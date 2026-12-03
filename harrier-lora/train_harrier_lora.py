"""2-GPU DDP GradCache LoRA trainer for microsoft/harrier-oss-v1-0.6b.

Key features:
- Exact parity with SentenceTransformer + TEI: Qwen3Model -> last_token_pool -> L2 normalize
- True GradCache (CachedMultipleNegativesRankingLoss) with cross-GPU all-gather across 2x RTX 3090
  enabling huge effective contrast batches (e.g., 64-128 queries x 256-512 candidates) even with
  3,000-char BEAM chunks and 3,500-token LongEmbed needle documents.
- Dual-mode query training (50% unprefixed for Hindsight/TEI default + 50% Harrier web_search_query
  instruction prefix) so the merged model excels in BOTH modes.
- Base-Harrier representation anchor (via `disable_adapter()`) on general/multilingual tasks to
  protect MTEB v2 / NanoBEIR / MIRACL / Belebele PT & ZH-TW without extra disk storage.
- Full-corpus held-out retrieval evaluation (Recall@1, Recall@10, MRR@10, nDCG@10) per task in
  BOTH unprefixed and prefixed modes.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModel, AutoTokenizer

HARRIER_QUERY_PREFIX = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "

HARRIER_LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def setup_distributed() -> tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local_rank}"))
        return rank, world_size, local_rank
    return 0, 1, 0


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    seq_lens = attention_mask.sum(dim=1) - 1
    batch_indices = torch.arange(last_hidden_states.size(0), device=last_hidden_states.device)
    return last_hidden_states[batch_indices, seq_lens]


def encode_chunk(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: list[str],
    max_len: int,
    device: torch.device,
) -> torch.Tensor:
    tok = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    tok = {k: v.to(device, non_blocking=True) for k, v in tok.items()}
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(**tok)
        pooled = last_token_pool(out.last_hidden_state, tok["attention_mask"])
    return F.normalize(pooled.float(), p=2, dim=-1)


@torch.no_grad()
def encode_all(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: list[str],
    max_len: int,
    device: torch.device,
    chunk_size: int = 16,
) -> torch.Tensor:
    """Length-sorted chunked encoding for fast evaluation and Pass-1 GradCache."""
    n = len(texts)
    if n == 0:
        return torch.empty((0, 1024), device=device, dtype=torch.float32)
    order = sorted(range(n), key=lambda i: len(texts[i]))
    embs_out = None
    i = 0
    while i < n:
        # Adaptive chunk size based on character length so long 3.5K-token docs don't OOM
        longest = len(texts[order[min(n - 1, i + chunk_size - 1)]])
        if longest > 6000:
            bs = 2
        elif longest > 2500:
            bs = 4
        elif longest > 1200:
            bs = 8
        else:
            bs = chunk_size
        idx = order[i : i + bs]
        e = encode_chunk(model, tokenizer, [texts[k] for k in idx], max_len=max_len, device=device)
        if embs_out is None:
            embs_out = torch.empty((n, e.shape[-1]), device=device, dtype=torch.float32)
        embs_out[idx] = e
        i += bs
    return embs_out


@torch.no_grad()
def evaluate_full_corpus(
    model: torch.nn.Module,
    tokenizer: Any,
    val_rows: list[dict[str, Any]],
    max_len: int,
    device: torch.device,
    use_prefix: bool = False,
) -> dict[str, Any]:
    """Evaluate Recall@1, Recall@10, MRR@10, nDCG@10 against the FULL combined validation corpus."""
    model.eval()
    # Build deduplicated shared document corpus across all val tasks (positive + all hard negatives)
    doc_to_id: dict[str, int] = {}
    corpus_docs: list[str] = []
    queries: list[str] = []
    pos_ids: list[int] = []
    hard_neg_ids: list[list[int]] = []
    tasks: list[str] = []

    for r in val_rows:
        pos = r["positive"]
        if pos not in doc_to_id:
            doc_to_id[pos] = len(corpus_docs)
            corpus_docs.append(pos)
        h_ids = []
        for ng in r.get("negatives") or []:
            if ng not in doc_to_id:
                doc_to_id[ng] = len(corpus_docs)
                corpus_docs.append(ng)
            h_ids.append(doc_to_id[ng])
        q_txt = (HARRIER_QUERY_PREFIX + r["query"]) if use_prefix else r["query"]
        queries.append(q_txt)
        pos_ids.append(doc_to_id[pos])
        hard_neg_ids.append(h_ids)
        tasks.append(r.get("task", "unknown"))

    q_emb = encode_all(model, tokenizer, queries, max_len=min(512, max_len), device=device, chunk_size=32)
    d_emb = encode_all(model, tokenizer, corpus_docs, max_len=max_len, device=device, chunk_size=16)

    # Full-corpus similarity matrix: [N_q, N_corpus]
    sims = (q_emb @ d_emb.T).cpu().numpy()
    per_task = collections.defaultdict(lambda: {"r1": 0.0, "r10": 0.0, "mrr10": 0.0, "ndcg10": 0.0, "hn_r1": 0.0, "n": 0})

    for i in range(len(queries)):
        row = sims[i]
        pid = pos_ids[i]
        pos_score = row[pid]
        # Exact rank (1-indexed) in full corpus
        rank = int((row > pos_score).sum()) + 1
        r1 = 1.0 if rank == 1 else 0.0
        r10 = 1.0 if rank <= 10 else 0.0
        mrr10 = (1.0 / rank) if rank <= 10 else 0.0
        ndcg10 = (1.0 / math.log2(rank + 1)) if rank <= 10 else 0.0

        # Also check 1-vs-hard-negatives accuracy
        h_scores = [row[hid] for hid in hard_neg_ids[i]]
        hn_r1 = 1.0 if (not h_scores or pos_score > max(h_scores)) else 0.0

        st = per_task[tasks[i]]
        st["r1"] += r1
        st["r10"] += r10
        st["mrr10"] += mrr10
        st["ndcg10"] += ndcg10
        st["hn_r1"] += hn_r1
        st["n"] += 1

    summary_tasks = {}
    tot_n = len(queries)
    tot_r1 = tot_r10 = tot_mrr = tot_ndcg = tot_hn = 0.0
    for t, st in sorted(per_task.items()):
        n = st["n"]
        tot_r1 += st["r1"]
        tot_r10 += st["r10"]
        tot_mrr += st["mrr10"]
        tot_ndcg += st["ndcg10"]
        tot_hn += st["hn_r1"]
        summary_tasks[t] = {
            "n": n,
            "R@1": round(100.0 * st["r1"] / n, 2),
            "R@10": round(100.0 * st["r10"] / n, 2),
            "nDCG@10": round(100.0 * st["ndcg10"] / n, 2),
            "HN_R@1": round(100.0 * st["hn_r1"] / n, 2),
        }

    return {
        "mode": "prefixed" if use_prefix else "unprefixed",
        "corpus_size": len(corpus_docs),
        "overall": {
            "n": tot_n,
            "R@1": round(100.0 * tot_r1 / max(1, tot_n), 2),
            "R@10": round(100.0 * tot_r10 / max(1, tot_n), 2),
            "MRR@10": round(100.0 * tot_mrr / max(1, tot_n), 2),
            "nDCG@10": round(100.0 * tot_ndcg / max(1, tot_n), 2),
            "HN_R@1": round(100.0 * tot_hn / max(1, tot_n), 2),
        },
        "tasks": summary_tasks,
    }


def gradcache_step(
    model_ddp: torch.nn.Module,
    raw_peft_model: Any,
    tokenizer: Any,
    batch_rows: list[dict[str, Any]],
    max_len: int,
    device: torch.device,
    rank: int,
    world_size: int,
    scale: float,
    anchor_weight: float,
    hard_neg_weight: float,
    n_hard_negs: int,
    rng: random.Random,
) -> tuple[float, float]:
    """One GradCache contrastive step across all GPUs with dual-mode queries + base-Harrier anchor."""
    B = len(batch_rows)
    queries: list[str] = []
    docs: list[str] = []
    weights: list[float] = []
    anchor_mask: list[float] = []

    for r in batch_rows:
        # 50% unprefixed (Hindsight TEI default), 50% Harrier native query prefix
        q_txt = (HARRIER_QUERY_PREFIX + r["query"]) if (rng.random() < 0.50) else r["query"]
        queries.append(q_txt)
        docs.append(r["positive"])
        negs = list(r.get("negatives") or [])
        while len(negs) < n_hard_negs:
            negs.append(negs[0] if negs else r["positive"])
        docs.extend(negs[:n_hard_negs])
        weights.append(float(r.get("weight", 1.0)))
        # Anchor general English and multilingual tasks lightly to base Harrier so MTEB/Belebele stay sharp
        t = r.get("task", "")
        is_anchor = 1.0 if (t == "general_en_replay" or t.startswith("multilingual_")) else 0.15
        anchor_mask.append(is_anchor)

    docs_per_q = 1 + n_hard_negs  # e.g. 4

    # ------------------------------------------------------------------
    # Pass 1 (no_grad): compute detached embeddings + base-Harrier anchor
    # ------------------------------------------------------------------
    model_ddp.eval()
    with torch.no_grad():
        q_det = encode_all(raw_peft_model, tokenizer, queries, max_len=min(512, max_len), device=device, chunk_size=16)
        d_det = encode_all(raw_peft_model, tokenizer, docs, max_len=max_len, device=device, chunk_size=8)

        if anchor_weight > 0:
            with raw_peft_model.disable_adapter():
                q_base = encode_all(raw_peft_model, tokenizer, queries, max_len=min(512, max_len), device=device, chunk_size=16)
                d_base = encode_all(raw_peft_model, tokenizer, docs, max_len=max_len, device=device, chunk_size=8)
        else:
            q_base = d_base = None

    # Gather detached embeddings from all ranks so every query contrasts against ALL GPUs' docs
    if world_size > 1:
        q_list = [torch.zeros_like(q_det) for _ in range(world_size)]
        d_list = [torch.zeros_like(d_det) for _ in range(world_size)]
        dist.all_gather(q_list, q_det)
        dist.all_gather(d_list, d_det)
        q_all = torch.cat(q_list, dim=0)
        d_all = torch.cat(d_list, dim=0)
    else:
        q_all = q_det
        d_all = d_det

    # Compute exact gradients w.r.t. local q_det and d_det on the full cross-GPU similarity matrix
    q_all = q_all.detach().clone().requires_grad_(True)
    d_all = d_all.detach().clone().requires_grad_(True)

    N_q = q_all.size(0)
    logits = (q_all @ d_all.T) * scale  # [world_size*B, world_size*B*docs_per_q]
    targets = torch.arange(N_q, device=device, dtype=torch.long) * docs_per_q

    # 1. Full cross-GPU InfoNCE (positive vs 3 explicit hard negs + all in-batch docs across GPUs)
    ce_full = F.cross_entropy(logits, targets, reduction="none")

    # 2. Explicit local hard-negative margin loss (positive vs its own 3 hard negatives)
    if hard_neg_weight > 0:
        local_block = logits.view(N_q, N_q, docs_per_q)[torch.arange(N_q, device=device), torch.arange(N_q, device=device)]
        ce_hard = F.cross_entropy(local_block, torch.zeros(N_q, device=device, dtype=torch.long), reduction="none")
    else:
        ce_hard = torch.zeros_like(ce_full)

    # Gather weights across ranks
    w_local = torch.tensor(weights, device=device, dtype=torch.float32)
    if world_size > 1:
        w_list = [torch.zeros_like(w_local) for _ in range(world_size)]
        dist.all_gather(w_list, w_local)
        w_all = torch.cat(w_list, dim=0)
    else:
        w_all = w_local

    # Scale loss by world_size so DDP's gradient averaging matches global mean
    contrast_loss = ((ce_full + hard_neg_weight * ce_hard) * w_all).mean()

    # 3. Local base-Harrier anchor loss (only on local slice, scaled cleanly)
    anchor_loss_val = 0.0
    total_loss = contrast_loss * world_size
    if anchor_weight > 0 and q_base is not None and d_base is not None:
        q_slice = q_all[rank * B : (rank + 1) * B]
        d_slice = d_all[rank * B * docs_per_q : (rank + 1) * B * docs_per_q]
        am_q = torch.tensor(anchor_mask, device=device, dtype=torch.float32)
        am_d = am_q.repeat_interleave(docs_per_q)
        anc_q = ((1.0 - (q_slice * q_base).sum(dim=-1)) * am_q).mean()
        anc_d = ((1.0 - (d_slice * d_base).sum(dim=-1)) * am_d).mean()
        anc_loss = anchor_weight * 0.5 * (anc_q + anc_d)
        anchor_loss_val = float(anc_loss.item())
        total_loss = total_loss + anc_loss

    total_loss.backward()
    q_grad_local = q_all.grad[rank * B : (rank + 1) * B].detach()
    d_grad_local = d_all.grad[rank * B * docs_per_q : (rank + 1) * B * docs_per_q].detach()

    # ------------------------------------------------------------------
    # Pass 2 (with grad, chunked + gradient checkpointing): backprop into LoRA!
    # ------------------------------------------------------------------
    model_ddp.train()
    # Chunk queries (short) and docs (adaptive by length to prevent OOM on 3.5K-token needle docs)
    all_chunks: list[tuple[list[str], torch.Tensor, int]] = []
    # Query chunks (batch 8)
    for s in range(0, B, 8):
        all_chunks.append((queries[s : s + 8], q_grad_local[s : s + 8], min(512, max_len)))
    # Doc chunks (adaptive by length)
    idx_d = 0
    while idx_d < len(docs):
        longest = max(len(x) for x in docs[idx_d : idx_d + 4])
        bs = 1 if longest > 5000 else (2 if longest > 2000 else 4)
        all_chunks.append((docs[idx_d : idx_d + bs], d_grad_local[idx_d : idx_d + bs], max_len))
        idx_d += bs

    # All DDP ranks must hit sync on the final chunk; wait: different ranks may have different chunk counts!
    # Therefore run all chunks under no_sync() and do ONE clean manual all_reduce on trainable grads after!
    sync_ctx = model_ddp.no_sync() if world_size > 1 else torch.enable_grad()
    with sync_ctx:
        for texts_c, grad_c, mlen in all_chunks:
            emb_c = encode_chunk(model_ddp, tokenizer, texts_c, max_len=mlen, device=device)
            surrogate = (emb_c * grad_c).sum()
            surrogate.backward()

    if world_size > 1:
        for p in raw_peft_model.parameters():
            if p.requires_grad and p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

    return float(contrast_loss.item()), anchor_loss_val


def main() -> None:
    p = argparse.ArgumentParser(description="2-GPU DDP GradCache LoRA trainer for Harrier-0.6B")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--train-file", required=True)
    p.add_argument("--val-file", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.08)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--batch-size-per-gpu", type=int, default=32, help="Outer GradCache queries per GPU (2 GPUs -> 64 queries, 256 docs)")
    p.add_argument("--n-hard-negs", type=int, default=3)
    p.add_argument("--max-len", type=int, default=3072)
    p.add_argument("--scale", type=float, default=20.0, help="Cosine logit scale (1 / tau)")
    p.add_argument("--anchor-weight", type=float, default=0.25)
    p.add_argument("--hard-neg-weight", type=float, default=0.35)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--eval-every-steps", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-baseline-eval", action="store_true")
    args = p.parse_args()

    rank, world_size, local_rank = setup_distributed()
    is_main = rank == 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed + rank)

    out_dir = Path(args.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Harrier-LoRA] Loading {args.model_dir} on {device} (world_size={world_size})...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModel.from_pretrained(args.model_dir, dtype=torch.bfloat16)
    base_model.config.use_cache = False

    lora_cfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=HARRIER_LORA_TARGETS,
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    peft_model.enable_input_require_grads()
    peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_model.to(device)

    if is_main:
        trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in peft_model.parameters())
        print(f"[Harrier-LoRA] Trainable params: {trainable:,} / {total:,} ({100.0 * trainable / total:.2f}%)", flush=True)

    train_rows = load_jsonl(args.train_file)
    val_rows = load_jsonl(args.val_file)
    if is_main:
        print(f"[Harrier-LoRA] Loaded {len(train_rows)} train, {len(val_rows)} val examples.", flush=True)

    history = []
    best_score = -1e9
    if is_main and not args.skip_baseline_eval:
        t0 = time.time()
        ev_un = evaluate_full_corpus(peft_model, tokenizer, val_rows, args.max_len, device, use_prefix=False)
        ev_pr = evaluate_full_corpus(peft_model, tokenizer, val_rows, args.max_len, device, use_prefix=True)
        print(f"[Baseline Eval ({time.time()-t0:.1f}s) UNPREFIXED] {json.dumps(ev_un)}", flush=True)
        print(f"[Baseline Eval PREFIXED] {json.dumps(ev_pr)}", flush=True)
        history.append({"step": 0, "epoch": 0.0, "unprefixed": ev_un, "prefixed": ev_pr})
        with open(out_dir / "eval_history.json", "w") as fh:
            json.dump(history, fh, indent=2)

    if world_size > 1:
        dist.barrier()
        model_ddp: torch.nn.Module = DDP(
            peft_model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False
        )
    else:
        model_ddp = peft_model

    global_bs = args.batch_size_per_gpu * world_size
    steps_per_epoch = len(train_rows) // global_bs
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if is_main:
        print(
            f"[Harrier-LoRA] global_bs={global_bs} ({global_bs * (1 + args.n_hard_negs)} docs/step), "
            f"{steps_per_epoch} steps/epoch, {total_steps} total steps, warmup={warmup_steps}",
            flush=True,
        )

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        rng_ep = random.Random(args.seed + epoch * 997)
        shuffled = list(train_rows)
        rng_ep.shuffle(shuffled)
        usable = shuffled[: steps_per_epoch * global_bs]

        t_start = time.time()
        run_c = run_a = 0.0
        run_n = 0

        for step_idx in range(steps_per_epoch):
            chunk_global = usable[step_idx * global_bs : (step_idx + 1) * global_bs]
            my_batch = chunk_global[rank * args.batch_size_per_gpu : (rank + 1) * args.batch_size_per_gpu]

            optimizer.zero_grad(set_to_none=True)
            c_loss, a_loss = gradcache_step(
                model_ddp=model_ddp,
                raw_peft_model=peft_model,
                tokenizer=tokenizer,
                batch_rows=my_batch,
                max_len=args.max_len,
                device=device,
                rank=rank,
                world_size=world_size,
                scale=args.scale,
                anchor_weight=args.anchor_weight,
                hard_neg_weight=args.hard_neg_weight,
                n_hard_negs=args.n_hard_negs,
                rng=rng_ep,
            )
            torch.nn.utils.clip_grad_norm_(
                [p for p in peft_model.parameters() if p.requires_grad], args.max_grad_norm
            )
            optimizer.step()
            scheduler.step()
            global_step += 1

            run_c += c_loss
            run_a += a_loss
            run_n += 1

            if is_main and (global_step % 10 == 0 or step_idx == steps_per_epoch - 1):
                lr_now = scheduler.get_last_lr()[0]
                print(
                    f"  ep={epoch}/{args.epochs} step={global_step}/{total_steps} "
                    f"contrast={run_c/run_n:.4f} anchor={run_a/run_n:.4f} lr={lr_now:.2e} ({time.time()-t_start:.0f}s)",
                    flush=True,
                )
                run_c = run_a = 0.0
                run_n = 0

            if args.eval_every_steps > 0 and global_step % args.eval_every_steps == 0 and step_idx < steps_per_epoch - 1:
                if world_size > 1:
                    dist.barrier()
                if is_main:
                    ev_un = evaluate_full_corpus(peft_model, tokenizer, val_rows, args.max_len, device, use_prefix=False)
                    ev_pr = evaluate_full_corpus(peft_model, tokenizer, val_rows, args.max_len, device, use_prefix=True)
                    print(f"[Eval step={global_step} UNPREFIXED] {json.dumps(ev_un)}", flush=True)
                    print(f"[Eval step={global_step} PREFIXED] {json.dumps(ev_pr)}", flush=True)
                    history.append({"step": global_step, "epoch": round(epoch - 1 + (step_idx + 1) / steps_per_epoch, 3), "unprefixed": ev_un, "prefixed": ev_pr})
                    with open(out_dir / "eval_history.json", "w") as fh:
                        json.dump(history, fh, indent=2)
                    score = 0.5 * (ev_un["overall"]["nDCG@10"] + ev_pr["overall"]["nDCG@10"])
                    if score > best_score:
                        best_score = score
                        peft_model.save_pretrained(out_dir / "best_adapter")
                        print(f"  -> Saved new best adapter (dual nDCG@10={score:.2f})", flush=True)
                if world_size > 1:
                    dist.barrier()

        # End-of-epoch eval
        if world_size > 1:
            dist.barrier()
        if is_main:
            ev_un = evaluate_full_corpus(peft_model, tokenizer, val_rows, args.max_len, device, use_prefix=False)
            ev_pr = evaluate_full_corpus(peft_model, tokenizer, val_rows, args.max_len, device, use_prefix=True)
            print(f"[End Epoch {epoch} UNPREFIXED] {json.dumps(ev_un)}", flush=True)
            print(f"[End Epoch {epoch} PREFIXED] {json.dumps(ev_pr)}", flush=True)
            history.append({"step": global_step, "epoch": float(epoch), "unprefixed": ev_un, "prefixed": ev_pr})
            with open(out_dir / "eval_history.json", "w") as fh:
                json.dump(history, fh, indent=2)
            peft_model.save_pretrained(out_dir / f"epoch_{epoch}_adapter")
            score = 0.5 * (ev_un["overall"]["nDCG@10"] + ev_pr["overall"]["nDCG@10"])
            if score > best_score:
                best_score = score
                peft_model.save_pretrained(out_dir / "best_adapter")
                print(f"  -> Saved new best adapter (dual nDCG@10={score:.2f})", flush=True)
        if world_size > 1:
            dist.barrier()

    if is_main:
        print(f"[Harrier-LoRA] Training complete! Best adapter saved to {out_dir / 'best_adapter'}", flush=True)
    cleanup_distributed()


if __name__ == "__main__":
    main()
