#!/usr/bin/env python3
"""PEFT LoRA Trainer for `mixedbread-ai/mxbai-rerank-large-v2` (Agent-Memory Reranker).

Follows RERANKER_PLAN.md (v4 hardened) strictly:
  - Exact verified prompt template matching `MxbaiRerankV2` and vLLM `mxbai_rerank_v2.jinja`.
  - Exact scoring token IDs: "0" (15) and "1" (16), raw margin s = logit("1") - logit("0").
  - Frozen `embed_tokens` and `lm_head` (`tie_word_embeddings=true` — never touched).
  - VRAM-optimal last-token 2-row projection (never allocates [B, L, 151936] vocab logits).
  - Minimal 2-term default loss:
      1. Pointwise BCE: BCEWithLogits(s - b0, y; pos_weight) with FIXED b0=6.0 (never learned).
      2. Anchor Margin MSE: lambda_anchor * mean((s_ft - s_base)^2) on unlabeled permissive English.
    Optional ablation flags (--listwise-weight, --teacher-kl-weight on mined-only pairs) default to 0.0.
  - Dynamic token-budget microbatching so 1K-6K char dialogue chunks never OOM on 18 GiB VRAM.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

MXBAI_PREFIX = (
    "<|im_start|>system\n"
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\n"
)
MXBAI_TASK_PROMPT = (
    "You are a search relevance expert who evaluates how well documents match search queries. "
    "For each query-document pair, carefully analyze the semantic relationship between them, "
    "then provide your binary relevance judgment (0 for not relevant, 1 for relevant).\nRelevance:"
)
MXBAI_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"


@dataclass
class EncodedPair:
    input_ids: list[int]
    label: float          # 1.0 or 0.0 for supervised; NaN for anchor
    weight: float
    is_anchor: bool
    base_margin: float    # s_base for anchor pairs, 0.0 otherwise
    task: str
    list_id: str
    neg_source: str       # "pos", "constructed", "mined", "anchor"
    teacher_prob: float   # -1.0 if unused


class MxbaiEncoder:
    def __init__(self, tokenizer: Any, max_length: int = 4096) -> None:
        self.tok = tokenizer
        self.max_length = max_length
        self.prefix_ids = self.tok.encode(MXBAI_PREFIX, add_special_tokens=False)
        self.task_ids = self.tok.encode("\n" + MXBAI_TASK_PROMPT, add_special_tokens=False)
        self.suffix_ids = self.tok.encode(MXBAI_SUFFIX, add_special_tokens=False)
        self.overhead = len(self.prefix_ids) + len(self.task_ids) + len(self.suffix_ids)

    def encode(self, query: str, doc: str) -> list[int]:
        q_ids = self.tok.encode(
            f"query: {query}",
            add_special_tokens=False,
            truncation=True,
            max_length=min(1024, self.max_length // 3),
        )
        doc_budget = max(64, self.max_length - self.overhead - len(q_ids) - 4)
        d_ids = self.tok.encode(
            f"\ndocument: {doc}",
            add_special_tokens=False,
            truncation=True,
            max_length=doc_budget,
        )
        return self.prefix_ids + q_ids + d_ids + self.task_ids + self.suffix_ids


def load_supervised_pairs(
    path: Path,
    enc: MxbaiEncoder,
    max_negs_per_list: int = 8,
    seed: int = 42,
) -> list[EncodedPair]:
    rng = random.Random(seed)
    pairs: list[EncodedPair] = []
    n_lists = 0
    with open(path, encoding="utf-8") as fh:
        lines = [line for line in fh if line.strip()]
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        n_lists += 1
        lid = str(row.get("id", f"list_{n_lists}"))
        task = str(row.get("task", "unknown"))
        query = str(row["query"])
        weight = float(row.get("weight", 1.0))

        positives = row.get("positives") or ([] if not row.get("positive") else [row["positive"]])
        for p in positives:
            txt = p["text"] if isinstance(p, dict) else str(p)
            if not txt.strip():
                continue
            pairs.append(
                EncodedPair(
                    input_ids=enc.encode(query, txt),
                    label=1.0,
                    weight=weight,
                    is_anchor=False,
                    base_margin=0.0,
                    task=task,
                    list_id=lid,
                    neg_source="pos",
                    teacher_prob=-1.0,
                )
            )

        raw_negs = list(row.get("negatives") or [])
        if len(raw_negs) > max_negs_per_list:
            # Preserve constructed negatives preferentially, subsample mined if excess
            constructed = [n for n in raw_negs if (not isinstance(n, dict)) or n.get("source", "constructed") == "constructed"]
            mined = [n for n in raw_negs if isinstance(n, dict) and n.get("source") == "mined"]
            rng.shuffle(constructed)
            rng.shuffle(mined)
            raw_negs = (constructed + mined)[:max_negs_per_list]

        for n in raw_negs:
            if isinstance(n, dict):
                txt = str(n.get("text", ""))
                src = str(n.get("source", "constructed"))
                t_prob = float(n["teacher_prob"]) if n.get("teacher_prob") is not None else -1.0
            else:
                txt = str(n)
                src = "constructed"
                t_prob = -1.0
            if not txt.strip():
                continue
            pairs.append(
                EncodedPair(
                    input_ids=enc.encode(query, txt),
                    label=0.0,
                    weight=weight,
                    is_anchor=False,
                    base_margin=0.0,
                    task=task,
                    list_id=lid,
                    neg_source=src,
                    teacher_prob=t_prob,
                )
            )
    print(
        f"[data] Loaded {n_lists:,} supervised lists -> {len(pairs):,} pairs "
        f"(pos={sum(1 for x in pairs if x.label > 0.5):,}, neg={sum(1 for x in pairs if x.label <= 0.5):,}) from {path.name}",
        flush=True,
    )
    return pairs


def load_anchor_pairs(path: Path, enc: MxbaiEncoder, max_docs_per_list: int = 6) -> list[EncodedPair]:
    pairs: list[EncodedPair] = []
    n_lists = 0
    with open(path, encoding="utf-8") as fh:
        lines = [line for line in fh if line.strip()]
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        n_lists += 1
        lid = str(row.get("id", f"anc_{n_lists}"))
        task = str(row.get("task", "anchor"))
        query = str(row["query"])
        docs = row.get("docs") or []
        margins = row.get("base_margins") or []
        if len(docs) != len(margins):
            continue
        for doc, bm in list(zip(docs, margins))[:max_docs_per_list]:
            if not str(doc).strip():
                continue
            pairs.append(
                EncodedPair(
                    input_ids=enc.encode(query, str(doc)),
                    label=float("nan"),
                    weight=1.0,
                    is_anchor=True,
                    base_margin=float(bm),
                    task=task,
                    list_id=lid,
                    neg_source="anchor",
                    teacher_prob=-1.0,
                )
            )
    print(f"[data] Loaded {n_lists:,} anchor lists -> {len(pairs):,} pre-scored pairs from {path.name}", flush=True)
    return pairs


def pack_token_batches(
    pairs: list[EncodedPair],
    max_tokens: int,
    max_batch_size: int,
    rng: random.Random,
    shuffle_buckets: bool = True,
) -> list[list[EncodedPair]]:
    """Length-sorted dynamic microbatching to maximize Blackwell throughput without OOM."""
    if not pairs:
        return []
    # Add mild random jitter to lengths before sorting so epochs don't form identical batches
    keyed = sorted(pairs, key=lambda x: len(x.input_ids) + (rng.randint(-32, 32) if shuffle_buckets else 0))
    batches: list[list[EncodedPair]] = []
    cur: list[EncodedPair] = []
    cur_max_len = 0
    for item in keyed:
        l = len(item.input_ids)
        next_max = max(cur_max_len, l)
        if cur and (len(cur) >= max_batch_size or next_max * (len(cur) + 1) > max_tokens):
            batches.append(cur)
            cur = [item]
            cur_max_len = l
        else:
            cur.append(item)
            cur_max_len = next_max
    if cur:
        batches.append(cur)
    if shuffle_buckets:
        rng.shuffle(batches)
    return batches


def compute_margins(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    w_diff: torch.Tensor,
) -> torch.Tensor:
    """Compute exact s = logit('1') - logit('0') via float32 last-token 2-row projection (matches vLLM exact fp32 score_weight)."""
    base_causal = model.get_base_model() if hasattr(model, "get_base_model") else model
    out = base_causal.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    )
    last_h = out.last_hidden_state[:, -1, :].float()  # [B, H]
    return torch.matmul(last_h, w_diff.float())


def collate_batch(
    batch: list[EncodedPair],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_l = max(len(x.input_ids) for x in batch)
    # Round up to multiple of 8 for Tensor Core alignment
    max_l = ((max_l + 7) // 8) * 8
    bs = len(batch)
    input_ids = torch.full((bs, max_l), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bs, max_l), dtype=torch.long)
    for i, item in enumerate(batch):
        l = len(item.input_ids)
        input_ids[i, max_l - l :] = torch.tensor(item.input_ids, dtype=torch.long)
        attn_mask[i, max_l - l :] = 1
    return input_ids.to(device, non_blocking=True), attn_mask.to(device, non_blocking=True)


def _auroc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return 0.0
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


@torch.no_grad()
def evaluate_dev(
    model: torch.nn.Module,
    w_diff: torch.Tensor,
    sup_val: list[EncodedPair],
    anc_val: list[EncodedPair],
    pad_id: int,
    device: torch.device,
    b0: float,
    pos_weight: float,
    max_tokens: int,
) -> dict[str, Any]:
    model.eval()
    rng = random.Random(0)

    # 1. Supervised val
    sup_batches = pack_token_batches(sup_val, max_tokens=max_tokens * 2, max_batch_size=32, rng=rng, shuffle_buckets=False)
    by_list: dict[str, list[tuple[float, float, str]]] = collections.defaultdict(list)
    pos_m, neg_m = [], []
    loss_sum, loss_n = 0.0, 0
    pw_t = torch.tensor(pos_weight, device=device, dtype=torch.float32)

    for batch in sup_batches:
        ids, mask = collate_batch(batch, pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            margins = compute_margins(model, ids, mask, w_diff)
        labels = torch.tensor([x.label for x in batch], device=device, dtype=torch.float32)
        losses = F.binary_cross_entropy_with_logits(margins - b0, labels, pos_weight=pw_t, reduction="none")
        loss_sum += float(losses.sum().item())
        loss_n += len(batch)
        for x, m in zip(batch, margins.cpu().tolist()):
            by_list[x.list_id].append((m, x.label, x.task))
            (pos_m if x.label > 0.5 else neg_m).append(m)

    # MRR@10 on answerable lists + Abstention AUROC (answerable list max vs all-negative list max)
    mrrs = []
    ans_max, abs_max = [], []
    by_task_mrr: dict[str, list[float]] = collections.defaultdict(list)
    for lid, items in by_list.items():
        items_sorted = sorted(items, key=lambda t: t[0], reverse=True)
        task = items[0][2]
        has_pos = any(y > 0.5 for _, y, _ in items)
        top_score = items_sorted[0][0]
        if has_pos:
            ans_max.append(top_score)
            rr = 0.0
            for rank, (_, y, _) in enumerate(items_sorted[:10], start=1):
                if y > 0.5:
                    rr = 1.0 / rank
                    break
            mrrs.append(rr)
            by_task_mrr[task].append(rr)
        else:
            abs_max.append(top_score)

    # 2. Anchor drift val
    anc_mae, anc_mse = None, None
    if anc_val:
        anc_batches = pack_token_batches(anc_val, max_tokens=max_tokens * 2, max_batch_size=32, rng=rng, shuffle_buckets=False)
        abs_errs, sq_errs = [], []
        for batch in anc_batches:
            ids, mask = collate_batch(batch, pad_id, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                margins = compute_margins(model, ids, mask, w_diff)
            base_m = torch.tensor([x.base_margin for x in batch], device=device, dtype=torch.float32)
            diff = (margins - base_m).cpu()
            abs_errs.extend(diff.abs().tolist())
            sq_errs.extend((diff ** 2).tolist())
        anc_mae = round(sum(abs_errs) / max(1, len(abs_errs)), 4)
        anc_mse = round(sum(sq_errs) / max(1, len(sq_errs)), 4)

    model.train()
    return {
        "val_bce": round(loss_sum / max(1, loss_n), 4),
        "val_mrr10": round(100.0 * sum(mrrs) / max(1, len(mrrs)), 2),
        "val_abstention_auroc": round(_auroc(ans_max, abs_max), 4) if abs_max and ans_max else None,
        "val_pos_margin_mean": round(sum(pos_m) / max(1, len(pos_m)), 3),
        "val_neg_margin_mean": round(sum(neg_m) / max(1, len(neg_m)), 3),
        "val_margin_gap": round((sum(pos_m) / max(1, len(pos_m))) - (sum(neg_m) / max(1, len(neg_m))), 3),
        "anchor_val_mae": anc_mae,
        "anchor_val_mse": anc_mse,
        "by_task_mrr10": {k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(by_task_mrr.items())},
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Train PEFT LoRA for mixedbread-ai/mxbai-rerank-large-v2")
    p.add_argument("--base-model", default="mixedbread-ai/mxbai-rerank-large-v2")
    p.add_argument("--train-sup", required=True, help="Supervised agent-memory train JSONL")
    p.add_argument("--val-sup", required=True, help="Supervised agent-memory val JSONL")
    p.add_argument("--train-anchor", default=None, help="Pre-scored unlabeled English anchor train JSONL")
    p.add_argument("--val-anchor", default=None, help="Pre-scored unlabeled English anchor val JSONL")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--max-tokens-per-batch", type=int, default=6144)
    p.add_argument("--max-batch-size", type=int, default=16)
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.06)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--b0", type=float, default=6.0, help="Fixed BCE margin offset (6.0 for large-v2, never learned)")
    p.add_argument("--pos-weight", type=float, default=2.5, help="BCE positive class weight")
    p.add_argument("--lambda-anchor", type=float, default=0.15, help="Anchor Margin MSE weight")
    p.add_argument("--teacher-kl-weight", type=float, default=0.0, help="Optional ablation: mined-only teacher KL weight")
    p.add_argument("--max-negs-per-list", type=int, default=8)
    p.add_argument("--eval-every-steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    device = torch.device("cuda:0")
    print(f"[train] Loading {args.base_model} in bfloat16...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, padding_side="left")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    id_0 = tokenizer.encode("0", add_special_tokens=False)
    id_1 = tokenizer.encode("1", add_special_tokens=False)
    assert id_0 == [15] and id_1 == [16], f"Expected mxbai Qwen2 token IDs [15]/[16], got {id_0}/{id_1}"
    no_id, yes_id = id_0[0], id_1[0]

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    assert getattr(base_model.lm_head, "bias", None) is None, "Expected bias-free lm_head"
    assert getattr(base_model.config, "tie_word_embeddings", True), "Verify tie_word_embeddings assumption"
    base_model.config.use_cache = False

    # Extract frozen 2-row projection vector in float32 BEFORE PEFT wrapping (exact match to vLLM from_2_way_softmax)
    with torch.no_grad():
        w_diff = (base_model.lm_head.weight[yes_id].float() - base_model.lm_head.weight[no_id].float()).detach().clone()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    # Assert embed_tokens and lm_head remain strictly frozen
    for n, param in model.named_parameters():
        if "embed_tokens" in n or "lm_head" in n:
            assert not param.requires_grad, f"Tied weight {n} must remain frozen!"

    # Startup exactness assertion: 2-row projection == full lm_head logits_to_keep=1
    enc = MxbaiEncoder(tokenizer, max_length=args.max_length)
    probe_ids = torch.tensor([enc.encode("test query", "test document")], dtype=torch.long, device=device)
    probe_mask = torch.ones_like(probe_ids)
    model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        m_fast = compute_margins(model, probe_ids, probe_mask, w_diff)
        full_out = model(input_ids=probe_ids, attention_mask=probe_mask, logits_to_keep=1)
        m_full = (full_out.logits[:, -1, yes_id] - full_out.logits[:, -1, no_id]).float()
    diff_check = float((m_fast - m_full).abs().max().item())
    assert diff_check < 0.25, f"2-row projection mismatch (exceeds bf16 ULP): {diff_check}"
    print(f"[train] Verified 2-row last-token projection parity: diff={diff_check:.6f}, probe_margin={m_fast.item():.4f}", flush=True)

    # Load datasets
    sup_train = load_supervised_pairs(Path(args.train_sup), enc, max_negs_per_list=args.max_negs_per_list, seed=args.seed)
    sup_val = load_supervised_pairs(Path(args.val_sup), enc, max_negs_per_list=12, seed=args.seed + 1)
    anc_train = load_anchor_pairs(Path(args.train_anchor), enc) if args.train_anchor else []
    anc_val = load_anchor_pairs(Path(args.val_anchor), enc) if args.val_anchor else []

    # Step 0 baseline validation
    init_metrics = evaluate_dev(
        model, w_diff, sup_val, anc_val, tokenizer.pad_token_id, device, args.b0, args.pos_weight, args.max_tokens_per_batch
    )
    print(f"[eval step=0] {json.dumps(init_metrics)}", flush=True)
    history: list[dict[str, Any]] = [{"step": 0, "epoch": 0.0, **init_metrics}]
    best_score = init_metrics["val_mrr10"] - 0.5 * (init_metrics["anchor_val_mae"] or 0.0)

    rng = random.Random(args.seed)
    est_sup_batches = len(pack_token_batches(sup_train, args.max_tokens_per_batch, args.max_batch_size, rng))
    steps_per_epoch = max(1, math.ceil(est_sup_batches / args.grad_accum_steps))
    total_steps = steps_per_epoch * args.epochs

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_steps * args.warmup_ratio)),
        num_training_steps=total_steps,
    )
    pw_t = torch.tensor(args.pos_weight, device=device, dtype=torch.float32)

    print(
        f"[train] Starting LoRA training: epochs={args.epochs}, est_steps={total_steps}, "
        f"b0={args.b0}, pos_weight={args.pos_weight}, lambda_anchor={args.lambda_anchor}",
        flush=True,
    )

    global_step = 0
    t_start = time.time()
    anc_batches_pool: list[list[EncodedPair]] = []
    anc_idx = 0

    def next_anchor_batch() -> list[EncodedPair] | None:
        nonlocal anc_batches_pool, anc_idx
        if not anc_train:
            return None
        if anc_idx >= len(anc_batches_pool):
            anc_batches_pool = pack_token_batches(
                anc_train, args.max_tokens_per_batch, args.max_batch_size, rng, shuffle_buckets=True
            )
            anc_idx = 0
        b = anc_batches_pool[anc_idx]
        anc_idx += 1
        return b

    model.train()
    for ep in range(1, args.epochs + 1):
        sup_batches = pack_token_batches(
            sup_train, args.max_tokens_per_batch, args.max_batch_size, rng, shuffle_buckets=True
        )
        optimizer.zero_grad(set_to_none=True)
        running_sup_loss = 0.0
        running_anc_loss = 0.0
        micro_in_step = 0

        for b_idx, batch in enumerate(sup_batches, start=1):
            ids, mask = collate_batch(batch, tokenizer.pad_token_id, device)
            labels = torch.tensor([x.label for x in batch], device=device, dtype=torch.float32)
            weights = torch.tensor([x.weight for x in batch], device=device, dtype=torch.float32)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                margins = compute_margins(model, ids, mask, w_diff)

            bce_vec = F.binary_cross_entropy_with_logits(
                margins - args.b0, labels, pos_weight=pw_t, reduction="none"
            )
            sup_loss = (bce_vec * weights).sum() / weights.sum().clamp(min=1e-6)

            # Optional mined-only teacher KL ablation (NEVER applied to constructed negatives!)
            if args.teacher_kl_weight > 0.0:
                mined_mask = torch.tensor(
                    [1.0 if (x.neg_source == "mined" and x.teacher_prob >= 0.0) else 0.0 for x in batch],
                    device=device,
                    dtype=torch.float32,
                )
                if mined_mask.sum().item() > 0:
                    t_probs = torch.tensor(
                        [max(1e-4, min(1.0 - 1e-4, x.teacher_prob)) if x.teacher_prob >= 0.0 else 0.5 for x in batch],
                        device=device,
                        dtype=torch.float32,
                    )
                    kl_vec = F.binary_cross_entropy_with_logits(margins - args.b0, t_probs, reduction="none")
                    sup_loss = sup_loss + args.teacher_kl_weight * (kl_vec * mined_mask).sum() / mined_mask.sum()

            (sup_loss / args.grad_accum_steps).backward()
            running_sup_loss += float(sup_loss.item())
            micro_in_step += 1

            is_step_boundary = (micro_in_step == args.grad_accum_steps) or (b_idx == len(sup_batches))
            if is_step_boundary:
                # One anchor microbatch per optimizer step keeps MTEB Eng v2 rock-solid with minimal overhead
                if args.lambda_anchor > 0.0 and anc_train:
                    ab = next_anchor_batch()
                    if ab:
                        a_ids, a_mask = collate_batch(ab, tokenizer.pad_token_id, device)
                        a_base = torch.tensor([x.base_margin for x in ab], device=device, dtype=torch.float32)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            a_margins = compute_margins(model, a_ids, a_mask, w_diff)
                        anc_loss = F.mse_loss(a_margins, a_base)
                        (args.lambda_anchor * anc_loss).backward()
                        running_anc_loss += float(anc_loss.item())

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 10 == 0 or global_step == 1:
                    lr_now = scheduler.get_last_lr()[0]
                    vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    print(
                        f"  [ep {ep} step {global_step}/{total_steps}] "
                        f"sup_bce={running_sup_loss / max(1, micro_in_step):.4f} "
                        f"anc_mse={running_anc_loss:.4f} grad={float(grad_norm):.2f} "
                        f"lr={lr_now:.2e} peak_vram={vram_gb:.2f}GiB ({time.time()-t_start:.0f}s)",
                        flush=True,
                    )

                running_sup_loss = 0.0
                running_anc_loss = 0.0
                micro_in_step = 0

                if args.eval_every_steps > 0 and global_step % args.eval_every_steps == 0:
                    metrics = evaluate_dev(
                        model, w_diff, sup_val, anc_val, tokenizer.pad_token_id, device,
                        args.b0, args.pos_weight, args.max_tokens_per_batch,
                    )
                    rec = {"step": global_step, "epoch": round(ep - 1 + b_idx / len(sup_batches), 3), **metrics}
                    history.append(rec)
                    print(f"[eval step={global_step}] {json.dumps(metrics)}", flush=True)
                    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
                    score = metrics["val_mrr10"] - 0.5 * (metrics["anchor_val_mae"] or 0.0)
                    if score > best_score:
                        best_score = score
                        model.save_pretrained(str(out_dir / "best_adapter"))
                        tokenizer.save_pretrained(str(out_dir / "best_adapter"))
                        print(f"  -> Saved new best_adapter (composite={score:.2f})", flush=True)

        # End-of-epoch eval & checkpoint
        metrics = evaluate_dev(
            model, w_diff, sup_val, anc_val, tokenizer.pad_token_id, device,
            args.b0, args.pos_weight, args.max_tokens_per_batch,
        )
        rec = {"step": global_step, "epoch": float(ep), **metrics}
        history.append(rec)
        print(f"[eval epoch={ep}] {json.dumps(metrics)}", flush=True)
        (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        ep_dir = out_dir / f"epoch_{ep}_adapter"
        model.save_pretrained(str(ep_dir))
        tokenizer.save_pretrained(str(ep_dir))
        score = metrics["val_mrr10"] - 0.5 * (metrics["anchor_val_mae"] or 0.0)
        if score >= best_score:
            best_score = score
            model.save_pretrained(str(out_dir / "best_adapter"))
            tokenizer.save_pretrained(str(out_dir / "best_adapter"))
            print(f"  -> Updated best_adapter at epoch {ep}", flush=True)

    print(f"[train] Done in {(time.time() - t_start) / 60.0:.1f} min. Outputs in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
