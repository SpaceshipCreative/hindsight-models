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
import hashlib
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
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModel, AutoTokenizer

HARRIER_QUERY_PREFIX = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
HINDSIGHT_PROD_QUERY_PREFIX = "Instruct: Given a search query, retrieve relevant memories that answer the query\nQuery: "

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


def stable_int64_hash(text: str) -> int:
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little", signed=True)
    return val if val != 0 else 1


def summarize_cosines(vals: list[float] | np.ndarray) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float32)
    if arr.size == 0:
        return {}
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "frac_ge_030": round(float((arr >= 0.30).mean()), 4),
        "frac_ge_070": round(float((arr >= 0.70).mean()), 4),
    }


def multi_gold_ndcg_at_k(gold_ranks_1idx: list[int], k: int = 10) -> float:
    """Exact binary multi-positive nDCG@k given 1-indexed ranks of all gold documents."""
    if not gold_ranks_1idx:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1) for r in gold_ranks_1idx if r <= k)
    n_ideal = min(k, len(gold_ranks_1idx))
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, n_ideal + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


@torch.no_grad()
def evaluate_full_corpus(
    model: torch.nn.Module,
    tokenizer: Any,
    val_rows: list[dict[str, Any]],
    max_len: int,
    device: torch.device,
    use_prefix: bool = False,
) -> dict[str, Any]:
    """Evaluate multi-positive Recall@1/@10/@50, MRR@10, nDCG@10, HN_R@1, and cosine calibration."""
    model.eval()
    doc_to_id: dict[str, int] = {}
    corpus_docs: list[str] = []

    def add_doc(txt: str) -> int:
        if txt not in doc_to_id:
            doc_to_id[txt] = len(corpus_docs)
            corpus_docs.append(txt)
        return doc_to_id[txt]

    # Merge any rows sharing identical (task, normalized_query) into a single multi-gold query
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    ordered_keys: list[tuple[str, str]] = []
    for r in val_rows:
        task = r.get("task", "unknown")
        q_raw = r["query"].strip()
        key = (task, q_raw.lower())
        if key not in grouped:
            grouped[key] = {"task": task, "query": q_raw, "pos_ids": set(), "neg_ids": set()}
            ordered_keys.append(key)
        pos_list = r.get("positives") or [r["positive"]]
        for p_txt in pos_list:
            if p_txt:
                grouped[key]["pos_ids"].add(add_doc(p_txt))
        for ng in r.get("negatives") or []:
            if ng:
                grouped[key]["neg_ids"].add(add_doc(ng))

    queries: list[str] = []
    pos_id_sets: list[set[int]] = []
    hard_neg_id_lists: list[list[int]] = []
    tasks: list[str] = []
    for key in ordered_keys:
        g = grouped[key]
        p_set = g["pos_ids"]
        # A gold doc can never also be counted as a hard negative for the same query
        h_list = sorted(g["neg_ids"] - p_set)
        q_txt = (HARRIER_QUERY_PREFIX + g["query"]) if use_prefix else g["query"]
        queries.append(q_txt)
        pos_id_sets.append(p_set)
        hard_neg_id_lists.append(h_list)
        tasks.append(g["task"])

    q_emb = encode_all(model, tokenizer, queries, max_len=min(512, max_len), device=device, chunk_size=32)
    d_emb = encode_all(model, tokenizer, corpus_docs, max_len=max_len, device=device, chunk_size=16)

    sims = (q_emb @ d_emb.T).cpu().numpy()
    per_task = collections.defaultdict(
        lambda: {"r1": 0.0, "r10": 0.0, "r50": 0.0, "mrr10": 0.0, "ndcg10": 0.0, "hn_r1": 0.0, "n": 0}
    )
    pos_cosines: list[float] = []
    rand_cosines: list[float] = []
    rng = np.random.default_rng(42)

    for i in range(len(queries)):
        row = sims[i]
        p_ids = sorted(pos_id_sets[i])
        gold_scores = [float(row[pid]) for pid in p_ids]
        best_pos = max(gold_scores)
        pos_cosines.append(best_pos)

        # Exact 1-indexed ranks of all gold docs (ties broken conservatively)
        gold_ranks = [int((row > row[pid]).sum()) + 1 for pid in p_ids]
        best_rank = min(gold_ranks)

        r1 = 1.0 if best_rank == 1 else 0.0
        r10 = 1.0 if best_rank <= 10 else 0.0
        r50 = 1.0 if best_rank <= 50 else 0.0
        mrr10 = (1.0 / best_rank) if best_rank <= 10 else 0.0
        ndcg10 = multi_gold_ndcg_at_k(gold_ranks, k=10)

        h_scores = [float(row[hid]) for hid in hard_neg_id_lists[i]]
        hn_r1 = 1.0 if (not h_scores or best_pos > max(h_scores)) else 0.0

        # Sample random non-gold cosines for Hindsight threshold calibration tracking
        rand_idxs = rng.integers(0, len(corpus_docs), size=8)
        for ri in rand_idxs:
            if int(ri) not in pos_id_sets[i]:
                rand_cosines.append(float(row[ri]))

        st = per_task[tasks[i]]
        st["r1"] += r1
        st["r10"] += r10
        st["r50"] += r50
        st["mrr10"] += mrr10
        st["ndcg10"] += ndcg10
        st["hn_r1"] += hn_r1
        st["n"] += 1

    summary_tasks = {}
    tot_n = len(queries)
    tot_r1 = tot_r10 = tot_r50 = tot_mrr = tot_ndcg = tot_hn = 0.0
    for t, st in sorted(per_task.items()):
        n = st["n"]
        tot_r1 += st["r1"]
        tot_r10 += st["r10"]
        tot_r50 += st["r50"]
        tot_mrr += st["mrr10"]
        tot_ndcg += st["ndcg10"]
        tot_hn += st["hn_r1"]
        summary_tasks[t] = {
            "n": n,
            "R@1": round(100.0 * st["r1"] / n, 2),
            "R@10": round(100.0 * st["r10"] / n, 2),
            "R@50": round(100.0 * st["r50"] / n, 2),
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
            "R@50": round(100.0 * tot_r50 / max(1, tot_n), 2),
            "MRR@10": round(100.0 * tot_mrr / max(1, tot_n), 2),
            "nDCG@10": round(100.0 * tot_ndcg / max(1, tot_n), 2),
            "HN_R@1": round(100.0 * tot_hn / max(1, tot_n), 2),
        },
        "cosine_calibration": {
            "positive_max": summarize_cosines(pos_cosines),
            "random_non_gold": summarize_cosines(rand_cosines),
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
    unprefixed_prob: float,
    rng: random.Random,
    teacher_q: np.ndarray | None = None,
    teacher_d: np.ndarray | None = None,
    teacher2_q: np.ndarray | None = None,
    teacher2_d: np.ndarray | None = None,
    fn_mask_ratio: float = 0.0,
    kl_weight: float = 0.0,
    kl_temp: float = 0.05,
    kl_include_synthetic: bool = False,
    anchor_target: str = "prompted",
) -> tuple[float, float, float]:
    """One GradCache contrastive step across all GPUs with:
    - Configurable base-Harrier anchor (default 'prompted': q_base uses HARRIER_QUERY_PREFIX; 'unprefixed' for ablations)
    - Shuffled hard-negative sampling + -inf masking for padded slots (never duplicates negs[0])
    - Group-ID & identical-query in-batch false-negative masking
    - Optional (v2b): NV-Retriever full-batch teacher FN masking (sim_teacher > fn_mask_ratio * sim_pos)
    - Optional (v2c): Confidence-preserving full-batch listwise KL distillation gated to non-blind tasks
    """
    SYNTHETIC_KL_EXCLUDED = {
        "long_needle",
        "error_code",
        "rare_surname",
        "beam_chunks",
        "beam_turns",
        "temporal_memory",
        "cause_chain",
    }
    B = len(batch_rows)
    queries: list[str] = []
    anchor_queries: list[str] = []
    docs: list[str] = []
    doc_valid: list[bool] = []
    doc_hashes: list[int] = []
    pos_hashes: list[int] = []
    group_hashes: list[int] = []
    query_hashes: list[int] = []
    weights: list[float] = []
    anchor_mask: list[float] = []
    kl_mask: list[float] = []
    tq_indices: list[int] = []
    td_indices: list[int] = []
    use_teacher = teacher_q is not None and teacher_d is not None and all("tq_idx" in r for r in batch_rows)

    for r in batch_rows:
        raw_q = r["query"].strip()
        is_symmetric = bool(r.get("symmetric", False))
        force_unpref = bool(r.get("force_unprefixed_query", False))
        custom_pref = r.get("query_prefix")
        if is_symmetric:
            q_txt = raw_q
            anchor_queries.append(raw_q)
        elif force_unpref:
            # 100% unprefixed student query (e.g. Honcho runtime) anchored to prompted Base Harrier!
            q_txt = raw_q
            anchor_queries.append((HARRIER_QUERY_PREFIX + raw_q) if anchor_target == "prompted" else raw_q)
        elif custom_pref:
            # Train 50% exact custom prefix (e.g. Hindsight prod systemd prefix) + 50% unprefixed
            use_unprefixed = rng.random() < 0.50
            q_txt = raw_q if use_unprefixed else (custom_pref + raw_q)
            anchor_queries.append((custom_pref + raw_q) if anchor_target == "prompted" else raw_q)
        else:
            use_unprefixed = rng.random() < unprefixed_prob
            q_txt = raw_q if use_unprefixed else (HARRIER_QUERY_PREFIX + raw_q)
            anchor_queries.append((HARRIER_QUERY_PREFIX + raw_q) if anchor_target == "prompted" else raw_q)
        queries.append(q_txt)

        # If row has multiple gold positives (e.g. collapsed cause_chain), sample one cleanly per step
        pos_candidates = [p for p in (r.get("positives") or [r["positive"]]) if p]
        pos_txt = r["positive"] if use_teacher else (rng.choice(pos_candidates) if len(pos_candidates) > 1 else pos_candidates[0])
        docs.append(pos_txt)
        doc_valid.append(True)
        p_hash = stable_int64_hash(pos_txt)
        doc_hashes.append(p_hash)
        pos_hashes.append(p_hash)
        if use_teacher:
            tq_indices.append(int(r["tq_idx"]))
            td_indices.append(int(r["td_pos_idx"]))

        # Pair negatives with their teacher doc indices (if present) and shuffle together!
        raw_negs = list(r.get("negatives") or [])
        raw_neg_tidxs = list(r.get("td_neg_idxs") or []) if use_teacher else []
        paired_negs: list[tuple[str, int]] = []
        for idx_n, ng in enumerate(raw_negs):
            if ng and ng != pos_txt:
                ti = int(raw_neg_tidxs[idx_n]) if idx_n < len(raw_neg_tidxs) else 0
                paired_negs.append((ng, ti))
        rng.shuffle(paired_negs)
        chosen_negs = paired_negs[:n_hard_negs]
        for ng, ti in chosen_negs:
            docs.append(ng)
            doc_valid.append(True)
            doc_hashes.append(stable_int64_hash(ng))
            if use_teacher:
                td_indices.append(ti)
        # Pad missing negative slots with dummy text that will be masked to -inf in logits & excluded from anchor!
        for _ in range(n_hard_negs - len(chosen_negs)):
            docs.append(".")
            doc_valid.append(False)
            doc_hashes.append(0)
            if use_teacher:
                td_indices.append(0)

        gid = str(r.get("group_id") or r.get("id") or raw_q.lower())
        group_hashes.append(stable_int64_hash(gid))
        query_hashes.append(stable_int64_hash(raw_q.lower()))
        weights.append(float(r.get("weight", 1.0)))

        t = r.get("task", "")
        # Anchor all general, scientific, and agent-memory tasks at 1.0 to bake base Harrier's
        # prompted query space (66.3 NanoBEIR / 23.21 SCIDOCS / 78.9 BEAM) into unprefixed queries
        # while locking raw document geometry (preserving 67.8 LongEmbed & cosine calibration).
        # Use lighter 0.25 anchor on tasks where base Harrier has known blind spots (long_needle, error_code, rare_surname).
        is_anchor = 0.25 if t in ("long_needle", "error_code", "rare_surname") else 1.0
        anchor_mask.append(is_anchor)
        kl_mask.append(1.0 if (kl_include_synthetic or t not in SYNTHETIC_KL_EXCLUDED) else 0.0)

    docs_per_q = 1 + n_hard_negs

    # ------------------------------------------------------------------
    # Pass 1 (no_grad): compute detached embeddings + prompted base-Harrier anchor
    # ------------------------------------------------------------------
    model_ddp.eval()
    with torch.no_grad():
        q_det = encode_all(raw_peft_model, tokenizer, queries, max_len=min(512, max_len), device=device, chunk_size=16)
        d_det = encode_all(raw_peft_model, tokenizer, docs, max_len=max_len, device=device, chunk_size=8)

        if anchor_weight > 0:
            with raw_peft_model.disable_adapter():
                q_base = encode_all(
                    raw_peft_model, tokenizer, anchor_queries, max_len=min(512, max_len), device=device, chunk_size=16
                )
                d_base = encode_all(raw_peft_model, tokenizer, docs, max_len=max_len, device=device, chunk_size=8)
        else:
            q_base = d_base = None

    def gather_tensor(t_local: torch.Tensor) -> torch.Tensor:
        if world_size <= 1:
            return t_local
        t_list = [torch.zeros_like(t_local) for _ in range(world_size)]
        dist.all_gather(t_list, t_local)
        return torch.cat(t_list, dim=0)

    q_all = gather_tensor(q_det)
    d_all = gather_tensor(d_det)
    w_all = gather_tensor(torch.tensor(weights, device=device, dtype=torch.float32))
    kl_m_all = gather_tensor(torch.tensor(kl_mask, device=device, dtype=torch.float32))
    d_valid_local = torch.tensor(doc_valid, device=device, dtype=torch.bool)
    d_valid_all = gather_tensor(d_valid_local)
    g_all = gather_tensor(torch.tensor(group_hashes, device=device, dtype=torch.long))
    qh_all = gather_tensor(torch.tensor(query_hashes, device=device, dtype=torch.long))
    ph_all = gather_tensor(torch.tensor(pos_hashes, device=device, dtype=torch.long))
    dh_all = gather_tensor(torch.tensor(doc_hashes, device=device, dtype=torch.long))

    # Compute exact gradients w.r.t. local q_det and d_det on the full cross-GPU similarity matrix
    q_all = q_all.detach().clone().requires_grad_(True)
    d_all = d_all.detach().clone().requires_grad_(True)

    N_q = q_all.size(0)
    logits = (q_all @ d_all.T) * scale  # [N_q, N_q * docs_per_q]
    targets = torch.arange(N_q, device=device, dtype=torch.long) * docs_per_q

    # Build mask for (a) padded invalid negative slots, (b) same-group / identical-query collisions,
    # (c) exact duplicate positive doc text appearing in other rows' slots, and
    # (d) optional NV-Retriever teacher false-negative mask (sim_teacher > fn_mask_ratio * sim_pos).
    invalid_col_mask = ~d_valid_all.unsqueeze(0).expand(N_q, -1)  # [N_q, N_d]
    same_q_or_group = (g_all.unsqueeze(1) == g_all.unsqueeze(0)) | (qh_all.unsqueeze(1) == qh_all.unsqueeze(0))
    eye_q = torch.eye(N_q, device=device, dtype=torch.bool)
    collide_other_row = (same_q_or_group & (~eye_q)).repeat_interleave(docs_per_q, dim=1)
    same_pos_text = (ph_all.unsqueeze(1) == dh_all.unsqueeze(0))
    own_pos_mask = torch.zeros_like(same_pos_text)
    own_pos_mask[torch.arange(N_q, device=device), targets] = True
    mask_out = (invalid_col_mask | collide_other_row | same_pos_text) & (~own_pos_mask)

    t_sims: torch.Tensor | None = None
    t2_sims: torch.Tensor | None = None
    if use_teacher:
        tq_local = torch.from_numpy(teacher_q[tq_indices].astype(np.float32)).to(device)
        td_local = torch.from_numpy(teacher_d[td_indices].astype(np.float32)).to(device)
        tq_all = gather_tensor(tq_local)
        td_all = gather_tensor(td_local)
        t_sims = tq_all @ td_all.T  # [N_q, N_d]
        own_row_mask = eye_q.repeat_interleave(docs_per_q, dim=1)
        if fn_mask_ratio > 0.0:
            t_pos = t_sims[torch.arange(N_q, device=device), targets].unsqueeze(1)
            fn_mask = (t_sims > (t_pos * fn_mask_ratio)) & (~own_row_mask) & (~own_pos_mask)
            mask_out = mask_out | fn_mask
        if teacher2_q is not None and teacher2_d is not None:
            t2q_local = torch.from_numpy(teacher2_q[tq_indices].astype(np.float32)).to(device)
            t2d_local = torch.from_numpy(teacher2_d[td_indices].astype(np.float32)).to(device)
            t2q_all = gather_tensor(t2q_local)
            t2d_all = gather_tensor(t2d_local)
            t2_sims = t2q_all @ t2d_all.T  # [N_q, N_d]
            if fn_mask_ratio > 0.0:
                t2_pos = t2_sims[torch.arange(N_q, device=device), targets].unsqueeze(1)
                fn_mask2 = (t2_sims > (t2_pos * fn_mask_ratio)) & (~own_row_mask) & (~own_pos_mask)
                mask_out = mask_out | fn_mask2

    masked_logits = logits.masked_fill(mask_out, -1e9)

    # 1. Full cross-GPU InfoNCE (positive vs valid hard negs + de-collided in-batch docs across GPUs)
    ce_full = F.cross_entropy(masked_logits, targets, reduction="none")

    # 2. Explicit local hard-negative margin loss (positive vs its own valid hard negatives)
    local_block = masked_logits.view(N_q, N_q, docs_per_q)[
        torch.arange(N_q, device=device), torch.arange(N_q, device=device)
    ]
    if hard_neg_weight > 0:
        ce_hard = F.cross_entropy(local_block, torch.zeros(N_q, device=device, dtype=torch.long), reduction="none")
    else:
        ce_hard = torch.zeros_like(ce_full)

    # 2b. Optional (v2c) confidence-preserving full-batch listwise KL distillation from teacher.
    # Uses raw temperature-scaled teacher cosine logits (NO per-row z-scoring, which erases teacher confidence),
    # covers the full unmasked candidate set (positive + valid hard negs + FN-masked in-batch docs),
    # and gates KL to non-blind tasks via kl_m_all.
    kl_loss_val = 0.0
    if kl_weight > 0.0 and t_sims is not None and float(kl_m_all.sum().item()) > 0.0:
        t_logits = (t_sims / max(1e-4, kl_temp)).masked_fill(mask_out, -1e9)
        p_teacher = F.softmax(t_logits, dim=-1)
        if t2_sims is not None:
            t2_logits = (t2_sims / max(1e-4, kl_temp)).masked_fill(mask_out, -1e9)
            p_teacher = 0.5 * (p_teacher + F.softmax(t2_logits, dim=-1))
        log_p_student = F.log_softmax(masked_logits, dim=-1)
        # KL(p_teacher || p_student) = sum p_t * (log p_t - log p_s), ignoring masked slots where p_t == 0
        kl_per_q = (
            p_teacher * (p_teacher.clamp(min=1e-12).log() - log_p_student)
        ).masked_fill(mask_out, 0.0).sum(dim=-1)
        kl_weights = w_all * kl_m_all
        kl_loss = (kl_per_q * kl_weights).sum() / kl_weights.sum().clamp(min=1.0)
        kl_loss_val = float(kl_loss.item())
    else:
        kl_loss = torch.zeros((), device=device, dtype=torch.float32)

    # Scale global-mean contrast_loss + kl_loss by world_size so manual ReduceOp.AVG matches global mean
    contrast_loss = ((ce_full + hard_neg_weight * ce_hard) * w_all).mean()

    # 3. Local base-Harrier anchor loss (local .mean() already matches global mean after ReduceOp.AVG)
    anchor_loss_val = 0.0
    total_loss = (contrast_loss + kl_weight * kl_loss) * world_size
    if anchor_weight > 0 and q_base is not None and d_base is not None:
        q_slice = q_all[rank * B : (rank + 1) * B]
        d_slice = d_all[rank * B * docs_per_q : (rank + 1) * B * docs_per_q]
        am_q = torch.tensor(anchor_mask, device=device, dtype=torch.float32)
        am_d = am_q.repeat_interleave(docs_per_q) * d_valid_local.float()
        anc_q = ((1.0 - (q_slice * q_base).sum(dim=-1)) * am_q).mean()
        denom_d = d_valid_local.float().sum().clamp(min=1.0)
        anc_d = ((1.0 - (d_slice * d_base).sum(dim=-1)) * am_d).sum() / denom_d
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
    all_chunks: list[tuple[list[str], torch.Tensor, int]] = []
    for s in range(0, B, 8):
        all_chunks.append((queries[s : s + 8], q_grad_local[s : s + 8], min(512, max_len)))
    idx_d = 0
    while idx_d < len(docs):
        longest = max(len(x) for x in docs[idx_d : idx_d + 4])
        bs = 1 if longest > 5000 else (2 if longest > 2000 else 4)
        all_chunks.append((docs[idx_d : idx_d + bs], d_grad_local[idx_d : idx_d + bs], max_len))
        idx_d += bs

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

    return float(contrast_loss.item()), anchor_loss_val, kl_loss_val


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
    p.add_argument("--lora-dropout", type=float, default=0.0, help="Must be 0.0 for exact GradCache Pass-1/Pass-2 parity")
    p.add_argument("--batch-size-per-gpu", type=int, default=32, help="Outer GradCache queries per GPU (2 GPUs -> 64 queries, 256 docs)")
    p.add_argument("--n-hard-negs", type=int, default=3)
    p.add_argument("--max-len", type=int, default=3072)
    p.add_argument("--scale", type=float, default=20.0, help="Cosine logit scale (1 / tau)")
    p.add_argument("--anchor-weight", type=float, default=0.25)
    p.add_argument(
        "--anchor-target",
        choices=["prompted", "unprefixed"],
        default="prompted",
        help="Query text encoded by frozen base Harrier for anchor loss ('prompted' default, 'unprefixed' for ablation)",
    )
    p.add_argument("--hard-neg-weight", type=float, default=0.35)
    p.add_argument("--unprefixed-prob", type=float, default=0.80, help="Fraction of student queries trained unprefixed (TEI default)")
    p.add_argument(
        "--select-mode",
        choices=["unprefixed", "dual"],
        default="unprefixed",
        help="Checkpoint selection metric: unprefixed (production TEI) or dual (avg unprefixed+prefixed)",
    )
    p.add_argument("--teacher-cache-dir", default=None, help="Optional dir with teacher_q.npy & teacher_d.npy (v2b/v2c)")
    p.add_argument("--use-teacher2", action="store_true", help="Also load teacher2_q.npy & teacher2_d.npy for 2-teacher union FN masking & ensemble KL")
    p.add_argument("--fn-mask-ratio", type=float, default=0.0, help="NV-Retriever in-batch FN mask threshold (e.g. 0.95 for v2b)")
    p.add_argument("--kl-weight", type=float, default=0.0, help="Confidence-preserving full-batch listwise KL distillation weight")
    p.add_argument("--kl-temp", type=float, default=0.05, help="Teacher raw-cosine softmax temperature for listwise KL (0.05 matches scale=20)")
    p.add_argument("--kl-include-synthetic", action="store_true", help="Also apply KL to synthetic tasks (default excludes teacher-blind synthetic tasks)")
    p.add_argument("--task-homogeneous", action="store_true", help="Sample task-homogeneous global batches (v2b; use only after data de-duplication)")
    p.add_argument("--max-steps", type=int, default=0, help="Optional hard step cap (0 = run full --epochs; cosine LR adapts to max_steps)")
    p.add_argument("--no-save-step-checkpoints", action="store_true", help="Disable saving step_<N>_adapter at every eval")
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--eval-every-steps", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--init-adapter", default=None, help="Optional existing LoRA adapter dir to warm-start from (e.g. v2c -> v2d)")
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

    if args.init_adapter:
        if is_main:
            print(f"[Harrier-LoRA] Warm-starting LoRA adapter from {args.init_adapter}...", flush=True)
        peft_model = PeftModel.from_pretrained(base_model, args.init_adapter, is_trainable=True)
    else:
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
    teacher_q = teacher_d = teacher2_q = teacher2_d = None
    if args.teacher_cache_dir:
        tc_dir = Path(args.teacher_cache_dir)
        teacher_q = np.load(tc_dir / "teacher_q.npy", mmap_mode="r")
        teacher_d = np.load(tc_dir / "teacher_d.npy", mmap_mode="r")
        if args.use_teacher2:
            teacher2_q = np.load(tc_dir / "teacher2_q.npy", mmap_mode="r")
            teacher2_d = np.load(tc_dir / "teacher2_d.npy", mmap_mode="r")
        if is_main:
            t2_str = f", t2_q={teacher2_q.shape}, t2_d={teacher2_d.shape}" if teacher2_q is not None else ""
            print(
                f"[Harrier-LoRA] Loaded teacher cache from {tc_dir}: "
                f"q={teacher_q.shape}, d={teacher_d.shape}{t2_str}, fn_mask={args.fn_mask_ratio}, kl_w={args.kl_weight}",
                flush=True,
            )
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
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    if is_main:
        run_cfg = {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "world_size": world_size,
            "global_bs": global_bs,
            "train_rows": len(train_rows),
            "val_rows": len(val_rows),
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "warmup_steps": warmup_steps,
            "args": vars(args),
        }
        with open(out_dir / "train_config.json", "w", encoding="utf-8") as fh:
            json.dump(run_cfg, fh, indent=2)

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
        if args.task_homogeneous:
            by_t: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
            for r in train_rows:
                by_t[r.get("task", "unknown")].append(r)
            batches_all: list[list[dict[str, Any]]] = []
            leftovers: list[dict[str, Any]] = []
            for t_rows in by_t.values():
                rng_ep.shuffle(t_rows)
                n_full = len(t_rows) // global_bs
                for b_i in range(n_full):
                    batches_all.append(t_rows[b_i * global_bs : (b_i + 1) * global_bs])
                leftovers.extend(t_rows[n_full * global_bs :])
            rng_ep.shuffle(leftovers)
            for b_i in range(len(leftovers) // global_bs):
                batches_all.append(leftovers[b_i * global_bs : (b_i + 1) * global_bs])
            rng_ep.shuffle(batches_all)
        else:
            shuffled = list(train_rows)
            rng_ep.shuffle(shuffled)
            batches_all = [
                shuffled[s * global_bs : (s + 1) * global_bs]
                for s in range(len(shuffled) // global_bs)
            ]

        t_start = time.time()
        run_c = run_a = run_k = 0.0
        run_n = 0

        for step_idx, chunk_global in enumerate(batches_all):
            my_batch = chunk_global[rank * args.batch_size_per_gpu : (rank + 1) * args.batch_size_per_gpu]

            optimizer.zero_grad(set_to_none=True)
            c_loss, a_loss, k_loss = gradcache_step(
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
                unprefixed_prob=args.unprefixed_prob,
                rng=rng_ep,
                teacher_q=teacher_q,
                teacher_d=teacher_d,
                teacher2_q=teacher2_q,
                teacher2_d=teacher2_d,
                fn_mask_ratio=args.fn_mask_ratio,
                kl_weight=args.kl_weight,
                kl_temp=args.kl_temp,
                kl_include_synthetic=args.kl_include_synthetic,
                anchor_target=args.anchor_target,
            )
            torch.nn.utils.clip_grad_norm_(
                [p for p in peft_model.parameters() if p.requires_grad], args.max_grad_norm
            )
            optimizer.step()
            scheduler.step()
            global_step += 1

            run_c += c_loss
            run_a += a_loss
            run_k += k_loss
            run_n += 1

            if is_main and (global_step % 10 == 0 or step_idx == len(batches_all) - 1):
                lr_now = scheduler.get_last_lr()[0]
                print(
                    f"  ep={epoch}/{args.epochs} step={global_step}/{total_steps} "
                    f"contrast={run_c/run_n:.4f} kl={run_k/run_n:.4f} anchor={run_a/run_n:.4f} lr={lr_now:.2e} ({time.time()-t_start:.0f}s)",
                    flush=True,
                )
                run_c = run_a = run_k = 0.0
                run_n = 0

            hit_max_steps = args.max_steps > 0 and global_step >= total_steps
            if (args.eval_every_steps > 0 and global_step % args.eval_every_steps == 0 and step_idx < len(batches_all) - 1) or hit_max_steps:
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
                    if not args.no_save_step_checkpoints:
                        peft_model.save_pretrained(out_dir / f"step_{global_step}_adapter")
                    score = (
                        ev_un["overall"]["nDCG@10"]
                        if args.select_mode == "unprefixed"
                        else 0.5 * (ev_un["overall"]["nDCG@10"] + ev_pr["overall"]["nDCG@10"])
                    )
                    if score > best_score:
                        best_score = score
                        peft_model.save_pretrained(out_dir / "best_adapter")
                        print(f"  -> Saved new best adapter ({args.select_mode} nDCG@10={score:.2f})", flush=True)
                if world_size > 1:
                    dist.barrier()
            if hit_max_steps:
                break

        if args.max_steps > 0 and global_step >= total_steps:
            break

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
            score = (
                ev_un["overall"]["nDCG@10"]
                if args.select_mode == "unprefixed"
                else 0.5 * (ev_un["overall"]["nDCG@10"] + ev_pr["overall"]["nDCG@10"])
            )
            if score > best_score:
                best_score = score
                peft_model.save_pretrained(out_dir / "best_adapter")
                print(f"  -> Saved new best adapter ({args.select_mode} nDCG@10={score:.2f})", flush=True)
        if world_size > 1:
            dist.barrier()

    if is_main:
        print(f"[Harrier-LoRA] Training complete! Best adapter saved to {out_dir / 'best_adapter'}", flush=True)
    cleanup_distributed()


if __name__ == "__main__":
    main()
