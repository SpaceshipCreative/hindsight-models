"""Run Long-Context & Memory Embedding benchmark columns (6-12 of 12) on Harrier models:
6. LongEmbed, long documents (nDCG@10: NarrativeQA, QMSum, SummScreenFD, 2WikiMultihopQA at 32K)
7. LongEmbed, needle and passkey (nDCG@1: Needle & Passkey, 256 to 32,768 tokens)
8. BEAM 100K, Hindsight-sized chunks (Recall@10, 3,000-char chunks)
9. BEAM 1M (Recall@10, turn-level evidence turns in top 10)
10. BEAM 1M, Hindsight-sized chunks (Recall@10, 3,000-char chunks)
11. LMEB (nDCG@10 across all dataset families in KaLM-Embedding/LMEB, honoring candidates.jsonl)

Supports Phase 0 3-way baselines (--prompt-mode none | web_search_query | custom) and
cosine-distribution calibration stats (for Hindsight's fixed cosine thresholds).
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import mteb
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer

HARRIER_WEB_SEARCH_PROMPT = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
)


def resolve_query_prompt(prompt_mode: str, custom_prompt: str | None) -> str:
    if prompt_mode == "none":
        return ""
    if prompt_mode == "web_search_query":
        return HARRIER_WEB_SEARCH_PROMPT
    if prompt_mode == "custom":
        if not custom_prompt:
            raise ValueError("--query-prompt is required when --prompt-mode=custom")
        return custom_prompt
    raise ValueError(f"Unknown prompt_mode: {prompt_mode}")


def summarize_cosines(vals: list[float] | np.ndarray) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float32)
    if arr.size == 0:
        return {}
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "frac_lt_030": round(float((arr < 0.30).mean()), 4),
        "frac_ge_030": round(float((arr >= 0.30).mean()), 4),
        "frac_ge_070": round(float((arr >= 0.70).mean()), 4),
    }


def apply_query_prompt(texts: list[str], query_prompt: str) -> list[str]:
    if not query_prompt:
        return texts
    return [query_prompt + t for t in texts]


def extract_metric(task_res: Any, metric_key: str = "ndcg_at_10") -> float | None:
    scores = task_res.scores
    vals = []
    for split_name, entries in scores.items():
        if not entries:
            continue
        for e in entries:
            v = e.get(metric_key, e.get("main_score"))
            if v is not None:
                vals.append(float(v))
    return (sum(vals) / len(vals)) if vals else None


def detect_pooling_mode(model_dir: str) -> str:
    """Detect pooling mode ('lasttoken' vs 'mean') from 1_Pooling/config.json (supports Harrier & hs-embed-1)."""
    cfg_path = Path(model_dir) / "1_Pooling" / "config.json"
    raw = None
    if cfg_path.exists():
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    else:
        try:
            fp = hf_hub_download(model_dir, "1_Pooling/config.json")
            raw = json.loads(Path(fp).read_text(encoding="utf-8"))
        except Exception:
            raw = None
    if isinstance(raw, dict):
        if raw.get("pooling_mode_lasttoken"):
            return "lasttoken"
        if raw.get("pooling_mode_mean_tokens"):
            return "mean"
        if raw.get("pooling_mode_cls_token"):
            return "cls"
    return "lasttoken"


def pool_hidden_states(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    pooling_mode: str,
) -> torch.Tensor:
    if pooling_mode == "mean":
        mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
        summed = (last_hidden_state * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-9)
        return summed / denom
    if pooling_mode == "cls":
        return last_hidden_state[:, 0]
    # Default: last-token pooling (Harrier / Qwen3)
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_state[:, -1]
    lens = attention_mask.sum(dim=1) - 1
    return last_hidden_state[torch.arange(last_hidden_state.size(0), device=last_hidden_state.device), lens]


def encode_texts_tei(
    tei_url: str,
    texts: list[str],
    batch_size: int = 32,
) -> np.ndarray:
    """Encode texts directly through a live TEI /embed endpoint (production parity)."""
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    base = tei_url.rstrip("/")
    chunks: list[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        payload = json.dumps({"inputs": batch, "normalize": True, "truncate": True}).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            vecs = json.loads(resp.read().decode("utf-8"))
        arr = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=-1, keepdims=True).clip(min=1e-12)
        chunks.append(arr / norms)
    return np.concatenate(chunks, axis=0)


def encode_texts_vllm_v2(
    vllm_url: str,
    model_name: str,
    texts: list[str],
    input_type: str = "document",
    batch_size: int = 24,
) -> np.ndarray:
    """Encode texts through a live vLLM /v2/embed endpoint (Nemotron-3.5-Embed)."""
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    base = vllm_url.rstrip("/")
    clean = [t if t.strip() else " " for t in texts]

    def send_batch(sub: list[str]) -> np.ndarray:
        payload = json.dumps(
            {
                "model": model_name,
                "input_type": input_type,
                "inputs": [{"content": [{"type": "text", "text": s}]} for s in sub],
                "embedding_types": ["float"],
                "truncate": "END",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/v2/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                vecs = json.loads(resp.read().decode("utf-8"))["embeddings"]["float"]
            arr = np.asarray(vecs, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=-1, keepdims=True).clip(min=1e-12)
            return arr / norms
        except Exception:
            if len(sub) > 1:
                mid = len(sub) // 2
                return np.concatenate([send_batch(sub[:mid]), send_batch(sub[mid:])], axis=0)
            raise

    chunks: list[np.ndarray] = []
    i = 0
    while i < len(clean):
        est_tokens = 0
        end = i
        while end < len(clean) and (end - i) < batch_size:
            t_est = max(8, len(clean[end]) // 3 + 8)
            if end > i and est_tokens + t_est > 14000:
                break
            est_tokens += t_est
            end += 1
        chunks.append(send_batch(clean[i:end]))
        i = end
    return np.concatenate(chunks, axis=0)


@torch.no_grad()
def encode_texts_fast(
    model: torch.nn.Module | None,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    max_len: int = 8192,
    pooling_mode: str = "lasttoken",
    tei_url: str | None = None,
    vllm_url: str | None = None,
    vllm_model: str | None = None,
    input_type: str = "document",
) -> np.ndarray:
    """Length-sorted adaptive-batch encoding (supports Harrier, hs-embed-1, live TEI, or live vLLM /v2/embed)."""
    if vllm_url:
        return encode_texts_vllm_v2(vllm_url, vllm_model or "", texts, input_type=input_type)
    if tei_url:
        return encode_texts_tei(tei_url, texts)
    n = len(texts)
    if n == 0:
        return np.zeros((0, 1), dtype=np.float32)
    order = sorted(range(n), key=lambda i: len(texts[i]))
    out: np.ndarray | None = None
    i = 0
    while i < n:
        longest = len(texts[order[min(n - 1, i + 31)]])
        if longest > 24000:
            bs = 1
        elif longest > 8000:
            bs = 2
        elif longest > 3000:
            bs = 8
        elif longest > 1000:
            bs = 16
        else:
            bs = 32
        idx = order[i : i + bs]
        tok = tokenizer(
            [texts[k] for k in idx],
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        tok = {k: v.to(device, non_blocking=True) for k, v in tok.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model(**tok).last_hidden_state
            pooled = pool_hidden_states(h, tok["attention_mask"], pooling_mode)
        emb = F.normalize(pooled.float(), p=2, dim=-1).cpu().numpy()
        if out is None:
            out = np.empty((n, emb.shape[-1]), dtype=np.float32)
        out[idx] = emb
        i += bs
    return out if out is not None else np.zeros((0, 1), dtype=np.float32)


def extract_beam_gold_chat_ids(q: dict[str, Any]) -> set[int]:
    """Extract gold turn indices strictly from structured `source_chat_ids`.

    Do NOT regex-scan free-text `conversation_references`, which picks up stray numbers
    like dates or sprint numbers (e.g. 'sprint 1 on March 29').
    """
    ids: set[int] = set()
    raw = q.get("source_chat_ids")
    if not raw:
        return ids
    if isinstance(raw, int):
        ids.add(raw)
    elif isinstance(raw, str):
        for m in re.findall(r"\d+", raw):
            ids.add(int(m))
    elif isinstance(raw, list):
        for x in raw:
            if isinstance(x, int):
                ids.add(x)
            else:
                for m in re.findall(r"\d+", str(x)):
                    ids.add(int(m))
    elif isinstance(raw, dict):
        for v in raw.values():
            for m in re.findall(r"\d+", str(v)):
                ids.add(int(m))
    return ids


def _flatten_beam_chat(chat_obj: Any) -> list[tuple[int, str]]:
    """Flatten conversation turns from either Mohammadta/BEAM or Mohammadta/BEAM-10M.

    Handles:
      - BEAM 100K/500K/1M: list[list[dict]] (sessions -> messages)
      - BEAM-10M: list[dict[plan_key, list[batch_dict{'turns': list[list[dict]]}]]]
    """
    turns: list[tuple[int, str]] = []
    running_idx = 0

    def _visit(node: Any) -> None:
        nonlocal running_idx
        if isinstance(node, dict):
            if "content" in node and ("role" in node or "id" in node or "index" in node):
                tid = node.get("id")
                if tid is None:
                    tid = node.get("index", running_idx)
                try:
                    nums = re.findall(r"\d+", str(tid))
                    tid_int = int(nums[-1]) if nums else running_idx
                except Exception:
                    tid_int = running_idx
                anchor = node.get("time_anchor")
                prefix = f"[{anchor}] " if anchor and str(anchor) != "None" else ""
                txt = f"{prefix}{node.get('role', 'user')}: {node.get('content', '')}"
                turns.append((tid_int, txt))
                running_idx += 1
                return
            if "turns" in node and node["turns"] is not None:
                _visit(node["turns"])
                return
            # Plan dicts like {"plan-1": [...], "plan-2": [...]} — sort numerically when possible
            def _plan_key(k: str) -> tuple[int, str]:
                m = re.findall(r"\d+", str(k))
                return (int(m[-1]) if m else 0, str(k))

            for k in sorted(node.keys(), key=_plan_key):
                v = node[k]
                if v is not None:
                    _visit(v)
        elif isinstance(node, list):
            for item in node:
                if item is not None:
                    _visit(item)

    _visit(chat_obj)
    return turns


def eval_beam_split(
    raw_model: torch.nn.Module | None,
    tokenizer: Any,
    device: torch.device,
    split_name: str,
    chunk_chars: int | None = None,
    query_prompt: str = "",
    pooling_mode: str = "lasttoken",
    tei_url: str | None = None,
    vllm_url: str | None = None,
    vllm_model: str | None = None,
    dataset_name: str | None = None,
    per_query_out: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate Recall (any-hit + fractional evidence turns & units) + nDCG@10 on BEAM / BEAM-10M."""
    ds_name = dataset_name or ("Mohammadta/BEAM-10M" if split_name == "10M" else "Mohammadta/BEAM")
    suite_key = f"beam_{split_name.lower()}_" + (
        "turns" if chunk_chars is None else ("chunks" if chunk_chars == 3000 else f"chunks_{chunk_chars}")
    )
    tag = f"BEAM {split_name}" + (f" ({chunk_chars}-char chunks)" if chunk_chars else " (turns)")
    t0 = time.time()
    print(f"[embed-long] Running {tag} ({ds_name})...", flush=True)
    ds = load_dataset(ds_name, split=split_name)

    total_q = 0
    hits_r1 = 0
    hits_r10 = 0
    hits_r50 = 0
    hits_r100 = 0
    turn_frac_r1 = 0.0
    turn_frac_r10 = 0.0
    turn_frac_r50 = 0.0
    turn_frac_r100 = 0.0
    unit_frac_r1 = 0.0
    unit_frac_r10 = 0.0
    unit_frac_r50 = 0.0
    unit_frac_r100 = 0.0
    ndcg10_sum = 0.0
    pos_cosines: list[float] = []
    rand_neg_cosines: list[float] = []
    rng = np.random.default_rng(42)

    for conv_i, row in enumerate(ds):
        conv_id = str(row.get("conversation_id", f"{split_name}_conv_{conv_i}"))
        turns = _flatten_beam_chat(row["chat"])

        # Build corpus units: either individual turns or ~chunk_chars chunks
        units_text: list[str] = []
        units_tids: list[set[int]] = []
        if chunk_chars is None:
            for tid_int, txt in turns:
                units_text.append(txt)
                units_tids.append({tid_int})
        else:
            cur_parts: list[str] = []
            cur_tids: set[int] = set()
            cur_len = 0
            for tid_int, txt in turns:
                if cur_parts and cur_len + len(txt) > chunk_chars:
                    units_text.append("\n".join(cur_parts))
                    units_tids.append(cur_tids)
                    cur_parts = [txt]
                    cur_tids = {tid_int}
                    cur_len = len(txt)
                else:
                    cur_parts.append(txt)
                    cur_tids.add(tid_int)
                    cur_len += len(txt) + 1
            if cur_parts:
                units_text.append("\n".join(cur_parts))
                units_tids.append(cur_tids)

        # Extract non-abstention questions with structured gold chat ids
        pq = row["probing_questions"]
        if isinstance(pq, str):
            try:
                pq = json.loads(pq)
            except Exception:
                pq = ast.literal_eval(pq)
        q_texts: list[str] = []
        q_golds: list[set[int]] = []
        q_meta: list[tuple[str, int]] = []
        for ability, qlist in (pq.items() if isinstance(pq, dict) else []):
            if ability == "abstention" or not isinstance(qlist, list):
                continue
            for q_idx_in_ab, q in enumerate(qlist):
                if not isinstance(q, dict):
                    continue
                gids = extract_beam_gold_chat_ids(q)
                qtxt = str(q.get("question") or "").strip()
                if qtxt and gids:
                    q_texts.append(qtxt)
                    q_golds.append(gids)
                    q_meta.append((str(ability), q_idx_in_ab))
        if not q_texts or not units_text:
            continue

        d_emb = encode_texts_fast(
            raw_model, tokenizer, units_text, device, max_len=2048, pooling_mode=pooling_mode,
            tei_url=tei_url, vllm_url=vllm_url, vllm_model=vllm_model, input_type="document",
        )
        q_emb = encode_texts_fast(
            raw_model,
            tokenizer,
            q_texts if vllm_url else apply_query_prompt(q_texts, query_prompt),
            device,
            max_len=512,
            pooling_mode=pooling_mode,
            tei_url=tei_url,
            vllm_url=vllm_url,
            vllm_model=vllm_model,
            input_type="query",
        )
        sims = q_emb @ d_emb.T  # [Nq, Nunits]

        for qi, gids in enumerate(q_golds):
            row_sims = sims[qi]
            order = np.argsort(-row_sims)
            total_q += 1

            gold_unit_set = {u for u, tids in enumerate(units_tids) if tids & gids}
            n_gold_turns = max(1, len(gids))
            n_gold_units = len(gold_unit_set)

            def _cov_at(k: int) -> tuple[int, float, float]:
                top_u = [int(u) for u in order[:k]]
                covered_tids: set[int] = set()
                hit_u = 0
                for u in top_u:
                    overlap = units_tids[u] & gids
                    if overlap:
                        covered_tids.update(overlap)
                        hit_u += 1
                any_hit = 1 if covered_tids else 0
                t_frac = len(covered_tids) / n_gold_turns
                u_frac = (hit_u / n_gold_units) if n_gold_units > 0 else 0.0
                return any_hit, t_frac, u_frac

            a1, tf1, uf1 = _cov_at(1)
            a10, tf10, uf10 = _cov_at(10)
            a50, tf50, uf50 = _cov_at(50)
            a100, tf100, uf100 = _cov_at(100)

            hits_r1 += a1
            hits_r10 += a10
            hits_r50 += a50
            hits_r100 += a100
            turn_frac_r1 += tf1
            turn_frac_r10 += tf10
            turn_frac_r50 += tf50
            turn_frac_r100 += tf100
            unit_frac_r1 += uf1
            unit_frac_r10 += uf10
            unit_frac_r50 += uf50
            unit_frac_r100 += uf100

            # Binary-relevance nDCG@10 over gold-containing units
            rel_map = {str(u): 1.0 for u in gold_unit_set}
            q_ndcg10 = ndcg_at_k([str(int(u)) for u in order[:10]], rel_map, k=10)
            ndcg10_sum += q_ndcg10

            if per_query_out is not None:
                ab_name, ab_idx = q_meta[qi]
                per_query_out.append({
                    "suite": suite_key,
                    "task": ab_name,
                    "query_id": f"{conv_id}:{ab_name}:{ab_idx}",
                    "conv_id": conv_id,
                    "n_gold_turns": len(gids),
                    "n_gold_units": n_gold_units,
                    "r1_any": float(a1),
                    "r10_any": float(a10),
                    "r50_any": float(a50),
                    "r100_any": float(a100),
                    "r1_turn_frac": round(tf1, 6),
                    "r10_turn_frac": round(tf10, 6),
                    "r50_turn_frac": round(tf50, 6),
                    "r100_turn_frac": round(tf100, 6),
                    "r1_unit_frac": round(uf1, 6),
                    "r10_unit_frac": round(uf10, 6),
                    "r50_unit_frac": round(uf50, 6),
                    "r100_unit_frac": round(uf100, 6),
                    "ndcg_10": round(q_ndcg10, 6),
                })

            # Collect cosine calibration samples (gold max vs random non-gold)
            if gold_unit_set:
                pos_cosines.append(float(max(row_sims[u] for u in gold_unit_set)))
                non_gold = [u for u in range(len(units_tids)) if u not in gold_unit_set]
                if non_gold:
                    sample_n = min(10, len(non_gold))
                    chosen = rng.choice(non_gold, size=sample_n, replace=False)
                    rand_neg_cosines.extend(float(row_sims[u]) for u in chosen)

        if (conv_i + 1) % 5 == 0 or (conv_i + 1) == len(ds):
            denom = max(1, total_q)
            print(
                f"  [{tag}] conv {conv_i+1}/{len(ds)} Qs={total_q} "
                f"anyR@10={100.0*hits_r10/denom:.1f}% "
                f"evTurnR@10={100.0*turn_frac_r10/denom:.1f}% "
                f"evUnitR@10={100.0*unit_frac_r10/denom:.1f}% ({time.time()-t0:.0f}s)",
                flush=True,
            )

    denom = max(1, total_q)
    return {
        "dataset": ds_name,
        "split": split_name,
        "chunk_chars": chunk_chars,
        "questions": total_q,
        "conversations": len(ds),
        # Backwards-compatible hit-any-gold-evidence recall
        "recall_at_1": round(100.0 * hits_r1 / denom, 1),
        "recall_at_10": round(100.0 * hits_r10 / denom, 1),
        "recall_at_50": round(100.0 * hits_r50 / denom, 1),
        "recall_at_100": round(100.0 * hits_r100 / denom, 1),
        # Fractional evidence turn recall: |covered_gold_turns| / |gold_turns|
        "evidence_turn_recall_at_1": round(100.0 * turn_frac_r1 / denom, 1),
        "evidence_turn_recall_at_10": round(100.0 * turn_frac_r10 / denom, 1),
        "evidence_turn_recall_at_50": round(100.0 * turn_frac_r50 / denom, 1),
        "evidence_turn_recall_at_100": round(100.0 * turn_frac_r100 / denom, 1),
        # Fractional evidence unit/chunk recall: |gold_units_in_top_k| / |gold_units|
        "evidence_unit_recall_at_1": round(100.0 * unit_frac_r1 / denom, 1),
        "evidence_unit_recall_at_10": round(100.0 * unit_frac_r10 / denom, 1),
        "evidence_unit_recall_at_50": round(100.0 * unit_frac_r50 / denom, 1),
        "evidence_unit_recall_at_100": round(100.0 * unit_frac_r100 / denom, 1),
        "ndcg_at_10": round(100.0 * ndcg10_sum / denom, 1),
        "cosine_calibration": {
            "positive_max": summarize_cosines(pos_cosines),
            "random_non_gold": summarize_cosines(rand_neg_cosines),
        },
    }


def ndcg_at_k(ranked_doc_ids: list[str], rel_map: dict[str, float], k: int = 10) -> float:
    dcg = 0.0
    for rank, did in enumerate(ranked_doc_ids[:k], start=1):
        rel = rel_map.get(did, 0.0)
        if rel > 0:
            dcg += (2.0 ** rel - 1.0) / math.log2(rank + 1)
    ideal_rels = sorted([r for r in rel_map.values() if r > 0], reverse=True)[:k]
    idcg = sum((2.0 ** r - 1.0) / math.log2(rank + 1) for rank, r in enumerate(ideal_rels, start=1))
    return (dcg / idcg) if idcg > 0 else 0.0


def find_ancestor_file(subdir: str, filename: str, files_set: set[str]) -> str | None:
    cur = subdir
    while cur:
        cand = f"{cur}/{filename}"
        if cand in files_set:
            return cand
        cur = cur.rsplit("/", 1)[0] if "/" in cur else ""
    return None


def load_lmeb_candidates(cand_fp: str) -> dict[str, list[str]]:
    """Load scene/query candidate pools from LMEB candidates.jsonl keyed by str(scene_id)."""
    mapping: dict[str, list[str]] = {}
    with open(cand_fp, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            sid = o.get("scene_id", o.get("query_id", o.get("id")))
            doc_ids = o.get("candidate_doc_ids") or o.get("doc_ids") or o.get("candidates")
            if sid is not None and isinstance(doc_ids, list):
                mapping[str(sid)] = [str(d) for d in doc_ids]
    return mapping


def resolve_candidate_doc_ids(
    qid: str,
    rel_map: dict[str, float],
    cand_map: dict[str, list[str]] | None,
    doc_to_scene: dict[str, str] | None,
) -> list[str] | None:
    """Resolve per-query candidate document IDs for LMEB datasets with candidates.jsonl.

    Matches all KaLM-Embedding/LMEB conventions:
      1. Exact match: str(scene_id) == qid (Covid-QA, ESG-Reports, MLDR, LooGLE, NovelQA, PeerQA, QASPER, DeepPlanning)
      2. Dialogue prefix: qid.split('_q_')[0] == str(scene_id) (LongMemEval, LoCoMo, ConvoMem, MemBench, REALTALK, TMD)
      3. Fallback via gold doc membership in a unique scene.
    """
    if not cand_map:
        return None
    if qid in cand_map:
        return cand_map[qid]
    if "_q_" in qid:
        prefix = qid.split("_q_", 1)[0]
        if prefix in cand_map:
            return cand_map[prefix]
    if doc_to_scene:
        for gd in rel_map:
            sid = doc_to_scene.get(gd)
            if sid is not None and sid in cand_map:
                return cand_map[sid]
    return None


def eval_lmeb(
    raw_model: torch.nn.Module | None,
    tokenizer: Any,
    device: torch.device,
    query_prompt: str = "",
    use_candidates: bool = True,
    pooling_mode: str = "lasttoken",
    tei_url: str | None = None,
    vllm_url: str | None = None,
    vllm_model: str | None = None,
    include_families: set[str] | None = None,
    exclude_families: set[str] | None = None,
    per_query_out: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate nDCG@10 across KaLM-Embedding/LMEB families (honoring candidates.jsonl) + short/long breakout."""
    t0 = time.time()
    print(f"[embed-long] Listing KaLM-Embedding/LMEB tasks (use_candidates={use_candidates})...", flush=True)
    api = HfApi()
    files = api.list_repo_files("KaLM-Embedding/LMEB", repo_type="dataset")
    files_set = set(files)
    subdirs = sorted(set("/".join(f.split("/")[:-1]) for f in files if f.endswith("queries.jsonl")))

    # Group subdirs by top-2-level dataset family (e.g. Dialogue/LoCoMo, Semantic/SciFact, etc.)
    by_family: dict[str, list[str]] = {}
    for sd in subdirs:
        parts = sd.split("/")
        fam = "/".join(parts[:2])
        if include_families and fam not in include_families:
            continue
        if exclude_families and fam in exclude_families:
            continue
        by_family.setdefault(fam, []).append(sd)

    print(f"[embed-long] Found {len(by_family)} LMEB dataset families across {sum(len(v) for v in by_family.values())} subdirs.", flush=True)
    corpus_emb_cache: dict[str, tuple[list[str], dict[str, int], list[int], np.ndarray]] = {}
    cand_cache: dict[str, tuple[dict[str, list[str]], dict[str, str]]] = {}
    fam_scores: dict[str, float] = {}
    fam_meta: dict[str, dict[str, Any]] = {}
    short_ndcgs: list[float] = []
    long_ndcgs: list[float] = []

    for fam_idx, (fam, fam_subdirs) in enumerate(sorted(by_family.items()), start=1):
        sub_ndcgs = []
        scoped_queries = 0
        global_queries = 0
        fam_short: list[float] = []
        fam_long: list[float] = []
        for sd in fam_subdirs:
            if f"{sd}/qrels.tsv" not in files_set:
                continue
            c_rel = find_ancestor_file(sd, "corpus.jsonl", files_set)
            if c_rel is None:
                continue

            if c_rel not in corpus_emb_cache:
                c_fp = hf_hub_download("KaLM-Embedding/LMEB", c_rel, repo_type="dataset")
                c_ids, c_txts, c_lens = [], [], []
                with open(c_fp, encoding="utf-8") as f:
                    for line in f:
                        o = json.loads(line)
                        c_ids.append(str(o.get("_id", o.get("id"))))
                        full_txt = (o.get("title", "") + " " + o.get("text", "")).strip()
                        c_txts.append(full_txt)
                        c_lens.append(len(full_txt))
                c_id_to_idx = {cid: idx for idx, cid in enumerate(c_ids)}
                c_emb = encode_texts_fast(
                    raw_model, tokenizer, c_txts, device, max_len=4096, pooling_mode=pooling_mode,
                    tei_url=tei_url, vllm_url=vllm_url, vllm_model=vllm_model, input_type="document",
                )
                corpus_emb_cache[c_rel] = (c_ids, c_id_to_idx, c_lens, c_emb)
                if len(corpus_emb_cache) > 4:
                    oldest = next(iter(corpus_emb_cache))
                    if oldest != c_rel:
                        del corpus_emb_cache[oldest]

            c_ids, c_id_to_idx, c_lens, c_emb = corpus_emb_cache[c_rel]

            cand_map: dict[str, list[str]] | None = None
            doc_to_scene: dict[str, str] | None = None
            if use_candidates:
                cand_rel = find_ancestor_file(sd, "candidates.jsonl", files_set)
                if cand_rel is not None:
                    if cand_rel not in cand_cache:
                        cand_fp = hf_hub_download("KaLM-Embedding/LMEB", cand_rel, repo_type="dataset")
                        cm = load_lmeb_candidates(cand_fp)
                        d2s: dict[str, str] = {}
                        for sid, dids in cm.items():
                            for did in dids:
                                d2s.setdefault(did, sid)
                        cand_cache[cand_rel] = (cm, d2s)
                    cand_map, doc_to_scene = cand_cache[cand_rel]

            q_fp = hf_hub_download("KaLM-Embedding/LMEB", f"{sd}/queries.jsonl", repo_type="dataset")
            r_fp = hf_hub_download("KaLM-Embedding/LMEB", f"{sd}/qrels.tsv", repo_type="dataset")

            qrels: dict[str, dict[str, float]] = {}
            with open(r_fp, encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) >= 3 and parts[0] != "query-id":
                        sc = float(parts[2])
                        if sc > 0:
                            qrels.setdefault(str(parts[0]), {})[str(parts[1])] = sc

            q_ids, q_txts = [], []
            with open(q_fp, encoding="utf-8") as f:
                for line in f:
                    o = json.loads(line)
                    qid = str(o.get("_id", o.get("id")))
                    if qid in qrels:
                        q_ids.append(qid)
                        q_txts.append(o["text"])
            if not q_ids:
                continue

            q_emb = encode_texts_fast(
                raw_model,
                tokenizer,
                q_txts if vllm_url else apply_query_prompt(q_txts, query_prompt),
                device,
                max_len=512,
                pooling_mode=pooling_mode,
                tei_url=tei_url,
                vllm_url=vllm_url,
                vllm_model=vllm_model,
                input_type="query",
            )
            q_scores: list[float] = []

            def _record_q(qid: str, score: float, is_scoped: bool) -> None:
                q_scores.append(score)
                gold_lens = [c_lens[c_id_to_idx[d]] for d in qrels[qid] if d in c_id_to_idx]
                max_gold_chars = max(gold_lens) if gold_lens else 0
                # ~2048 chars ≈ 512 tokens boundary
                bucket = "long" if max_gold_chars >= 2048 else "short"
                if bucket == "long":
                    fam_long.append(score)
                    long_ndcgs.append(score)
                else:
                    fam_short.append(score)
                    short_ndcgs.append(score)
                if per_query_out is not None:
                    scene_id = qid.split("_q_", 1)[0] if "_q_" in qid else qid
                    per_query_out.append({
                        "suite": "lmeb",
                        "task": fam,
                        "subdir": sd,
                        "query_id": f"{sd}:{qid}",
                        "conv_id": f"{fam}:{scene_id}",
                        "scoped": is_scoped,
                        "length_bucket": bucket,
                        "max_gold_chars": max_gold_chars,
                        "ndcg_10": round(score, 6),
                    })

            # Partition queries into scene-scoped vs global-corpus so each takes the fastest exact path
            global_positions: list[int] = []
            for qi, qid in enumerate(q_ids):
                cand_dids = resolve_candidate_doc_ids(qid, qrels[qid], cand_map, doc_to_scene)
                if cand_dids is not None:
                    cand_idxs = [c_id_to_idx[d] for d in cand_dids if d in c_id_to_idx]
                    if cand_idxs:
                        scoped_queries += 1
                        sub_sims = q_emb[qi] @ c_emb[cand_idxs].T
                        top_k = min(10, len(cand_idxs))
                        if top_k < len(cand_idxs):
                            local_top = np.argpartition(-sub_sims, top_k - 1)[:top_k]
                        else:
                            local_top = np.arange(len(cand_idxs))
                        local_top = local_top[np.argsort(-sub_sims[local_top])]
                        ranked_ids = [c_ids[cand_idxs[li]] for li in local_top]
                        _record_q(qid, ndcg_at_k(ranked_ids, qrels[qid], k=10), True)
                        continue
                global_positions.append(qi)

            if global_positions:
                global_queries += len(global_positions)
                for start in range(0, len(global_positions), 256):
                    pos_slice = global_positions[start : start + 256]
                    sims = q_emb[pos_slice] @ c_emb.T
                    top_k = min(10, sims.shape[1])
                    part_idx = np.argpartition(-sims, top_k - 1, axis=1)[:, :top_k]
                    for row_i, qi in enumerate(pos_slice):
                        cand_idxs = part_idx[row_i]
                        cand_idxs = cand_idxs[np.argsort(-sims[row_i, cand_idxs])]
                        ranked_ids = [c_ids[ci] for ci in cand_idxs]
                        _record_q(q_ids[qi], ndcg_at_k(ranked_ids, qrels[q_ids[qi]], k=10), False)

            if q_scores:
                sub_ndcgs.append(sum(q_scores) / len(q_scores))

        if sub_ndcgs:
            fam_scores[fam] = round(100.0 * (sum(sub_ndcgs) / len(sub_ndcgs)), 2)
            fam_meta[fam] = {
                "scoped_queries": scoped_queries,
                "global_queries": global_queries,
                "short_ndcg10": round(100.0 * sum(fam_short) / len(fam_short), 2) if fam_short else None,
                "long_ndcg10": round(100.0 * sum(fam_long) / len(fam_long), 2) if fam_long else None,
                "n_short": len(fam_short),
                "n_long": len(fam_long),
            }
            scope_tag = "scene-scoped" if scoped_queries and not global_queries else (
                "global" if global_queries and not scoped_queries else f"mixed({scoped_queries}/{global_queries})"
            )
            print(
                f"  [LMEB {fam_idx}/{len(by_family)}] {fam}: nDCG@10={fam_scores[fam]:.2f} "
                f"[{scope_tag}] ({time.time()-t0:.0f}s)",
                flush=True,
            )

    overall = round(sum(fam_scores.values()) / max(1, len(fam_scores)), 1)
    print(f"  -> LMEB overall ({len(fam_scores)} families)={overall:.1f} ({time.time()-t0:.0f}s)", flush=True)
    return {
        "overall_ndcg10": overall,
        "n_families": len(fam_scores),
        "short_doc_ndcg10": round(100.0 * sum(short_ndcgs) / len(short_ndcgs), 2) if short_ndcgs else None,
        "long_doc_ndcg10": round(100.0 * sum(long_ndcgs) / len(long_ndcgs), 2) if long_ndcgs else None,
        "n_short_queries": len(short_ndcgs),
        "n_long_queries": len(long_ndcgs),
        "use_candidates": use_candidates,
        "families": fam_scores,
        "family_scoping": fam_meta,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--prompt-mode",
        choices=["none", "web_search_query", "custom"],
        default="none",
        help="Query prompt mode: none (TEI unprefixed default), web_search_query (Harrier query prefix), or custom",
    )
    p.add_argument("--query-prompt", default=None, help="Custom query prefix when --prompt-mode=custom")
    p.add_argument("--max-seq-length", type=int, default=32768, help="Max sequence length for LongEmbed")
    p.add_argument("--skip-long-docs", action="store_true")
    p.add_argument("--skip-needle", action="store_true")
    p.add_argument("--skip-beam", action="store_true")
    p.add_argument("--beam-only-100k", action="store_true", help="Evaluate BEAM 100K only (keeps BEAM 1M as report-once test)")
    p.add_argument(
        "--beam-chunk-sizes",
        default="3000",
        help="Comma-separated BEAM chunk sizes in chars (default '3000'; use '1500,3000,6000' for Rule 4 re-chunking check)",
    )
    p.add_argument(
        "--include-beam-10m",
        action="store_true",
        help="Also evaluate Mohammadta/BEAM-10M (turn-level) when not --beam-only-100k",
    )
    p.add_argument("--skip-lmeb", action="store_true")
    p.add_argument(
        "--lmeb-families",
        default=None,
        help="Optional comma-separated LMEB family whitelist (e.g. 'Dialogue/LongMemEval,Episodic/KnowMeBench')",
    )
    p.add_argument(
        "--lmeb-exclude",
        default=None,
        help="Optional comma-separated LMEB families to exclude (e.g. 'Dialogue/LoCoMo' when LoCoMo is dev)",
    )
    p.add_argument(
        "--lmeb-ignore-candidates",
        action="store_true",
        help="Reproduce legacy global-corpus LMEB behavior (default honors candidates.jsonl)",
    )
    p.add_argument(
        "--save-per-query",
        action="store_true",
        help="Write per-query scores to <out_stem>_per_query.jsonl for paired & conversation-clustered bootstrap CIs",
    )
    p.add_argument(
        "--tei-url",
        default=None,
        help="Optional live TEI base URL (e.g. http://127.0.0.1:8002) to run BEAM & LMEB directly through TEI",
    )
    p.add_argument(
        "--vllm-embed-url",
        default=None,
        help="Optional live vLLM /v2/embed base URL (e.g. http://127.0.0.1:8004) for Nemotron-3.5-Embed",
    )
    args = p.parse_args()

    query_prompt = resolve_query_prompt(args.prompt_mode, args.query_prompt)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {
        "model": args.model_dir,
        "mode": "unprefixed" if not query_prompt else args.prompt_mode,
        "query_prompt": query_prompt,
        "max_seq_length": args.max_seq_length,
        "tei_url": args.tei_url,
    }

    def save() -> None:
        with open(out_path, "w") as fh:
            json.dump(results, fh, indent=2)

    device = torch.device(args.device)

    # Part A: LongEmbed via MTEB
    if not (args.skip_long_docs and args.skip_needle):
        print(
            f"[embed-long] Loading SentenceTransformer({args.model_dir}) "
            f"at max_seq_length={args.max_seq_length} (prompt_mode={args.prompt_mode})...",
            flush=True,
        )
        st_model = SentenceTransformer(
            args.model_dir,
            device=args.device,
            model_kwargs={"dtype": torch.bfloat16},
        )
        st_model.max_seq_length = args.max_seq_length
        if query_prompt:
            # Apply query-only prompt via SentenceTransformers prompts dict (documents stay raw)
            st_model.prompts = dict(getattr(st_model, "prompts", {}) or {})
            st_model.prompts["query"] = query_prompt
            st_model.prompts["document"] = ""
            st_model.prompts["passage"] = ""
            st_model.default_prompt_name = None
        else:
            st_model.prompts = {}
            st_model.default_prompt_name = None

        cache_suffix = f"mteb_long_cache_{out_path.stem}"
        cache = mteb.ResultCache(cache_path=str(out_path.parent / cache_suffix))

        # 6. LongEmbed Long Documents (4 tasks, nDCG@10)
        if not args.skip_long_docs:
            t0 = time.time()
            long_doc_names = ["LEMBNarrativeQARetrieval", "LEMBQMSumRetrieval", "LEMBSummScreenFDRetrieval", "LEMBWikimQARetrieval"]
            ld_scores = {}
            for tname in long_doc_names:
                t1 = time.time()
                print(f"[embed-long] Running {tname} (max_seq_length={args.max_seq_length})...", flush=True)
                task = mteb.get_task(tname)
                res = mteb.evaluate(st_model, tasks=[task], encode_kwargs={"batch_size": 1}, cache=cache, show_progress_bar=False)
                sc = extract_metric(res.task_results[0], "ndcg_at_10")
                if sc is not None:
                    ld_scores[tname] = round(100.0 * sc, 2)
                    print(f"    {tname}: nDCG@10={ld_scores[tname]} ({time.time()-t1:.0f}s)", flush=True)
                    results["longembed_long_docs_detail"] = ld_scores
                    results["longembed_long_docs"] = round(sum(ld_scores.values()) / len(ld_scores), 1)
                    save()
            print(f"  -> LongEmbed Long Docs={results.get('longembed_long_docs')} ({time.time()-t0:.0f}s)", flush=True)

        # 7. LongEmbed Needle & Passkey (2 tasks, nDCG@1 across 256 to 32,768 tokens)
        if not args.skip_needle:
            t0 = time.time()
            np_names = ["LEMBNeedleRetrieval", "LEMBPasskeyRetrieval"]
            np_scores = {}
            for tname in np_names:
                t1 = time.time()
                print(f"[embed-long] Running {tname} (nDCG@1, up to {args.max_seq_length} tokens)...", flush=True)
                task = mteb.get_task(tname)
                res = mteb.evaluate(st_model, tasks=[task], encode_kwargs={"batch_size": 1}, cache=cache, show_progress_bar=False)
                sc = extract_metric(res.task_results[0], "ndcg_at_1")
                if sc is not None:
                    np_scores[tname] = round(100.0 * sc, 2)
                    print(f"    {tname}: nDCG@1={np_scores[tname]} ({time.time()-t1:.0f}s)", flush=True)
                    results["longembed_needle_passkey_detail"] = np_scores
                    results["longembed_needle_passkey"] = round(sum(np_scores.values()) / len(np_scores), 1)
                    save()
            print(f"  -> LongEmbed Needle & Passkey={results.get('longembed_needle_passkey')} ({time.time()-t0:.0f}s)", flush=True)

        del st_model
        torch.cuda.empty_cache()

    if not (args.skip_beam and args.skip_lmeb):
        if args.vllm_embed_url:
            tokenizer = None
            raw_model = None
            pooling_mode = "vllm_v2_embed"
            print(f"[embed-long] Using live vLLM /v2/embed endpoint {args.vllm_embed_url} for BEAM...", flush=True)
        elif args.tei_url:
            tokenizer = None
            raw_model = None
            pooling_mode = "tei"
            print(f"[embed-long] Using live TEI endpoint {args.tei_url} for BEAM & LMEB...", flush=True)
        else:
            pooling_mode = detect_pooling_mode(args.model_dir)
            print(f"[embed-long] Detected pooling_mode={pooling_mode} for {args.model_dir}", flush=True)
            tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            raw_model = AutoModel.from_pretrained(args.model_dir, dtype=torch.bfloat16).to(device).eval()
        results["pooling_mode"] = pooling_mode

        per_query_records: list[dict[str, Any]] | None = [] if args.save_per_query else None
        per_query_path = out_path.with_name(f"{out_path.stem}_per_query.jsonl")

        def save_per_query() -> None:
            if per_query_records is None:
                return
            with open(per_query_path, "w", encoding="utf-8") as pqf:
                for rec in per_query_records:
                    pqf.write(json.dumps(rec, ensure_ascii=False) + "\n")

        chunk_sizes = [int(x.strip()) for x in args.beam_chunk_sizes.split(",") if x.strip()]

        # 8-10. BEAM 100K (chunks), BEAM 1M (chunks & turns), optional BEAM 10M (turns)
        if not args.skip_beam:
            for cs in chunk_sizes:
                key_100k = "beam_100k_chunks" if cs == 3000 else f"beam_100k_chunks_{cs}"
                results[key_100k] = eval_beam_split(
                    raw_model, tokenizer, device, "100K", chunk_chars=cs,
                    query_prompt=query_prompt, pooling_mode=pooling_mode, tei_url=args.tei_url,
                    vllm_url=args.vllm_embed_url, vllm_model=args.model_dir,
                    per_query_out=per_query_records,
                )
                save()
                save_per_query()
            if not args.beam_only_100k:
                for cs in chunk_sizes:
                    key_1m = "beam_1m_chunks" if cs == 3000 else f"beam_1m_chunks_{cs}"
                    results[key_1m] = eval_beam_split(
                        raw_model, tokenizer, device, "1M", chunk_chars=cs,
                        query_prompt=query_prompt, pooling_mode=pooling_mode, tei_url=args.tei_url,
                        vllm_url=args.vllm_embed_url, vllm_model=args.model_dir,
                        per_query_out=per_query_records,
                    )
                    save()
                    save_per_query()
                results["beam_1m_turns"] = eval_beam_split(
                    raw_model, tokenizer, device, "1M", chunk_chars=None,
                    query_prompt=query_prompt, pooling_mode=pooling_mode, tei_url=args.tei_url,
                    vllm_url=args.vllm_embed_url, vllm_model=args.model_dir,
                    per_query_out=per_query_records,
                )
                save()
                save_per_query()
                if args.include_beam_10m:
                    results["beam_10m_turns"] = eval_beam_split(
                        raw_model, tokenizer, device, "10M", chunk_chars=None,
                        query_prompt=query_prompt, pooling_mode=pooling_mode, tei_url=args.tei_url,
                        vllm_url=args.vllm_embed_url, vllm_model=args.model_dir,
                        dataset_name="Mohammadta/BEAM-10M",
                        per_query_out=per_query_records,
                    )
                    save()
                    save_per_query()

        # 11. LMEB (dataset families, scene-scoped via candidates.jsonl)
        if not args.skip_lmeb:
            inc_fams = {x.strip() for x in args.lmeb_families.split(",") if x.strip()} if args.lmeb_families else None
            exc_fams = {x.strip() for x in args.lmeb_exclude.split(",") if x.strip()} if args.lmeb_exclude else None
            results["lmeb"] = eval_lmeb(
                raw_model,
                tokenizer,
                device,
                query_prompt=query_prompt,
                use_candidates=not args.lmeb_ignore_candidates,
                pooling_mode=pooling_mode,
                tei_url=args.tei_url,
                vllm_url=args.vllm_embed_url,
                vllm_model=args.model_dir,
                include_families=inc_fams,
                exclude_families=exc_fams,
                per_query_out=per_query_records,
            )
            save()
            save_per_query()

        if per_query_records is not None:
            results["per_query_file"] = str(per_query_path)
            save()

    print("\n=== EMBED LONG & MEMORY (COLS 6-12) COMPLETE ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
