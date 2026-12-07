"""Pre-training diagnostic suite addressing the Harrier v2a technical critique:

1. SCIDOCS with vs. without the 344 empty-abstract documents (isolates empty-abstract hubness vs
   general unprefixed query weakness across Base UN, Base PR, hs-embed-1, v1, v2a_a1.0, v2a_a0.5).
2. Memory-to-Memory (Document-to-Document) cosine calibration (what Hindsight's 0.70 retain link
   graph actually measures!):
   - (a) BEAM 100K same-conversation chunk pairs vs. cross-conversation chunk pairs (doc-to-doc)
   - (b) Superseded-fact vs. current-fact pairs from hindsight_facts & temporal_memory val
         (directly tests whether training with superseded facts as hard negatives breaks link-graph
         doc-to-doc similarity between a memory and its update!)
   - (c) Short-document vs. long-document bias test (directly tests whether scirepeval bare-title
         hard negatives penalize short facts relative to long documents).
3. Gold-below-0.30 rate across BEAM 100K (summarized from existing Phase 0 / v2a JSONs).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer

HARRIER_WEB_SEARCH_PROMPT = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
)


def detect_pooling_mode(model_dir: str) -> str:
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


@torch.no_grad()
def encode_texts(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    pooling_mode: str,
    max_len: int = 2048,
    base_bs: int = 32,
) -> np.ndarray:
    n = len(texts)
    if n == 0:
        return np.zeros((0, 1), dtype=np.float32)
    order = sorted(range(n), key=lambda i: len(texts[i]))
    out: np.ndarray | None = None
    i = 0
    while i < n:
        longest = len(texts[order[min(n - 1, i + base_bs - 1)]])
        bs = 4 if longest > 2500 else (8 if longest > 1200 else (16 if longest > 600 else base_bs))
        idx = order[i : i + bs]
        tok = tokenizer(
            [texts[k] if texts[k].strip() else " " for k in idx],
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        tok = {k: v.to(device, non_blocking=True) for k, v in tok.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model(**tok).last_hidden_state
            mask = tok["attention_mask"]
            if pooling_mode == "mean":
                m = mask.unsqueeze(-1).to(h.dtype)
                pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
            elif pooling_mode == "cls":
                pooled = h[:, 0]
            else:
                if mask[:, -1].sum() == mask.shape[0]:
                    pooled = h[:, -1]
                else:
                    lens = mask.sum(dim=1) - 1
                    pooled = h[torch.arange(h.size(0), device=h.device), lens]
        emb = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1).cpu().numpy()
        if out is None:
            out = np.empty((n, emb.shape[-1]), dtype=np.float32)
        out[idx] = emb
        i += bs
    return out


def summarize(arr: list[float] | np.ndarray) -> dict[str, float]:
    a = np.asarray(arr, dtype=np.float32)
    if a.size == 0:
        return {}
    return {
        "n": int(a.size),
        "mean": round(float(a.mean()), 4),
        "p10": round(float(np.percentile(a, 10)), 4),
        "p50": round(float(np.percentile(a, 50)), 4),
        "p90": round(float(np.percentile(a, 90)), 4),
        "frac_lt_030": round(float((a < 0.30).mean()), 4),
        "frac_ge_030": round(float((a >= 0.30).mean()), 4),
        "frac_ge_070": round(float((a >= 0.70).mean()), 4),
    }


def ndcg_at_10(ranked_ids: list[str], rel_map: dict[str, float]) -> float:
    dcg = 0.0
    for rank, did in enumerate(ranked_ids[:10], start=1):
        rel = rel_map.get(did, 0.0)
        if rel > 0:
            dcg += (2.0 ** rel - 1.0) / math.log2(rank + 1)
    ideal = sorted([r for r in rel_map.values() if r > 0], reverse=True)[:10]
    idcg = sum((2.0 ** r - 1.0) / math.log2(rank + 1) for rank, r in enumerate(ideal, start=1))
    return (dcg / idcg) if idcg > 0 else 0.0


def load_scidocs() -> tuple[list[str], list[str], list[str], list[str], list[bool], dict[str, dict[str, float]]]:
    corpus_ds = load_dataset("mteb/scidocs", "corpus", split="corpus")
    queries_ds = load_dataset("mteb/scidocs", "queries", split="queries")
    qrels_ds = load_dataset("mteb/scidocs", split="test")
    qrels: dict[str, dict[str, float]] = collections.defaultdict(dict)
    for row in qrels_ds:
        sc = float(row["score"])
        if sc > 0:
            qrels[str(row["query-id"])][str(row["corpus-id"])] = sc
    c_ids, c_txts, c_empty = [], [], []
    for row in corpus_ds:
        title = (row.get("title") or "").strip()
        text = (row.get("text") or "").strip()
        c_ids.append(str(row["_id"]))
        c_txts.append((title + " " + text).strip())
        c_empty.append(len(text) == 0)
    q_ids, q_txts = [], []
    for row in queries_ds:
        qid = str(row["_id"])
        if qid in qrels:
            q_ids.append(qid)
            q_txts.append((row.get("text") or "").strip())
    return q_ids, q_txts, c_ids, c_txts, c_empty, qrels


def load_beam_100k_chunks(chunk_chars: int = 3000) -> list[list[str]]:
    ds = load_dataset("Mohammadta/BEAM", split="100K")
    convs: list[list[str]] = []
    for row in ds:
        chunks: list[str] = []
        buf: list[str] = []
        buf_len = 0
        for session in row["chat"]:
            for m in session:
                anchor = m.get("time_anchor")
                prefix = f"[{anchor}] " if anchor and anchor != "None" else ""
                txt = (m.get("content") or "").strip()
                if not txt:
                    continue
                line = f"{prefix}{m.get('role', 'user')}: {txt}"
                if buf and buf_len + len(line) > chunk_chars:
                    chunks.append("\n".join(buf))
                    buf = []
                    buf_len = 0
                buf.append(line)
                buf_len += len(line)
        if buf:
            chunks.append("\n".join(buf))
        if len(chunks) >= 4:
            convs.append(chunks)
        if len(convs) >= 10:
            break
    return convs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--val-file", required=True, help="Path to data_v2a/val.jsonl (for superseded-fact & short-fact probes)")
    p.add_argument("--out-json", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="List of label=path[:prompted] entries",
    )
    args = p.parse_args()

    device = torch.device(args.device)
    print("[diag] Loading SCIDOCS, BEAM 100K chunks, and val superseded/short-fact probes...", flush=True)
    q_ids, q_txts, c_ids, c_txts, c_empty, qrels = load_scidocs()
    empty_mask = np.asarray(c_empty, dtype=bool)
    beam_convs = load_beam_100k_chunks()

    val_rows = [json.loads(l) for l in open(args.val_file, encoding="utf-8") if l.strip()]
    hs_rows = [r for r in val_rows if r.get("task") == "hindsight_facts"]
    temp_rows = [r for r in val_rows if r.get("task") == "temporal_memory"]
    # Superseded-fact doc-to-doc pairs: (positive current fact, first hard-neg superseded/related fact)
    superseded_pairs: list[tuple[str, str]] = []
    for r in hs_rows + temp_rows:
        pos = r["positive"]
        negs = r.get("negatives") or []
        if pos and negs:
            superseded_pairs.append((pos, negs[0]))
    # Unrelated fact pairs (shifted by half list)
    unrelated_fact_pairs = [
        (superseded_pairs[i][0], superseded_pairs[(i + len(superseded_pairs) // 2) % len(superseded_pairs)][0])
        for i in range(len(superseded_pairs))
    ]
    # Short-doc vs long-doc probe: compare doc-to-doc and query-to-doc cosine on short (<120 char) vs long (>600 char) docs
    short_docs = [r["positive"] for r in hs_rows if len(r["positive"]) < 140][:120]
    long_docs = [r["positive"] for r in val_rows if r.get("task") in ("msmarco_en", "hotpot_multihop", "general_en_replay") and len(r["positive"]) > 500][:120]
    short_qs = [r["query"] for r in hs_rows if len(r["positive"]) < 140][:120]

    # Flatten BEAM chunks for batch encoding
    beam_flat: list[str] = []
    beam_conv_id: list[int] = []
    for ci, chs in enumerate(beam_convs):
        for ch in chs:
            beam_flat.append(ch)
            beam_conv_id.append(ci)
    beam_conv_arr = np.asarray(beam_conv_id)

    results: dict[str, Any] = {
        "scidocs_n_empty_abstracts": int(empty_mask.sum()),
        "n_superseded_pairs": len(superseded_pairs),
        "n_beam_convs": len(beam_convs),
        "n_beam_chunks": len(beam_flat),
        "models": {},
    }

    for spec in args.models:
        label, rest = spec.split("=", 1)
        use_prompt = False
        if rest.endswith(":prompted"):
            model_dir = rest[: -len(":prompted")]
            use_prompt = True
        else:
            model_dir = rest
        t0 = time.time()
        pooling = detect_pooling_mode(model_dir)
        print(f"\n[diag] === {label} ({model_dir}, pooling={pooling}, prompted={use_prompt}) ===", flush=True)
        tok = AutoTokenizer.from_pretrained(model_dir)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModel.from_pretrained(model_dir, dtype=torch.bfloat16).to(device).eval()

        # 1. SCIDOCS with & without 344 empty-abstract docs
        sc_q_in = [HARRIER_WEB_SEARCH_PROMPT + q for q in q_txts] if use_prompt else q_txts
        q_emb = encode_texts(model, tok, sc_q_in, device, pooling, max_len=512, base_bs=64)
        c_emb = encode_texts(model, tok, c_txts, device, pooling, max_len=1024, base_bs=32)
        sims = q_emb @ c_emb.T
        nd_all, nd_no_empty = [], []
        empty_hits = 0
        for qi, qid in enumerate(q_ids):
            row = sims[qi]
            top10 = np.argpartition(-row, 9)[:10]
            top10 = top10[np.argsort(-row[top10])]
            nd_all.append(ndcg_at_10([c_ids[i] for i in top10], qrels[qid]))
            empty_hits += int(empty_mask[top10].sum())

            row_ne = np.where(empty_mask, -1e9, row)
            top10_ne = np.argpartition(-row_ne, 9)[:10]
            top10_ne = top10_ne[np.argsort(-row_ne[top10_ne])]
            nd_no_empty.append(ndcg_at_10([c_ids[i] for i in top10_ne], qrels[qid]))

        # Also check SCIDOCS doc-to-doc bias: query-to-empty vs query-to-non-empty random cosine
        q_to_empty_mean = float(sims[:, empty_mask].mean())
        q_to_full_mean = float(sims[:, ~empty_mask].mean())

        # 2. Memory-to-Memory (Doc-to-Doc) Cosines — ALWAYS unprefixed (documents are never query-prefixed)
        # 2a. BEAM 100K chunk-to-chunk
        b_emb = encode_texts(model, tok, beam_flat, device, pooling, max_len=1536, base_bs=16)
        b_sim = b_emb @ b_emb.T
        n_b = len(beam_flat)
        triu_i, triu_j = np.triu_indices(n_b, k=1)
        same_conv_mask = beam_conv_arr[triu_i] == beam_conv_arr[triu_j]
        same_conv_cos = b_sim[triu_i[same_conv_mask], triu_j[same_conv_mask]]
        # Adjacent chunks (immediately neighboring turns in same conv)
        adj_cos = [float(b_sim[i, i + 1]) for i in range(n_b - 1) if beam_conv_id[i] == beam_conv_id[i + 1]]
        diff_conv_cos = b_sim[triu_i[~same_conv_mask], triu_j[~same_conv_mask]]

        # 2b. Superseded-fact vs. current-fact doc-to-doc cosine
        p_txts = [a for a, _ in superseded_pairs]
        s_txts = [b for _, b in superseded_pairs]
        u_txts = [b for _, b in unrelated_fact_pairs]
        p_emb = encode_texts(model, tok, p_txts, device, pooling, max_len=512, base_bs=64)
        s_emb = encode_texts(model, tok, s_txts, device, pooling, max_len=512, base_bs=64)
        u_emb = encode_texts(model, tok, u_txts, device, pooling, max_len=512, base_bs=64)
        sup_cos = (p_emb * s_emb).sum(axis=-1)
        unrel_cos = (p_emb * u_emb).sum(axis=-1)

        # 2c. Short-doc vs. long-doc length bias
        sq_in = [HARRIER_WEB_SEARCH_PROMPT + q for q in short_qs] if use_prompt else short_qs
        sq_emb = encode_texts(model, tok, sq_in, device, pooling, max_len=256, base_bs=64)
        sd_emb = encode_texts(model, tok, short_docs, device, pooling, max_len=512, base_bs=64)
        ld_emb = encode_texts(model, tok, long_docs, device, pooling, max_len=1024, base_bs=32)
        # Non-matching (off-diagonal) query->short_doc vs query->long_doc cosine
        sq_sd = sq_emb @ sd_emb.T
        np.fill_diagonal(sq_sd, np.nan)
        sq_to_short_nonmatch = float(np.nanmean(sq_sd))
        sq_to_long_nonmatch = float((sq_emb @ ld_emb.T).mean())
        sd_to_sd = sd_emb @ sd_emb.T
        np.fill_diagonal(sd_to_sd, np.nan)
        short_doc_self_cos = float(np.nanmean(sd_to_sd))
        short_to_long_doc_cos = float((sd_emb @ ld_emb.T).mean())

        entry = {
            "scidocs": {
                "ndcg_at_10": round(100.0 * float(np.mean(nd_all)), 2),
                "ndcg_at_10_no_empty_abstracts": round(100.0 * float(np.mean(nd_no_empty)), 2),
                "empty_abs_top10_pct": round(100.0 * empty_hits / (len(q_ids) * 10), 2),
                "mean_cos_q_to_empty_abs": round(q_to_empty_mean, 4),
                "mean_cos_q_to_full_abs": round(q_to_full_mean, 4),
            },
            "memory_to_memory_cosine": {
                "beam_adjacent_chunks": summarize(adj_cos),
                "beam_same_conv_chunks": summarize(same_conv_cos),
                "beam_cross_conv_chunks": summarize(diff_conv_cos),
                "superseded_vs_current_fact": summarize(sup_cos),
                "unrelated_facts": summarize(unrel_cos),
            },
            "short_doc_length_bias": {
                "q_to_nonmatch_short_fact_mean": round(sq_to_short_nonmatch, 4),
                "q_to_nonmatch_long_doc_mean": round(sq_to_long_nonmatch, 4),
                "diff_short_minus_long_q": round(sq_to_short_nonmatch - sq_to_long_nonmatch, 4),
                "short_doc_to_short_doc_mean": round(short_doc_self_cos, 4),
                "short_doc_to_long_doc_mean": round(short_to_long_doc_cos, 4),
            },
            "elapsed_s": round(time.time() - t0, 1),
        }
        results["models"][label] = entry
        print(
            f"  SCIDOCS: all={entry['scidocs']['ndcg_at_10']} | no_empty={entry['scidocs']['ndcg_at_10_no_empty_abstracts']} "
            f"(empty_top10={entry['scidocs']['empty_abs_top10_pct']}%)",
            flush=True,
        )
        print(
            f"  Mem2Mem: sup_fact={entry['memory_to_memory_cosine']['superseded_vs_current_fact']['mean']:.3f} "
            f"(>=0.7:{entry['memory_to_memory_cosine']['superseded_vs_current_fact']['frac_ge_070']*100:.1f}%) "
            f"| unrel_fact={entry['memory_to_memory_cosine']['unrelated_facts']['mean']:.3f} "
            f"| beam_adj={entry['memory_to_memory_cosine']['beam_adjacent_chunks']['mean']:.3f} "
            f"| beam_same={entry['memory_to_memory_cosine']['beam_same_conv_chunks']['mean']:.3f} "
            f"| beam_diff={entry['memory_to_memory_cosine']['beam_cross_conv_chunks']['mean']:.3f}",
            flush=True,
        )
        print(
            f"  LenBias: q->short={entry['short_doc_length_bias']['q_to_nonmatch_short_fact_mean']:.4f} "
            f"vs q->long={entry['short_doc_length_bias']['q_to_nonmatch_long_doc_mean']:.4f} "
            f"(diff={entry['short_doc_length_bias']['diff_short_minus_long_q']:+.4f})",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[diag] Saved full diagnostics to {out_path}", flush=True)


if __name__ == "__main__":
    main()
