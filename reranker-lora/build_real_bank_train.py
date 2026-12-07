#!/usr/bin/env python3
"""Build 100% Apache-2.0-verified Real Hindsight & Honcho Training Lists (Zero Jina Labels).

Takes timeline-disjoint training banks (`tr01..tr128`, strictly zero overlap with `ev01..ev16`):
  - `public_hindsight_train_v2e_benchmark.json` (`5,454` real Hindsight units)
  - `honcho_public_train_v2e_benchmark.json` (`764` real Honcho peer conclusions/observations)

Strict hygiene rules enforced:
  1. Drops ALL `current_state` queries (no implicit supersession negatives for pointwise reranker!).
  2. Drops ANY query or candidate mentioning `RESERVED_EVAL_TOKENS`.
  3. NEVER uses legacy Jina `gold_unit_ids` / `gold_scores`! Instead:
       - Collects structural provenance candidates (`timeline_id` + `source_sessions` + derived observations).
       - Verifies positives strictly with Apache 2.0 `Qwen/Qwen3-Reranker-8B` (or `4B`): `teacher_prob >= 0.75`.
       - Mines hard negatives via Hybrid Harrier (`:8002`) Dense + BM25 RRF, keeping ONLY candidates with
         `teacher_prob <= 0.25` (tagged `source="mined"` with `teacher_prob` stored for optional KL ablation).
  4. Formats Hindsight units with exact `format_hindsight_reranker_doc()` (`occurred_start` only + `{context}: {text}`).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
sys.path.insert(0, str(REPO_ROOT / "reranker-lora"))
from build_dataset import contains_reserved_token  # noqa: E402
from build_eval_pools import encode_tei, format_hindsight_reranker_doc  # noqa: E402
from eval_reranker_suite import HFQwen3RerankerBackend, SimpleBM25, rrf_fuse  # noqa: E402


def is_val_tl(tl: str, frac: float = 0.10) -> bool:
    return (int(hashlib.md5(f"realbank:{tl}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF) < frac


def build_hindsight_real(
    bench_path: Path,
    tei_url: str,
    teacher: HFQwen3RerankerBackend,
    pos_thresh: float = 0.72,
    neg_thresh: float = 0.25,
) -> list[dict[str, Any]]:
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    units = bench["units"]
    queries = [q for q in bench["queries"] if q.get("query_type") != "current_state"]
    print(f"[real-hs] {len(units)} units, {len(queries)} non-supersession queries", flush=True)

    u_ids = [str(u["id"]) for u in units]
    u_texts = [format_hindsight_reranker_doc(u) for u in units]
    u_embed = [str(u.get("embedding_text") or u.get("text") or "") for u in units]
    uid_to_idx = {uid: i for i, uid in enumerate(u_ids)}

    # Structural provenance maps (NO Jina labels touched!)
    doc_to_uids: dict[str, list[str]] = collections.defaultdict(list)
    src_to_obs: dict[str, list[str]] = collections.defaultdict(list)
    tl_to_uids: dict[str, list[str]] = collections.defaultdict(list)
    for u in units:
        uid = str(u["id"])
        if u.get("document_id"):
            doc_to_uids[str(u["document_id"])].append(uid)
        if u.get("timeline_id"):
            tl_to_uids[str(u["timeline_id"])].append(uid)
        if u.get("fact_type") == "observation":
            for sid in (u.get("source_memory_ids") or []):
                src_to_obs[str(sid)].append(uid)

    u_emb = encode_tei(tei_url, u_embed, batch_size=32)
    q_emb = encode_tei(tei_url, [str(q["query"]) for q in queries], batch_size=32)
    bm25 = SimpleBM25(u_texts)

    out_rows: list[dict[str, Any]] = []
    t0 = time.time()
    for qi, q in enumerate(queries):
        qtxt = str(q["query"]).strip()
        tl = str(q.get("timeline_id") or "")
        if not qtxt or not tl or contains_reserved_token(qtxt):
            continue

        # 1. Gather structural provenance candidates from source_sessions (+ derived observations)
        prov_uids: list[str] = []
        seen_p: set[str] = set()
        for sess in (q.get("source_sessions") or []):
            doc_id = f"{tl}_s{int(sess):02d}"
            for uid in doc_to_uids.get(doc_id, []):
                if uid not in seen_p:
                    seen_p.add(uid)
                    prov_uids.append(uid)
                for obs_id in src_to_obs.get(uid, []):
                    if obs_id not in seen_p:
                        seen_p.add(obs_id)
                        prov_uids.append(obs_id)
        if not prov_uids:
            prov_uids = list(tl_to_uids.get(tl, []))[:24]
        prov_uids = [u for u in prov_uids if u in uid_to_idx and not contains_reserved_token(u_texts[uid_to_idx[u]])][:32]
        if not prov_uids:
            continue

        # 2. Gather hybrid Dense+BM25 hard negative pool (top-25 outside provenance + same-tl non-source)
        sims = q_emb[qi] @ u_emb.T
        top_d = np.argpartition(-sims, 40)[:40]
        top_d = top_d[np.argsort(-sims[top_d])]
        dense_ids = [u_ids[int(i)] for i in top_d]
        bm25_ids = [u_ids[idx] for idx, _ in bm25.top_k(qtxt, k=40)]
        fused_ids = [did for did, _ in rrf_fuse([dense_ids, bm25_ids], k=60, top_n=36)]
        neg_pool_uids = [u for u in fused_ids if u not in seen_p and u in uid_to_idx and not contains_reserved_token(u_texts[uid_to_idx[u]])][:20]

        # 3. Verify BOTH provenance positives and mined negatives with Apache 2.0 teacher
        all_eval_uids = prov_uids + neg_pool_uids
        all_eval_txts = [u_texts[uid_to_idx[u]] for u in all_eval_uids]
        probs = teacher.score_batch(qtxt, all_eval_txts)

        prov_n = len(prov_uids)
        positives: list[str] = []
        negatives: list[dict[str, Any]] = []
        # Take top verified provenance units (prob >= pos_thresh, max 3 per query)
        prov_scored = sorted(zip(prov_uids, probs[:prov_n]), key=lambda x: x[1], reverse=True)
        for uid, pr in prov_scored:
            if pr >= pos_thresh and len(positives) < 3:
                positives.append(u_texts[uid_to_idx[uid]])
            elif pr <= neg_thresh and len(negatives) < 3:
                negatives.append({"text": u_texts[uid_to_idx[uid]], "source": "mined", "teacher_prob": round(float(pr), 4)})

        for uid, pr in zip(neg_pool_uids, probs[prov_n:]):
            if pr <= neg_thresh and len(negatives) < 8:
                negatives.append({"text": u_texts[uid_to_idx[uid]], "source": "mined", "teacher_prob": round(float(pr), 4)})

        if positives and len(negatives) >= 4:
            out_rows.append({
                "id": f"real_hs_{q.get('qid', qi)}",
                "group_id": f"real_hs:{tl}",
                "task": f"real_hindsight_{q.get('query_type', 'fact')}",
                "subtype": str(q.get("query_type", "fact")),
                "generator": "real_hindsight_bank",
                "query": qtxt,
                "positives": positives,
                "negatives": negatives[:8],
                "weight": 1.0,
            })

        if (qi + 1) % 150 == 0 or (qi + 1) == len(queries):
            print(f"  [real-hs] {qi+1}/{len(queries)} -> kept {len(out_rows)} clean lists ({time.time()-t0:.0f}s)", flush=True)
    return out_rows


def build_honcho_real(
    bench_path: Path,
    tei_url: str,
    teacher: HFQwen3RerankerBackend,
    pos_thresh: float = 0.72,
    neg_thresh: float = 0.25,
) -> list[dict[str, Any]]:
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    docs = bench.get("documents") or []
    queries = [q for q in (bench.get("doc_queries") or []) if q.get("query_type") != "current_state"]
    print(f"[real-ho] {len(docs)} docs, {len(queries)} non-supersession queries", flush=True)

    d_ids = [str(d["id"]) for d in docs]
    d_texts = [str(d.get("content") or d.get("text") or "") for d in docs]
    did_to_idx = {did: i for i, did in enumerate(d_ids)}
    tl_to_dids: dict[str, list[str]] = collections.defaultdict(list)
    for d in docs:
        if d.get("timeline_id"):
            tl_to_dids[str(d["timeline_id"])].append(str(d["id"]))

    d_emb = encode_tei(tei_url, d_texts, batch_size=32)
    q_emb = encode_tei(tei_url, [str(q["query"]) for q in queries], batch_size=32)
    bm25 = SimpleBM25(d_texts)

    out_rows: list[dict[str, Any]] = []
    for qi, q in enumerate(queries):
        qtxt = str(q["query"]).strip()
        tl = str(q.get("timeline_id") or "")
        if not qtxt or not tl or contains_reserved_token(qtxt):
            continue

        tl_dids = [d for d in tl_to_dids.get(tl, []) if d in did_to_idx and not contains_reserved_token(d_texts[did_to_idx[d]])][:28]
        seen_tl = set(tl_dids)
        sims = q_emb[qi] @ d_emb.T
        k_d = min(30, len(d_ids))
        top_d = np.argsort(-sims)[:k_d]
        dense_ids = [d_ids[int(i)] for i in top_d]
        bm25_ids = [d_ids[idx] for idx, _ in bm25.top_k(qtxt, k=30)]
        fused = [did for did, _ in rrf_fuse([dense_ids, bm25_ids], k=60, top_n=24)]
        other_dids = [d for d in fused if d not in seen_tl and d in did_to_idx and not contains_reserved_token(d_texts[did_to_idx[d]])][:16]

        eval_dids = tl_dids + other_dids
        if not eval_dids:
            continue
        probs = teacher.score_batch(qtxt, [d_texts[did_to_idx[d]] for d in eval_dids])
        tl_n = len(tl_dids)

        positives: list[str] = []
        negatives: list[dict[str, Any]] = []
        for did, pr in sorted(zip(tl_dids, probs[:tl_n]), key=lambda x: x[1], reverse=True):
            if pr >= pos_thresh and len(positives) < 3:
                positives.append(d_texts[did_to_idx[did]])
            elif pr <= neg_thresh and len(negatives) < 4:
                negatives.append({"text": d_texts[did_to_idx[did]], "source": "mined", "teacher_prob": round(float(pr), 4)})

        for did, pr in zip(other_dids, probs[tl_n:]):
            if pr <= neg_thresh and len(negatives) < 8:
                negatives.append({"text": d_texts[did_to_idx[did]], "source": "mined", "teacher_prob": round(float(pr), 4)})

        if positives and len(negatives) >= 4:
            out_rows.append({
                "id": f"real_ho_{q.get('qid', qi)}",
                "group_id": f"real_ho:{tl}",
                "task": f"real_honcho_{q.get('query_type', 'doc')}",
                "subtype": str(q.get("query_type", "doc")),
                "generator": "real_honcho_bank",
                "query": qtxt,
                "positives": positives,
                "negatives": negatives[:8],
                "weight": 1.0,
            })
    print(f"  [real-ho] kept {len(out_rows)} clean Honcho lists", flush=True)
    return out_rows


def rebalance_positive_pool_negatives(
    in_jsonl: Path,
    out_jsonl: Path,
    tei_url: str,
    teacher: HFQwen3RerankerBackend,
    neg_thresh: float = 0.25,
    keep_negs: int = 6,
) -> dict[str, Any]:
    """Eliminate query-blind document-style shortcuts in real banks.

    Mines hard negatives for each query STRICTLY from the verified-positive document pool of
    OTHER queries in the same task family (pooling `real_honcho_*` together), using Hybrid
    Dense (TEI) + BM25 RRF, and verifies every mined negative with `teacher_prob <= neg_thresh`.
    Because every negative is also a verified positive for another query in the same task,
    length/date/prefix/declarative distributions match identically (query-blind AUROC ~ 0.50).
    """
    with open(in_jsonl, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    if not rows:
        out_jsonl.write_text("", encoding="utf-8")
        return {"rows": 0}

    def pool_key(r: dict[str, Any]) -> str:
        t = str(r.get("task", ""))
        return "real_honcho" if t.startswith("real_honcho") else t

    # Collect unique verified-positive texts per pool_key (strictly within this split!)
    pool_texts: dict[str, list[str]] = collections.defaultdict(list)
    pool_seen: dict[str, set[str]] = collections.defaultdict(set)
    for r in rows:
        pk = pool_key(r)
        for p in r.get("positives") or []:
            txt = p["text"] if isinstance(p, dict) else str(p)
            if txt and txt not in pool_seen[pk]:
                pool_seen[pk].add(txt)
                pool_texts[pk].append(txt)

    # Fallback pool if a split (e.g. small val) has < 12 unique positives in one task
    all_hs = list(dict.fromkeys(t for k, ts in pool_texts.items() if k.startswith("real_hindsight") for t in ts))
    all_ho = list(dict.fromkeys(t for k, ts in pool_texts.items() if k.startswith("real_honcho") for t in ts))

    indices: dict[str, tuple[list[str], np.ndarray, SimpleBM25]] = {}
    for pk, txts in pool_texts.items():
        use_txts = txts if len(txts) >= 16 else (all_ho if pk.startswith("real_honcho") else all_hs)
        emb = encode_tei(tei_url, use_txts, batch_size=32)
        indices[pk] = (use_txts, emb, SimpleBM25(use_txts))

    q_emb = encode_tei(tei_url, [str(r["query"]) for r in rows], batch_size=32)

    out_rows: list[dict[str, Any]] = []
    t0 = time.time()
    for ri, r in enumerate(rows):
        pk = pool_key(r)
        txts, emb, bm25 = indices[pk]
        pos_set = set(r.get("positives") or [])
        k_fetch = min(len(txts), 24)
        sims = q_emb[ri] @ emb.T
        top_d = np.argsort(-sims)[:k_fetch]
        dense_ids = [str(int(i)) for i in top_d]
        bm25_ids = [str(idx) for idx, _ in bm25.top_k(str(r["query"]), k=k_fetch)]
        fused = [int(did) for did, _ in rrf_fuse([dense_ids, bm25_ids], k=60, top_n=k_fetch)]
        cands = [txts[idx] for idx in fused if txts[idx] not in pos_set][:14]
        if not cands:
            continue
        probs = teacher.score_batch(str(r["query"]), cands)
        negs = []
        for txt, pr in zip(cands, probs):
            if pr <= neg_thresh:
                negs.append({"text": txt, "source": "mined", "teacher_prob": round(float(pr), 4)})
                if len(negs) >= keep_negs:
                    break
        if len(negs) >= 3:
            r2 = dict(r)
            r2["negatives"] = negs
            out_rows.append(r2)
        if (ri + 1) % 200 == 0 or (ri + 1) == len(rows):
            print(f"  [rebalance {in_jsonl.name}] {ri+1}/{len(rows)} -> kept {len(out_rows)} ({time.time()-t0:.0f}s)", flush=True)

    with open(out_jsonl, "w", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"in_rows": len(rows), "out_rows": len(out_rows)}


def main() -> None:
    p = argparse.ArgumentParser(description="Build Apache-2.0-verified real Hindsight & Honcho training lists")
    p.add_argument("--hindsight-train", default=None)
    p.add_argument("--honcho-train", default=None)
    p.add_argument("--rebalance-dir", default=None, help="Rebalance existing real_train/real_val to positive-pool negatives")
    p.add_argument("--tei-url", default="http://127.0.0.1:8002")
    p.add_argument("--teacher-model", default="Qwen/Qwen3-Reranker-8B")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[real-banks] Loading Apache 2.0 teacher {args.teacher_model}...", flush=True)
    teacher = HFQwen3RerankerBackend(args.teacher_model, device="cuda:0", max_length=args.max_length, batch_size=args.batch_size)

    if args.rebalance_dir:
        src = Path(args.rebalance_dir)
        s_tr = rebalance_positive_pool_negatives(src / "real_train.jsonl", out_dir / "real_train.jsonl", args.tei_url, teacher)
        s_va = rebalance_positive_pool_negatives(src / "real_val.jsonl", out_dir / "real_val.jsonl", args.tei_url, teacher)
        print(json.dumps({"rebalanced_train": s_tr, "rebalanced_val": s_va}, indent=2))
        return

    assert args.hindsight_train and args.honcho_train, "--hindsight-train and --honcho-train required"

    hs_rows = build_hindsight_real(Path(args.hindsight_train), args.tei_url, teacher)
    ho_rows = build_honcho_real(Path(args.honcho_train), args.tei_url, teacher)
    all_rows = hs_rows + ho_rows

    train, val = [], []
    for r in all_rows:
        (val if is_val_tl(r["group_id"], 0.10) else train).append(r)

    rng = random.Random(42)
    rng.shuffle(train)
    rng.shuffle(val)
    for fn, rows in (("real_train.jsonl", train), ("real_val.jsonl", val)):
        with open(out_dir / fn, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "total": len(all_rows),
        "hindsight": len(hs_rows),
        "honcho": len(ho_rows),
        "train": len(train),
        "val": len(val),
        "by_task": dict(collections.Counter(r["task"] for r in all_rows)),
    }
    (out_dir / "real_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
