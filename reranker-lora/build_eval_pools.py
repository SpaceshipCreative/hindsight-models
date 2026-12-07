#!/usr/bin/env python3
"""Build standardized Stage-1 candidate pools for Reranker Phase 0 / Phase 3 evaluation.

Outputs JSONL files directly consumable by `benchmarks/eval_reranker_suite.py --custom-pool-jsonl`
and `reranker-lora/calibrate_reranker_platt.py`.

Each JSONL line follows the exact schema:
  {
    "query_id": str,
    "conv_id": str,
    "category": str | null,
    "query": str,
    "candidates": [
      {"doc_id": str, "text": str, "stage1_score": float, "meta": {...optional Hindsight boost meta...}}
    ],
    "qrels": {doc_id: float_rel, ...}   # ALL gold docs in corpus (for exact pool Recall@N ceiling)
  }

Supported pool builders:
  1. `--hindsight-benchmark`: Real Hindsight-extracted bank (`public_hindsight_eval_benchmark.json`),
     formatting candidate texts with Hindsight's exact `reranking.py` L616-641 cross-encoder format
     (`[Date: Month DD, YYYY (YYYY-MM-DD)] {context}: {text}`, `occurred_start` only) and exact
     boost metadata (`recency`, `temporal`, `proof_count`).
  2. `--honcho-benchmark`: Real Honcho-extracted peer conclusions (`honcho_public_eval_benchmark.json`).
  3. `--lmeb-families`: `KaLM-Embedding/LMEB` families (e.g., `KnowMeBench`, `MemBench`, `ConvoMem`,
     `LoCoMo`). Automatically splits `LoCoMo` strictly by conversation into `locomo_cal` (first half)
     and `locomo_dev` (second half), and quarantines `LongMemEval` unless `--allow-quarantined-test`.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import math
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

# Reuse SimpleBM25 & rrf_fuse from eval_reranker_suite.py if present, else define fallback
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
from eval_reranker_suite import SimpleBM25, rrf_fuse  # noqa: E402


# ---------------------------------------------------------------------------
# Embedding Encoders (TEI HTTP or Local HuggingFace)
# ---------------------------------------------------------------------------
def encode_tei(tei_url: str, texts: list[str], batch_size: int = 32) -> np.ndarray:
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    base = tei_url.rstrip("/")
    clean = [t if t.strip() else " " for t in texts]
    chunks: list[np.ndarray] = []
    for i in range(0, len(clean), batch_size):
        sub = clean[i : i + batch_size]
        payload = json.dumps({"inputs": sub, "truncate": True}).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            vecs = json.loads(resp.read().decode("utf-8"))
        arr = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=-1, keepdims=True).clip(min=1e-12)
        chunks.append(arr / norms)
    return np.concatenate(chunks, axis=0)


class LocalEmbedder:
    """Fast length-sorted HF embedder (supports Harrier, hs-embed-1, KaLM-Embedding, etc.)."""

    def __init__(self, model_dir: str, device: str = "cuda:0", max_length: int = 4096) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        self.torch = torch
        self.model = SentenceTransformer(
            model_dir,
            device=device,
            trust_remote_code=True,
            model_kwargs={"dtype": torch.bfloat16},
        )
        self.model.max_seq_length = max_length

    def encode(self, texts: list[str], prompt: str = "", batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        inputs = [f"{prompt}{t}" if prompt else t for t in texts]
        arr = self.model.encode(
            inputs,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(arr, dtype=np.float32)


def encode_texts(
    texts: list[str],
    tei_url: str | None,
    local_embedder: LocalEmbedder | None,
    prompt: str = "",
    batch_size: int = 32,
) -> np.ndarray:
    if tei_url:
        inputs = [f"{prompt}{t}" if prompt else t for t in texts]
        return encode_tei(tei_url, inputs, batch_size=batch_size)
    if local_embedder is not None:
        return local_embedder.encode(texts, prompt=prompt, batch_size=batch_size)
    raise ValueError("Must specify either --tei-url or --embed-model")


# ---------------------------------------------------------------------------
# Exact Hindsight Candidate Formatting (`vectorize-io/hindsight` reranking.py)
# ---------------------------------------------------------------------------
def _parse_iso_dt(val: Any) -> dt.datetime | None:
    if not val or str(val).strip().lower() in ("none", "null", ""):
        return None
    s = str(val).strip()
    # Handle postgres style '2025-02-10 14:00:00.03+00'
    s = s.replace(" ", "T")
    if s.endswith("+00"):
        s = s + ":00"
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(s)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed
    except Exception:
        try:
            d = dt.date.fromisoformat(s[:10])
            return dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc)
        except Exception:
            return None


def format_hindsight_reranker_doc(unit: dict[str, Any]) -> str:
    """Exact replica of `vectorize-io/hindsight` reranking.py L616-641.

    Uses `occurred_start` ONLY (NOT `mentioned_at`) for the `[Date: ...]` prefix,
    followed by optional `{context}: ` and `text`.
    """
    parts: list[str] = []
    occ = _parse_iso_dt(unit.get("occurred_start"))
    if occ is not None:
        parts.append(f"[Date: {occ.strftime('%B %d, %Y')} ({occ.strftime('%Y-%m-%d')})]")
    ctx = str(unit.get("context") or "").strip()
    txt = str(unit.get("text") or "").strip()
    body = f"{ctx}: {txt}" if ctx else txt
    parts.append(body)
    return " ".join(p for p in parts if p)


def build_hindsight_pools(
    bench_path: Path,
    out_dir: Path,
    tei_url: str | None,
    local_embedder: LocalEmbedder | None,
    query_prompt: str,
    top_k_list: list[int],
    fusion: str = "rrf",
) -> None:
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    units = bench["units"]
    queries = bench["queries"]
    print(f"[pools] Hindsight bank {bench.get('bank_id')}: {len(units)} units, {len(queries)} queries", flush=True)

    u_ids = [str(u["id"]) for u in units]
    u_embed_texts = [str(u.get("embedding_text") or u.get("text") or "") for u in units]
    u_rerank_texts = [format_hindsight_reranker_doc(u) for u in units]

    # Compute realistic Hindsight recency & proof_count metadata relative to latest unit timestamp
    ts_list = [_parse_iso_dt(u.get("mentioned_at")) or _parse_iso_dt(u.get("occurred_start")) for u in units]
    valid_ts = [t for t in ts_list if t is not None]
    max_ts = max(valid_ts) if valid_ts else dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
    min_ts = min(valid_ts) if valid_ts else max_ts
    span_days = max(1.0, (max_ts - min_ts).total_seconds() / 86400.0)

    u_metas: list[dict[str, Any]] = []
    for u, ts in zip(units, ts_list):
        if ts is not None:
            age_days = max(0.0, (max_ts - ts).total_seconds() / 86400.0)
            # Smooth recency score in [0.1, 1.0] (newest=1.0, oldest=0.1)
            recency = round(max(0.1, 1.0 - 0.9 * (age_days / span_days)), 4)
        else:
            recency = 0.5
        proof_count = int(u.get("proof_count") or 1)
        u_metas.append({
            "recency": recency,
            "temporal": 0.5,
            "proof_count": proof_count,
            "fact_type": u.get("fact_type"),
            "timeline_id": u.get("timeline_id"),
            "strategy_boost": 0.0,
        })

    doc_emb = encode_texts(u_embed_texts, tei_url, local_embedder, prompt="")
    q_texts = [str(q["query"]) for q in queries]
    q_emb = encode_texts(q_texts, tei_url, local_embedder, prompt=query_prompt)
    bm25 = SimpleBM25(u_rerank_texts)
    id_to_idx = {uid: i for i, uid in enumerate(u_ids)}

    max_k = max(top_k_list)
    sims = q_emb @ doc_emb.T  # [Q, D]

    for top_k in top_k_list:
        rows = []
        for qi, q in enumerate(queries):
            gold_ids = [str(g) for g in (q.get("gold_unit_ids") or []) if str(g) in id_to_idx]
            if not gold_ids:
                continue
            dense_order = np.argsort(-sims[qi])[: max(top_k, 100)]
            dense_ids = [u_ids[int(idx)] for idx in dense_order]
            if fusion == "rrf":
                bm25_hits = bm25.top_k(str(q["query"]), k=max(top_k, 100))
                bm25_ids = [u_ids[idx] for idx, _ in bm25_hits]
                fused = rrf_fuse([dense_ids, bm25_ids], k=60, top_n=top_k)
            else:
                fused = [(u_ids[int(idx)], float(sims[qi, int(idx)])) for idx in dense_order[:top_k]]

            cands = []
            for did, s1_sc in fused:
                ui = id_to_idx[did]
                cands.append({
                    "doc_id": did,
                    "text": u_rerank_texts[ui],
                    "stage1_score": round(float(s1_sc), 6),
                    "meta": u_metas[ui],
                })
            rows.append({
                "query_id": str(q.get("qid", f"q_{qi}")),
                "conv_id": str(q.get("timeline_id", q.get("qid", qi))),
                "category": str(q.get("query_type", "unknown")),
                "query": str(q["query"]),
                "candidates": cands,
                "qrels": {g: 1.0 for g in gold_ids},
            })
        out_fp = out_dir / f"{bench_path.stem}_{fusion}_top{top_k}.jsonl"
        with open(out_fp, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        ceil = sum(len(set(r["qrels"]) & {c["doc_id"] for c in r["candidates"]}) / len(r["qrels"]) for r in rows) / max(1, len(rows))
        print(f"  -> Wrote {out_fp.name}: {len(rows)} queries, pool_Recall@{top_k}_ceiling={100*ceil:.2f}%", flush=True)


# ---------------------------------------------------------------------------
# Honcho Pool Builder (`honcho_public_eval_benchmark.json`)
# ---------------------------------------------------------------------------
def build_honcho_pools(
    bench_path: Path,
    out_dir: Path,
    tei_url: str | None,
    local_embedder: LocalEmbedder | None,
    query_prompt: str,
    top_k_list: list[int],
    fusion: str = "rrf",
) -> None:
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    docs = bench.get("documents") or []
    queries = bench.get("doc_queries") or bench.get("queries") or []
    print(f"[pools] Honcho workspace {bench.get('workspace_id')}: {len(docs)} docs, {len(queries)} doc_queries", flush=True)
    if not docs or not queries:
        return

    d_ids = [str(d["id"]) for d in docs]
    d_texts = [str(d.get("content") or d.get("text") or "") for d in docs]
    id_to_idx = {did: i for i, did in enumerate(d_ids)}

    doc_emb = encode_texts(d_texts, tei_url, local_embedder, prompt="")
    q_texts = [str(q["query"]) for q in queries]
    q_emb = encode_texts(q_texts, tei_url, local_embedder, prompt=query_prompt)
    bm25 = SimpleBM25(d_texts)
    sims = q_emb @ doc_emb.T

    for top_k in top_k_list:
        rows = []
        for qi, q in enumerate(queries):
            raw_golds = q.get("gold_doc_ids") or q.get("gold_ids") or q.get("gold_unit_ids") or []
            gold_ids = [str(g) for g in raw_golds if str(g) in id_to_idx]
            if not gold_ids:
                continue
            dense_order = np.argsort(-sims[qi])[: max(top_k, 100)]
            dense_ids = [d_ids[int(idx)] for idx in dense_order]
            if fusion == "rrf":
                bm25_hits = bm25.top_k(str(q["query"]), k=max(top_k, 100))
                bm25_ids = [d_ids[idx] for idx, _ in bm25_hits]
                fused = rrf_fuse([dense_ids, bm25_ids], k=60, top_n=top_k)
            else:
                fused = [(d_ids[int(idx)], float(sims[qi, int(idx)])) for idx in dense_order[:top_k]]

            cands = [
                {
                    "doc_id": did,
                    "text": d_texts[id_to_idx[did]],
                    "stage1_score": round(float(s1_sc), 6),
                }
                for did, s1_sc in fused
            ]
            rows.append({
                "query_id": str(q.get("qid", f"hq_{qi}")),
                "conv_id": str(q.get("timeline_id", q.get("qid", qi))),
                "category": str(q.get("query_type", "honcho_doc")),
                "query": str(q["query"]),
                "candidates": cands,
                "qrels": {g: 1.0 for g in gold_ids},
            })
        out_fp = out_dir / f"{bench_path.stem}_{fusion}_top{top_k}.jsonl"
        with open(out_fp, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        ceil = sum(len(set(r["qrels"]) & {c["doc_id"] for c in r["candidates"]}) / len(r["qrels"]) for r in rows) / max(1, len(rows))
        print(f"  -> Wrote {out_fp.name}: {len(rows)} queries, pool_Recall@{top_k}_ceiling={100*ceil:.2f}%", flush=True)


# ---------------------------------------------------------------------------
# LMEB Pool Builder (`KaLM-Embedding/LMEB`: KnowMeBench, MemBench, ConvoMem, LoCoMo)
# ---------------------------------------------------------------------------
def _find_ancestor_file(subdir: str, filename: str, files_set: set[str]) -> str | None:
    parts = subdir.split("/")
    for depth in range(len(parts), 0, -1):
        cand = "/".join(parts[:depth]) + f"/{filename}"
        if cand in files_set:
            return cand
    return None


def _load_candidates(path: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            key = o.get("scene_id", o.get("query_id", o.get("_id", o.get("id"))))
            cands = o.get("candidate_doc_ids") or o.get("candidate_ids") or o.get("doc_ids") or o.get("candidates")
            if key is not None and isinstance(cands, list):
                out[str(key)] = [str(x) for x in cands]
    return out


def _resolve_scene_cands(qid: str, rel_map: dict[str, float], cand_map: dict[str, list[str]] | None, doc_to_scene: dict[str, str] | None) -> list[str] | None:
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


def build_lmeb_pools(
    family_filters: list[str],
    out_dir: Path,
    tei_url: str | None,
    local_embedder: LocalEmbedder | None,
    query_prompt: str,
    top_k: int = 100,
    tag: str = "harrier",
    fusion: str = "dense",
    allow_quarantined_test: bool = False,
    max_queries_per_family: int = 0,
) -> None:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    files = api.list_repo_files("KaLM-Embedding/LMEB", repo_type="dataset")
    files_set = set(files)
    subdirs = sorted(set("/".join(f.split("/")[:-1]) for f in files if f.endswith("queries.jsonl")))

    by_family: dict[str, list[str]] = collections.defaultdict(list)
    for sd in subdirs:
        parts = sd.split("/")
        fam = "/".join(parts[:2])
        short_name = parts[1] if len(parts) > 1 else fam
        if any(f.lower() in (fam.lower(), short_name.lower()) for f in family_filters):
            if "longmemeval" in fam.lower() and not allow_quarantined_test:
                print(f"[pools] SKIPPING quarantined test suite {fam} (pass --allow-quarantined-test ONLY for final release)", flush=True)
                continue
            by_family[fam].append(sd)

    print(f"[pools] Matched LMEB families: {list(by_family.keys())}", flush=True)

    for fam, fam_subdirs in sorted(by_family.items()):
        t0 = time.time()
        all_rows: list[dict[str, Any]] = []
        corpus_cache: dict[str, tuple[list[str], list[str], dict[str, int], np.ndarray, SimpleBM25 | None]] = {}
        cand_cache: dict[str, tuple[dict[str, list[str]], dict[str, str]]] = {}

        for sd in fam_subdirs:
            if f"{sd}/qrels.tsv" not in files_set:
                continue
            c_rel = _find_ancestor_file(sd, "corpus.jsonl", files_set)
            if c_rel is None:
                continue
            if c_rel not in corpus_cache:
                c_fp = hf_hub_download("KaLM-Embedding/LMEB", c_rel, repo_type="dataset")
                c_ids, c_txts = [], []
                with open(c_fp, encoding="utf-8") as f:
                    for line in f:
                        o = json.loads(line)
                        c_ids.append(str(o.get("_id", o.get("id"))))
                        c_txts.append((o.get("title", "") + " " + o.get("text", "")).strip())
                c_id_to_idx = {cid: idx for idx, cid in enumerate(c_ids)}
                c_emb = encode_texts(c_txts, tei_url, local_embedder, prompt="")
                bm25 = SimpleBM25(c_txts) if fusion == "rrf" else None
                corpus_cache[c_rel] = (c_ids, c_txts, c_id_to_idx, c_emb, bm25)

            c_ids, c_txts, c_id_to_idx, c_emb, bm25 = corpus_cache[c_rel]
            cand_rel = _find_ancestor_file(sd, "candidates.jsonl", files_set)
            cand_map, doc_to_scene = None, None
            if cand_rel:
                if cand_rel not in cand_cache:
                    cand_fp = hf_hub_download("KaLM-Embedding/LMEB", cand_rel, repo_type="dataset")
                    cm = _load_candidates(cand_fp)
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
                        q_txts.append(str(o["text"]))
            if not q_ids:
                continue

            q_emb = encode_texts(q_txts, tei_url, local_embedder, prompt=query_prompt)
            for qi, qid in enumerate(q_ids):
                cand_dids = _resolve_scene_cands(qid, qrels[qid], cand_map, doc_to_scene)
                if cand_dids is not None:
                    cand_idxs = [c_id_to_idx[d] for d in cand_dids if d in c_id_to_idx]
                else:
                    cand_idxs = None

                if cand_idxs is not None:
                    sub_sims = q_emb[qi] @ c_emb[cand_idxs].T
                    k = min(top_k, len(cand_idxs))
                    local_top = np.argsort(-sub_sims)[:k]
                    ranked = [(c_ids[cand_idxs[int(li)]], float(sub_sims[int(li)])) for li in local_top]
                else:
                    sims = q_emb[qi] @ c_emb.T
                    k = min(top_k, len(c_ids))
                    top_idx = np.argpartition(-sims, k - 1)[:k] if k < len(c_ids) else np.arange(len(c_ids))
                    top_idx = top_idx[np.argsort(-sims[top_idx])]
                    dense_ids = [c_ids[int(ci)] for ci in top_idx]
                    if fusion == "rrf" and bm25 is not None:
                        bm25_ids = [c_ids[idx] for idx, _ in bm25.top_k(q_txts[qi], k=max(top_k, 100))]
                        ranked = rrf_fuse([dense_ids, bm25_ids], k=60, top_n=top_k)
                    else:
                        ranked = [(c_ids[int(ci)], float(sims[int(ci)])) for ci in top_idx]

                scene_id = qid.split("_q_", 1)[0] if "_q_" in qid else sd
                all_rows.append({
                    "query_id": f"{sd}:{qid}",
                    "conv_id": f"{fam}:{scene_id}",
                    "category": sd.split("/")[-1],
                    "query": q_txts[qi],
                    "candidates": [
                        {"doc_id": did, "text": c_txts[c_id_to_idx[did]], "stage1_score": round(float(sc), 6)}
                        for did, sc in ranked
                    ],
                    "qrels": qrels[qid],
                })

        if max_queries_per_family > 0 and len(all_rows) > max_queries_per_family:
            # Deterministic stratified subsample across conversations
            stride = len(all_rows) / max_queries_per_family
            all_rows = [all_rows[int(i * stride)] for i in range(max_queries_per_family)]

        safe_name = fam.split("/")[-1].lower()
        if safe_name == "locomo":
            # Strict conversation split: first half -> cal, second half -> dev (never reuse cal for dev!)
            convs = sorted({r["conv_id"] for r in all_rows})
            half = max(1, len(convs) // 2)
            cal_convs = set(convs[:half])
            cal_rows = [r for r in all_rows if r["conv_id"] in cal_convs]
            dev_rows = [r for r in all_rows if r["conv_id"] not in cal_convs]
            for split_name, split_rows in (("locomo_cal", cal_rows), ("locomo_dev", dev_rows)):
                fp = out_dir / f"lmeb_{split_name}_{tag}_{fusion}_top{top_k}.jsonl"
                with open(fp, "w", encoding="utf-8") as fh:
                    for r in split_rows:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                ceil = sum(len(set(r["qrels"]) & {c["doc_id"] for c in r["candidates"]}) / len(r["qrels"]) for r in split_rows) / max(1, len(split_rows))
                print(f"  -> Wrote {fp.name}: {len(split_rows)} queries ({len({r['conv_id'] for r in split_rows})} convs), ceiling={100*ceil:.2f}% ({time.time()-t0:.1f}s)", flush=True)
        else:
            fp = out_dir / f"lmeb_{safe_name}_{tag}_{fusion}_top{top_k}.jsonl"
            with open(fp, "w", encoding="utf-8") as fh:
                for r in all_rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            ceil = sum(len(set(r["qrels"]) & {c["doc_id"] for c in r["candidates"]}) / len(r["qrels"]) for r in all_rows) / max(1, len(all_rows))
            print(f"  -> Wrote {fp.name}: {len(all_rows)} queries, ceiling={100*ceil:.2f}% ({time.time()-t0:.1f}s)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Build Stage-1 candidate pools for reranker calibration & evaluation")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tei-url", default=None, help="Live TEI endpoint (e.g. http://127.0.0.1:8002)")
    p.add_argument("--embed-model", default=None, help="Local HF embedding model path/ID (alternative to --tei-url)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--query-prompt", default="", help="Optional query prompt prefix")
    p.add_argument("--hindsight-benchmark", default=None, help="Path to public_hindsight_*_benchmark.json")
    p.add_argument("--honcho-benchmark", default=None, help="Path to honcho_public_*_benchmark.json")
    p.add_argument("--lmeb-families", default=None, help="Comma-separated LMEB families (e.g. KnowMeBench,MemBench,ConvoMem,LoCoMo)")
    p.add_argument("--top-k", default="50,300", help="Comma-separated top-K depths for Hindsight/Honcho (default 50,300)")
    p.add_argument("--lmeb-top-k", type=int, default=100, help="Top-K depth for LMEB pools (100 for card reproduction)")
    p.add_argument("--fusion", choices=["dense", "rrf"], default="rrf", help="Stage-1 fusion mode")
    p.add_argument("--tag", default="harrier", help="Filename tag for embedder identity")
    p.add_argument("--max-queries-per-family", type=int, default=0, help="Optional cap per LMEB family (0=all)")
    p.add_argument("--allow-quarantined-test", action="store_true", help="Allow LongMemEval pool build (release ONLY)")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    local_embedder = LocalEmbedder(args.embed_model, device=args.device) if args.embed_model else None

    top_k_list = [int(x.strip()) for x in args.top_k.split(",") if x.strip()]
    if args.hindsight_benchmark:
        build_hindsight_pools(
            Path(args.hindsight_benchmark), out_dir, args.tei_url, local_embedder, args.query_prompt, top_k_list, fusion=args.fusion
        )
    if args.honcho_benchmark:
        build_honcho_pools(
            Path(args.honcho_benchmark), out_dir, args.tei_url, local_embedder, args.query_prompt, top_k_list, fusion=args.fusion
        )
    if args.lmeb_families:
        fams = [x.strip() for x in args.lmeb_families.split(",") if x.strip()]
        build_lmeb_pools(
            fams,
            out_dir,
            args.tei_url,
            local_embedder,
            args.query_prompt,
            top_k=args.lmeb_top_k,
            tag=args.tag,
            fusion=args.fusion,
            allow_quarantined_test=args.allow_quarantined_test,
            max_queries_per_family=args.max_queries_per_family,
        )


if __name__ == "__main__":
    main()
