#!/usr/bin/env python3
"""
Hindsight-Native Benchmark Builder & Evaluator on a Zero-PII Live-Retained Public Bank
(`harrier-public-eval` / `harrier-public-train`).

Stage A (`build`):
  Takes exported Hindsight public bank JSON (`public_hindsight_{eval,train}_bank.json`),
  maps every timeline query to its real Hindsight-extracted gold memory units
  (`world`, `experience`, and consolidated `observation` units whose `document_id`
  or `source_memory_ids` trace back to the query's `source_sessions`), verifies &
  ranks candidate provenance units using Jina-Reranker-v3.5 (`:8003`) + key-term
  overlap so noisy/tangential extracted facts aren't labeled gold, and writes:
    - `<prefix>_benchmark.json` (ready for evaluation or training conversion)

Stage B (`eval`):
  Evaluates one or more HuggingFace embedding models on `harrier-public-eval` in BOTH:
    - `prod_prefix`: Hindsight's exact production systemd query prefix
      ("Instruct: Given a search query, retrieve relevant memories that answer the query\nQuery: ")
    - `unprefixed`: raw query ("")
  Reports:
    - Overall & per-query-type R@1, R@10, R@50, MRR@10, nDCG@10
    - Fact-type breakdown (world/experience vs. consolidated observation)
    - Hindsight 0.30 floor (`pos_mean`, `gold_lt_030`, `rand_mean`, `rand_ge_030`)
    - Real Hindsight Memory-to-Memory Link-Graph Geometry (mean, frac >= 0.70, frac >= 0.30):
        * Observation <-> Source Fact (real `source_memory_ids`)
        * Same-Timeline Shared-Entity Facts (real `unit_entities`)
        * Caused-By Linked Facts (real `memory_links`)
        * Cross-Timeline Unrelated Facts (negative control)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROD_QUERY_PREFIX = (
    "Instruct: Given a search query, retrieve relevant memories that answer the query\nQuery: "
)


def jina_rerank(
    rerank_url: str,
    model: str,
    query: str,
    documents: list[str],
    max_retries: int = 3,
) -> list[float]:
    if not documents:
        return []
    payload = {
        "model": model,
        "query": query,
        "documents": documents,
        "top_n": len(documents),
    }
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(
                rerank_url,
                data=json.dumps(payload).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            scores = [0.0] * len(documents)
            for item in data.get("results", []):
                scores[item["index"]] = float(item["relevance_score"])
            return scores
        except Exception as e:
            last_err = e
            time.sleep(1.0 * attempt)
    raise RuntimeError(f"Jina rerank failed after {max_retries} attempts: {last_err}")


def tokenize_terms(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9][a-z0-9._:/-]{1,}", s.lower()) if len(w) >= 2}


def cmd_build(args: argparse.Namespace) -> None:
    bank = json.loads(Path(args.bank_json).read_text())
    units = bank["units"]
    links = bank["links"]
    timelines = bank["timelines"]

    uid_to_unit = {u["id"]: u for u in units}
    doc_to_uids: dict[str, list[str]] = defaultdict(list)
    tl_to_uids: dict[str, list[str]] = defaultdict(list)
    # Map any fact unit -> observations derived from it
    src_to_obs: dict[str, list[str]] = defaultdict(list)

    for u in units:
        if u.get("document_id"):
            doc_to_uids[u["document_id"]].append(u["id"])
        if u.get("timeline_id"):
            tl_to_uids[u["timeline_id"]].append(u["id"])
        if u["fact_type"] == "observation":
            for sid in u.get("source_memory_ids") or []:
                src_to_obs[sid].append(u["id"])
            # Infer timeline_id for observation from its source_memory_ids
            src_tls = {uid_to_unit[sid]["timeline_id"] for sid in (u.get("source_memory_ids") or []) if sid in uid_to_unit and uid_to_unit[sid].get("timeline_id")}
            if len(src_tls) == 1:
                u["timeline_id"] = next(iter(src_tls))
                tl_to_uids[u["timeline_id"]].append(u["id"])

    # Preflight Jina reranker
    if args.rerank_url:
        _ = jina_rerank(args.rerank_url, args.rerank_model, "ping", ["pong"])
        print(f"[build] Jina reranker preflight OK: {args.rerank_url}", flush=True)

    queries_out = []
    skipped = 0
    for tl in timelines:
        tid = tl["timeline_id"]
        tl_uids = list(dict.fromkeys(tl_to_uids.get(tid, [])))
        if not tl_uids:
            continue
        for qidx, qobj in enumerate(tl["queries"]):
            q_text = qobj["query"].strip()
            q_type = qobj.get("query_type", "general")
            exp_ans = qobj.get("expected_answer", "")
            src_sess = qobj.get("source_sessions") or []
            src_doc_ids = {f"{tid}_s{int(s):02d}" for s in src_sess}

            # Candidate provenance pool:
            # 1) units directly extracted from source_sessions
            # 2) observations whose source_memory_ids overlap those units
            # 3) fallback: all units from the same timeline (never cross-timeline!)
            prov_uids = []
            for d_id in src_doc_ids:
                prov_uids.extend(doc_to_uids.get(d_id, []))
            obs_uids = []
            for pid in prov_uids:
                obs_uids.extend(src_to_obs.get(pid, []))
            cand_uids = list(dict.fromkeys(prov_uids + obs_uids))
            if not cand_uids:
                cand_uids = list(tl_uids)
            # Also include all timeline units if observation query so relevant consolidated observations are seen
            if q_type == "observation":
                tl_obs = [uid for uid in tl_uids if uid_to_unit[uid]["fact_type"] == "observation"]
                cand_uids = list(dict.fromkeys(cand_uids + tl_obs))
            # Include full timeline units as backup candidates (still strictly same timeline)
            all_tl_cands = list(dict.fromkeys(cand_uids + tl_uids))

            # Score all same-timeline candidates with Jina reranker on (query + expected answer hint for gold verification!)
            # Using expected_answer strictly for GROUND-TRUTH LABEL VERIFICATION (never passed to student at eval time!)
            verify_query = f"{q_text} (Answer: {exp_ans})" if exp_ans else q_text
            cand_texts = [uid_to_unit[u]["embedding_text"] for u in all_tl_cands]
            if args.rerank_url:
                scores_q = jina_rerank(args.rerank_url, args.rerank_model, q_text, cand_texts)
                scores_v = jina_rerank(args.rerank_url, args.rerank_model, verify_query, cand_texts)
                scores = [0.5 * sq + 0.5 * sv for sq, sv in zip(scores_q, scores_v)]
            else:
                ans_terms = tokenize_terms(exp_ans + " " + " ".join(qobj.get("key_terms") or []))
                scores = []
                for txt in cand_texts:
                    t = tokenize_terms(txt)
                    scores.append(len(ans_terms & t) / max(len(ans_terms), 1))

            ranked = sorted(
                zip(all_tl_cands, scores),
                key=lambda x: x[1],
                reverse=True,
            )
            top_score = ranked[0][1] if ranked else 0.0
            if top_score < args.min_gold_score:
                skipped += 1
                continue

            # Select verified gold units: top-1 + any within relative margin & above floor, max 4
            gold_uids = []
            gold_scores = {}
            for uid, sc in ranked[:6]:
                in_prov = uid in set(cand_uids)
                thresh = max(args.min_gold_score, top_score * (0.72 if in_prov else 0.85))
                if sc >= thresh and len(gold_uids) < 4:
                    gold_uids.append(uid)
                    gold_scores[uid] = round(sc, 4)

            if not gold_uids:
                skipped += 1
                continue

            # Same-timeline non-gold distractors (hard negatives for training / diagnostics!)
            gold_set = set(gold_uids)
            same_tl_neg_uids = [uid for uid, sc in ranked if uid not in gold_set and sc < top_score * 0.50][:10]

            queries_out.append({
                "qid": f"{tid}_q{qidx+1:02d}",
                "timeline_id": tid,
                "domain": tl["domain"],
                "query": q_text,
                "query_type": q_type,
                "expected_answer": exp_ans,
                "source_sessions": src_sess,
                "gold_unit_ids": gold_uids,
                "gold_scores": gold_scores,
                "same_tl_neg_unit_ids": same_tl_neg_uids,
                "has_observation_gold": any(uid_to_unit[u]["fact_type"] == "observation" for u in gold_uids),
            })

    # Build real Hindsight Memory-to-Memory Link-Graph pair sets
    rng = random.Random(42)
    obs_src_pairs = []
    for u in units:
        if u["fact_type"] == "observation":
            for sid in u.get("source_memory_ids") or []:
                if sid in uid_to_unit:
                    obs_src_pairs.append([u["id"], sid])

    # Same-timeline shared-entity pairs across DIFFERENT sessions (temporal/update/entity graph!)
    entity_to_units: dict[tuple[str, str], list[str]] = defaultdict(list)
    for u in units:
        if u["fact_type"] in ("world", "experience") and u.get("timeline_id"):
            for ent in u.get("entities") or []:
                entity_to_units[(u["timeline_id"], ent.lower())].append(u["id"])
    same_tl_entity_pairs_set = set()
    cross_sess_entity_pairs_set = set()
    for (tid, ent), uids in entity_to_units.items():
        if len(uids) < 2 or len(uids) > 25:
            continue
        for i in range(len(uids)):
            for j in range(i + 1, len(uids)):
                a, b = sorted((uids[i], uids[j]))
                same_tl_entity_pairs_set.add((a, b))
                if uid_to_unit[a].get("document_id") != uid_to_unit[b].get("document_id"):
                    cross_sess_entity_pairs_set.add((a, b))
    same_tl_entity_pairs = [list(p) for p in sorted(same_tl_entity_pairs_set)]
    cross_sess_entity_pairs = [list(p) for p in sorted(cross_sess_entity_pairs_set)]
    rng.shuffle(same_tl_entity_pairs)
    rng.shuffle(cross_sess_entity_pairs)

    caused_by_pairs = [
        [lk["from_unit_id"], lk["to_unit_id"]]
        for lk in links
        if lk["link_type"] == "caused_by"
        and lk["from_unit_id"] in uid_to_unit
        and lk["to_unit_id"] in uid_to_unit
    ]

    # Cross-timeline unrelated negative control pairs
    fact_units = [u for u in units if u.get("timeline_id")]
    unrelated_pairs = []
    seen_unrel = set()
    for _ in range(5000):
        if len(unrelated_pairs) >= 1000:
            break
        a, b = rng.sample(fact_units, 2)
        if a["timeline_id"] != b["timeline_id"]:
            key = tuple(sorted((a["id"], b["id"])))
            if key not in seen_unrel:
                seen_unrel.add(key)
                unrelated_pairs.append(list(key))

    out = {
        "bank_id": bank["bank_id"],
        "counts": {
            "units": len(units),
            "by_fact_type": bank["counts"]["by_fact_type"],
            "queries": len(queries_out),
            "skipped_queries": skipped,
            "queries_with_obs_gold": sum(1 for q in queries_out if q["has_observation_gold"]),
            "obs_src_pairs": len(obs_src_pairs),
            "cross_sess_entity_pairs": len(cross_sess_entity_pairs),
            "caused_by_pairs": len(caused_by_pairs),
            "unrelated_pairs": len(unrelated_pairs),
        },
        "units": units,
        "queries": queries_out,
        "graph_pairs": {
            "obs_to_source": obs_src_pairs[:1000],
            "cross_session_same_entity": cross_sess_entity_pairs[:1000],
            "same_timeline_same_entity": same_tl_entity_pairs[:1000],
            "caused_by": caused_by_pairs[:1000],
            "unrelated_cross_timeline": unrelated_pairs,
        },
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[build] Wrote {args.out_json}: {json.dumps(out['counts'])}", flush=True)


def encode_hf(model_dir: str, texts: list[str], batch_size: int = 32, max_len: int = 2048, device: str = "cuda:0") -> np.ndarray:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModel.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to(device).eval()

    # Sort by length for fast minimal padding
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = None
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            batch = [texts[i] for i in idxs]
            enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
            h = model(**enc).last_hidden_state
            # Last-token pooling (left-padded -> index -1)
            emb = F.normalize(h[:, -1, :].float(), p=2, dim=-1).cpu().numpy()
            if out is None:
                out = np.zeros((len(texts), emb.shape[1]), dtype=np.float32)
            out[idxs] = emb

    del model
    torch.cuda.empty_cache()
    return out


def eval_retrieval(q_emb: np.ndarray, d_emb: np.ndarray, queries: list[dict], uid_to_idx: dict[str, int]) -> dict[str, Any]:
    sims = q_emb @ d_emb.T  # [Q, D]
    rng = random.Random(123)
    all_n = sims.shape[1]

    def compute_slice(indices: list[int]) -> dict[str, Any]:
        r1 = r10 = r50 = mrr10 = ndcg10 = 0.0
        pos_maxes = []
        rand_vals = []
        for qi in indices:
            q = queries[qi]
            gold_idxs = {uid_to_idx[u] for u in q["gold_unit_ids"] if u in uid_to_idx}
            if not gold_idxs:
                continue
            row = sims[qi]
            top50 = np.argpartition(-row, min(50, all_n - 1))[:50]
            top50 = top50[np.argsort(-row[top50])]

            hits1 = 1.0 if top50[0] in gold_idxs else 0.0
            hits10 = len(set(top50[:10].tolist()) & gold_idxs) / len(gold_idxs)
            hits50 = len(set(top50[:50].tolist()) & gold_idxs) / len(gold_idxs)
            r1 += hits1
            r10 += hits10
            r50 += hits50

            rr = 0.0
            dcg = 0.0
            for rank, idx in enumerate(top50[:10], 1):
                if int(idx) in gold_idxs:
                    if rr == 0.0:
                        rr = 1.0 / rank
                    dcg += 1.0 / math.log2(rank + 1)
            idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(gold_idxs), 10) + 1))
            mrr10 += rr
            ndcg10 += dcg / idcg if idcg > 0 else 0.0

            pos_maxes.append(max(float(row[g]) for g in gold_idxs))
            # Sample 10 random non-gold docs
            sampled = 0
            while sampled < 10:
                ri = rng.randrange(all_n)
                if ri not in gold_idxs:
                    rand_vals.append(float(row[ri]))
                    sampled += 1

        n = len(pos_maxes)
        pa = np.array(pos_maxes, dtype=np.float32)
        ra = np.array(rand_vals, dtype=np.float32)
        return {
            "n": n,
            "R@1": round(100.0 * r1 / n, 2),
            "R@10": round(100.0 * r10 / n, 2),
            "R@50": round(100.0 * r50 / n, 2),
            "MRR@10": round(100.0 * mrr10 / n, 2),
            "nDCG@10": round(100.0 * ndcg10 / n, 2),
            "pos_mean": round(float(pa.mean()), 4),
            "gold_lt_030": round(100.0 * float((pa < 0.30).mean()), 2),
            "gold_ge_070": round(100.0 * float((pa >= 0.70).mean()), 2),
            "rand_mean": round(float(ra.mean()), 4),
            "rand_ge_030": round(100.0 * float((ra >= 0.30).mean()), 2),
        }

    overall = compute_slice(list(range(len(queries))))
    by_type: dict[str, Any] = {}
    type_buckets: dict[str, list[int]] = defaultdict(list)
    for i, q in enumerate(queries):
        type_buckets[q["query_type"]].append(i)
    for qt, idxs in sorted(type_buckets.items()):
        by_type[qt] = compute_slice(idxs)

    return {"overall": overall, "by_query_type": by_type}


def eval_graph(d_emb: np.ndarray, graph_pairs: dict[str, list[list[str]]], uid_to_idx: dict[str, int]) -> dict[str, Any]:
    out = {}
    for name, pairs in graph_pairs.items():
        vals = []
        for a, b in pairs:
            if a in uid_to_idx and b in uid_to_idx:
                vals.append(float(np.dot(d_emb[uid_to_idx[a]], d_emb[uid_to_idx[b]])))
        if not vals:
            out[name] = {"n": 0}
            continue
        arr = np.array(vals, dtype=np.float32)
        out[name] = {
            "n": len(vals),
            "mean": round(float(arr.mean()), 4),
            "p50": round(float(np.median(arr)), 4),
            "frac_ge_070": round(100.0 * float((arr >= 0.70).mean()), 2),
            "frac_ge_030": round(100.0 * float((arr >= 0.30).mean()), 2),
        }
    return out


def cmd_eval(args: argparse.Namespace) -> None:
    bench = json.loads(Path(args.bench_json).read_text())
    units = bench["units"]
    queries = bench["queries"]
    graph_pairs = bench["graph_pairs"]
    uid_to_idx = {u["id"]: i for i, u in enumerate(units)}
    doc_texts = [u["embedding_text"] for u in units]
    q_raw = [q["query"] for q in queries]
    q_prod = [PROD_QUERY_PREFIX + q["query"] for q in queries]

    results = {}
    for spec in args.models:
        label, mdir = spec.split("=", 1)
        t0 = time.time()
        print(f"\n[eval] Encoding {label} ({mdir})...", flush=True)
        d_emb = encode_hf(mdir, doc_texts, batch_size=args.batch_size, device=args.device)
        q_un_emb = encode_hf(mdir, q_raw, batch_size=args.batch_size, device=args.device)
        q_pr_emb = encode_hf(mdir, q_prod, batch_size=args.batch_size, device=args.device)

        res_un = eval_retrieval(q_un_emb, d_emb, queries, uid_to_idx)
        res_pr = eval_retrieval(q_pr_emb, d_emb, queries, uid_to_idx)
        res_gr = eval_graph(d_emb, graph_pairs, uid_to_idx)
        results[label] = {
            "model_dir": mdir,
            "unprefixed": res_un,
            "prod_prefix": res_pr,
            "link_graph": res_gr,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        ou = res_un["overall"]
        op = res_pr["overall"]
        go = res_gr.get("obs_to_source", {})
        ge = res_gr.get("cross_session_same_entity", {})
        gu = res_gr.get("unrelated_cross_timeline", {})
        print(
            f"  [{label}] UN: nDCG@10={ou['nDCG@10']:.2f} R@10={ou['R@10']:.2f} <0.30={ou['gold_lt_030']:.2f}% | "
            f"PROD_PREF: nDCG@10={op['nDCG@10']:.2f} R@10={op['R@10']:.2f} <0.30={op['gold_lt_030']:.2f}% | "
            f"GRAPH obs={go.get('mean',0):.3f}({go.get('frac_ge_070',0):.1f}%>=.7) "
            f"ent={ge.get('mean',0):.3f}({ge.get('frac_ge_070',0):.1f}%>=.7) "
            f"unrel={gu.get('mean',0):.3f}",
            flush=True,
        )

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps({"bank_id": bench["bank_id"], "counts": bench["counts"], "results": results}, indent=2))
    print(f"\n[eval] Saved -> {args.out_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build")
    pb.add_argument("--bank-json", required=True)
    pb.add_argument("--out-json", required=True)
    pb.add_argument("--rerank-url", default="http://127.0.0.1:8003/v1/rerank")
    pb.add_argument("--rerank-model", default="jinaai/jina-reranker-v3.5")
    pb.add_argument("--min-gold-score", type=float, default=0.35)

    pe = sub.add_parser("eval")
    pe.add_argument("--bench-json", required=True)
    pe.add_argument("--out-json", required=True)
    pe.add_argument("--device", default="cuda:0")
    pe.add_argument("--batch-size", type=int, default=32)
    pe.add_argument("--models", nargs="+", required=True, help="label=/path/to/model")

    args = ap.parse_args()
    if args.cmd == "build":
        cmd_build(args)
    elif args.cmd == "eval":
        cmd_eval(args)


if __name__ == "__main__":
    main()
