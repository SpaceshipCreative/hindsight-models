#!/usr/bin/env python3
"""Symmetric 2-Parameter Affine Platt Calibration for Rerankers (Profile A & Profile B).

Implements RERANKER_PLAN.md symmetric calibration rule:
  Every candidate (`hs-rerank-1`, `jina-v3.5`, untuned `mxbai-rerank-large-v2`, and
  trained `mxbai-rerank-large-v2`) receives the EXACT SAME 2-parameter affine Platt fit:
      p(s) = sigmoid((s - M) / S)
  where `M = logit_mean`, `S = logit_sigma` (passed directly to vLLM `--pooler-config`).

Profiles:
  - Profile A (Generic / Honcho abstention): Fits (M, S) by minimizing binary NLL on raw
    scores over the calibration pool (balancing positives and negatives via prior weighting
    so scores stay calibrated in [0, 1] without sigmoid saturation).
  - Profile B (Hindsight post-boost ranking): Fits (M, S) directly against Hindsight's exact
    `apply_hindsight_boost(sigmoid((s - M) / S), meta)` formula (alpha_r=0.2, alpha_t=0.2,
    alpha_p=0.1) via multi-start grid + Nelder-Mead maximizing post-boost (0.5*nDCG@10 + 0.5*R@10).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
from eval_reranker_suite import (  # noqa: E402
    CohereHTTPBackend,
    HFCrossEncoderBackend,
    HFMxbaiRerankerBackend,
    apply_hindsight_boost,
    ndcg_at_k,
    recall_at_k,
    sigmoid_platt,
)


def extract_raw_pool_scores(
    backend_type: str,
    model: str,
    pool_rows: list[dict[str, Any]],
    adapter_dir: str | None = None,
    wise_alpha: float = 1.0,
    rerank_url: str | None = None,
    device: str = "cuda:0",
    batch_size: int = 16,
    max_length: int = 8192,
) -> list[list[float]]:
    """Score every query's candidates returning RAW logits/scores before sigmoid."""
    if backend_type == "hf_mxbai":
        be = HFMxbaiRerankerBackend(
            model_dir=model,
            device=device,
            max_length=max_length,
            batch_size=batch_size,
            adapter_dir=adapter_dir,
            wise_alpha=wise_alpha,
            return_raw_logits=True,
        )
        return [be.score_batch(str(r["query"]), [str(c["text"]) for c in r["candidates"]]) for r in pool_rows]

    if backend_type == "hf_cross_encoder":
        import torch
        from sentence_transformers import CrossEncoder

        ce = CrossEncoder(model, device=device, max_length=max_length)
        ident = torch.nn.Identity()
        out = []
        for r in pool_rows:
            pairs = [(str(r["query"]), str(c["text"])) for c in r["candidates"]]
            preds = ce.predict(pairs, batch_size=batch_size, activation_fn=ident, show_progress_bar=False)
            out.append([float(x) for x in preds])
        return out

    if backend_type == "cohere_http":
        if not rerank_url:
            raise ValueError("--rerank-url required for cohere_http")
        be = CohereHTTPBackend(url=rerank_url, model_name=model)
        return [be.score_batch(str(r["query"]), [str(c["text"]) for c in r["candidates"]]) for r in pool_rows]

    raise ValueError(f"Unsupported backend_type: {backend_type}")


def fit_profile_a_nll(
    pool_rows: list[dict[str, Any]],
    raw_scores_list: list[list[float]],
) -> dict[str, Any]:
    """Fit (M, S) by minimizing class-balanced NLL on raw scores (for generic/Honcho abstention)."""
    xs, ys = [], []
    for row, scores in zip(pool_rows, raw_scores_list):
        qrels = {str(k): float(v) for k, v in row["qrels"].items() if float(v) > 0}
        for c, sc in zip(row["candidates"], scores):
            xs.append(float(sc))
            ys.append(1.0 if str(c["doc_id"]) in qrels else 0.0)
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    n_pos = max(1.0, float(y.sum()))
    n_neg = max(1.0, float(len(y) - n_pos))
    # Production-prior balanced weight: gently upweight positives so M sits cleanly between neg & pos
    pos_w = min(8.0, math.sqrt(n_neg / n_pos))
    w = np.where(y > 0.5, pos_w, 1.0)

    m0 = float(np.median(x[y > 0.5]) + np.median(x[y <= 0.5])) * 0.5 if n_pos > 0 and n_neg > 0 else float(np.mean(x))
    s0 = max(0.25, float(np.std(x)))

    def loss_fn(params: np.ndarray) -> float:
        m, log_s = float(params[0]), float(params[1])
        s = math.exp(max(-4.0, min(4.0, log_s)))
        z = np.clip((x - m) / s, -30.0, 30.0)
        # Stable BCE: softplus(z) - y*z
        nll = np.logaddexp(0.0, z) - y * z
        # Tiny L2 guard against degenerate S -> 0
        reg = 1e-4 * (log_s ** 2)
        return float(np.sum(w * nll) / np.sum(w) + reg)

    res = minimize(loss_fn, x0=np.array([m0, math.log(s0)]), method="BFGS")
    m_hat = round(float(res.x[0]), 4)
    s_hat = round(float(math.exp(max(-4.0, min(4.0, float(res.x[1]))))), 4)
    probs = 1.0 / (1.0 + np.exp(-np.clip((x - m_hat) / s_hat, -30.0, 30.0)))
    return {
        "logit_mean": m_hat,
        "logit_sigma": s_hat,
        "nll": round(float(res.fun), 5),
        "pos_prob_p50": round(float(np.median(probs[y > 0.5])), 4),
        "neg_prob_p50": round(float(np.median(probs[y <= 0.5])), 4),
        "pooler_config": {"logit_mean": m_hat, "logit_sigma": s_hat},
    }


def eval_post_boost(
    pool_rows: list[dict[str, Any]],
    raw_scores_list: list[list[float]],
    logit_mean: float,
    logit_sigma: float,
) -> tuple[float, float, float]:
    ndcgs, r10s = [], []
    for row, scores in zip(pool_rows, raw_scores_list):
        qrels = {str(k): float(v) for k, v in row["qrels"].items() if float(v) > 0}
        if not qrels:
            continue
        cands = row["candidates"]
        boosted = [
            apply_hindsight_boost(sigmoid_platt(sc, logit_mean, logit_sigma), c.get("meta"))
            for sc, c in zip(scores, cands)
        ]
        order = sorted(range(len(cands)), key=lambda i: boosted[i], reverse=True)
        ranked = [str(cands[i]["doc_id"]) for i in order]
        ndcgs.append(ndcg_at_k(ranked, qrels, k=10))
        r10s.append(recall_at_k(ranked, qrels, k=10, any_hit=False))
    nd = 100.0 * sum(ndcgs) / max(1, len(ndcgs))
    r10 = 100.0 * sum(r10s) / max(1, len(r10s))
    return 0.5 * nd + 0.5 * r10, nd, r10


def fit_profile_b_hindsight(
    pool_rows: list[dict[str, Any]],
    raw_scores_list: list[list[float]],
    init_m: float,
    init_s: float,
) -> dict[str, Any]:
    """Fit (M, S) directly against Hindsight post-boost ranking (grid + Nelder-Mead)."""
    all_raw = [sc for lst in raw_scores_list for sc in lst]
    raw_std = max(0.25, float(np.std(all_raw)))
    # Coarse grid around Profile A operating point (prevents sigmoid saturation)
    m_grid = [init_m + d * raw_std for d in (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)]
    s_grid = [max(0.2, init_s * f) for f in (0.35, 0.6, 1.0, 1.5, 2.5, 4.0)]

    best = (-1.0, init_m, init_s, 0.0, 0.0)
    for m in m_grid:
        for s in s_grid:
            obj, nd, r10 = eval_post_boost(pool_rows, raw_scores_list, m, s)
            if obj > best[0]:
                best = (obj, m, s, nd, r10)

    # Local Nelder-Mead refinement around best grid point
    def neg_obj(params: np.ndarray) -> float:
        m = float(params[0])
        s = math.exp(max(-3.0, min(4.0, float(params[1]))))
        obj, _, _ = eval_post_boost(pool_rows, raw_scores_list, m, s)
        return -obj

    res = minimize(
        neg_obj,
        x0=np.array([best[1], math.log(max(0.1, best[2]))]),
        method="Nelder-Mead",
        options={"maxiter": 80, "xatol": 0.05, "fatol": 1e-4},
    )
    m_ref = float(res.x[0])
    s_ref = math.exp(max(-3.0, min(4.0, float(res.x[1]))))
    obj_ref, nd_ref, r10_ref = eval_post_boost(pool_rows, raw_scores_list, m_ref, s_ref)
    if obj_ref >= best[0]:
        best = (obj_ref, m_ref, s_ref, nd_ref, r10_ref)

    # Compute unboosted reference (pure reranker order)
    unboosted_nd, unboosted_r10 = [], []
    for row, scores in zip(pool_rows, raw_scores_list):
        qrels = {str(k): float(v) for k, v in row["qrels"].items() if float(v) > 0}
        if not qrels:
            continue
        cands = row["candidates"]
        order = sorted(range(len(cands)), key=lambda i: scores[i], reverse=True)
        ranked = [str(cands[i]["doc_id"]) for i in order]
        unboosted_nd.append(ndcg_at_k(ranked, qrels, k=10))
        unboosted_r10.append(recall_at_k(ranked, qrels, k=10, any_hit=False))

    m_hat = round(best[1], 4)
    s_hat = round(best[2], 4)
    return {
        "logit_mean": m_hat,
        "logit_sigma": s_hat,
        "cal_post_boost_ndcg10": round(best[3], 2),
        "cal_post_boost_r10": round(best[4], 2),
        "cal_unboosted_ndcg10": round(100.0 * sum(unboosted_nd) / max(1, len(unboosted_nd)), 2),
        "cal_unboosted_r10": round(100.0 * sum(unboosted_r10) / max(1, len(unboosted_r10)), 2),
        "pooler_config": {"logit_mean": m_hat, "logit_sigma": s_hat},
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Symmetric 2-parameter Platt calibrator (Profile A & Profile B)")
    p.add_argument("--backend", choices=["hf_mxbai", "hf_cross_encoder", "cohere_http"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--adapter-dir", default=None)
    p.add_argument("--wise-alpha", type=float, default=1.0)
    p.add_argument("--rerank-url", default=None)
    p.add_argument("--cal-pool-jsonl", required=True, help="Dedicated calibration pool JSONL (NOT dev or test!)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-length", type=int, default=8192)
    p.add_argument("--out-json", required=True)
    args = p.parse_args()

    t0 = time.time()
    with open(args.cal_pool_jsonl, encoding="utf-8") as fh:
        pool_rows = [json.loads(line) for line in fh if line.strip()]
    print(f"[platt] Scoring {len(pool_rows)} calibration queries with {args.backend}:{args.model}...", flush=True)
    raw_scores_list = extract_raw_pool_scores(
        args.backend,
        args.model,
        pool_rows,
        adapter_dir=args.adapter_dir,
        wise_alpha=args.wise_alpha,
        rerank_url=args.rerank_url,
        device=args.device,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )
    prof_a = fit_profile_a_nll(pool_rows, raw_scores_list)
    prof_b = fit_profile_b_hindsight(pool_rows, raw_scores_list, prof_a["logit_mean"], prof_a["logit_sigma"])

    report = {
        "backend": args.backend,
        "model": args.model,
        "adapter_dir": args.adapter_dir,
        "wise_alpha": args.wise_alpha if args.adapter_dir else None,
        "cal_pool": args.cal_pool_jsonl,
        "n_queries": len(pool_rows),
        "profile_a_generic_honcho": prof_a,
        "profile_b_hindsight_post_boost": prof_b,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
