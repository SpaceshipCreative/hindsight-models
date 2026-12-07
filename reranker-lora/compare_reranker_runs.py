#!/usr/bin/env python3
"""Paired Query & Conversation-Clustered 95% Bootstrap CI Comparator for Reranker Runs.

Consumes `<run>_per_query.jsonl` files produced by `benchmarks/eval_reranker_suite.py --save-per-query`
and computes per-suite / per-category:
  - Baseline vs. Candidate mean & delta (percentage points)
  - Paired query 95% bootstrap CI (2,000 resamples)
  - Conversation-clustered 95% bootstrap CI (resampling by `conv_id` when multi-query conversations exist)
  - 80%-power Minimum Detectable Effect (MDE = 2.8 * paired_SE)
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
from pathlib import Path
from typing import Any


def load_per_query(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            key = (str(obj.get("suite", "")), str(obj.get("query_id", "")))
            rows[key] = obj
    return rows


def paired_bootstrap_ci(
    diffs: list[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Return (mean, lo_95, hi_95, mde_80)."""
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    mean = sum(diffs) / n
    if n == 1:
        return mean, mean, mean, 0.0
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    var = sum((x - mean) ** 2 for x in diffs) / max(1, n - 1)
    se = math.sqrt(var / n)
    mde = 2.8 * se
    return mean, lo, hi, mde


def clustered_bootstrap_ci(
    clusters: dict[str, list[float]],
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Resample entire conversations (`conv_id`) with replacement."""
    cids = sorted(clusters.keys())
    k = len(cids)
    all_diffs = [x for cid in cids for x in clusters[cid]]
    if not all_diffs:
        return 0.0, 0.0, 0.0
    mean = sum(all_diffs) / len(all_diffs)
    if k <= 1:
        return mean, mean, mean
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = 0.0
        cnt = 0
        for _ in range(k):
            vals = clusters[cids[rng.randrange(k)]]
            s += sum(vals)
            cnt += len(vals)
        boots.append(s / max(1, cnt))
    boots.sort()
    return mean, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def compare_runs(
    base_path: Path,
    cand_path: Path,
    metric: str = "ndcg_10",
    n_boot: int = 2000,
) -> dict[str, Any]:
    base = load_per_query(base_path)
    cand = load_per_query(cand_path)
    common = sorted(set(base.keys()) & set(cand.keys()))

    by_suite: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = collections.defaultdict(list)
    for k in common:
        b, c = base[k], cand[k]
        if metric in b and metric in c:
            by_suite[k[0]].append((b, c))

    out: dict[str, Any] = {
        "base": str(base_path),
        "candidate": str(cand_path),
        "metric": metric,
        "suites": {},
    }
    for suite, pairs in sorted(by_suite.items()):
        b_vals = [100.0 * float(b[metric]) for b, _ in pairs]
        c_vals = [100.0 * float(c[metric]) for _, c in pairs]
        diffs = [cv - bv for bv, cv in zip(b_vals, c_vals)]
        clusters: dict[str, list[float]] = collections.defaultdict(list)
        for (b, _), d in zip(pairs, diffs):
            clusters[str(b.get("conv_id", b.get("query_id")))].append(d)

        delta, q_lo, q_hi, mde = paired_bootstrap_ci(diffs, n_boot=n_boot)
        use_cluster = len(clusters) < len(pairs) and len(clusters) >= 3
        if use_cluster:
            _, c_lo, c_hi = clustered_bootstrap_ci(clusters, n_boot=n_boot)
        else:
            c_lo, c_hi = q_lo, q_hi

        out["suites"][suite] = {
            "n_queries": len(pairs),
            "n_clusters": len(clusters),
            "base_mean": round(sum(b_vals) / len(b_vals), 2),
            "cand_mean": round(sum(c_vals) / len(c_vals), 2),
            "delta": round(delta, 2),
            "query_ci95": [round(q_lo, 2), round(q_hi, 2)],
            "cluster_ci95": [round(c_lo, 2), round(c_hi, 2)],
            "mde_80pct": round(mde, 2),
            "sig_positive": bool(c_lo > 0.0),
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Paired & conversation-clustered bootstrap CI comparator")
    p.add_argument("--base-per-query", required=True)
    p.add_argument("--cand-per-query", required=True)
    p.add_argument("--metric", default="ndcg_10", choices=["ndcg_10", "r10", "r1", "mrr_10"])
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--out-json", default=None)
    args = p.parse_args()

    res = compare_runs(Path(args.base_per_query), Path(args.cand_per_query), metric=args.metric, n_boot=args.n_boot)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(f"\nMetric: `{args.metric}` | Base: `{Path(args.base_per_query).name}` -> Cand: `{Path(args.cand_per_query).name}`\n")
    print(f"| Suite | N (Clusters) | Base | Cand | Delta | 95% CI (Clustered) | MDE (80%) | Sig>0 |")
    print(f"| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for s, v in res["suites"].items():
        ci = f"[{v['cluster_ci95'][0]:+.2f}, {v['cluster_ci95'][1]:+.2f}]"
        sig = "YES" if v["sig_positive"] else "no"
        print(f"| {s} | {v['n_queries']} ({v['n_clusters']}) | {v['base_mean']:.2f} | {v['cand_mean']:.2f} | {v['delta']:+.2f} | {ci} | ±{v['mde_80pct']:.2f} | {sig} |")


if __name__ == "__main__":
    main()
