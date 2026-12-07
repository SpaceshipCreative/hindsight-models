"""Battery 4 — Production Ops Stress, Classic Filler Noul, and LongMemEval 40-Q Pointwise keep_noul Audit."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "glide-lora")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from eval_decision_suite import ask_systemone, load_lmeb_recall_tasks
from prompts import (
    make_consolidation_relation,
    make_keep_noul,
    make_page_impact,
    make_sufficiency,
)


def _expected_score(ans: dict[str, Any]) -> float:
    if "expected" in ans and isinstance(ans["expected"], (int, float)):
        return float(ans["expected"])
    probs = ans.get("probabilities")
    if isinstance(probs, dict):
        return sum(float(k) * float(v) for k, v in probs.items())
    if isinstance(probs, list):
        return sum(i * float(p) for i, p in enumerate(probs))
    return float(ans.get("score", 0.0))


async def run_b4(base_url: str, model_label: str, concurrency: int) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=120.0) as client:
        # 1. 5 unseen operational stress cases
        ops_cases = [
            (
                "ops1_rename",
                *make_page_impact(
                    "payments-api service architecture",
                    "The payments-api service handles card authorization on port 8080 using Postgres 15.",
                    "As of May 2026, the payments-api service has been renamed to checkout-core and moved to port 9090.",
                ),
                lambda a: (a.get("choice") != "no", f"choice={a.get('choice')} p_no={a.get('probabilities', {}).get('no', 0.0):.4f}"),
            ),
            (
                "ops2_indirect_dep",
                *make_page_impact(
                    "EU checkout launch schedule",
                    "The EU checkout launch is targeted for October 15 and depends on Stripe SEPA instant approval.",
                    "Stripe announced a 6-week freeze on all new SEPA instant merchant approvals starting October 1.",
                ),
                lambda a: (a.get("choice") != "no", f"choice={a.get('choice')} p_no={a.get('probabilities', {}).get('no', 0.0):.4f}"),
            ),
            (
                "ops3_unrelated",
                *make_page_impact(
                    "Kubernetes cluster autoscaler runbook",
                    "The production EKS cluster scales worker nodes between 12 and 64 using Karpenter.",
                    "The office kitchen switched from oat milk to almond milk for the espresso machine.",
                ),
                lambda a: (a.get("choice") == "no", f"choice={a.get('choice')} p_no={a.get('probabilities', {}).get('no', 0.0):.4f}"),
            ),
            (
                "ops4_partial_suff",
                *make_sufficiency(
                    "Which team owns the billing gateway and what database does it use?",
                    "The billing gateway is owned by the FinOps Platform team.",
                ),
                lambda a: (
                    int(round(a.get("score", -1))) == 1,
                    f"score={a.get('score')} exp={_expected_score(a):.3f}",
                ),
            ),
            (
                "ops5_contradict_triage",
                *make_consolidation_relation(
                    "The API rate limit was lowered from 1,000 req/min to 250 req/min on Monday.",
                    ["The public API enforces a rate limit of 1,000 requests per minute per key."],
                ),
                lambda a: (
                    a.get("choice") == "changes",
                    f"choice={a.get('choice')} conf={max((a.get('probabilities') or {0: 0}).values()):.3f}",
                ),
            ),
        ]

        ops_details: dict[str, dict[str, Any]] = {}
        ops_pass = 0
        for name, st, q, check_fn in ops_cases:
            ans = await ask_systemone(client, base_url, st, q)
            ok, detail = check_fn(ans)
            ops_details[name] = {"pass": bool(ok), "detail": detail}
            ops_pass += int(bool(ok))

        # 2. Classic filler negatives noul
        fillers = ["voila", "Please continue", "Thanks!", "Sounds good, let me know."]
        filler_noul: dict[str, float] = {}
        for txt in fillers:
            st, q = make_keep_noul("What database engine does the analytics pipeline use?", txt)
            ans = await ask_systemone(client, base_url, st, q)
            filler_noul[txt] = round(float(ans.get("noul", 0.0)), 6)

        # 3. LongMemEval 40-Q pointwise keep_noul audit
        tasks = load_lmeb_recall_tasks("Dialogue/LongMemEval", n_questions=40, max_pool=100, seed=42)
        r1 = r5 = r10 = 0
        pos_scores: list[float] = []
        neg_scores: list[float] = []

        async def score_one(query: str, doc: str) -> float:
            st, q = make_keep_noul(query, doc[:1200])
            async with sem:
                ans = await ask_systemone(client, base_url, st, q)
            return float(ans.get("noul", 0.0))

        for item in tasks:
            qtext = item["query"]
            docs = item["docs"]
            pos_set = set(item["gold_positions"])
            scores = await asyncio.gather(*[score_one(qtext, d) for d in docs])
            for idx, sc in enumerate(scores):
                if idx in pos_set:
                    pos_scores.append(sc)
                else:
                    neg_scores.append(sc)
            order = sorted(range(len(docs)), key=lambda i: -scores[i])
            if any(i in pos_set for i in order[:1]):
                r1 += 1
            if any(i in pos_set for i in order[:5]):
                r5 += 1
            if any(i in pos_set for i in order[:10]):
                r10 += 1

    n_q = max(1, len(tasks))
    return {
        "model": model_label,
        "ops_pass": ops_pass,
        "ops_total": len(ops_cases),
        "ops_details": ops_details,
        "filler_noul": filler_noul,
        "longmemeval_pointwise_r1": round(100.0 * r1 / n_q, 1),
        "longmemeval_pointwise_r5": round(100.0 * r5 / n_q, 1),
        "longmemeval_pointwise_r10": round(100.0 * r10 / n_q, 1),
        "pos_noul_median": round(statistics.median(pos_scores), 4) if pos_scores else 0.0,
        "pos_noul_mean": round(statistics.mean(pos_scores), 4) if pos_scores else 0.0,
        "neg_noul_median": round(statistics.median(neg_scores), 6) if neg_scores else 0.0,
        "neg_noul_mean": round(statistics.mean(neg_scores), 6) if neg_scores else 0.0,
        "neg_noul_min": round(min(neg_scores), 6) if neg_scores else 0.0,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--model-label", default="GLiDE-2B")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--out-json", required=True)
    args = p.parse_args()
    res = asyncio.run(run_b4(args.base_url, args.model_label, args.concurrency))
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
