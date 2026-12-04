"""Independent Non-SQuAD OOD Page-Refresh Benchmark.

Evaluates page-impact gating on a completely different source & structure than SQuAD 2.0:
- Uses `framolfese/2WikiMultihopQA` `validation` split: takes real multi-sentence biographical/historical
  entity articles, splits sentences into an existing page stub (first 1-2 sentences) vs. a held-out
  additive sentence from the SAME entity (positive) or a DIFFERENT entity from the same question's
  distractor context (hard same-topic negative!).
- 200 positives (`ood_new_facts_caught`) + 200 hard same-context negatives (`ood_refreshes_skipped`) = 400 cases.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import httpx
from datasets import load_dataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "glide-lora")))
from prompts import make_page_impact


async def ask_one(client: httpx.AsyncClient, base_url: str, state: str, q: dict[str, Any]) -> dict[str, Any]:
    r = await client.post(f"{base_url}/v1/systemone", json={"model": "glide-2b", "state": state, "questions": {"impact": q}})
    r.raise_for_status()
    return r.json()["answers"]["impact"]


async def run_eval(base_url: str, concurrency: int = 12, seed: int = 123) -> dict[str, Any]:
    ds = load_dataset("framolfese/2WikiMultihopQA", split="validation")
    rng = random.Random(seed)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)

    pos_cases, neg_cases = [], []
    seen_titles = set()
    for i in idxs:
        if len(pos_cases) >= 200 and len(neg_cases) >= 200:
            break
        row = ds[i]
        titles = row["context"]["title"]
        sents_list = row["context"]["sentences"]
        if len(titles) < 4:
            continue
        for ti, (t, sents) in enumerate(zip(titles, sents_list)):
            if t in seen_titles or len(sents) < 4:
                continue
            seen_titles.add(t)
            page = " ".join(s.strip() for s in sents[:2])
            if len(pos_cases) < 200:
                mem = " ".join(s.strip() for s in sents[2:4])
                pos_cases.append((t, page, mem, True))
            if len(neg_cases) < 200:
                other_idxs = [j for j in range(len(titles)) if j != ti and len(sents_list[j]) >= 2]
                if other_idxs:
                    oj = rng.choice(other_idxs)
                    mem_neg = " ".join(s.strip() for s in sents_list[oj][:2])
                    neg_cases.append((t, page, mem_neg, False))
            break

    all_cases = pos_cases[:200] + neg_cases[:200]
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=60.0) as client:
        async def score(topic: str, page: str, mem: str, is_pos: bool) -> tuple[bool, bool]:
            st, q = make_page_impact(topic, page, mem)
            async with sem:
                ans = await ask_one(client, base_url, st, q)
            ch = ans.get("choice") or max((ans.get("probabilities") or {"yes": 1.0}).items(), key=lambda x: x[1])[0]
            return is_pos, (ch != "no")

        res = await asyncio.gather(*[score(*c) for c in all_cases])

    pos_res = res[:200]
    neg_res = res[200:]
    overall = round(100.0 * sum(1 for y, p in res if y == p) / len(res), 1)
    caught = round(100.0 * sum(1 for y, p in pos_res if p) / len(pos_res), 1)
    skipped = round(100.0 * sum(1 for y, p in neg_res if not p) / len(neg_res), 1)
    return {
        "benchmark": "2WikiMultihopQA_val_OOD_page_refresh",
        "n_cases": len(res),
        "ood_overall_acc": overall,
        "ood_new_facts_caught": caught,
        "ood_refreshes_skipped": skipped,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8011")
    p.add_argument("--concurrency", type=int, default=12)
    p.add_argument("--out-json", required=True)
    args = p.parse_args()
    out = asyncio.run(run_eval(args.base_url, concurrency=args.concurrency))
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
