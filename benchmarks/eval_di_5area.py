"""Fast, reproducible 11-benchmark 5-Area Decision Index 0.3 Diagnostic Suite.

Uses the EXACT Decision Index 0.3 area weights (from apolinario/decision-index/index-0.3.json):
- Knowledge & Reasoning (25.8494%): MMLU-Pro, CRUXEval, GSM8K (size-matched distractors), WinoGrande
- Language Understanding (25.8494%): ANLI (test_r2), HellaSwag, BoolQ
- Retrieval & Classification (20.0229%): BANKING77 (10-way), SciQ
- Tools & Automation (18.2783%): When2Call (mcq)
- Arts & Human Taste (10.0000%): New Yorker Caption Contest (matching, validation)

All benchmarks are strictly held-out test/validation splits and NEVER used in v3 training.
Scores are chance-corrected skill = 100 * (raw - chance) / (1 - chance).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import httpx
import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download

AREA_WEIGHTS = {
    "knowledge": 0.258494,
    "language": 0.258494,
    "retrieval": 0.200229,
    "tools": 0.182783,
    "arts": 0.100000,
}


async def ask_systemone(
    client: httpx.AsyncClient,
    base_url: str,
    state: Any,
    question: dict[str, Any],
    model_name: str = "glide-2b",
) -> dict[str, Any]:
    payload = {"model": model_name, "state": state, "questions": {"q": question}}
    for attempt in range(4):
        try:
            r = await client.post(f"{base_url}/v1/systemone", json=payload)
            if r.status_code == 200:
                return r.json()["answers"]["q"]
            if r.status_code == 422:
                return {"error": r.text[:200]}
        except Exception as exc:
            if attempt == 3:
                return {"error": str(exc)}
            await asyncio.sleep(0.5 * (attempt + 1))
    return {"error": "failed"}


def parse_gsm8k_num(answer_str: str) -> str:
    m = re.search(r"####\s*([^\n]+)", answer_str)
    s = m.group(1).strip() if m else answer_str.strip().splitlines()[-1].strip()
    return s.replace(",", "")


def build_panel(n_per_task: int = 200, seed: int = 42) -> dict[str, list[tuple[str, float, list[tuple[Any, dict, int]]]]]:
    rng = random.Random(seed)
    panel: dict[str, list[tuple[str, float, list[tuple[Any, dict, int]]]]] = {k: [] for k in AREA_WEIGHTS}

    # --- 1. KNOWLEDGE & REASONING ---
    print("[di-5area] Loading Knowledge & Reasoning (MMLU-Pro, CRUXEval, GSM8K, WinoGrande)...", flush=True)
    # 1a. MMLU-Pro (up to 10-way choice)
    mp = list(load_dataset("TIGER-Lab/MMLU-Pro", split="test"))
    rng.shuffle(mp)
    mp_items = []
    mp_chances = []
    for r in mp[:n_per_task]:
        opts = [str(o) for o in r["options"] if o is not None]
        lbl = int(r["answer_index"])
        if lbl < 0 or lbl >= len(opts):
            continue
        mp_chances.append(1.0 / len(opts))
        mp_items.append((
            f"Subject: {r.get('category', 'general')}\nQuestion: {r['question'].strip()}",
            {"type": "choice", "instructions": "Select the correct answer.",
             "criteria": {f"o{i}": o for i, o in enumerate(opts)}},
            lbl,
        ))
    panel["knowledge"].append(("MMLU-Pro", sum(mp_chances) / len(mp_chances), mp_items))

    # 1b. CRUXEval (4-way output prediction)
    cx = list(load_dataset("cruxeval-org/cruxeval", split="test"))
    rng.shuffle(cx)
    all_outputs = [str(r["output"]) for r in cx]
    cx_items = []
    for i, r in enumerate(cx[:n_per_task]):
        gold = str(r["output"])
        # Pick 3 distinct distractor outputs of similar string length
        cands_pool = [o for o in all_outputs if o != gold]
        cands_pool.sort(key=lambda o: abs(len(o) - len(gold)) + rng.random() * 5.0)
        dists = []
        for o in cands_pool:
            if o not in dists:
                dists.append(o)
            if len(dists) == 3:
                break
        opts = [gold] + dists
        order = list(range(4)); rng.shuffle(order)
        cx_items.append((
            f"Python function:\n```python\n{r['code']}\n```\nFunction call: f({r['input']})",
            {"type": "choice", "instructions": "What exact output does f(...) return?",
             "criteria": {f"o{j}": opts[o] for j, o in enumerate(order)}},
            order.index(0),
        ))
    panel["knowledge"].append(("CRUXEval", 0.25, cx_items))

    # 1c. GSM8K (4-way size-matched distractors from other GSM8K test problems, matching DI 0.3)
    gm = list(load_dataset("openai/gsm8k", "main", split="test"))
    rng.shuffle(gm)
    gm_nums = []
    for r in gm:
        s = parse_gsm8k_num(r["answer"])
        try:
            val = float(s)
        except Exception:
            val = None
        gm_nums.append((s, val))
    gm_items = []
    for i, r in enumerate(gm[:n_per_task]):
        gs, gval = gm_nums[i]
        # Size-matched distractors from other test answers
        others = [(s, v) for j, (s, v) in enumerate(gm_nums) if j != i and s != gs]
        if gval is not None:
            others.sort(key=lambda x: abs((x[1] if x[1] is not None else 1e9) - gval) + rng.random() * max(1.0, abs(gval) * 0.3))
        else:
            rng.shuffle(others)
        dists = []
        for s, _ in others:
            if s not in dists:
                dists.append(s)
            if len(dists) == 3:
                break
        opts = [gs] + dists
        order = list(range(4)); rng.shuffle(order)
        gm_items.append((
            r["question"].strip(),
            {"type": "choice", "instructions": "What is the exact numeric answer to the math word problem?",
             "criteria": {f"o{j}": opts[o] for j, o in enumerate(order)}},
            order.index(0),
        ))
    panel["knowledge"].append(("GSM8K", 0.25, gm_items))

    # 1d. WinoGrande (2-way)
    wg = list(load_dataset("allenai/winogrande", "winogrande_xl", split="validation"))
    rng.shuffle(wg)
    panel["knowledge"].append(("WinoGrande", 0.50, [
        (r["sentence"],
         {"type": "choice", "instructions": "Which option best fills the blank (_) in the sentence?",
          "criteria": {"1": r["option1"], "2": r["option2"]}},
         int(r["answer"]) - 1)
        for r in wg[:n_per_task] if r["answer"] in ("1", "2")
    ]))

    # --- 2. LANGUAGE UNDERSTANDING ---
    print("[di-5area] Loading Language Understanding (ANLI r2, HellaSwag, BoolQ)...", flush=True)
    anli = list(load_dataset("facebook/anli", split="test_r2"))
    rng.shuffle(anli)
    panel["language"].append(("ANLI_r2", 1.0 / 3.0, [
        (f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}",
         {"type": "choice", "instructions": "What is the relationship between the premise and hypothesis?",
          "criteria": {"entailment": "Entailment", "neutral": "Neutral", "contradiction": "Contradiction"}},
         int(r["label"]))
        for r in anli[:n_per_task]
    ]))

    hs = list(load_dataset("Rowan/hellaswag", split="validation"))
    rng.shuffle(hs)
    panel["language"].append(("HellaSwag", 0.25, [
        (f"Context ({r['activity_label']}): {r['ctx']}",
         {"type": "choice", "instructions": "Which ending most plausibly continues the context?",
          "criteria": {str(i): e for i, e in enumerate(r["endings"])}},
         int(r["label"]))
        for r in hs[:n_per_task] if str(r["label"]).isdigit()
    ]))

    bq = list(load_dataset("google/boolq", split="validation"))
    rng.shuffle(bq)
    panel["language"].append(("BoolQ", 0.50, [
        (r["passage"],
         {"type": "noul", "instructions": r["question"].strip() + "?"},
         0 if r["answer"] else 1)
        for r in bq[:n_per_task]
    ]))

    # --- 3. RETRIEVAL & CLASSIFICATION ---
    print("[di-5area] Loading Retrieval & Classification (BANKING77, SciQ)...", flush=True)
    bk = list(load_dataset("mteb/banking77", split="test"))
    all_bk_labels = sorted(set(str(r["label_text"]) for r in bk))
    rng.shuffle(bk)
    bk_items = []
    for r in bk[:n_per_task]:
        gold = str(r["label_text"])
        dists = rng.sample([l for l in all_bk_labels if l != gold], k=9)
        opts = [gold] + dists
        order = list(range(10)); rng.shuffle(order)
        bk_items.append((
            f"Customer banking query: {r['text']}",
            {"type": "choice", "instructions": "Which banking intent category matches this customer query?",
             "criteria": {f"c{j}": opts[o] for j, o in enumerate(order)}},
            order.index(0),
        ))
    panel["retrieval"].append(("BANKING77_10way", 0.10, bk_items))

    sc = list(load_dataset("allenai/sciq", split="test"))
    rng.shuffle(sc)
    sc_items = []
    for r in sc[:n_per_task]:
        opts = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]
        order = list(range(4)); rng.shuffle(order)
        sc_items.append((
            r["support"].strip() or "Science question.",
            {"type": "choice", "instructions": r["question"].strip(),
             "criteria": {f"o{j}": opts[o] for j, o in enumerate(order)}},
            order.index(0),
        ))
    panel["retrieval"].append(("SciQ", 0.25, sc_items))

    # --- 4. TOOLS & AUTOMATION ---
    print("[di-5area] Loading Tools & Automation (When2Call mcq)...", flush=True)
    w2c = list(load_dataset("nvidia/When2Call", split="mcq"))
    rng.shuffle(w2c)
    w2c_items = []
    w2c_chances = []
    for r in w2c[:n_per_task]:
        ans_map = r["answers"]
        gold_key = str(r["correct_answer"])
        if not isinstance(ans_map, dict) or gold_key not in ans_map:
            continue
        keys = [k for k, v in ans_map.items() if v is not None]
        if gold_key not in keys or len(keys) < 2:
            continue
        rng.shuffle(keys)
        tools_str = "\n".join(str(t)[:400] for t in (r.get("tools") or [])[:6])
        state = {"user_request": r["question"], "available_tools": tools_str}
        w2c_chances.append(1.0 / len(keys))
        w2c_items.append((
            state,
            {"type": "choice",
             "instructions": "Which assistant action/response is most appropriate given the user request and available tools?",
             "criteria": {k: str(ans_map[k])[:300] for k in keys}},
            keys.index(gold_key),
        ))
    panel["tools"].append(("When2Call", sum(w2c_chances) / len(w2c_chances), w2c_items))

    # --- 5. ARTS & HUMAN TASTE ---
    print("[di-5area] Loading Arts & Human Taste (New Yorker Caption Contest matching)...", flush=True)
    ny_files = [f for f in HfApi().list_repo_files("jmhessel/newyorker_caption_contest", repo_type="dataset")
                if "matching" in f and "val" in f and f.endswith(".parquet")]
    ny_fp = hf_hub_download("jmhessel/newyorker_caption_contest", ny_files[0], repo_type="dataset")
    pf = pq.ParquetFile(ny_fp)
    tbl = pf.read(columns=[c for c in pf.schema_arrow.names if c != "image"])
    ny_rows = tbl.to_pylist()
    rng.shuffle(ny_rows)
    ny_items = []
    ny_chances = []
    for r in ny_rows[:n_per_task]:
        choices = r["caption_choices"]
        if isinstance(choices, str):
            import ast
            choices = ast.literal_eval(choices)
        lbl_str = str(r["label"]).strip().upper()
        lbl_idx = ord(lbl_str) - ord("A") if len(lbl_str) == 1 and lbl_str.isalpha() else int(lbl_str)
        if not choices or lbl_idx < 0 or lbl_idx >= len(choices):
            continue
        ny_chances.append(1.0 / len(choices))
        ny_items.append((
            f"New Yorker cartoon description:\n{r.get('from_description') or r.get('image_description')}",
            {"type": "choice",
             "instructions": "Which caption was written for this New Yorker cartoon?",
             "criteria": {chr(ord('A') + i): str(c) for i, c in enumerate(choices)}},
            lbl_idx,
        ))
    panel["arts"].append(("NewYorker_Caption", sum(ny_chances) / len(ny_chances), ny_items))

    return panel


async def eval_endpoint(base_url: str, panel: dict, concurrency: int = 12) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    area_results = {}
    t0 = time.time()
    async with httpx.AsyncClient(timeout=120.0) as client:
        for area_id, bench_list in panel.items():
            b_scores = {}
            skills = []
            raws = []
            for bname, chance, items in bench_list:
                async def score_one(st, q, lbl):
                    async with sem:
                        ans = await ask_systemone(client, base_url, st, q)
                    if "error" in ans:
                        return False
                    if q["type"] == "noul":
                        pred = 0 if float(ans.get("noul", 0.0)) >= 0.5 else 1
                    else:
                        pmap = ans.get("probabilities") or {}
                        keys = list(q["criteria"].keys())
                        pred = max(range(len(keys)), key=lambda i: pmap.get(keys[i], 0.0)) if pmap else 0
                    return pred == lbl

                ok = await asyncio.gather(*[score_one(*it) for it in items])
                raw = sum(ok) / max(1, len(ok))
                skill = 100.0 * (raw - chance) / (1.0 - chance)
                b_scores[bname] = {"raw": round(100.0 * raw, 2), "skill": round(skill, 2), "n": len(ok)}
                skills.append(skill)
                raws.append(100.0 * raw)
                print(f"  [{area_id:10s}] {bname:20s}: skill={skill:6.2f}  raw={100*raw:6.2f} ({time.time()-t0:.0f}s)", flush=True)

            area_results[area_id] = {
                "weight": AREA_WEIGHTS[area_id],
                "skill": round(sum(skills) / max(1, len(skills)), 2),
                "raw": round(sum(raws) / max(1, len(raws)), 2),
                "benchmarks": b_scores,
            }

    weighted_skill = sum(area_results[a]["skill"] * AREA_WEIGHTS[a] for a in AREA_WEIGHTS)
    weighted_raw = sum(area_results[a]["raw"] * AREA_WEIGHTS[a] for a in AREA_WEIGHTS)
    return {
        "endpoint": base_url,
        "weighted_di_skill": round(weighted_skill, 2),
        "weighted_di_raw": round(weighted_raw, 2),
        "areas": area_results,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--n-per-task", type=int, default=200)
    p.add_argument("--concurrency", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", required=True)
    args = p.parse_args()

    panel = build_panel(n_per_task=args.n_per_task, seed=args.seed)
    res = asyncio.run(eval_endpoint(args.base_url, panel, concurrency=args.concurrency))
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n")
    print("\n=== 5-AREA DECISION INDEX 0.3 DIAGNOSTIC SUMMARY ===")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
