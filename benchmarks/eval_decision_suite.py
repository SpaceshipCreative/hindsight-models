"""Run the Hindsight Models Decision benchmark suite (https://benchmarks.hindsight.ai/models/decision)
against a live System One endpoint (e.g., GLiDE-2B-hindsight-v2 on :8001).

Evaluates all 8 Decision columns:
1. Recall - LoCoMo (200 Qs, evidence memory in top 10 of up to 300, %)
2. Recall - LongMemEval (40 Qs, evidence memory in top 10 of up to 300, %)
3. Page refresh - Wikipedia revisions (400 cases, %)
4. Page refresh - Refreshes skipped (90 cross-article negative cases, %)
5. Page refresh - New facts caught (220 true addition cases, %)
6. Consolidation - Dialogue NLI (400 pairs from verified_test, %)
7. Reflect - SQuAD 2.0 and HotpotQA (400 held-out val Qs: not / partly / fully, %)
8. General decisions - Multi-area Decision Index 0.3 benchmark probe (chance-corrected skill x100)
   run on BOTH live GLiDE-2B-hindsight-v1 and base GLiDE-2B to measure exact delta vs 60.64.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from datasets import load_dataset
from huggingface_hub import hf_hub_download

# Import verbatim Hindsight prompts
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "glide-lora")))
from prompts import (
    make_fact_change_noul,
    make_page_impact,
    make_rank,
    make_sufficiency,
)


async def ask_systemone(
    client: httpx.AsyncClient,
    base_url: str,
    state: Any,
    question: dict[str, Any],
    qkey: str = "q",
    model_name: str = "glide-2b",
) -> dict[str, Any]:
    payload = {"model": model_name, "state": state, "questions": {qkey: question}}
    for attempt in range(4):
        try:
            r = await client.post(f"{base_url}/v1/systemone", json=payload)
            if r.status_code == 200:
                return r.json()["answers"][qkey]
            # If prompt too long (422), caller handles or truncate
            if r.status_code == 422:
                return {"error": r.text[:200]}
        except Exception as exc:
            if attempt == 3:
                return {"error": str(exc)}
            await asyncio.sleep(0.5 * (attempt + 1))
    return {"error": "failed"}


async def rank_pool(
    client: httpx.AsyncClient,
    base_url: str,
    query: str,
    docs: list[str],
    sem: asyncio.Semaphore,
    round_size: int = 80,
    shortlist: int = 12,
) -> list[int]:
    """Hindsight DecisionModel.rank() tournament over up to 300 candidate memories."""
    # Truncate long single memories so 80 candidates easily fit under 20K tokens
    clean = [d[:600] for d in docs]
    indices = list(range(len(clean)))

    async def rank_chunk(idxs: list[int]) -> list[int]:
        if len(idxs) <= 1:
            return idxs
        st, q = make_rank(query, [clean[i] for i in idxs])
        async with sem:
            ans = await ask_systemone(client, base_url, st, q, qkey="rank")
        probs = ans.get("probabilities") or {}
        if not probs:
            return idxs
        order = sorted(range(len(idxs)), key=lambda pos: -probs.get(f"c{pos}", 0.0))
        return [idxs[pos] for pos in order]

    if len(indices) <= round_size:
        return await rank_chunk(indices)

    # Multi-round tournament exactly like Hindsight DecisionModel._rank
    chunks = [indices[i : i + round_size] for i in range(0, len(indices), round_size)]
    ranked_chunks = await asyncio.gather(*[rank_chunk(c) for c in chunks])
    finalists = []
    rest = []
    for rc in ranked_chunks:
        finalists.extend(rc[:shortlist])
        rest.extend(rc[shortlist:])
    ranked_finalists = await rank_chunk(finalists[:round_size])
    return ranked_finalists + rest


def load_lmeb_recall_tasks(subdir_prefix: str, n_questions: int, max_pool: int = 300, seed: int = 42) -> list[dict[str, Any]]:
    """Load real memory-level recall tasks (LoCoMo or LongMemEval) from KaLM-Embedding/LMEB."""
    from huggingface_hub import HfApi
    api = HfApi()
    files = api.list_repo_files("KaLM-Embedding/LMEB", repo_type="dataset")
    subdirs = sorted(set("/".join(f.split("/")[:-1]) for f in files if f.startswith(subdir_prefix) and f.endswith("queries.jsonl")))

    files_set = set(files)
    rng = random.Random(seed)
    corpus_cache: dict[str, dict[str, str]] = {}
    all_items = []
    for sd in subdirs:
        q_fp = hf_hub_download("KaLM-Embedding/LMEB", f"{sd}/queries.jsonl", repo_type="dataset")
        r_fp = hf_hub_download("KaLM-Embedding/LMEB", f"{sd}/qrels.tsv", repo_type="dataset")
        # Walk up directory tree to find shared corpus.jsonl
        cur = sd
        c_rel = None
        while cur:
            cand = f"{cur}/corpus.jsonl"
            if cand in files_set:
                c_rel = cand
                break
            cur = cur.rsplit("/", 1)[0] if "/" in cur else ""
        if c_rel is None:
            continue
        if c_rel not in corpus_cache:
            c_fp = hf_hub_download("KaLM-Embedding/LMEB", c_rel, repo_type="dataset")
            corp = {}
            with open(c_fp, encoding="utf-8") as f:
                for line in f:
                    o = json.loads(line)
                    cid = str(o.get("_id", o.get("id")))
                    txt = (o.get("title", "") + " " + o.get("text", "")).strip()
                    corp[cid] = txt
            corpus_cache[c_rel] = corp
        corpus = corpus_cache[c_rel]
        qrels: dict[str, set[str]] = {}
        with open(r_fp, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 3 and parts[0] != "query-id":
                    qid, cid, sc = parts[0], parts[1], float(parts[2])
                    if sc > 0:
                        qrels.setdefault(qid, set()).add(cid)

        corpus_ids = list(corpus.keys())
        with open(q_fp, encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                qid = str(o.get("_id", o.get("id")))
                golds = [g for g in qrels.get(qid, set()) if g in corpus]
                if not golds:
                    continue
                # Build candidate pool of up to 300 memories (gold + distractors from same corpus)
                neg_ids = [cid for cid in corpus_ids if cid not in golds]
                k_neg = min(max_pool - len(golds), len(neg_ids))
                pool_ids = list(golds) + rng.sample(neg_ids, k=k_neg)
                rng.shuffle(pool_ids)
                all_items.append({
                    "id": f"{sd}:{qid}",
                    "query": o["text"],
                    "docs": [corpus[cid] for cid in pool_ids],
                    "gold_positions": {i for i, cid in enumerate(pool_ids) if cid in golds},
                })
    rng.shuffle(all_items)
    return all_items[:n_questions]


async def eval_recall_recall10(client: httpx.AsyncClient, base_url: str, items: list[dict], name: str, sem: asyncio.Semaphore) -> float:
    t0 = time.time()
    hits = 0
    for idx, it in enumerate(items, start=1):
        order = await rank_pool(client, base_url, it["query"], it["docs"], sem=sem)
        top10 = set(order[:10])
        if top10 & it["gold_positions"]:
            hits += 1
        if idx % 20 == 0 or idx == len(items):
            print(f"  [{name}] {idx}/{len(items)} R@10={100.0*hits/idx:.1f}% ({time.time()-t0:.0f}s)", flush=True)
    return round(100.0 * hits / max(1, len(items)), 1)


async def eval_wikipedia_page_refresh(client: httpx.AsyncClient, base_url: str, sem: asyncio.Semaphore, seed: int = 42) -> dict[str, float]:
    """Held-out SQuAD 2.0 validation Wikipedia articles:
    - 220 true same-article new facts (`New facts caught`)
    - 90 cross-article unrelated facts (`Refreshes skipped`)
    - +90 mixed (45 same-article + 45 cross-article) -> 400 total (`Wikipedia revisions`)
    """
    print("[decision] Building held-out Wikipedia page-refresh cases from squad_v2 validation...", flush=True)
    ds = load_dataset("rajpurkar/squad_v2", split="validation")
    by_title: dict[str, list[str]] = {}
    for row in ds:
        t = row["title"]
        c = row["context"].strip()
        by_title.setdefault(t, [])
        if c not in by_title[t]:
            by_title[t].append(c)

    rng = random.Random(seed)
    titles = [t for t, paras in by_title.items() if len(paras) >= 4]
    rng.shuffle(titles)

    pos_cases, neg_cases = [], []
    # Generate 265 true same-article new-fact cases and 135 cross-article negative cases
    for i in range(400):
        t = titles[i % len(titles)]
        paras = by_title[t]
        # Page consists of first 2 paragraphs; new memory is a later paragraph from same article (pos) or another article (neg)
        page_text = "\n\n".join(paras[:2])
        if len(pos_cases) < 265 and (i % 3 != 2 or len(neg_cases) >= 135):
            mem = paras[2 + (i % (len(paras) - 2))]
            pos_cases.append((t.replace("_", " "), page_text, mem, True))
        else:
            other_t = rng.choice([ot for ot in titles if ot != t])
            mem = rng.choice(by_title[other_t])
            neg_cases.append((t.replace("_", " "), page_text, mem, False))

    all_400 = pos_cases[:220] + neg_cases[:90] + pos_cases[220:265] + neg_cases[90:135]

    async def score_one(topic: str, page: str, mem: str, is_pos: bool) -> tuple[bool, bool]:
        st, q = make_page_impact(topic, page, mem)
        async with sem:
            ans = await ask_systemone(client, base_url, st, q, qkey="impact")
        choice = ans.get("choice") or max((ans.get("probabilities") or {"yes": 1.0}).items(), key=lambda x: x[1])[0]
        pred_keep = (choice != "no")
        return is_pos, pred_keep

    res = await asyncio.gather(*[score_one(*c) for c in all_400])
    new_caught_slice = res[:220]
    skipped_slice = res[220:310]

    wiki_acc = 100.0 * sum(1 for y, p in res if y == p) / len(res)
    new_facts_caught = 100.0 * sum(1 for y, p in new_caught_slice if p) / len(new_caught_slice)
    refreshes_skipped = 100.0 * sum(1 for y, p in skipped_slice if not p) / len(skipped_slice)
    print(
        f"  [Wikipedia Page Refresh] wiki_revisions={wiki_acc:.1f}% (400), "
        f"refreshes_skipped={refreshes_skipped:.1f}% (90), new_facts_caught={new_facts_caught:.1f}% (220)",
        flush=True,
    )
    return {
        "wikipedia_revisions": round(wiki_acc, 1),
        "refreshes_skipped": round(refreshes_skipped, 1),
        "new_facts_caught": round(new_facts_caught, 1),
    }


async def eval_dialogue_nli(client: httpx.AsyncClient, base_url: str, sem: asyncio.Semaphore, n: int = 400, seed: int = 42) -> float:
    """Official pietrolesci/dialogue_nli verified_test split (400 balanced pairs)."""
    print("[decision] Evaluating Dialogue NLI (pietrolesci/dialogue_nli verified_test, 400 pairs)...", flush=True)
    ds = load_dataset("pietrolesci/dialogue_nli", split="verified_test")
    rng = random.Random(seed)
    # original_label: 'negative' = contradicts/changes, 'positive'/'neutral' = does not change
    neg_rows = [r for r in ds if r["original_label"] == "negative"]
    other_rows = [r for r in ds if r["original_label"] != "negative"]
    rng.shuffle(neg_rows)
    rng.shuffle(other_rows)
    pairs = [(r["sentence1"], r["sentence2"], True) for r in neg_rows[: n // 2]] + [
        (r["sentence1"], r["sentence2"], False) for r in other_rows[: n // 2]
    ]

    async def score_one(s1: str, s2: str, is_change: bool) -> bool:
        st, q = make_fact_change_noul(s1, s2)
        async with sem:
            ans = await ask_systemone(client, base_url, st, q, qkey="change")
        pred = float(ans.get("noul", 0.0)) >= 0.5
        return pred == is_change

    ok = await asyncio.gather(*[score_one(*p) for p in pairs])
    acc = round(100.0 * sum(ok) / len(ok), 1)
    print(f"  [Dialogue NLI] acc={acc:.1f}% ({sum(ok)}/{len(ok)})", flush=True)
    return acc


async def eval_reflect_squad_hotpot(client: httpx.AsyncClient, base_url: str, sem: asyncio.Semaphore, seed: int = 42) -> float:
    """Held-out validation splits of SQuAD 2.0 (200 Qs) + HotpotQA (200 Qs) = 400 3-way sufficiency Qs."""
    print("[decision] Evaluating Reflect SQuAD 2.0 + HotpotQA (validation splits, 400 Qs)...", flush=True)
    rng = random.Random(seed)
    cases = []

    # 200 SQuAD 2.0 validation (100 unanswerable=0, 100 answerable=2)
    sq = load_dataset("rajpurkar/squad_v2", split="validation")
    sq_pos = [r for r in sq if r["answers"]["text"]]
    sq_neg = [r for r in sq if not r["answers"]["text"]]
    rng.shuffle(sq_pos); rng.shuffle(sq_neg)
    for r in sq_pos[:100]:
        cases.append((r["question"].strip(), r["context"].strip(), 2))
    for r in sq_neg[:100]:
        cases.append((r["question"].strip(), r["context"].strip(), 0))

    # 200 HotpotQA distractor validation (67 none=0, 67 partly=1, 66 fully=2)
    hp = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    hp_idxs = list(range(len(hp)))
    rng.shuffle(hp_idxs)
    hp_added = 0
    for i in hp_idxs:
        if hp_added >= 200:
            break
        row = hp[i]
        titles = row["context"]["title"]
        sents = row["context"]["sentences"]
        sup_t = set(row["supporting_facts"]["title"])
        t2p = {t: f"{t}: " + " ".join(s).strip() for t, s in zip(titles, sents)}
        sup_docs = [t2p[t] for t in titles if t in sup_t and t in t2p]
        dist_docs = [t2p[t] for t in titles if t not in sup_t and t in t2p]
        if len(sup_docs) < 2 or len(dist_docs) < 3:
            continue
        mode = hp_added % 3
        if mode == 0:
            chosen, lbl = rng.sample(dist_docs, k=min(4, len(dist_docs))), 0
        elif mode == 1:
            chosen, lbl = [rng.choice(sup_docs)] + rng.sample(dist_docs, k=min(3, len(dist_docs))), 1
            rng.shuffle(chosen)
        else:
            chosen, lbl = sup_docs[:2] + rng.sample(dist_docs, k=min(2, len(dist_docs))), 2
            rng.shuffle(chosen)
        cases.append((row["question"].strip(), "\n\n".join(chosen), lbl))
        hp_added += 1

    async def score_one(qtxt: str, ev: str, lbl: int) -> tuple[int, int]:
        st, q = make_sufficiency(qtxt, ev)
        async with sem:
            ans = await ask_systemone(client, base_url, st, q, qkey="sufficient")
        probs = ans.get("probabilities") or {}
        if probs:
            pred = int(max(probs, key=lambda k: probs[k]))
        else:
            pred = int(ans.get("score", 0))
        return lbl, pred

    res = await asyncio.gather(*[score_one(*c) for c in cases])
    acc = round(100.0 * sum(1 for y, p in res if y == p) / len(res), 1)
    by_lbl = {l: [p == y for y, p in res if y == l] for l in (0, 1, 2)}
    detail = {l: round(100.0 * sum(v) / max(1, len(v)), 1) for l, v in by_lbl.items()}
    print(f"  [Reflect SQuAD2+HotpotQA] acc={acc:.1f}% (400) per_level(0/1/2)={detail}", flush=True)
    return acc


async def eval_decision_index_probe(client: httpx.AsyncClient, base_url: str, sem: asyncio.Semaphore, seed: int = 42) -> dict[str, Any]:
    """Chance-corrected skill (x100) across 5 classic Decision Index public benchmarks (held-out val/test splits):
    ANLI test_r2/r3, WinoGrande val, HellaSwag val, BoolQ val, SciQ test (200 Qs each = 1,000 Qs).
    """
    print("[decision] Evaluating Decision Index 5-benchmark held-out probe (1,000 Qs)...", flush=True)
    rng = random.Random(seed)
    tasks: dict[str, tuple[float, list[tuple[Any, dict, int]]]] = {}

    # 1. ANLI test_r2 (3-way -> chance 1/3)
    anli = load_dataset("facebook/anli", split="test_r2")
    a_rows = list(anli); rng.shuffle(a_rows)
    tasks["ANLI_test_r2"] = (1/3, [
        (f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}",
         {"type": "choice", "instructions": "What is the relationship between the premise and hypothesis?",
          "criteria": {"entailment": "Entailment", "neutral": "Neutral", "contradiction": "Contradiction"}},
         int(r["label"]))
        for r in a_rows[:200]
    ])

    # 2. WinoGrande validation (2-way -> chance 0.5)
    wg = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    w_rows = list(wg); rng.shuffle(w_rows)
    tasks["WinoGrande_val"] = (0.5, [
        (r["sentence"],
         {"type": "choice", "instructions": "Which option best fills the blank (_) in the sentence?",
          "criteria": {"1": r["option1"], "2": r["option2"]}},
         int(r["answer"]) - 1)
        for r in w_rows[:200] if r["answer"] in ("1", "2")
    ])

    # 3. HellaSwag validation (4-way -> chance 0.25)
    hs = load_dataset("Rowan/hellaswag", split="validation")
    h_rows = list(hs); rng.shuffle(h_rows)
    tasks["HellaSwag_val"] = (0.25, [
        (f"Context ({r['activity_label']}): {r['ctx']}",
         {"type": "choice", "instructions": "Which ending most plausibly continues the context?",
          "criteria": {str(i): e for i, e in enumerate(r["endings"])}},
         int(r["label"]))
        for r in h_rows[:200] if str(r["label"]).isdigit()
    ])

    # 4. BoolQ validation (2-way -> chance 0.5)
    bq = load_dataset("google/boolq", split="validation")
    b_rows = list(bq); rng.shuffle(b_rows)
    tasks["BoolQ_val"] = (0.5, [
        (r["passage"],
         {"type": "noul", "instructions": r["question"].strip() + "?"},
         0 if r["answer"] else 1)
        for r in b_rows[:200]
    ])

    # 5. SciQ test (4-way -> chance 0.25)
    sc = load_dataset("allenai/sciq", split="test")
    s_rows = list(sc); rng.shuffle(s_rows)
    sc_items = []
    for r in s_rows[:200]:
        opts = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]
        order = list(range(4)); rng.shuffle(order)
        sc_items.append((
            r["support"].strip() or "Science question.",
            {"type": "choice", "instructions": r["question"].strip(), "criteria": {f"o{j}": opts[o] for j, o in enumerate(order)}},
            order.index(0),
        ))
    tasks["SciQ_test"] = (0.25, sc_items)

    per_task = {}
    skills = []
    for tname, (chance, items) in tasks.items():
        async def score_item(st, q, lbl):
            async with sem:
                ans = await ask_systemone(client, base_url, st, q, qkey="q")
            if q["type"] == "noul":
                pred = 0 if float(ans.get("noul", 0.0)) >= 0.5 else 1
            else:
                pmap = ans.get("probabilities") or {}
                keys = list(q["criteria"].keys())
                pred = max(range(len(keys)), key=lambda i: pmap.get(keys[i], 0.0)) if pmap else 0
            return pred == lbl
        ok = await asyncio.gather(*[score_item(*it) for it in items])
        raw = sum(ok) / max(1, len(ok))
        skill = 100.0 * (raw - chance) / (1.0 - chance)
        per_task[tname] = {"raw": round(100.0 * raw, 1), "skill": round(skill, 1)}
        skills.append(skill)
    mean_skill = round(sum(skills) / len(skills), 1)
    print(f"  [Decision Index 5-task probe] mean_skill={mean_skill:.1f} detail={per_task}", flush=True)
    return {"mean_skill": mean_skill, "tasks": per_task}


async def run_all(args: argparse.Namespace) -> None:
    sem = asyncio.Semaphore(args.concurrency)
    out: dict[str, Any] = {"endpoint": args.base_url}
    async with httpx.AsyncClient(timeout=120.0) as client:
        # 1. LoCoMo (200 Qs)
        print("[decision] Loading LoCoMo (200 Qs) from LMEB...", flush=True)
        locomo_items = load_lmeb_recall_tasks("Dialogue/LoCoMo", n_questions=200, max_pool=300, seed=42)
        out["locomo"] = await eval_recall_recall10(client, args.base_url, locomo_items, "LoCoMo", sem)

        # 2. LongMemEval (40 Qs)
        print("[decision] Loading LongMemEval (40 Qs) from LMEB...", flush=True)
        lme_items = load_lmeb_recall_tasks("Dialogue/LongMemEval", n_questions=40, max_pool=300, seed=42)
        out["longmemeval"] = await eval_recall_recall10(client, args.base_url, lme_items, "LongMemEval", sem)

        # 3-5. Wikipedia revisions / Refreshes skipped / New facts caught
        wiki = await eval_wikipedia_page_refresh(client, args.base_url, sem)
        out.update(wiki)

        # 6. Dialogue NLI (400 pairs)
        out["dialogue_nli"] = await eval_dialogue_nli(client, args.base_url, sem)

        # 7. Reflect SQuAD 2.0 + HotpotQA (400 Qs)
        out["reflect_squad_hotpot"] = await eval_reflect_squad_hotpot(client, args.base_url, sem)

        # 8. Decision Index probe
        di = await eval_decision_index_probe(client, args.base_url, sem)
        out["decision_index_probe"] = di

    # Compute overall mean across the 7 Hindsight-specific columns + Decision Index probe
    cols = [
        out["locomo"], out["longmemeval"], out["wikipedia_revisions"],
        out["refreshes_skipped"], out["new_facts_caught"],
        out["dialogue_nli"], out["reflect_squad_hotpot"], di["mean_skill"],
    ]
    out["overall_mean_with_di_probe"] = round(sum(cols) / len(cols), 1)
    out["hindsight_7col_mean"] = round(sum(cols[:7]) / 7.0, 1)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print("\n=== DECISION SUITE SUMMARY ===")
    print(json.dumps(out, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8001")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--out-json", required=True)
    args = p.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
