"""Build 100% clean-room, zero-benchmaxxing public + programmatic datasets for GLiDE-2B-hindsight-v3.

STRICT FIREWALL (ZERO OVERLAP WITH ANY BENCHMARK):
- NEVER touches `squad_v2`, `hotpot_qa`, `dialogue_nli`, `LoCoMo`, `LongMemEval`, or ANY of the 37
  Decision Index 0.3 datasets (CRUXEval, GSM8K, MMLU-Pro, WinoGrande, ANLI, HellaSwag, BANKING77,
  When2Call, New Yorker, etc.).

What this script builds (~11,500 examples + optional base-GLiDE soft-KL replay):
1. Clean-Room Reflect & Recall from `dgslibisey/MuSiQue` (train) + `framolfese/2WikiMultihopQA` (train):
   - 3-way `sufficient` (0=not/unanswerable, 1=partly, 2=fully)
   - `depth` (0..5 adaptive cutoff)
   - `rank` (10 cands) & `rank_long` (20-36 cands)
   - `keep_noul` + conversational filler negatives + `compare_noul` (side-by-side listwise noul)
2. Clean-Room Consolidation NLI from `nyu-mll/multi_nli` (train only — no ANLI):
   - `consolidation_triage`, `consolidation_nli`, `touches`
3. Programmatic Python Execution Trace (`~1,800` 4-way choice — exact Python-executed gold + buggy mutants):
   - Teaches genuine mental code tracing (addresses Base GLiDE's 0.00 CRUXEval weakness with zero overlap)
4. Programmatic Multi-Step Quantitative Reasoning (`~1,400` 4-way choice — exact Python-verified math):
   - Teaches multi-step arithmetic/rate/percentage/date reasoning with size-matched distractors (zero GSM8K)
5. Expanded Base-GLiDE Soft-KL Anchor Replay (`~4,000` examples from non-DI public train sets + JSON tool schemas):
   - Protects already-strong general skills (including Tools & Automation 85.7%) from forgetting.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_dataset

from prompts import (
    make_compare_noul,
    make_consolidation_relation,
    make_consolidation_touches,
    make_depth,
    make_fact_change_noul,
    make_keep_noul,
    make_rank,
    make_sufficiency,
)

FILLER_TURNS = [
    "voila",
    "Please continue",
    "Please continue Please continue Please continue",
    "Continue writing please",
    "Thanks!",
    "Thank you so much, that really helps.",
    "Sounds good, let's do that.",
    "Got it, makes sense!",
    "Okay, cool.",
    "Sure, go ahead.",
    "Can you elaborate a bit more on that?",
    "Great, I'll check that out later.",
    "Haha, nice one!",
    "Good morning! How are you doing today?",
    "Wait, can you rephrase that last paragraph?",
    "Awesome, appreciate the quick reply.",
    "Let me think about it and get back to you.",
    "Yes, please keep going.",
    "Alright, talk to you tomorrow!",
]

TIMESTAMPS = [
    "08:15 AM on Tuesday 14 March, 2023 - Session 41",
    "06:50 AM on Wednesday 12 October, 2022 - Session 132",
    "09:22 PM on Friday 05 May, 2023 - Session 88",
    "02:40 PM on Sunday 19 February, 2023 - Session 19",
    "11:05 AM on Monday 27 November, 2023 - Session 204",
    "04:18 PM on Thursday 08 June, 2023 - Session 117",
]


def is_val_key(key: str, val_frac: float = 0.10) -> bool:
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < val_frac


def build_musique_2wiki_tasks(
    rng: random.Random,
    n_suf: int = 3400,
    n_rank: int = 900,
    n_rank_long: int = 700,
    n_depth: int = 600,
    n_keep: int = 1800,
    n_compare: int = 700,
) -> tuple[list[dict], list[dict]]:
    """100% zero-HotpotQA, zero-SQuAD2 multi-hop Reflect & Recall tasks."""
    train_out, val_out = [], []

    print("[v3-pub] Loading dgslibisey/MuSiQue (train) + framolfese/2WikiMultihopQA (train)...", flush=True)
    mq = list(load_dataset("dgslibisey/MuSiQue", split="train"))
    w2 = list(load_dataset("framolfese/2WikiMultihopQA", split="train"))
    rng.shuffle(mq)
    rng.shuffle(w2)

    # Normalize into unified multi-hop records: (uid, question, answerable, sup_docs, dist_docs)
    records = []
    extra_pool: list[str] = []

    for r in mq[:12000]:
        paras = r.get("paragraphs") or []
        sup_docs = [f"{p['title']}: {p['paragraph_text'].strip()}" for p in paras if p.get("is_supporting")]
        dist_docs = [f"{p['title']}: {p['paragraph_text'].strip()}" for p in paras if not p.get("is_supporting")]
        for d in dist_docs[:2]:
            if len(extra_pool) < 8000:
                extra_pool.append(d)
        if len(dist_docs) >= 3 and (len(sup_docs) >= 2 or not r.get("answerable", True)):
            records.append((f"mq:{r['id']}", r["question"].strip(), bool(r.get("answerable", True)), sup_docs, dist_docs))

    for r in w2[:12000]:
        titles = r["context"]["title"]
        sents = r["context"]["sentences"]
        sup_t = set(r["supporting_facts"]["title"])
        t2p = {t: f"{t}: " + " ".join(s).strip() for t, s in zip(titles, sents)}
        sup_docs = [t2p[t] for t in titles if t in sup_t and t in t2p]
        dist_docs = [t2p[t] for t in titles if t not in sup_t and t in t2p]
        for d in dist_docs[:2]:
            if len(extra_pool) < 8000:
                extra_pool.append(d)
        if len(sup_docs) >= 2 and len(dist_docs) >= 4:
            records.append((f"w2:{r['id']}", r["question"].strip(), True, sup_docs, dist_docs))

    rng.shuffle(records)
    print(f"[v3-pub] Unified clean multi-hop pool: {len(records)} records, {len(extra_pool)} extra distractors.", flush=True)

    c_suf = c_rank = c_rlong = c_depth = c_keep = c_cmp = 0
    for uid, qtxt, ans_flag, sup_docs, dist_docs in records:
        if all([c_suf >= n_suf, c_rank >= n_rank, c_rlong >= n_rank_long, c_depth >= n_depth, c_keep >= n_keep, c_cmp >= n_compare]):
            break
        target = val_out if is_val_key(uid, 0.10) else train_out

        # 1. 3-way Reflect Sufficiency (0=not, 1=partly, 2=fully)
        if c_suf < n_suf:
            if not ans_flag:
                # Naturally unanswerable MuSiQue question (contains partial facts or distractors -> 0)
                chosen = (sup_docs[:1] + rng.sample(dist_docs, k=min(3, len(dist_docs))))[:4]
                rng.shuffle(chosen)
                lbl = 0
            else:
                mode = c_suf % 3
                if mode == 0:
                    chosen = rng.sample(dist_docs, k=min(4, len(dist_docs)))
                    lbl = 0
                elif mode == 1:
                    # Strictly partial: 1 of >=2 supporting hops
                    k_part = max(1, len(sup_docs) // 2)
                    if k_part >= len(sup_docs):
                        k_part = len(sup_docs) - 1
                    chosen = rng.sample(sup_docs, k=k_part) + rng.sample(dist_docs, k=min(3, len(dist_docs)))
                    rng.shuffle(chosen)
                    lbl = 1
                else:
                    chosen = sup_docs + rng.sample(dist_docs, k=min(2, len(dist_docs)))
                    rng.shuffle(chosen)
                    lbl = 2
            st, q = make_sufficiency(qtxt, "\n\n".join(chosen))
            target.append({
                "id": f"v3_suf_{uid}",
                "task": "sufficient_clean",
                "state": st,
                "question": q,
                "label": lbl,
                "shuffle_options": False,
                "weight": 1.25,
            })
            c_suf += 1
            continue

        if not ans_flag or len(sup_docs) < 2:
            continue

        # 2. Standard Rank (10 candidates)
        if c_rank < n_rank:
            cands = sup_docs[:2] + dist_docs[:8]
            rng.shuffle(cands)
            pos = [i for i, c in enumerate(cands) if c in sup_docs[:2]]
            st, q = make_rank(qtxt, cands)
            target.append({
                "id": f"v3_rank_{uid}",
                "task": "rank",
                "state": st,
                "question": q,
                "label": pos[0],
                "positive_indices": pos,
                "shuffle_options": True,
                "weight": 1.0,
            })
            c_rank += 1
            continue

        # 3. Long-Pool Rank (20-36 candidates)
        if c_rlong < n_rank_long:
            n_ex = rng.randint(12, 26)
            cands = [d[:600] for d in (sup_docs[:2] + dist_docs[:8] + rng.sample(extra_pool, k=n_ex))]
            rng.shuffle(cands)
            sup_pre = {d[:600] for d in sup_docs[:2]}
            pos = [i for i, c in enumerate(cands) if c in sup_pre]
            if pos:
                st, q = make_rank(qtxt, cands)
                target.append({
                    "id": f"v3_rlong_{uid}",
                    "task": "rank_long",
                    "state": st,
                    "question": q,
                    "label": pos[0],
                    "positive_indices": pos,
                    "shuffle_options": True,
                    "weight": 1.15,
                })
                c_rlong += 1
            continue

        # 4. Depth cutoff (0..5)
        if c_depth < n_depth:
            d_mode = c_depth % 4
            if d_mode == 0:
                ranked, dlbl = [sup_docs[0]] + dist_docs[:7], 0
            elif d_mode == 1:
                ranked, dlbl = sup_docs[:2] + dist_docs[:6], 1
            elif d_mode == 2 and len(sup_docs) >= 3:
                ranked, dlbl = sup_docs[:3] + dist_docs[:5], 2
            else:
                ranked, dlbl = sup_docs[:2], 5
            st, q = make_depth(qtxt, ranked)
            target.append({
                "id": f"v3_depth_{uid}",
                "task": "depth",
                "state": st,
                "question": q,
                "label": dlbl,
                "shuffle_options": False,
                "weight": 0.9,
            })
            c_depth += 1
            continue

        # 5. Pointwise keep_noul (balanced pos / hard dist / dated filler)
        if c_keep < n_keep:
            gid = f"keep_{uid}"
            # Positive supporting doc
            st_p, q_p = make_keep_noul(qtxt, rng.choice(sup_docs))
            target.append({
                "id": f"v3_keep_pos_{uid}",
                "group_id": gid,
                "task": "keep_noul",
                "state": st_p,
                "question": q_p,
                "label": 0,
                "shuffle_options": False,
                "weight": 1.15,
            })
            # Negative: 60% hard distractor, 40% dated conversational filler
            if c_keep % 5 < 3:
                neg_mem = rng.choice(dist_docs)
            else:
                neg_mem = f"Data time: {rng.choice(TIMESTAMPS)} {rng.choice(FILLER_TURNS)}"
            st_n, q_n = make_keep_noul(qtxt, neg_mem)
            target.append({
                "id": f"v3_keep_neg_{uid}",
                "group_id": gid,
                "task": "keep_noul",
                "state": st_n,
                "question": q_n,
                "label": 1,
                "shuffle_options": False,
                "weight": 1.15,
            })
            c_keep += 2
            continue

        # 6. Side-by-side listwise COMPARE_INSTRUCTIONS
        if c_cmp < n_compare:
            cands = sup_docs[:2] + dist_docs[:6]
            rng.shuffle(cands)
            is_pos = (c_cmp % 2 == 0)
            chosen_idx = rng.choice([i for i, c in enumerate(cands) if (c in sup_docs[:2]) == is_pos])
            st, q = make_compare_noul(qtxt, cands, key=f"c{chosen_idx}")
            target.append({
                "id": f"v3_cmp_{uid}",
                "task": "compare_noul",
                "state": st,
                "question": q,
                "label": 0 if is_pos else 1,
                "shuffle_options": False,
                "weight": 1.15,
            })
            c_cmp += 1

    print(f"[v3-pub] MuSiQue+2Wiki clean tasks: train={len(train_out)}, val={len(val_out)}", flush=True)
    return train_out, val_out


def build_mnli_consolidation(rng: random.Random, n_mnli: int = 2400) -> tuple[list[dict], list[dict]]:
    """MNLI train ONLY (strictly excludes ANLI since ANLI is Decision Index id 12)."""
    print("[v3-pub] Loading nyu-mll/multi_nli (train split only, zero ANLI)...", flush=True)
    mnli = load_dataset("nyu-mll/multi_nli", split="train")
    idxs = list(range(len(mnli)))
    rng.shuffle(idxs)
    counts = {0: 0, 1: 0, 2: 0}
    per_cls = n_mnli // 3
    train_out, val_out = [], []
    for i in idxs:
        row = mnli[i]
        lbl = int(row["label"])
        if lbl not in counts or counts[lbl] >= per_cls:
            continue
        prem, hyp = row["premise"].strip(), row["hypothesis"].strip()
        if not prem or not hyp:
            continue
        counts[lbl] += 1
        target = val_out if is_val_key(f"v3_mnli:{i}", 0.10) else train_out
        fmt = counts[lbl] % 3
        if fmt == 0:
            st, q = make_consolidation_relation(hyp, [prem])
            target.append({"id": f"v3_mnli_rel_{i}", "task": "consolidation_triage", "state": st, "question": q, "label": lbl, "shuffle_options": True, "weight": 1.0})
        elif fmt == 1:
            st, q = make_fact_change_noul(prem, hyp)
            target.append({"id": f"v3_mnli_noul_{i}", "task": "consolidation_nli", "state": st, "question": q, "label": 0 if lbl == 2 else 1, "shuffle_options": False, "weight": 1.2})
        else:
            st, q = make_consolidation_touches(hyp, [prem], key="o0")
            target.append({"id": f"v3_mnli_touch_{i}", "task": "consolidation_triage", "state": st, "question": q, "label": 0 if lbl == 2 else 1, "shuffle_options": False, "weight": 1.0})
        if all(v >= per_cls for v in counts.values()):
            break
    print(f"[v3-pub] MNLI consolidation: train={len(train_out)}, val={len(val_out)}", flush=True)
    return train_out, val_out


# ---------------------------------------------------------------------------
# Programmatic Python Code Execution Trace Generator (Zero CRUXEval Overlap!)
# ---------------------------------------------------------------------------
def gen_python_trace_example(rng: random.Random, idx: int) -> dict[str, Any] | None:
    """Generate a synthetic Python function, execute exact gold output + buggy mutant distractors."""
    kind = idx % 8
    words = ["alpha", "beta", "delta", "gamma", "omega", "prism", "quark", "nexus", "cobalt", "amber", "spark", "frost"]
    if kind == 0:
        # List filter + transform
        nums = [rng.randint(-9, 15) for _ in range(rng.randint(5, 8))]
        mod = rng.choice([2, 3, 4])
        add = rng.randint(1, 5)
        code = f"def f(xs):\n    out = []\n    for x in xs:\n        if x % {mod} == 0:\n            out.append(x + {add})\n        else:\n            out.append(x - 1)\n    return out"
        inp = repr(nums)
        gold = [x + add if x % mod == 0 else x - 1 for x in nums]
        muts = [
            [x + add if x % mod != 0 else x - 1 for x in nums],
            [x + add for x in nums if x % mod == 0],
            [x - add if x % mod == 0 else x + 1 for x in nums],
            [x + add if x % mod == 0 else x for x in nums],
        ]
    elif kind == 1:
        # String slicing & case transformation
        s = "".join(rng.choices("abcdefghijkLMNOPQRST", k=rng.randint(6, 10)))
        step = rng.choice([2, 3])
        start = rng.choice([0, 1])
        code = f"def f(s):\n    part = s[{start}::{step}]\n    return part[::-1].lower()"
        inp = repr(s)
        gold = s[start::step][::-1].lower()
        muts = [
            s[start::step].lower(),
            s[::step][::-1].lower(),
            s[start::step][::-1].upper(),
            s[start + 1 :: step][::-1].lower(),
            s[::-step].lower(),
        ]
    elif kind == 2:
        # Dict frequency / accumulation
        seq = rng.choices(words[:5], k=rng.randint(6, 9))
        thresh = rng.choice([1, 2])
        code = f"def f(items):\n    d = {{}}\n    for w in items:\n        d[w] = d.get(w, 0) + 1\n    return sorted([k for k, v in d.items() if v > {thresh}])"
        inp = repr(seq)
        cnt = collections.Counter(seq)
        gold = sorted([k for k, v in cnt.items() if v > thresh])
        muts = [
            sorted([k for k, v in cnt.items() if v >= thresh]),
            sorted([k for k, v in cnt.items() if v == thresh]),
            sorted(list(cnt.keys())),
            sorted([k for k, v in cnt.items() if v > thresh], reverse=True),
        ]
    elif kind == 3:
        # Running accumulator with conditional reset
        nums = [rng.randint(-4, 9) for _ in range(rng.randint(5, 8))]
        cap = rng.randint(8, 16)
        code = f"def f(nums):\n    total = 0\n    best = 0\n    for n in nums:\n        total = max(0, total + n)\n        if total > {cap}:\n            total = {cap}\n        best = max(best, total)\n    return (total, best)"
        inp = repr(nums)
        def run(arr, c, reset_zero=True):
            tot = bst = 0
            for n in arr:
                tot = max(0, tot + n) if reset_zero else tot + n
                if tot > c:
                    tot = c
                bst = max(bst, tot)
            return (tot, bst)
        gold = run(nums, cap)
        muts = [
            (gold[1], gold[0]),
            run(nums, cap + 3),
            run(nums, cap, reset_zero=False),
            (sum(nums), max(nums)),
            (gold[0] + 1, gold[1]),
        ]
    elif kind == 4:
        # Nested loop pair count
        nums = [rng.randint(1, 10) for _ in range(rng.randint(5, 7))]
        tgt = rng.randint(8, 15)
        code = f"def f(a):\n    c = 0\n    for i in range(len(a)):\n        for j in range(i + 1, len(a)):\n            if a[i] + a[j] == {tgt}:\n                c += 1\n    return c"
        inp = repr(nums)
        gold = sum(1 for i in range(len(nums)) for j in range(i + 1, len(nums)) if nums[i] + nums[j] == tgt)
        muts = [
            sum(1 for i in range(len(nums)) for j in range(len(nums)) if nums[i] + nums[j] == tgt),
            gold + 1,
            max(0, gold - 1),
            gold + 2,
            sum(1 for i in range(len(nums)) for j in range(i + 1, len(nums)) if nums[i] + nums[j] >= tgt),
        ]
    elif kind == 5:
        # Word join & replace
        toks = rng.sample(words, k=rng.randint(4, 6))
        min_l = rng.choice([5, 6])
        code = f"def f(words):\n    res = [w[0].upper() + w[-1] for w in words if len(w) >= {min_l}]\n    return '-'.join(res)"
        inp = repr(toks)
        gold = "-".join([w[0].upper() + w[-1] for w in toks if len(w) >= min_l])
        muts = [
            "-".join([w[0].upper() + w[-1] for w in toks if len(w) > min_l]),
            "-".join([w[0].upper() + w[-1] for w in toks]),
            "-".join([w[0].lower() + w[-1] for w in toks if len(w) >= min_l]),
            "-".join([w[0].upper() + w[1] for w in toks if len(w) >= min_l]),
        ]
    elif kind == 6:
        # Stack / pop simulation
        ops = [rng.choice(["push", "push", "pop", "dup"]) for _ in range(rng.randint(5, 7))]
        vals = [rng.randint(1, 9) for _ in ops]
        pairs = [(o, v) if o == "push" else (o, 0) for o, v in zip(ops, vals)]
        code = (
            "def f(ops):\n"
            "    st = []\n"
            "    for op, v in ops:\n"
            "        if op == 'push':\n"
            "            st.append(v)\n"
            "        elif op == 'pop' and st:\n"
            "            st.pop()\n"
            "        elif op == 'dup' and st:\n"
            "            st.append(st[-1])\n"
            "    return sum(st)"
        )
        inp = repr(pairs)
        def sim(ps, skip_dup=False, pop_first=False):
            st = []
            for op, v in ps:
                if op == "push":
                    st.append(v)
                elif op == "pop" and st:
                    st.pop(0 if pop_first else -1)
                elif op == "dup" and st and not skip_dup:
                    st.append(st[-1])
            return sum(st)
        gold = sim(pairs)
        muts = [sim(pairs, skip_dup=True), sim(pairs, pop_first=True), gold + 2, max(0, gold - 3), sum(v for o, v in pairs if o == "push")]
    else:
        # Dict inversion / lookup chain
        k1, k2, k3, k4 = rng.sample(["a", "b", "c", "d", "e", "f"], k=4)
        mapping = {k1: k2, k2: k3, k3: k4}
        steps = rng.choice([2, 3, 4])
        code = f"def f(m, start):\n    cur = start\n    for _ in range({steps}):\n        cur = m.get(cur, cur)\n    return cur"
        inp = f"{mapping!r}, {k1!r}"
        cur = k1
        for _ in range(steps):
            cur = mapping.get(cur, cur)
        gold = cur
        muts = [k1, k2, k3, k4, "None"]

    gold_s = repr(gold)
    dists = []
    for m in muts:
        ms = repr(m)
        if ms != gold_s and ms not in dists:
            dists.append(ms)
        if len(dists) == 3:
            break
    if len(dists) < 3:
        return None
    opts = [gold_s] + dists
    order = list(range(4)); rng.shuffle(order)
    key_style = rng.choice([["A", "B", "C", "D"], ["o0", "o1", "o2", "o3"], ["1", "2", "3", "4"]])
    return {
        "id": f"v3_pytrace_{idx}",
        "task": "reasoning_code_trace",
        "state": f"Python function:\n```python\n{code}\n```\nCall: f({inp})",
        "question": {
            "type": "choice",
            "instructions": "Trace the Python function carefully. What exact value does f(...) return?",
            "criteria": {key_style[j]: opts[o] for j, o in enumerate(order)},
        },
        "label": order.index(0),
        "shuffle_options": True,
        "weight": 1.15,
    }


# ---------------------------------------------------------------------------
# Programmatic Multi-Step Quantitative Reasoning Generator (Zero GSM8K Overlap!)
# ---------------------------------------------------------------------------
def gen_quant_word_example(rng: random.Random, idx: int) -> dict[str, Any] | None:
    kind = idx % 6
    names = ["Elena", "Marcus", "Priya", "Devon", "Tessa", "Nolan", "Sora", "Mateo"]
    who = rng.choice(names)
    if kind == 0:
        # Multi-step inventory + percentage discount
        n_boxes = rng.randint(4, 14)
        per_box = rng.randint(6, 20)
        broken = rng.randint(2, 12)
        price = rng.randint(3, 15)
        total = n_boxes * per_box
        sellable = total - broken
        gold = sellable * price
        text = (
            f"{who} receives {n_boxes} crates containing {per_box} sensors each. "
            f"During inspection, {broken} sensors fail QA and are discarded. "
            f"The remaining sensors are sold at ${price} each. What is the total revenue in dollars?"
        )
        cands = [total * price, (sellable + broken // 2) * price, sellable * (price + 1), max(1, gold - price * 2)]
    elif kind == 1:
        # Rate + break time distance
        v1 = rng.randint(40, 75)
        h1 = rng.randint(2, 4)
        v2 = rng.randint(30, 65)
        h2 = rng.randint(2, 5)
        gold = v1 * h1 + v2 * h2
        text = (
            f"A delivery van drives at {v1} km/h for {h1} hours, pauses for a 45-minute lunch break, "
            f"and then drives at {v2} km/h for {h2} hours. What total distance in km did the van travel?"
        )
        cands = [v1 * h1 + v2 * (h2 + 1), (v1 + v2) * (h1 + h2) // 2, gold + v1, abs(v1 * h2 + v2 * h1)]
    elif kind == 2:
        # Two-stage percent change (exact integers)
        base = rng.choice([100, 200, 250, 400, 500, 800, 1000])
        inc = rng.choice([10, 20, 25, 30, 50])
        dec = rng.choice([10, 20, 25])
        after_inc = base * (100 + inc) // 100
        gold = after_inc * (100 - dec) // 100
        text = (
            f"A cloud service starts with {base} active nodes. In Q1, capacity increases by {inc}%. "
            f"In Q2, the team downscales the new Q1 count by {dec}%. How many active nodes remain?"
        )
        cands = [base * (100 + inc - dec) // 100, after_inc, base * (100 - dec) // 100, gold + base // 10]
    elif kind == 3:
        # Combined work rate / production quota
        r1 = rng.randint(12, 30)
        r2 = rng.randint(10, 25)
        hrs = rng.randint(3, 8)
        bonus = rng.randint(15, 60)
        gold = (r1 + r2) * hrs + bonus
        text = (
            f"Machine A stamps {r1} brackets per hour and Machine B stamps {r2} brackets per hour. "
            f"Both machines run simultaneously for {hrs} hours, and the warehouse already had {bonus} brackets in stock. "
            f"How many total brackets are in stock at the end?"
        )
        cands = [(r1 + r2) * hrs, r1 * hrs + bonus, (r1 + r2) * (hrs + 1) + bonus, gold - bonus // 2]
    elif kind == 4:
        # Budget split with fixed fee
        budget = rng.randint(300, 900)
        fee = rng.randint(30, 120)
        unit = rng.randint(12, 35)
        gold = (budget - fee) // unit
        text = (
            f"{who} has a team budget of ${budget}. After paying a mandatory ${fee} setup fee, "
            f"how many complete ${unit} licenses can {who} purchase with the remaining funds?"
        )
        cands = [budget // unit, gold + 1, max(1, gold - 1), (budget + fee) // unit]
    else:
        # Sequential day/count arithmetic
        start = rng.randint(15, 50)
        add_d = rng.randint(4, 12)
        sub_d = rng.randint(2, add_d - 1)
        days = rng.randint(4, 9)
        gold = start + (add_d - sub_d) * days
        text = (
            f"A support queue begins Monday morning with {start} open tickets. "
            f"Every day for {days} days, {add_d} new tickets arrive and {sub_d} tickets are closed. "
            f"How many open tickets remain after {days} days?"
        )
        cands = [start + add_d * days, start + (add_d - sub_d) * (days - 1), start + (add_d + sub_d) * days, max(0, gold - sub_d)]

    gold_s = str(gold)
    dists = []
    for c in cands:
        cs = str(c)
        if cs != gold_s and cs not in dists:
            dists.append(cs)
        if len(dists) == 3:
            break
    if len(dists) < 3:
        return None
    opts = [gold_s] + dists
    order = list(range(4)); rng.shuffle(order)
    key_style = rng.choice([["A", "B", "C", "D"], ["opt1", "opt2", "opt3", "opt4"]])
    return {
        "id": f"v3_quant_{idx}",
        "task": "reasoning_quant",
        "state": text,
        "question": {
            "type": "choice",
            "instructions": "Solve the word problem step by step and choose the exact numeric answer.",
            "criteria": {key_style[j]: opts[o] for j, o in enumerate(order)},
        },
        "label": order.index(0),
        "shuffle_options": True,
        "weight": 1.1,
    }


def build_programmatic_reasoning(rng: random.Random, n_py: int = 1800, n_quant: int = 1400) -> tuple[list[dict], list[dict]]:
    train_out, val_out = [], []
    for i in range(n_py):
        ex = gen_python_trace_example(rng, i)
        if ex:
            (val_out if is_val_key(ex["id"], 0.08) else train_out).append(ex)
    for i in range(n_quant):
        ex = gen_quant_word_example(rng, i)
        if ex:
            (val_out if is_val_key(ex["id"], 0.08) else train_out).append(ex)
    print(f"[v3-pub] Programmatic Python trace + quant math: train={len(train_out)}, val={len(val_out)}", flush=True)
    return train_out, val_out


def build_base_glide_anchor_replay(
    rng: random.Random,
    model_dir: str,
    device: str = "cuda:0",
    n_agnews: int = 900,
    n_obqa: int = 900,
    n_boolq: int = 900,
    n_sciq: int = 900,
    n_tools: int = 800,
) -> tuple[list[dict], list[dict]]:
    """Build ~4,400 general anchor replay items (non-DI splits only) anchored to Base GLiDE-2B soft probs."""
    print("[v3-pub] Building expanded base-GLiDE soft-KL anchor replay (strictly non-DI train splits)...", flush=True)
    raw_items = []

    # 1. AG News train (not in DI 0.3)
    ag = list(load_dataset("fancyzhx/ag_news", split="train"))
    rng.shuffle(ag)
    ag_map = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
    for i, r in enumerate(ag[:n_agnews]):
        raw_items.append((f"rep_ag_{i}", r["text"], {
            "type": "choice", "instructions": "Which news category best matches this article?",
            "criteria": {k.lower().replace("/", "_"): k for k in ag_map.values()},
        }, int(r["label"])))

    # 2. OpenBookQA train (not in DI 0.3)
    ob = list(load_dataset("allenai/openbookqa", "main", split="train"))
    rng.shuffle(ob)
    for i, r in enumerate(ob[:n_obqa]):
        labels = r["choices"]["label"]
        texts = r["choices"]["text"]
        lbl = labels.index(r["answerKey"])
        raw_items.append((f"rep_ob_{i}", f"Science question: {r['question_stem']}", {
            "type": "choice", "instructions": "Select the scientifically accurate answer.",
            "criteria": {l: t for l, t in zip(labels, texts)},
        }, lbl))

    # 3. BoolQ train (not in DI 0.3; our diagnostic uses validation)
    bq = list(load_dataset("google/boolq", split="train"))
    rng.shuffle(bq)
    for i, r in enumerate(bq[:n_boolq]):
        raw_items.append((f"rep_bq_{i}", r["passage"], {
            "type": "noul", "instructions": r["question"].strip() + "?",
        }, 0 if r["answer"] else 1))

    # 4. SciQ train (not in DI 0.3; our diagnostic uses test)
    sc = list(load_dataset("allenai/sciq", split="train"))
    rng.shuffle(sc)
    for i, r in enumerate(sc[:n_sciq]):
        opts = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]
        order = list(range(4)); rng.shuffle(order)
        raw_items.append((f"rep_sc_{i}", r["support"].strip() or "Science fact.", {
            "type": "choice", "instructions": r["question"].strip(),
            "criteria": {f"o{j}": opts[o] for j, o in enumerate(order)},
        }, order.index(0)))

    # 5. Programmatic JSON Tool-Selection anchor prompts (protects Tools & Automation 85.7%!)
    tool_catalog = [
        ("get_weather", "Fetch current weather and forecast for a city and date"),
        ("book_flight", "Reserve an airline ticket given origin, destination, date, and passenger"),
        ("cancel_order", "Cancel an existing e-commerce order by order_id"),
        ("track_shipment", "Look up live carrier tracking status for a package tracking_number"),
        ("create_calendar_event", "Schedule a meeting with title, start_time, end_time, and attendees"),
        ("send_slack_message", "Post a message to a specified Slack channel or user"),
        ("query_sql_metrics", "Run a read-only SQL aggregation over analytics tables"),
        ("reset_user_password", "Trigger a password reset email for an IAM user account"),
        ("convert_currency", "Convert an amount from source_currency to target_currency at live FX rate"),
        ("issue_refund", "Refund a payment charge_id back to the customer's card"),
        ("search_knowledge_base", "Search internal technical documentation and runbooks"),
        ("create_jira_ticket", "Open a new bug or task issue in a Jira project"),
    ]
    req_templates = [
        ("get_weather", "Will it rain in Seattle this Friday afternoon?"),
        ("book_flight", "Book a round-trip flight from Austin to Chicago next Tuesday for Alex."),
        ("cancel_order", "Please cancel order #88214 before it ships."),
        ("track_shipment", "Where is my FedEx parcel 1Z999AA10123456784 right now?"),
        ("create_calendar_event", "Put a 30-minute design sync with Sam and Priya on Thursday at 2pm."),
        ("send_slack_message", "Notify #ops-alerts that the staging deploy finished cleanly."),
        ("query_sql_metrics", "How many weekly active users signed up in October by country?"),
        ("reset_user_password", "Lock and send a password reset link for user j.miller@acme.io."),
        ("convert_currency", "How much is 450 EUR in Japanese yen today?"),
        ("issue_refund", "Refund charge ch_39ab12 because the customer was billed twice."),
        ("search_knowledge_base", "Find our runbook for rotating expired TLS certificates."),
        ("create_jira_ticket", "File a high-priority bug in PAYMENTS for timeout spikes on checkout."),
    ]
    for i in range(n_tools):
        gold_name, base_req = req_templates[i % len(req_templates)]
        subset = rng.sample(tool_catalog, k=rng.randint(5, 8))
        if all(t[0] != gold_name for t in subset):
            subset[0] = next(t for t in tool_catalog if t[0] == gold_name)
        rng.shuffle(subset)
        state = {"user_request": f"[req-{i}] {base_req}", "context": {"channel": rng.choice(["web", "api", "cli", "mobile"])}}
        q = {
            "type": "choice",
            "instructions": "Which tool should the assistant invoke to fulfill `user_request`?",
            "criteria": {t[0]: t[1] for t in subset},
        }
        lbl = [t[0] for t in subset].index(gold_name)
        raw_items.append((f"rep_tool_{i}", state, q, lbl))

    # Score ALL raw_items with Base GLiDE-2B to capture exact base soft-target distributions!
    sys.path.insert(0, os.path.abspath(model_dir))
    from glide.model import Glide, left_pad
    from glide.prompt import options_for

    glide_obj = Glide.from_pretrained(model_dir, device=device, dtype=torch.bfloat16, vision=False)
    net = glide_obj.network.eval()
    prompter, tok, pad_id, temp = glide_obj.prompter, glide_obj.tokenizer, glide_obj.pad_id, glide_obj.temperature

    rendered = []
    for uid, st, q, lbl in raw_items:
        opts = options_for(q)
        ids = tok.encode(prompter.text(st, q, opts), add_special_tokens=False)[:2048]
        rendered.append((uid, st, q, lbl, len(opts), ids))

    order = sorted(range(len(rendered)), key=lambda idx: len(rendered[idx][5]))
    probs_out: dict[int, list[float]] = {}
    i = 0
    dev = torch.device(device)
    with torch.no_grad():
        while i < len(order):
            j = i + 1
            while j < len(order) and (j - i + 1) * len(rendered[order[j]][5]) <= 8192:
                j += 1
            b_idxs = order[i:j]
            x, m = left_pad([rendered[k][5] for k in b_idxs], pad_id, dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = net(x, m)
            for r_i, k in enumerate(b_idxs):
                n_o = rendered[k][4]
                p = F.softmax(logits[r_i, :n_o].float() / temp, dim=-1).cpu().tolist()
                probs_out[k] = [round(float(v), 6) for v in p]
            i = j

    del glide_obj, net
    torch.cuda.empty_cache()

    train_out, val_out = [], []
    for k, (uid, st, q, lbl, _, _) in enumerate(rendered):
        rec = {
            "id": uid,
            "task": "replay_general",
            "state": st,
            "question": q,
            "label": lbl,
            "target_probs": probs_out[k],
            "shuffle_options": False,
            "weight": 1.0,
        }
        (val_out if is_val_key(uid, 0.08) else train_out).append(rec)

    print(f"[v3-pub] Base-GLiDE anchor replay: train={len(train_out)}, val={len(val_out)}", flush=True)
    return train_out, val_out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=3030)
    args = p.parse_args()

    rng = random.Random(args.seed)
    odir = Path(args.out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    m_tr, m_va = build_musique_2wiki_tasks(rng)
    n_tr, n_va = build_mnli_consolidation(rng)
    p_tr, p_va = build_programmatic_reasoning(rng)
    r_tr, r_va = build_base_glide_anchor_replay(rng, model_dir=args.model_dir, device=args.device)

    for sp, rows in [("train", m_tr + n_tr + p_tr + r_tr), ("val", m_va + n_va + p_va + r_va)]:
        rng.shuffle(rows)
        fp = odir / f"v3_public_{sp}.jsonl"
        with open(fp, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        cnt = collections.Counter(r["task"] for r in rows)
        print(f"=== v3_public_{sp}: {len(rows)} total ===", flush=True)
        for k, v in sorted(cnt.items()):
            print(f"  {k:24s}: {v:5d}", flush=True)


if __name__ == "__main__":
    main()
