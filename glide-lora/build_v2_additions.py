"""Build strictly train-split-only v2 augmentation datasets for GLiDE-2B-hindsight-v2.

Targets the exact two gaps diagnosed from GLiDE-2B-hindsight-v1 benchmarks:
1. Additive multi-section encyclopedic `page_impact` (SQuAD 2.0 `train` split ONLY,
   explicitly verified disjoint from `validation` titles) with hard lexical-overlap
   cross-article negatives -> closes the `New facts caught` / `Wikipedia revisions` gap
   while preserving high `Refreshes skipped`.
2. Expanded pointwise `keep_noul` (SQuAD 2.0 `train`, HotpotQA `train`, plus dialogue
   filler & temporal-anchor turns), side-by-side listwise `COMPARE_INSTRUCTIONS` noul,
   and long-pool (20-40 candidate) `rank` -> fixes conversational filler noise & long-pool
   recall (`LongMemEval` 100%).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset

from prompts import (
    make_compare_noul,
    make_keep_noul,
    make_page_impact,
    make_rank,
)

STOPWORDS = {
    "the", "and", "for", "that", "with", "from", "this", "was", "were", "are", "has",
    "have", "had", "not", "but", "his", "her", "its", "their", "they", "which", "who",
    "into", "also", "been", "more", "than", "one", "two", "such", "when", "where",
    "after", "before", "about", "over", "under", "between", "during", "first", "other",
}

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
    "That's hilarious.",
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


def is_val_key(key: str, val_frac: float = 0.11) -> bool:
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < val_frac


def tokenize_keywords(text: str) -> set[str]:
    toks = re.findall(r"[a-zA-Z]{4,}", text.lower())
    return {t for t in toks if t not in STOPWORDS}


def build_wiki_additive_impact(
    rng: random.Random,
    n_pos: int = 1600,
    n_neg: int = 800,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build additive multi-section page-impact pairs strictly from squad_v2 `train`."""
    print("[v2] Loading rajpurkar/squad_v2 (train + validation titles for strict disjointness check)...", flush=True)
    ds_train = load_dataset("rajpurkar/squad_v2", split="train")
    ds_val = load_dataset("rajpurkar/squad_v2", split="validation")
    val_titles = {row["title"] for row in ds_val}

    by_title: dict[str, list[str]] = {}
    for row in ds_train:
        t = row["title"]
        if t in val_titles:
            continue
        c = row["context"].strip()
        by_title.setdefault(t, [])
        if c not in by_title[t]:
            by_title[t].append(c)

    titles = [t for t, paras in by_title.items() if len(paras) >= 5]
    assert set(titles).isdisjoint(val_titles), "Train/val title contamination detected!"
    print(f"[v2] SQuAD2 train articles (>=5 paras, 0 overlap w/ val): {len(titles)}", flush=True)

    # Precompute title keyword sets for hard lexical-overlap cross-article negatives
    title_kw: dict[str, set[str]] = {}
    for t in titles:
        sample_txt = t.replace("_", " ") + " " + " ".join(by_title[t][:4])
        title_kw[t] = tokenize_keywords(sample_txt)

    hard_neighbors: dict[str, list[str]] = {}
    for t in titles:
        kw = title_kw[t]
        scored = []
        for ot in titles:
            if ot == t:
                continue
            ov = len(kw & title_kw[ot])
            if ov > 0:
                scored.append((ov, ot))
        scored.sort(key=lambda x: -x[0])
        hard_neighbors[t] = [ot for _, ot in scored[:12]] or [ot for ot in titles if ot != t][:12]

    train_out, val_out = [], []

    # 1. Positives: page = 2-5 paragraphs (including long 4-6 para pages), memory = another paragraph from SAME article
    for i in range(n_pos):
        t = titles[i % len(titles)]
        paras = by_title[t]
        # Mix standard 2-paragraph overview pages (65%) with longer 4-6 paragraph pages (35%)
        if i % 3 == 0 and len(paras) >= 8:
            k_page = rng.randint(4, min(6, len(paras) - 2))
        else:
            k_page = rng.randint(2, min(3, len(paras) - 2))
        # Use opening paragraphs 70% of the time (matches wiki overview -> new section), random slice 30%
        if rng.random() < 0.70:
            page_idxs = list(range(k_page))
        else:
            page_idxs = sorted(rng.sample(range(len(paras)), k=k_page))
        rem_idxs = [j for j in range(len(paras)) if j not in set(page_idxs)]
        mem_idx = rng.choice(rem_idxs)

        topic = t.replace("_", " ")
        page_text = "\n\n".join(paras[j] for j in page_idxs)
        mem_text = paras[mem_idx]
        state, q = make_page_impact(topic, page_text, mem_text)
        target = val_out if is_val_key(f"wiki_title:{t}", 0.11) else train_out
        target.append({
            "id": f"v2_wiki_add_{i}_{t}",
            "task": "impact_wiki_add",
            "state": state,
            "question": q,
            "label": 0,  # "yes"
            "shuffle_options": True,
            "weight": 1.35,
        })

    # 2. Negatives: 50% hard lexical-overlap neighbor article, 50% random cross-article
    for i in range(n_neg):
        t = titles[(i * 7 + 3) % len(titles)]
        paras = by_title[t]
        k_page = rng.randint(2, min(4, len(paras) - 1))
        page_text = "\n\n".join(paras[:k_page])
        if i % 2 == 0:
            other_t = rng.choice(hard_neighbors[t])
            neg_kind = "hard"
        else:
            other_t = rng.choice([ot for ot in titles if ot != t])
            neg_kind = "rand"
        mem_text = rng.choice(by_title[other_t])
        topic = t.replace("_", " ")
        state, q = make_page_impact(topic, page_text, mem_text)
        target = val_out if is_val_key(f"wiki_title:{t}", 0.11) else train_out
        target.append({
            "id": f"v2_wiki_skip_{neg_kind}_{i}_{t}",
            "task": "impact_wiki_skip",
            "state": state,
            "question": q,
            "label": 4,  # "no"
            "shuffle_options": True,
            "weight": 1.15,
        })

    print(f"[v2] Wiki additive page_impact: train={len(train_out)}, val={len(val_out)}", flush=True)
    return train_out, val_out


def build_v2_recall_tasks(
    rng: random.Random,
    synth_packets_path: Path | None,
    n_squad_keep: int = 1000,
    n_hotpot_keep: int = 800,
    n_filler_keep: int = 800,
    n_compare: int = 600,
    n_long_rank: int = 600,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_out, val_out = [], []

    # 1. SQuAD 2.0 train keep_noul (answerable=true, unanswerable/wrong-para=false)
    print("[v2] Building SQuAD2 train keep_noul...", flush=True)
    sq = load_dataset("rajpurkar/squad_v2", split="train")
    pos_rows, neg_rows = [], []
    by_title: dict[str, list[str]] = {}
    for row in sq:
        by_title.setdefault(row["title"], [])
        if row["context"] not in by_title[row["title"]]:
            by_title[row["title"]].append(row["context"])
        if row["answers"]["text"]:
            pos_rows.append(row)
        else:
            neg_rows.append(row)
    rng.shuffle(pos_rows)
    rng.shuffle(neg_rows)

    half = n_squad_keep // 2
    for idx, row in enumerate(pos_rows[:half]):
        st, q = make_keep_noul(row["question"].strip(), row["context"].strip())
        target = val_out if is_val_key(f"v2_sq_keep:{row['id']}", 0.11) else train_out
        target.append({
            "id": f"v2_sq_keep_pos_{idx}",
            "task": "keep_noul",
            "state": st,
            "question": q,
            "label": 0,  # true
            "shuffle_options": False,
            "weight": 1.1,
        })
    for idx, row in enumerate(neg_rows[:half]):
        # Half unanswerable same-topic (tricky!), half wrong paragraph from same article
        mem = row["context"].strip()
        if idx % 2 == 1 and len(by_title[row["title"]]) > 1:
            others = [c for c in by_title[row["title"]] if c != row["context"]]
            mem = rng.choice(others).strip()
        st, q = make_keep_noul(row["question"].strip(), mem)
        target = val_out if is_val_key(f"v2_sq_keep:{row['id']}", 0.11) else train_out
        target.append({
            "id": f"v2_sq_keep_neg_{idx}",
            "task": "keep_noul",
            "state": st,
            "question": q,
            "label": 1,  # false
            "shuffle_options": False,
            "weight": 1.1,
        })

    # 2. HotpotQA train: extra keep_noul + COMPARE_INSTRUCTIONS listwise noul + long-pool (20-36 cands) rank
    print("[v2] Building HotpotQA train keep_noul, compare_noul, and long-pool rank...", flush=True)
    hp = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
    hp_indices = list(range(len(hp)))
    rng.shuffle(hp_indices)
    # Build a pool of extra distractor paragraphs for 20-36 candidate rank lists
    extra_pool: list[str] = []
    for i in hp_indices[:2500]:
        r = hp[i]
        for t, s in zip(r["context"]["title"], r["context"]["sentences"]):
            extra_pool.append(f"{t}: " + " ".join(s).strip())
            if len(extra_pool) >= 6000:
                break
        if len(extra_pool) >= 6000:
            break

    keep_c = cmp_c = rank_c = 0
    for idx in hp_indices[2500:]:
        if keep_c >= n_hotpot_keep and cmp_c >= n_compare and rank_c >= n_long_rank:
            break
        row = hp[idx]
        qtxt = row["question"].strip()
        titles = row["context"]["title"]
        sents = row["context"]["sentences"]
        sup_t = set(row["supporting_facts"]["title"])
        t2p = {t: f"{t}: " + " ".join(s).strip() for t, s in zip(titles, sents)}
        sup_docs = [t2p[t] for t in titles if t in sup_t and t in t2p]
        dist_docs = [t2p[t] for t in titles if t not in sup_t and t in t2p]
        if len(sup_docs) < 2 or len(dist_docs) < 4:
            continue
        target = val_out if is_val_key(f"v2_hp:{row['id']}", 0.11) else train_out

        if keep_c < n_hotpot_keep:
            is_pos = (keep_c % 2 == 0)
            mem = rng.choice(sup_docs) if is_pos else rng.choice(dist_docs)
            st, q = make_keep_noul(qtxt, mem)
            target.append({
                "id": f"v2_hp_keep_{row['id']}",
                "task": "keep_noul",
                "state": st,
                "question": q,
                "label": 0 if is_pos else 1,
                "shuffle_options": False,
                "weight": 1.1,
            })
            keep_c += 1
            continue

        if cmp_c < n_compare:
            # Side-by-side listwise COMPARE_INSTRUCTIONS (8 candidates, ask about one pos or one hard dist)
            cands = sup_docs[:2] + dist_docs[:6]
            rng.shuffle(cands)
            is_pos = (cmp_c % 2 == 0)
            chosen_idx = rng.choice([i for i, c in enumerate(cands) if (c in sup_docs[:2]) == is_pos])
            st, q = make_compare_noul(qtxt, cands, key=f"c{chosen_idx}")
            target.append({
                "id": f"v2_hp_cmp_{row['id']}",
                "task": "compare_noul",
                "state": st,
                "question": q,
                "label": 0 if is_pos else 1,
                "shuffle_options": False,
                "weight": 1.15,
            })
            cmp_c += 1
            continue

        if rank_c < n_long_rank:
            # 20 to 36 candidates (2 supporting + 8 hard in-question distractors + 10-26 random distractors)
            n_extra = rng.randint(10, 26)
            cands = [d[:600] for d in (sup_docs[:2] + dist_docs[:8] + rng.sample(extra_pool, k=n_extra))]
            rng.shuffle(cands)
            sup_prefixes = {d[:600] for d in sup_docs[:2]}
            pos = [i for i, c in enumerate(cands) if c in sup_prefixes]
            if not pos:
                continue
            st, q = make_rank(qtxt, cands)
            target.append({
                "id": f"v2_hp_longrank_{row['id']}",
                "task": "rank_long",
                "state": st,
                "question": q,
                "label": pos[0],
                "positive_indices": pos,
                "shuffle_options": True,
                "weight": 1.2,
            })
            rank_c += 1

    # 3. Conversational Filler & Temporal-Anchor Dialogue `keep_noul`
    print("[v2] Building conversational filler & temporal-dialogue keep_noul...", flush=True)
    # Pair real questions (from SQuAD2 + synthetic timelines) with short filler turns -> label=1 (false)
    # and synthetic timeline current facts -> label=0 (true)
    synth_timelines = []
    if synth_packets_path and synth_packets_path.exists():
        with open(synth_packets_path, encoding="utf-8") as fh:
            for line in fh:
                o = json.loads(line)
                if o.get("kind") == "timeline":
                    synth_timelines.append(o["pkt"])

    filler_added = 0
    for idx, pkt in enumerate(synth_timelines):
        qtxt = str(pkt.get("question") or "").strip()
        c1 = str(pkt.get("current_fact_1") or "").strip()
        c2 = str(pkt.get("current_fact_2") or "").strip()
        dists = pkt.get("distractors") or []
        if not qtxt or not c1:
            continue
        target = val_out if is_val_key(f"v2_tl:{idx}", 0.11) else train_out
        # Positive: current fact
        st, q = make_keep_noul(qtxt, c1)
        target.append({
            "id": f"v2_tl_keep_pos1_{idx}",
            "task": "keep_noul_dialogue",
            "state": st,
            "question": q,
            "label": 0,
            "shuffle_options": False,
            "weight": 1.25,
        })
        filler_added += 1
        if c2:
            st2, q2 = make_keep_noul(qtxt, c2)
            target.append({
                "id": f"v2_tl_keep_pos2_{idx}",
                "task": "keep_noul_dialogue",
                "state": st2,
                "question": q2,
                "label": 0,
                "shuffle_options": False,
                "weight": 1.25,
            })
            filler_added += 1
        # Negative 1: dated conversational filler (kills the "voila" / "Please continue" bug!)
        ts = rng.choice(TIMESTAMPS)
        filler = f"Data time: {ts} {rng.choice(FILLER_TURNS)}"
        stf, qf = make_keep_noul(qtxt, filler)
        target.append({
            "id": f"v2_tl_keep_filler_{idx}",
            "task": "keep_noul_dialogue",
            "state": stf,
            "question": qf,
            "label": 1,
            "shuffle_options": False,
            "weight": 1.35,
        })
        filler_added += 1
        # Negative 2: hard same-domain distractor
        if dists:
            std, qd = make_keep_noul(qtxt, str(rng.choice(dists)))
            target.append({
                "id": f"v2_tl_keep_dist_{idx}",
                "task": "keep_noul_dialogue",
                "state": std,
                "question": qd,
                "label": 1,
                "shuffle_options": False,
                "weight": 1.2,
            })
            filler_added += 1

    # Top up conversational filler negatives with diverse SQuAD/Hotpot questions up to n_filler_keep
    extra_idx = 0
    while filler_added < n_filler_keep and extra_idx < len(pos_rows):
        row = pos_rows[half + extra_idx]
        extra_idx += 1
        qtxt = row["question"].strip()
        ts = rng.choice(TIMESTAMPS)
        filler = f"Data time: {ts} {rng.choice(FILLER_TURNS)}"
        stf, qf = make_keep_noul(qtxt, filler)
        target = val_out if is_val_key(f"v2_filler:{extra_idx}", 0.11) else train_out
        target.append({
            "id": f"v2_filler_neg_{extra_idx}",
            "task": "keep_noul_dialogue",
            "state": stf,
            "question": qf,
            "label": 1,
            "shuffle_options": False,
            "weight": 1.25,
        })
        filler_added += 1

    print(f"[v2] Recall v2 tasks: train={len(train_out)}, val={len(val_out)}", flush=True)
    return train_out, val_out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True, help="Existing v1 data directory containing train/val/synthetic_packets")
    p.add_argument("--out-dir", required=True, help="Output directory for combined v2 train.jsonl & val.jsonl")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    rng = random.Random(args.seed)
    ddir = Path(args.data_dir)
    odir = Path(args.out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    w_tr, w_va = build_wiki_additive_impact(rng, n_pos=1600, n_neg=800)
    r_tr, r_va = build_v2_recall_tasks(
        rng,
        synth_packets_path=ddir / "synthetic_packets.jsonl",
        n_squad_keep=1000,
        n_hotpot_keep=800,
        n_filler_keep=800,
        n_compare=600,
        n_long_rank=600,
    )

    def read_jsonl(fp: Path) -> list[dict]:
        rows = []
        with open(fp, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    v1_pub_tr = read_jsonl(ddir / "public_train.jsonl")
    v1_pub_va = read_jsonl(ddir / "public_val.jsonl")
    v1_syn_tr = read_jsonl(ddir / "synth_train.jsonl")
    v1_syn_va = read_jsonl(ddir / "synth_val.jsonl")

    # Slightly soften v1 synth impact_skip weight from 1.35 -> 1.10 so operational hard negatives stay sharp
    # without overpowering positive recall
    for rows in (v1_syn_tr, v1_syn_va):
        for r in rows:
            if r.get("task") == "impact_skip":
                r["weight"] = 1.10

    for split_name, merged in [
        ("train", v1_pub_tr + v1_syn_tr + w_tr + r_tr),
        ("val", v1_pub_va + v1_syn_va + w_va + r_va),
    ]:
        rng.shuffle(merged)
        out_fp = odir / f"{split_name}.jsonl"
        with open(out_fp, "w", encoding="utf-8") as fh:
            for r in merged:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts = collections.Counter(r.get("task", "?") for r in merged)
        print(f"=== v2 {split_name}: {len(merged)} total ===", flush=True)
        for k, v in sorted(counts.items()):
            print(f"  {k:24s}: {v:5d} ({100.0 * v / max(1, len(merged)):5.1f}%)", flush=True)


if __name__ == "__main__":
    main()
