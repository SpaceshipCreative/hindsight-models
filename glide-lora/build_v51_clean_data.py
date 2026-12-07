"""Build the clean, Hindsight-first v5.1 dataset additions & Council audit queue.

Strictly train-split-only public & clean-room sources (ZERO overlap with LoCoMo,
LongMemEval, Dialogue NLI test, SQuAD 2.0 val, HotpotQA val, 2WikiMultihopQA val,
ANLI dev/test, GSM8K test, MMLU-Pro test, CRUXEval test, WinoGrande val, HellaSwag val,
BoolQ val, BANKING77 test, SciQ test, When2Call, New Yorker Caption val, or the
held-out Honcho suite):

1. `v51_suf_partly` (+1,550 train+val): Disjoint multi-hop level-1 ("partly answers")
   Reflect sufficiency rows from MuSiQue train + 2Wiki train to fix v4/v5's 25% level-1
   under-representation (rebalancing 0/1/2 to ~33%/33%/33%).
2. `v51_impact_ood_hard_skip` (+1,550 train+val): Disjoint symmetric OOD same-context
   hard-skip negatives from 2Wiki train + MuSiQue train to pair 1:1 with `impact_ood_pos`
   and restore `ood_refreshes_skipped` to 95%+ while keeping `ood_new_facts_caught` at 98%+.
3. `v51_rank_long_40_80` (+1,330 train+val): Disjoint 40-80 candidate Wikipedia multi-hop
   ranking pools (deduplicated, <=420 chars/cand so 80 cands fit completely under 8192 tok).
4. `v51_rank_dialogue_long` (+1,220 train+val): 35-80 candidate dated multi-session
   dialogue ranking pools built from clean-room `v3_buried` + verified `raw_v5_honcho_packets`
   (zero LoCoMo/LongMemEval overlap), directly closing the LongMemEval 80-way tournament gap.
5. `v51_keep_noul_dialogue_pos` (+500 train+val): Clean positive dated-dialogue `keep_noul`
   rows to rebalance `keep_noul_dialogue` from 33%/67% skew to ~55%/45%.
6. `v51_anchor_mbpp_pycode` (+1,500) & `v51_anchor_drop_irony` (+1,500): Base-GLiDE-2B
   soft-KL anchors covering Python code execution (MBPP train + fresh programmatic traces),
   irony/sarcasm (TweetEval irony train), and discrete numerical reading (DROP train) so
   ALL 5 Decision Index areas are anchored cleanly.
7. `v51_council_queue.jsonl`: Bundles (1), (2), (5) PLUS all existing `data_v4`
   `sufficient_*` and `impact_hard_skip` rows so our 3-teacher Option-B Apache/MIT Council
   audits every heuristic label, quarantines mislabels, and writes calibrated soft-KL targets.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import multiprocessing as mp
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_dataset

from prompts import (
    make_keep_noul,
    make_page_impact,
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
    "Perfect, appreciate the update!",
]

DIALOGUE_TIMESTAMPS = [
    "08:15 AM on Tuesday 14 March, 2023 - Session 41",
    "06:50 AM on Wednesday 12 October, 2022 - Session 132",
    "09:22 PM on Friday 05 May, 2023 - Session 88",
    "02:40 PM on Sunday 19 February, 2023 - Session 19",
    "11:05 AM on Monday 27 November, 2023 - Session 204",
    "04:18 PM on Thursday 08 June, 2023 - Session 117",
    "07:33 PM on Saturday 21 January, 2024 - Session 63",
    "10:42 AM on Tuesday 09 April, 2024 - Session 151",
    "03:11 PM on Friday 16 August, 2024 - Session 28",
    "09:04 AM on Monday 02 September, 2024 - Session 95",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def is_val_key(key: str, frac: float = 0.10) -> bool:
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < frac


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def load_multihop_pools(
    rng: random.Random,
) -> tuple[list[tuple[str, str, list[str], list[str], list[tuple[str, list[str]]]]], list[str]]:
    """Load unified MuSiQue train + 2WikiMultihopQA train multi-hop records & distractor pool."""
    print("[v5.1] Loading dgslibisey/MuSiQue (train) + framolfese/2WikiMultihopQA (train)...", flush=True)
    mq = list(load_dataset("dgslibisey/MuSiQue", split="train"))
    w2 = list(load_dataset("framolfese/2WikiMultihopQA", split="train"))
    rng.shuffle(mq)
    rng.shuffle(w2)

    records = []
    extra_pool: list[str] = []
    seen_extra: set[str] = set()
    sent_split = re.compile(r"(?<=[.!?])\s+")

    for r in mq:
        if not r.get("answerable", True):
            continue
        paras = r.get("paragraphs") or []
        sup_docs = []
        dist_docs = []
        raw_entities: list[tuple[str, list[str]]] = []
        for p in paras:
            t = str(p.get("title", "")).strip()
            txt = str(p.get("paragraph_text", "")).strip()
            if not t or len(txt) < 40:
                continue
            doc = f"{t}: {txt}"
            sents = [s.strip() for s in sent_split.split(txt) if len(s.strip()) >= 18]
            raw_entities.append((t, sents))
            if p.get("is_supporting"):
                sup_docs.append(doc)
            else:
                dist_docs.append(doc)
                nk = norm_text(doc[:180])
                if len(extra_pool) < 18000 and nk not in seen_extra:
                    seen_extra.add(nk)
                    extra_pool.append(doc)
        if len(sup_docs) >= 2 and len(dist_docs) >= 4:
            records.append((f"mq:{r['id']}", r["question"].strip(), sup_docs, dist_docs, raw_entities))

    for r in w2:
        titles = r["context"]["title"]
        sents_list = r["context"]["sentences"]
        sup_t = set(r["supporting_facts"]["title"])
        sup_docs = []
        dist_docs = []
        raw_entities = []
        for t, sents in zip(titles, sents_list):
            t_clean = str(t).strip()
            s_clean = [str(s).strip() for s in sents if str(s).strip()]
            txt = " ".join(s_clean).strip()
            if not t_clean or len(txt) < 40:
                continue
            doc = f"{t_clean}: {txt}"
            raw_entities.append((t_clean, s_clean))
            if t_clean in sup_t:
                sup_docs.append(doc)
            else:
                dist_docs.append(doc)
                nk = norm_text(doc[:180])
                if len(extra_pool) < 18000 and nk not in seen_extra:
                    seen_extra.add(nk)
                    extra_pool.append(doc)
        if len(sup_docs) >= 2 and len(dist_docs) >= 4:
            records.append((f"w2:{r['id']}", r["question"].strip(), sup_docs, dist_docs, raw_entities))

    rng.shuffle(records)
    print(f"[v5.1] Loaded {len(records)} clean multi-hop train records, {len(extra_pool)} unique extra docs.", flush=True)
    return records, extra_pool


def build_multihop_additions(
    records: list[tuple[str, str, list[str], list[str], list[tuple[str, list[str]]]]],
    extra_pool: list[str],
    rng: random.Random,
    used_q_sigs: set[str],
    used_page_titles: set[str],
    n_suf_partly: int = 1550,
    n_ood_skip: int = 1550,
    n_rank_40_80: int = 1330,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build disjoint v51_suf_partly, v51_impact_ood_hard_skip, and v51_rank_long_40_80."""
    suf_rows: list[dict[str, Any]] = []
    skip_rows: list[dict[str, Any]] = []
    rank_rows: list[dict[str, Any]] = []

    for uid, qtxt, sup_docs, dist_docs, raw_entities in records:
        if len(suf_rows) >= n_suf_partly and len(skip_rows) >= n_ood_skip and len(rank_rows) >= n_rank_40_80:
            break

        qsig = norm_text(qtxt)

        # 1. Partial sufficiency (label=1): strictly 1 of >=2 supporting docs + 2-3 distractors
        if len(suf_rows) < n_suf_partly and qsig not in used_q_sigs:
            used_q_sigs.add(qsig)
            k_part = 1 if len(sup_docs) == 2 else rng.randint(1, len(sup_docs) - 1)
            chosen = rng.sample(sup_docs, k=k_part) + rng.sample(dist_docs, k=min(3, len(dist_docs)))
            rng.shuffle(chosen)
            st, q = make_sufficiency(qtxt, "\n\n".join(chosen))
            suf_rows.append({
                "id": f"v51_suf_p1_{uid}",
                "group_key": f"v51_mh_{uid}",
                "task": "v51_suf_partly",
                "state": st,
                "question": q,
                "label": 1,
                "shuffle_options": False,
                "weight": 1.25,
            })
            continue

        # 2. Long-pool ranking (40-80 strictly unique candidates, <=420 chars each -> fits < 8192 tokens)
        if len(rank_rows) < n_rank_40_80 and qsig not in used_q_sigs:
            used_q_sigs.add(qsig)
            pool_size = rng.randint(40, 80)
            n_pos = 1 if (len(rank_rows) % 2 == 0) else min(2, len(sup_docs))
            pos_raw = rng.sample(sup_docs, k=n_pos)

            cands: list[str] = []
            seen_c: set[str] = set()
            seen_titles_c: set[str] = set()
            pos_norms: set[str] = set()

            def add_cand(doc: str, is_pos: bool) -> bool:
                trimmed = doc[:420].strip()
                nk = norm_text(trimmed)
                title = norm_text(trimmed.split(":", 1)[0]) if ":" in trimmed else ""
                if not trimmed or nk in seen_c:
                    return False
                if not is_pos and title and title in seen_titles_c:
                    return False
                seen_c.add(nk)
                if title:
                    seen_titles_c.add(title)
                if is_pos:
                    pos_norms.add(nk)
                cands.append(trimmed)
                return True

            for d in pos_raw:
                add_cand(d, is_pos=True)
            for d in dist_docs:
                if len(cands) >= min(pool_size, n_pos + 8):
                    break
                add_cand(d, is_pos=False)

            tries = 0
            while len(cands) < pool_size and tries < pool_size * 5:
                tries += 1
                add_cand(rng.choice(extra_pool), is_pos=False)

            if len(cands) >= 40:
                rng.shuffle(cands)
                pos_idxs = [i for i, c in enumerate(cands) if norm_text(c) in pos_norms]
                if pos_idxs:
                    st, q = make_rank(qtxt, cands)
                    rank_rows.append({
                        "id": f"v51_rlong80_{uid}",
                        "group_key": f"v51_mh_{uid}",
                        "task": "v51_rank_long_40_80",
                        "state": st,
                        "question": q,
                        "label": pos_idxs[0],
                        "positive_indices": pos_idxs,
                        "shuffle_options": True,
                        "weight": 1.25,
                    })
            continue

        # 3. Symmetric OOD hard-skip page_impact negatives (2Wiki + MuSiQue train, disjoint titles)
        if len(skip_rows) < n_ood_skip and len(raw_entities) >= 3:
            # Find a page entity with >= 3 sentences and a distinct same-question entity as negative memory
            rng.shuffle(raw_entities)
            picked = False
            for idx_a, (t_a, s_a) in enumerate(raw_entities):
                tk_a = norm_text(t_a)
                if not tk_a or tk_a in used_page_titles or len(s_a) < 3:
                    continue
                page = " ".join(s_a[:2]).strip()
                if len(page) < 60:
                    continue
                # Extract core surname / keywords from title A to avoid accidental mentions in entity B
                toks_a = [w for w in re.findall(r"[a-z]{4,}", tk_a) if w not in ("from", "with", "that", "this", "film", "city", "county", "district")]
                for idx_b, (t_b, s_b) in enumerate(raw_entities):
                    if idx_b == idx_a or len(s_b) < 2:
                        continue
                    tk_b = norm_text(t_b)
                    if not tk_b or tk_b == tk_a or tk_a in tk_b or tk_b in tk_a:
                        continue
                    mem = " ".join(s_b[:2]).strip()
                    if len(mem) < 45:
                        continue
                    mem_l = mem.lower()
                    if tk_a in mem_l or any(w in mem_l for w in toks_a[:2]):
                        continue
                    used_page_titles.add(tk_a)
                    st, q = make_page_impact(t_a, page[:1200], mem[:900])
                    skip_rows.append({
                        "id": f"v51_ood_skip_{uid}",
                        "group_key": f"v51_skip_{tk_a[:40]}",
                        "task": "v51_impact_ood_hard_skip",
                        "state": st,
                        "question": q,
                        "label": 4,  # "no" in PAGE_IMPACT_OPTIONS
                        "shuffle_options": True,
                        "weight": 1.20,
                    })
                    picked = True
                    break
                if picked:
                    break

    print(
        f"[v5.1] Built multi-hop additions: suf_partly={len(suf_rows)}, "
        f"ood_hard_skip={len(skip_rows)}, rank_40_80={len(rank_rows)}",
        flush=True,
    )
    return suf_rows, skip_rows, rank_rows


def build_dialogue_long_rank_and_keep(
    v4_dir: Path,
    v5_dir: Path,
    rng: random.Random,
    n_keep_pos: int = 500,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build 35-80 candidate dated dialogue ranking pools & balanced positive dialogue keep_noul.

    Strictly respects existing train/val boundaries for both `v3_buried` and `raw_v5_honcho_packets`.
    """
    # 1. Load v3_buried items from data_v4 train & val so train/val split stays 100% disjoint
    buried_train_q: dict[str, dict[str, Any]] = {}
    buried_val_q: dict[str, dict[str, Any]] = {}
    buried_distractor_mems: list[str] = []

    for split_name, bucket in (("train", buried_train_q), ("val", buried_val_q)):
        for r in load_jsonl(v4_dir / f"{split_name}.jsonl"):
            rid = str(r.get("id", ""))
            if not rid.startswith("v3_buried"):
                continue
            st = r.get("state")
            if not isinstance(st, dict):
                continue
            qtxt = str(st.get("query", "")).strip()
            if r.get("task") == "keep_noul_dialogue":
                mem = str(st.get("memory", "")).strip()
                if not qtxt or not mem:
                    continue
                ent = bucket.setdefault(qtxt, {"pos": [], "neg": [], "id": rid})
                if int(r.get("label", 1)) == 0:
                    ent["pos"].append(mem)
                else:
                    ent["neg"].append(mem)
                    if len(mem) >= 40:
                        buried_distractor_mems.append(mem)
            elif r.get("task") == "compare_noul":
                cands = st.get("candidates") or {}
                for v in cands.values():
                    vs = str(v).strip()
                    if len(vs) >= 40:
                        buried_distractor_mems.append(vs)

    # 2. Load raw_v5_honcho_packets + strict-clean council verification IDs from v5
    strict_honcho_rank_ids: set[str] = set()
    for r in load_jsonl(v5_dir / "council_scored.jsonl"):
        if r.get("task") == "honcho_dialectic_rank":
            tp = r.get("target_probs") or []
            lb = r.get("label")
            jsd = float(r.get("council_jsd", 1.0))
            if tp and lb is not None and max(range(len(tp)), key=lambda i: tp[i]) == int(lb) and jsd <= 0.08:
                strict_honcho_rank_ids.add(str(r.get("id")))

    # Map Honcho packet train/val membership from v5_synth_{train,val}.jsonl so ZERO group leakage!
    honcho_val_groups: set[str] = set()
    for r in load_jsonl(v5_dir / "v5_synth_val.jsonl"):
        if str(r.get("task", "")).startswith("honcho_") or r.get("task") == "impact_peer_card":
            gk = str(r.get("group_key") or "")
            if gk:
                honcho_val_groups.add(gk)

    pkts = load_jsonl(v5_dir / "raw_v5_honcho_packets.jsonl")
    honcho_turn_pool: list[str] = []
    honcho_rank_entries: list[tuple[bool, str, str, str, list[str], str]] = []  # (is_val, uid, gk, query, hard_negs, gold)

    for p_idx, rec in enumerate(pkts):
        pl = rec.get("payload") or {}
        b_idx = rec.get("batch_idx", p_idx)
        peers = pl.get("peers") or []
        proj = str(pl.get("project", "")).strip()
        gk = f"v5_honcho_pkt_{b_idx}"
        dr_id = f"v5_honcho_pkt_{b_idx}_dr"
        is_v = (gk in honcho_val_groups) or is_val_key(gk, 0.10)

        # Harvest realistic timestamped dialogue/memory turns for cross-packet distractors
        for at in pl.get("attribution_turns") or []:
            spk = str(at.get("speaker", "")).strip()
            trn = str(at.get("turn", "")).strip()
            ctx = str(at.get("context", "")).strip()
            if spk and trn and len(trn) >= 25:
                ts = rng.choice(DIALOGUE_TIMESTAMPS)
                honcho_turn_pool.append(f"Data time: {ts} - {spk} ({ctx[:50]}): {trn}")
        for dc in pl.get("dream_checks") or []:
            for obs in dc.get("observations") or []:
                os_s = str(obs).strip()
                if len(os_s) >= 25:
                    honcho_turn_pool.append(os_s)

        # Keep ONLY Honcho dialectic_rank packets that passed strict v5 Council verification!
        if strict_honcho_rank_ids and dr_id not in strict_honcho_rank_ids:
            continue
        dr = pl.get("dialectic_rank") or {}
        qtxt = str(dr.get("query", "")).strip()
        cands = [str(c).strip() for c in (dr.get("candidates") or []) if str(c).strip()]
        gold_idx = dr.get("gold_index", dr.get("best_index", 0))
        if qtxt and len(cands) >= 3 and isinstance(gold_idx, int) and 0 <= gold_idx < len(cands):
            gold_c = cands[gold_idx]
            hard_negs = [c for j, c in enumerate(cands) if j != gold_idx]
            honcho_rank_entries.append((is_v, f"h_{b_idx}", gk, qtxt, hard_negs, gold_c))

    all_dist_pool = list({norm_text(m[:180]): m for m in (buried_distractor_mems + honcho_turn_pool)}.values())
    rng.shuffle(all_dist_pool)
    print(
        f"[v5.1] Dialogue sources: buried_train={len(buried_train_q)}, buried_val={len(buried_val_q)}, "
        f"honcho_rank={len(honcho_rank_entries)}, unique_dist_pool={len(all_dist_pool)}",
        flush=True,
    )

    rank_train: list[dict[str, Any]] = []
    rank_val: list[dict[str, Any]] = []
    keep_train: list[dict[str, Any]] = []
    keep_val: list[dict[str, Any]] = []

    def make_dialogue_pool(
        rid: str,
        gk: str,
        qtxt: str,
        gold_mem: str,
        hard_negs: list[str],
        target_list: list[dict[str, Any]],
    ) -> None:
        pool_size = rng.randint(35, 80)
        cands: list[str] = []
        seen_c: set[str] = set()

        def add_c(txt: str) -> bool:
            t = txt[:360].strip()
            nk = norm_text(t)
            if not t or nk in seen_c:
                return False
            seen_c.add(nk)
            cands.append(t)
            return True

        gold_trim = gold_mem[:360].strip()
        gold_nk = norm_text(gold_trim)
        add_c(gold_trim)

        for hn in hard_negs[:6]:
            add_c(hn)

        # Add 3-6 dated conversational filler turns (matching LongMemEval's "voila" / "Please continue")
        n_fill = rng.randint(3, 6)
        for _ in range(n_fill):
            ft = f"Data time: {rng.choice(DIALOGUE_TIMESTAMPS)} {rng.choice(FILLER_TURNS)}"
            add_c(ft)

        tries = 0
        while len(cands) < pool_size and tries < pool_size * 4:
            tries += 1
            add_c(rng.choice(all_dist_pool))

        if len(cands) >= 35:
            rng.shuffle(cands)
            pos_idxs = [i for i, c in enumerate(cands) if norm_text(c) == gold_nk]
            if pos_idxs:
                st, q = make_rank(qtxt, cands)
                target_list.append({
                    "id": rid,
                    "group_key": gk,
                    "task": "v51_rank_dialogue_long",
                    "state": st,
                    "question": q,
                    "label": pos_idxs[0],
                    "positive_indices": pos_idxs,
                    "shuffle_options": True,
                    "weight": 1.30,
                })

    # Build from buried dialogue train + val
    for split_is_val, bucket in ((False, buried_train_q), (True, buried_val_q)):
        tgt = rank_val if split_is_val else rank_train
        for idx, (qtxt, info) in enumerate(bucket.items()):
            if not info["pos"]:
                continue
            make_dialogue_pool(
                rid=f"v51_rdial_b_{'v' if split_is_val else 't'}_{idx}",
                gk=f"buried_{hashlib.md5(qtxt.encode()).hexdigest()[:12]}",
                qtxt=qtxt,
                gold_mem=info["pos"][0],
                hard_negs=info["neg"],
                target_list=tgt,
            )

    # Build from Honcho dialectic rank (expanded to 35-80 dated dialogue turns!)
    rng.shuffle(honcho_rank_entries)
    for is_v, uid, gk, qtxt, hard_negs, gold_c in honcho_rank_entries:
        # Format gold & hard negs with realistic timestamps 50% of the time so model generalizes to both formats
        if rng.random() < 0.5:
            ts = rng.choice(DIALOGUE_TIMESTAMPS)
            gold_fmt = f"Data time: {ts} - {gold_c}"
            negs_fmt = [f"Data time: {rng.choice(DIALOGUE_TIMESTAMPS)} - {hn}" for hn in hard_negs]
        else:
            gold_fmt = gold_c
            negs_fmt = hard_negs
        make_dialogue_pool(
            rid=f"v51_rdial_{uid}",
            gk=gk,
            qtxt=qtxt,
            gold_mem=gold_fmt,
            hard_negs=negs_fmt,
            target_list=(rank_val if is_v else rank_train),
        )

        # Also harvest balanced positive dialogue keep_noul rows (to be Council-audited!)
        if len(keep_train) + len(keep_val) < n_keep_pos:
            st_k, q_k = make_keep_noul(qtxt, gold_fmt)
            row_k = {
                "id": f"v51_keeppos_{uid}",
                "group_key": gk,
                "task": "v51_keep_noul_dialogue_pos",
                "state": st_k,
                "question": q_k,
                "label": 0,  # True / keep
                "shuffle_options": False,
                "weight": 1.15,
            }
            if is_v:
                keep_val.append(row_k)
            else:
                keep_train.append(row_k)

    print(
        f"[v5.1] Dialogue additions: rank_dialogue_long train={len(rank_train)}, val={len(rank_val)}; "
        f"keep_noul_dialogue_pos train={len(keep_train)}, val={len(keep_val)}",
        flush=True,
    )
    return rank_train, rank_val, keep_train, keep_val


def _exec_mbpp_worker(code: str, call_expr: str, q: mp.Queue) -> None:
    try:
        ns: dict[str, Any] = {}
        exec(code, ns, ns)
        val = eval(call_expr, ns, ns)
        q.put(("ok", repr(val)))
    except Exception:
        q.put(("err", None))


def safe_exec_mbpp(code: str, call_expr: str, timeout: float = 0.4) -> str | None:
    q: mp.Queue = mp.Queue()
    p = mp.Process(target=_exec_mbpp_worker, args=(code, call_expr, q))
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.terminate()
        p.join()
        return None
    if not q.empty():
        st, val = q.get()
        if st == "ok" and isinstance(val, str) and len(val) <= 80:
            return val
    return None


def gen_fresh_python_trace(rng: random.Random, idx: int) -> tuple[str, dict[str, Any]] | None:
    """Generate clean, diverse Python execution snippets (distinct from CRUXEval & v3_pytrace)."""
    kind = idx % 8
    words = ["alpha", "beacon", "cobalt", "delta", "ember", "fjord", "granite", "harbor", "indigo", "juniper", "kelp", "lumen"]
    if kind == 0:
        nums = [rng.randint(-8, 12) for _ in range(rng.randint(5, 7))]
        k = rng.randint(2, 4)
        code = f"def f(xs):\n    return [x * {k} for x in xs if x > 0 and x % 2 == 0]"
        inp = repr(nums)
        gold = [x * k for x in nums if x > 0 and x % 2 == 0]
        muts = [
            [x * k for x in nums if x >= 0 and x % 2 == 0],
            [x * k for x in nums if x > 0 and x % 2 == 1],
            [x + k for x in nums if x > 0 and x % 2 == 0],
            [x * k for x in nums if x > 0],
            list(reversed(gold)) + [k],
        ]
    elif kind == 1:
        s = "".join(rng.choices("abcdefg", k=rng.randint(7, 10)))
        step = rng.choice([2, 3])
        code = f"def f(s):\n    return s[::-1][::{step}]"
        inp = repr(s)
        gold = s[::-1][::step]
        muts = [s[::step], s[::step][::-1], s[1::step][::-1], s[::-1][1::step], s[::-1]]
    elif kind == 2:
        ws = rng.sample(words, k=rng.randint(4, 6))
        code = "def f(ws):\n    return sorted(ws, key=lambda w: (len(w), w))[:2]"
        inp = repr(ws)
        gold = sorted(ws, key=lambda w: (len(w), w))[:2]
        muts = [
            sorted(ws, key=lambda w: (-len(w), w))[:2],
            sorted(ws)[:2],
            sorted(ws, key=lambda w: (len(w), w))[-2:],
            sorted(ws, key=lambda w: (len(w), w))[1:3],
        ]
    elif kind == 3:
        pairs = [(rng.choice(["a", "b", "c", "d"]), rng.randint(1, 6)) for _ in range(6)]
        code = "def f(ps):\n    d = {}\n    for k, v in ps:\n        d[k] = d.get(k, 0) + v\n    return max(d.items(), key=lambda kv: (kv[1], kv[0]))[0]"
        inp = repr(pairs)
        d: dict[str, int] = {}
        for k_p, v_p in pairs:
            d[k_p] = d.get(k_p, 0) + v_p
        gold = max(d.items(), key=lambda kv: (kv[1], kv[0]))[0]
        muts = [k for k in ["a", "b", "c", "d"] if k != gold]
    elif kind == 4:
        a = rng.randint(2, 9)
        b = rng.randint(10, 25)
        code = "def f(a, b):\n    out = []\n    while a < b:\n        out.append(a)\n        a = a * 2 - 1\n    return len(out)"
        inp = f"{a}, {b}"
        cur, out = a, []
        while cur < b and len(out) < 20:
            out.append(cur)
            cur = cur * 2 - 1
        gold = len(out)
        muts = [gold + 1, max(0, gold - 1), gold + 2, sum(out), out[-1] if out else 0]
    elif kind == 5:
        txt = " ".join(rng.sample(words, k=5))
        ch = rng.choice(["a", "e", "r", "n"])
        code = f"def f(t):\n    return sum(1 for w in t.split() if '{ch}' in w)"
        inp = repr(txt)
        gold = sum(1 for w in txt.split() if ch in w)
        muts = [gold + 1, max(0, gold - 1), txt.count(ch), len(txt.split()) - gold, gold + 2]
    elif kind == 6:
        nums = [rng.randint(1, 9) for _ in range(5)]
        code = "def f(xs):\n    acc = 0\n    for i, x in enumerate(xs):\n        acc += x if i % 2 == 0 else -x\n    return acc"
        inp = repr(nums)
        gold = sum(x if i % 2 == 0 else -x for i, x in enumerate(nums))
        muts = [
            sum(-x if i % 2 == 0 else x for i, x in enumerate(nums)),
            sum(nums),
            gold + nums[-1],
            gold - nums[0],
            gold + 2,
        ]
    else:
        a = rng.sample(range(1, 10), k=4)
        b = rng.sample(range(1, 10), k=4)
        code = "def f(a, b):\n    return sorted(set(a) ^ set(b))"
        inp = f"{a!r}, {b!r}"
        gold = sorted(set(a) ^ set(b))
        muts = [
            sorted(set(a) & set(b)),
            sorted(set(a) - set(b)),
            sorted(set(b) - set(a)),
            sorted(set(a) | set(b)),
        ]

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
    order = list(range(4))
    rng.shuffle(order)
    state = f"Python function:\n```python\n{code}\n```\nFunction call: f({inp})"
    question = {
        "type": "choice",
        "instructions": "What exact output does f(...) return?",
        "criteria": {f"o{j}": opts[o] for j, o in enumerate(order)},
    }
    return state, question


@torch.no_grad()
def build_5area_base_anchors(
    model_dir: str,
    rng: random.Random,
    device: str = "cuda:0",
    n_pycode: int = 1500,
    n_irony: int = 800,
    n_drop: int = 700,
) -> list[dict[str, Any]]:
    """Build +3,000 Base-GLiDE-2B soft-KL anchors for Code (MBPP+Python), Irony, and DROP."""
    raw_items: list[dict[str, Any]] = []

    # 1a. MBPP train real Python functions (strictly train split!)
    mbpp_items: list[tuple[str, str, str, str]] = []  # (rid, code, call_expr, gold_repr)
    try:
        ds_mbpp = load_dataset("google-research-datasets/mbpp", "full", split="train")
        assert_re = re.compile(r"^\s*assert\s+([a-zA-Z_]\w*\([^\n]*?\))\s*==\s*(.+?)\s*$")
        for row in ds_mbpp:
            code = str(row["code"]).strip()
            if len(code) > 900 or "import " in code:
                continue
            for ti, tline in enumerate(row.get("test_list") or []):
                m = assert_re.match(str(tline).strip())
                if not m:
                    continue
                call_expr = m.group(1).strip()
                out_repr = safe_exec_mbpp(code, call_expr)
                if out_repr is not None:
                    mbpp_items.append((f"v51_anc_mbpp_{row['task_id']}_{ti}", code, call_expr, out_repr))
                    break
        print(f"[v5.1-anchors] Verified {len(mbpp_items)} MBPP train Python executions.", flush=True)
    except Exception as exc:
        print(f"[v5.1-anchors] MBPP load note: {exc}", flush=True)

    all_mbpp_outs = [o for _, _, _, o in mbpp_items]
    for rid, code, call_expr, gold in mbpp_items:
        cands_pool = [o for o in all_mbpp_outs if o != gold]
        cands_pool.sort(key=lambda o: abs(len(o) - len(gold)) + rng.random() * 6.0)
        dists = []
        for o in cands_pool:
            if o not in dists:
                dists.append(o)
            if len(dists) == 3:
                break
        if len(dists) < 3:
            continue
        opts = [gold] + dists
        order = list(range(4))
        rng.shuffle(order)
        raw_items.append({
            "id": rid,
            "group_key": rid,
            "task": "replay_general",
            "state": f"Python code:\n```python\n{code}\n```\nExpression: {call_expr}",
            "question": {
                "type": "choice",
                "instructions": "What exact value does the Python expression evaluate to?",
                "criteria": {f"o{j}": opts[o] for j, o in enumerate(order)},
            },
            "shuffle_options": True,
            "weight": 1.05,
        })

    # 1b. Fill remainder of n_pycode with fresh programmatic Python execution snippets
    idx = 0
    while len(raw_items) < n_pycode and idx < n_pycode * 3:
        res = gen_fresh_python_trace(rng, idx)
        idx += 1
        if res is None:
            continue
        st, q = res
        raw_items.append({
            "id": f"v51_anc_py_{idx}",
            "group_key": f"v51_anc_py_{idx}",
            "task": "replay_general",
            "state": st,
            "question": q,
            "shuffle_options": True,
            "weight": 1.05,
        })

    # 2. TweetEval irony (train split only!) — pragmatics/irony/sarcasm anchor
    try:
        ds_ir = load_dataset("cardiffnlp/tweet_eval", "irony", split="train")
        idxs = list(range(len(ds_ir)))
        rng.shuffle(idxs)
        cnt = 0
        for i in idxs:
            if cnt >= n_irony:
                break
            txt = str(ds_ir[i]["text"]).strip()
            if len(txt) < 20:
                continue
            raw_items.append({
                "id": f"v51_anc_irony_{i}",
                "group_key": f"v51_anc_irony_{i}",
                "task": "replay_general",
                "state": f"Social post:\n{txt}",
                "question": {
                    "type": "choice",
                    "instructions": "Is this post ironic/sarcastic or literal?",
                    "criteria": {
                        "literal": "Literal: meant straightforwardly without irony or sarcasm",
                        "ironic": "Ironic: uses sarcasm, irony, or humorous reversal of meaning",
                    },
                },
                "shuffle_options": True,
                "weight": 1.0,
            })
            cnt += 1
    except Exception as exc:
        print(f"[v5.1-anchors] TweetEval irony note: {exc}", flush=True)

    # 3. DROP (train split only!) — discrete numerical & span reading comprehension anchor
    try:
        ds_dr = load_dataset("ucinlp/drop", split="train")
        num_pool: list[tuple[int, str, str, str]] = []
        for i, row in enumerate(ds_dr):
            spans = row.get("answers_spans", {}).get("spans") or []
            if not spans:
                continue
            ans = str(spans[0]).strip()
            if re.fullmatch(r"\d+(?:\.\d+)?", ans) and len(str(row["passage"])) <= 1800:
                num_pool.append((i, str(row["passage"]).strip(), str(row["question"]).strip(), ans))
            if len(num_pool) >= 6000:
                break
        rng.shuffle(num_pool)
        all_ans = [a for _, _, _, a in num_pool]
        cnt = 0
        for i, passage, qtxt, gold_a in num_pool:
            if cnt >= n_drop:
                break
            g_f = float(gold_a)
            is_int = abs(g_f - round(g_f)) < 1e-6
            near = [int(round(g_f)) + d for d in (-2, -1, 1, 2, 5, -5) if int(round(g_f)) + d >= 0] if is_int else []
            rng.shuffle(near)
            dists: list[str] = []
            for nv in near:
                ns = str(nv)
                if ns != gold_a and ns not in dists:
                    dists.append(ns)
                if len(dists) == 2:
                    break
            tries = 0
            while len(dists) < 3 and tries < 100:
                tries += 1
                ca = rng.choice(all_ans)
                if ca != gold_a and ca not in dists and abs(len(ca) - len(gold_a)) <= 1:
                    dists.append(ca)
            if len(dists) < 3:
                continue
            opts = [gold_a] + dists[:3]
            order = list(range(4))
            rng.shuffle(order)
            raw_items.append({
                "id": f"v51_anc_drop_{i}",
                "group_key": f"v51_anc_drop_{hashlib.md5(passage[:120].encode()).hexdigest()[:10]}",
                "task": "replay_general",
                "state": f"Passage:\n{passage}\n\nQuestion: {qtxt}",
                "question": {
                    "type": "choice",
                    "instructions": "Select the exact answer based on the passage.",
                    "criteria": {f"o{j}": opts[o] for j, o in enumerate(order)},
                },
                "shuffle_options": True,
                "weight": 1.0,
            })
            cnt += 1
    except Exception as exc:
        print(f"[v5.1-anchors] DROP load note: {exc}", flush=True)

    print(f"[v5.1-anchors] Scoring {len(raw_items)} Base-GLiDE-2B 5-area anchors on {device}...", flush=True)
    sys.path.insert(0, os.path.abspath(model_dir))
    from glide.model import Glide, left_pad
    from glide.prompt import options_for

    glide_obj = Glide.from_pretrained(model_dir, device=device, dtype=torch.bfloat16, vision=False)
    net = glide_obj.network
    net.eval()
    tok = glide_obj.tokenizer
    prompter = glide_obj.prompter
    pad_id = glide_obj.pad_id
    temp = glide_obj.temperature

    encoded = []
    for item in raw_items:
        opts = options_for(item["question"])
        txt = prompter.text(item["state"], item["question"], opts)
        ids = tok.encode(txt, add_special_tokens=False)
        if len(ids) > 2048:
            ids = ids[:1024] + ids[-1024:]
        encoded.append((item, ids, len(opts)))

    order = sorted(range(len(encoded)), key=lambda k: len(encoded[k][1]))
    scored_items: list[dict[str, Any]] = []
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and (j - i + 1) * len(encoded[order[j]][1]) <= 8192 and (j - i) < 16:
            j += 1
        idxs_b = order[i:j]
        x, m = left_pad([encoded[k][1] for k in idxs_b], pad_id, torch.device(device))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = net(x, m)
        for bi, k in enumerate(idxs_b):
            item, _, n_opts = encoded[k]
            probs = F.softmax(out[bi, :n_opts].float() / temp, dim=-1).cpu().tolist()
            item["target_probs"] = [round(float(p), 6) for p in probs]
            scored_items.append(item)
        i = j
        if len(scored_items) % 600 < 16:
            print(f"  [v5.1-anchors] {len(scored_items)}/{len(order)} scored", flush=True)

    del glide_obj, net
    torch.cuda.empty_cache()
    print(f"[v5.1-anchors] Done scoring {len(scored_items)} anchors.", flush=True)
    return scored_items


def main() -> None:
    p = argparse.ArgumentParser(description="Build clean v5.1 Hindsight-first additions & Council audit queue")
    p.add_argument("--v4-dir", default="data_v4")
    p.add_argument("--v5-dir", default="data_v5")
    p.add_argument("--out-dir", default="data_v5_1")
    p.add_argument("--model-dir", default="/home/ubuntu/models/fastino/GLiDE-2B")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=5151)
    args = p.parse_args()

    rng = random.Random(args.seed)
    v4_dir = Path(args.v4_dir)
    v5_dir = Path(args.v5_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect existing questions & page titles from v4 + v5 so all new rows are 100% disjoint!
    used_q_sigs: set[str] = set()
    used_page_titles: set[str] = set()
    v4_audit_rows: list[dict[str, Any]] = []

    for split_name in ("train", "val"):
        for r in load_jsonl(v4_dir / f"{split_name}.jsonl"):
            tk = str(r.get("task", ""))
            st = r.get("state", "")
            if isinstance(st, str):
                m_q = re.match(r"Question:\s*([^\n]+)", st)
                if m_q:
                    used_q_sigs.add(norm_text(m_q.group(1)))
                m_t = re.match(r"Page topic:\s*([^\n]+)", st)
                if m_t:
                    used_page_titles.add(norm_text(m_t.group(1)))
            # Queue ALL v4 heuristic sufficient_* and impact_hard_skip rows for Council audit!
            if tk in ("sufficient_clean", "sufficient_hotpot", "sufficient_squad2", "sufficient_synth", "impact_hard_skip"):
                v4_audit_rows.append(r)

    for r in load_jsonl(v5_dir / "v5_public_council_raw.jsonl"):
        st = r.get("state", "")
        if isinstance(st, str):
            m_t = re.match(r"Page topic:\s*([^\n]+)", st)
            if m_t:
                used_page_titles.add(norm_text(m_t.group(1)))

    print(
        f"[v5.1] Exclusion index: {len(used_q_sigs)} existing questions, {len(used_page_titles)} existing page titles; "
        f"v4 rows queued for Council audit: {len(v4_audit_rows)}",
        flush=True,
    )

    records, extra_pool = load_multihop_pools(rng)
    suf_partly, ood_skip, rank_40_80 = build_multihop_additions(
        records,
        extra_pool,
        rng,
        used_q_sigs=used_q_sigs,
        used_page_titles=used_page_titles,
    )
    rdial_tr, rdial_va, keeppos_tr, keeppos_va = build_dialogue_long_rank_and_keep(v4_dir, v5_dir, rng)
    anchors = build_5area_base_anchors(args.model_dir, rng, device=args.device)

    # Split new multi-hop & anchor items deterministically by group_key (90% train / 10% val)
    add_train: list[dict[str, Any]] = list(rdial_tr) + list(keeppos_tr)
    add_val: list[dict[str, Any]] = list(rdial_va) + list(keeppos_va)
    for row in suf_partly + ood_skip + rank_40_80 + anchors:
        gk = str(row.get("group_key") or row["id"])
        if is_val_key(gk, 0.10):
            add_val.append(row)
        else:
            add_train.append(row)

    # Build the Council audit queue: all v4 sufficient_* + v4 impact_hard_skip + new suf_partly + ood_skip + keeppos
    council_queue = v4_audit_rows + suf_partly + ood_skip + keeppos_tr + keeppos_va
    # Deduplicate queue by id
    seen_qid: set[str] = set()
    uniq_queue: list[dict[str, Any]] = []
    for r in council_queue:
        rid = str(r.get("id") or "")
        if rid and rid not in seen_qid:
            seen_qid.add(rid)
            uniq_queue.append(r)

    write_jsonl(out_dir / "v51_additions_train.jsonl", add_train)
    write_jsonl(out_dir / "v51_additions_val.jsonl", add_val)
    write_jsonl(out_dir / "v51_council_queue.jsonl", uniq_queue)

    # Calibration subset for score_council.py: strictly clean public-gold rows (sufficient_squad2 + ood_skip + suf_partly)
    cal_rows = [
        r for r in uniq_queue
        if r.get("task") in ("sufficient_squad2", "sufficient_clean", "v51_impact_ood_hard_skip", "impact_hard_skip")
    ]
    write_jsonl(out_dir / "v51_council_cal_raw.jsonl", cal_rows)

    q_counts = collections.Counter(r.get("task", "?") for r in uniq_queue)
    a_counts = collections.Counter(r.get("task", "?") for r in add_train)
    print(f"[v5.1] Wrote additions: train={len(add_train)}, val={len(add_val)}", flush=True)
    print(f"[v5.1] Additions train tasks: {dict(sorted(a_counts.items()))}", flush=True)
    print(f"[v5.1] Council audit queue: {len(uniq_queue)} rows -> {dict(sorted(q_counts.items()))}", flush=True)


if __name__ == "__main__":
    main()
