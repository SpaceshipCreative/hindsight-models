"""Build the deterministic public & Base-GLiDE soft-KL anchor expansion for GLiDE-2B v5.

Strictly train-split-only public sources (ZERO overlap with LoCoMo, LongMemEval, Dialogue NLI,
SQuAD 2.0 dev, HotpotQA dev, 2WikiMultihopQA val, ANLI dev/test, GSM8K test, MMLU-Pro test,
CRUXEval test, WinoGrande val, HellaSwag val, BoolQ val, BANKING77 test, SciQ test, When2Call,
New Yorker Caption val, or the held-out Honcho suite):

1. +2,000 Hindsight OOD additive positive `page_impact` items (2Wiki train + MuSiQue train)
   to fix v4's over-skipping dip (`ood_new_facts_caught: 88.0%` -> target `97-99%`).
2. +3,500 additional disjoint `anli_direct_nli` items (`facebook/anli` train_r1/r2/r3)
   skipping IDs already present in `data_v4` (attacks v4's `ANLI_r2` -6.0 pt regression).
3. +1,400 `v5_quant_gsm8k_train` 4-way/6-way quantitative choice items (`openai/gsm8k` train only,
   size-matched numeric distractors; attacks v4's `GSM8K` -2.5 pt regression).
4. +9,000 additional Base-GLiDE soft-KL anchor replay items (pushing `replay_general` from ~6K -> ~15K)
   scored locally with Base `fastino/GLiDE-2B` across CommonsenseQA, RACE, SNLI, MNLI, OpenBookQA,
   ARC-Challenge, and AG News train splits.

Also writes `v5_public_council_raw.jsonl` containing buckets (1)-(3) so the Option-B System-1
Council (`score_council.py`) can replace hard labels with calibrated multi-teacher soft-KL targets.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_dataset

from prompts import make_page_impact


def load_jsonl(path: Path) -> list[dict[str, Any]]:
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


def parse_gsm8k_num(answer_str: str) -> str:
    m = re.search(r"####\s*([^\n]+)", answer_str)
    s = m.group(1).strip() if m else answer_str.strip().splitlines()[-1].strip()
    return s.replace(",", "")


def build_ood_additive_positives(
    rng: random.Random,
    existing_ids: set[str],
    n_total: int = 2000,
) -> list[dict[str, Any]]:
    """Build OOD additive positive page-impact items from 2Wiki train + MuSiQue train."""
    rows: list[dict[str, Any]] = []
    seen_titles: set[str] = set()

    # 1. 2WikiMultihopQA train: split multi-sentence supporting entity articles into page stub + additive follow-up
    ds_2w = load_dataset("framolfese/2WikiMultihopQA", split="train")
    idxs = list(range(len(ds_2w)))
    rng.shuffle(idxs)
    for i in idxs:
        if len(rows) >= n_total // 2:
            break
        rid = f"v5_ood_pos_2w_{i}"
        if rid in existing_ids:
            continue
        ex = ds_2w[i]
        ctx = ex.get("context", {})
        titles = ctx.get("title", [])
        sents_list = ctx.get("sentences", [])
        for t, sents in zip(titles, sents_list):
            t_clean = str(t).strip()
            if not t_clean or t_clean.lower() in seen_titles or len(sents) < 4:
                continue
            page = " ".join(s.strip() for s in sents[:2])
            mem = " ".join(s.strip() for s in sents[2:4])
            if len(page) < 60 or len(mem) < 45:
                continue
            seen_titles.add(t_clean.lower())
            st, q = make_page_impact(t_clean, page[:1200], mem[:900])
            rows.append({
                "id": rid,
                "group_key": f"2w_{t_clean.lower()}",
                "task": "impact_ood_pos",
                "state": st,
                "question": q,
                "label": 0,  # "yes" in PAGE_IMPACT_OPTIONS
                "shuffle_options": True,
                "weight": 1.20,
            })
            break

    # 2. MuSiQue train: split longer supporting paragraphs into existing page + additive sentences
    ds_mq = load_dataset("dgslibisey/MuSiQue", split="train")
    idxs2 = list(range(len(ds_mq)))
    rng.shuffle(idxs2)
    sent_split = re.compile(r"(?<=[.!?])\s+")
    for i in idxs2:
        if len(rows) >= n_total:
            break
        rid = f"v5_ood_pos_mq_{i}"
        if rid in existing_ids:
            continue
        ex = ds_mq[i]
        paras = [p for p in ex.get("paragraphs", []) if p.get("is_supporting")]
        rng.shuffle(paras)
        for p in paras:
            t_clean = str(p.get("title", "")).strip()
            text = str(p.get("paragraph_text", "")).strip()
            if not t_clean or t_clean.lower() in seen_titles:
                continue
            sents = [s.strip() for s in sent_split.split(text) if len(s.strip()) >= 20]
            if len(sents) < 4:
                continue
            cut = min(2, len(sents) // 2)
            page = " ".join(sents[:cut])
            mem = " ".join(sents[cut : cut + 2])
            if len(page) < 60 or len(mem) < 45:
                continue
            seen_titles.add(t_clean.lower())
            st, q = make_page_impact(t_clean, page[:1200], mem[:900])
            rows.append({
                "id": rid,
                "group_key": f"mq_{t_clean.lower()}",
                "task": "impact_ood_pos",
                "state": st,
                "question": q,
                "label": 0,  # "yes"
                "shuffle_options": True,
                "weight": 1.20,
            })
            break

    print(f"[v5-public] Built {len(rows)} OOD additive positive page_impact rows.", flush=True)
    return rows


def build_extra_anli(
    rng: random.Random,
    existing_ids: set[str],
    existing_states: set[str],
    n_total: int = 3500,
) -> list[dict[str, Any]]:
    """Expand disjoint ANLI train_r1/r2/r3 direct 3-way NLI rows (skipping anything in data_v4)."""
    rows: list[dict[str, Any]] = []
    # Emphasize r2 (hardest adversarial round) & r3
    quotas = [("train_r1", 900), ("train_r2", 1400), ("train_r3", 1200)]
    for split_name, quota in quotas:
        ds = load_dataset("facebook/anli", split=split_name)
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        by_lbl: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
        per_lbl = quota // 3 + 2
        for i in idxs:
            if all(len(v) >= per_lbl for v in by_lbl.values()):
                break
            ex = ds[i]
            lbl = int(ex["label"])
            if lbl not in (0, 1, 2) or len(by_lbl[lbl]) >= per_lbl:
                continue
            uid = ex.get("uid", f"{split_name}_{i}")
            rid = f"v5_anli_{split_name}_{uid}"
            state = f"Premise:\n{str(ex['premise']).strip()}\n\nHypothesis:\n{str(ex['hypothesis']).strip()}"
            sh = hashlib.md5(state.encode("utf-8")).hexdigest()
            if rid in existing_ids or sh in existing_states:
                continue
            existing_states.add(sh)
            by_lbl[lbl].append({
                "id": rid,
                "group_key": f"anli_{uid}",
                "task": "anli_direct_nli",
                "state": state,
                "question": {
                    "type": "choice",
                    "instructions": (
                        "Based strictly on the Premise, determine the relationship of the Hypothesis: "
                        "does the Premise entail it, contradict it, or leave it neither entailed nor contradicted?"
                    ),
                    "criteria": {
                        "entailment": "Entailment: the Hypothesis logically follows from the Premise",
                        "neutral": "Neutral: the Premise neither proves nor contradicts the Hypothesis",
                        "contradiction": "Contradiction: the Hypothesis conflicts with or is ruled out by the Premise",
                    },
                },
                "label": lbl,
                "shuffle_options": True,
                "weight": 1.15,
            })
        for v in by_lbl.values():
            rows.extend(v[: quota // 3])

    rng.shuffle(rows)
    rows = rows[:n_total]
    print(f"[v5-public] Built {len(rows)} extra disjoint ANLI train rows.", flush=True)
    return rows


def build_gsm8k_train_choice(
    rng: random.Random,
    existing_ids: set[str],
    n_total: int = 1400,
) -> list[dict[str, Any]]:
    """Build 4-way & 6-way quantitative choice items strictly from openai/gsm8k TRAIN split."""
    ds = load_dataset("openai/gsm8k", "main", split="train")
    pool: list[tuple[int, str, str, float]] = []
    for i, ex in enumerate(ds):
        num_s = parse_gsm8k_num(ex["answer"])
        try:
            num_f = float(num_s)
        except ValueError:
            continue
        pool.append((i, str(ex["question"]).strip(), num_s, num_f))

    all_nums = [(s, f) for _, _, s, f in pool]
    rng.shuffle(pool)
    rows: list[dict[str, Any]] = []
    for i, q_txt, gold_s, gold_f in pool:
        if len(rows) >= n_total:
            break
        rid = f"v5_gsm8k_tr_{i}"
        if rid in existing_ids:
            continue
        n_opts = 4 if (len(rows) % 3 != 0) else 6
        # Mix plausible arithmetic near-misses + size-matched train numbers
        dists: list[str] = []
        is_int = abs(gold_f - round(gold_f)) < 1e-6
        near_cands: list[float] = []
        if is_int and abs(gold_f) >= 2:
            g_int = int(round(gold_f))
            near_cands = [
                g_int + 1, g_int - 1, g_int + 2, g_int * 2, max(0, g_int // 2),
                int(round(g_int * 1.5)), g_int + 10, max(1, g_int - 10),
            ]
        rng.shuffle(near_cands)
        for nc in near_cands:
            s_nc = str(int(nc)) if is_int else f"{nc:.2f}"
            if s_nc != gold_s and s_nc not in dists and nc >= 0:
                dists.append(s_nc)
            if len(dists) >= (n_opts - 1) // 2 + 1:
                break
        # Fill remaining distractors with same-magnitude numbers from other train items
        tries = 0
        while len(dists) < n_opts - 1 and tries < 200:
            tries += 1
            cand_s, cand_f = rng.choice(all_nums)
            if cand_s == gold_s or cand_s in dists:
                continue
            if abs(len(cand_s) - len(gold_s)) <= 1 and cand_f >= 0:
                dists.append(cand_s)
        if len(dists) < n_opts - 1:
            continue
        opts = [gold_s] + dists[: n_opts - 1]
        order = list(range(n_opts))
        rng.shuffle(order)
        rows.append({
            "id": rid,
            "group_key": f"gsm8k_tr_{i}",
            "task": "v5_quant_gsm8k_train",
            "state": f"Math word problem:\n{q_txt}",
            "question": {
                "type": "choice",
                "instructions": "Select the exact numerical answer to the math problem.",
                "criteria": {f"o{j}": opts[o] for j, o in enumerate(order)},
            },
            "label": order.index(0),
            "shuffle_options": True,
            "weight": 1.05,
        })

    print(f"[v5-public] Built {len(rows)} GSM8K train-only quantitative choice rows.", flush=True)
    return rows


@torch.no_grad()
def build_extra_base_anchors(
    model_dir: str,
    rng: random.Random,
    existing_ids: set[str],
    existing_states: set[str],
    device: str = "cuda:0",
    n_total: int = 9000,
) -> list[dict[str, Any]]:
    """Build +9,000 Base-GLiDE soft-KL anchor replay rows from strictly train-only public splits."""
    raw_items: list[dict[str, Any]] = []

    def add_item(rid: str, group_key: str, state: str, question: dict[str, Any]) -> bool:
        sh = hashlib.md5(state.encode("utf-8")).hexdigest()
        if rid in existing_ids or sh in existing_states:
            return False
        existing_states.add(sh)
        raw_items.append({
            "id": rid,
            "group_key": group_key,
            "task": "replay_general",
            "state": state,
            "question": question,
            "shuffle_options": True,
            "weight": 1.0,
        })
        return True

    # 1. CommonsenseQA train (~1,800)
    csqa = load_dataset("tau/commonsense_qa", split="train")
    idxs = list(range(len(csqa)))
    rng.shuffle(idxs)
    cnt = 0
    for i in idxs:
        if cnt >= 1800:
            break
        row = csqa[i]
        texts = row["choices"]["text"]
        if len(texts) < 2:
            continue
        ok = add_item(
            f"v5_anchor_csqa_{i}",
            f"csqa_{i}",
            f"Question: {row['question']}",
            {
                "type": "choice",
                "instructions": "Select the most sensible answer to the question.",
                "criteria": {f"o{k}": t for k, t in enumerate(texts)},
            },
        )
        cnt += int(ok)

    # 2. RACE all/train (~2,200, concise passages <= 2200 chars)
    race = load_dataset("ehovy/race", "all", split="train")
    idxs = list(range(len(race)))
    rng.shuffle(idxs)
    cnt = 0
    for i in idxs:
        if cnt >= 2200:
            break
        row = race[i]
        art = str(row["article"]).strip()
        opts = row["options"]
        if len(art) > 2200 or len(opts) < 2:
            continue
        ok = add_item(
            f"v5_anchor_race_{i}",
            f"race_{hashlib.md5(art[:160].encode()).hexdigest()[:10]}",
            f"Passage:\n{art}\n\nQuestion: {row['question']}",
            {
                "type": "choice",
                "instructions": "Choose the best answer based on the passage.",
                "criteria": {f"o{k}": o for k, o in enumerate(opts)},
            },
        )
        cnt += int(ok)

    # 3. SNLI train (~1,400)
    snli = load_dataset("stanfordnlp/snli", split="train")
    idxs = list(range(len(snli)))
    rng.shuffle(idxs)
    cnt = 0
    for i in idxs:
        if cnt >= 1400:
            break
        row = snli[i]
        if int(row["label"]) not in (0, 1, 2):
            continue
        ok = add_item(
            f"v5_anchor_snli_{i}",
            f"snli_{i}",
            f"Premise: {row['premise']}\n\nHypothesis: {row['hypothesis']}",
            {
                "type": "choice",
                "instructions": "Does the premise entail, contradict, or stay neutral toward the hypothesis?",
                "criteria": {
                    "entailment": "Entailment",
                    "neutral": "Neutral",
                    "contradiction": "Contradiction",
                },
            },
        )
        cnt += int(ok)

    # 4. MultiNLI train (~1,400)
    try:
        mnli = load_dataset("nyu-mll/multi_nli", split="train")
        idxs = list(range(len(mnli)))
        rng.shuffle(idxs)
        cnt = 0
        for i in idxs:
            if cnt >= 1400:
                break
            row = mnli[i]
            if int(row["label"]) not in (0, 1, 2):
                continue
            ok = add_item(
                f"v5_anchor_mnli_{i}",
                f"mnli_{i}",
                f"Genre: {row.get('genre', 'general')}\nPremise: {row['premise']}\n\nHypothesis: {row['hypothesis']}",
                {
                    "type": "choice",
                    "instructions": "Classify the NLI relationship between Premise and Hypothesis.",
                    "criteria": {
                        "entailment": "Entailment",
                        "neutral": "Neutral",
                        "contradiction": "Contradiction",
                    },
                },
            )
            cnt += int(ok)
    except Exception as exc:
        print(f"[v5-anchors] Skipping MNLI ({exc})", flush=True)

    # 5. OpenBookQA train (~1,200)
    try:
        obqa = load_dataset("allenai/openbookqa", "main", split="train")
        idxs = list(range(len(obqa)))
        rng.shuffle(idxs)
        cnt = 0
        for i in idxs:
            if cnt >= 1200:
                break
            row = obqa[i]
            texts = row["choices"]["text"]
            if len(texts) < 2:
                continue
            ok = add_item(
                f"v5_anchor_obqa_{i}",
                f"obqa_{i}",
                f"Science question: {row['question_stem']}",
                {
                    "type": "choice",
                    "instructions": "Select the scientifically accurate completion.",
                    "criteria": {f"o{k}": t for k, t in enumerate(texts)},
                },
            )
            cnt += int(ok)
    except Exception as exc:
        print(f"[v5-anchors] Skipping OpenBookQA ({exc})", flush=True)

    # 6. ARC-Challenge train (~1,000)
    try:
        arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train")
        idxs = list(range(len(arc)))
        rng.shuffle(idxs)
        cnt = 0
        for i in idxs:
            if cnt >= 1000:
                break
            row = arc[i]
            texts = row["choices"]["text"]
            if len(texts) < 2:
                continue
            ok = add_item(
                f"v5_anchor_arc_{i}",
                f"arc_{i}",
                f"Question: {row['question']}",
                {
                    "type": "choice",
                    "instructions": "Choose the correct answer.",
                    "criteria": {f"o{k}": t for k, t in enumerate(texts)},
                },
            )
            cnt += int(ok)
    except Exception as exc:
        print(f"[v5-anchors] Skipping ARC-Challenge ({exc})", flush=True)

    rng.shuffle(raw_items)
    raw_items = raw_items[:n_total]

    print(f"[v5-anchors] Scoring {len(raw_items)} Base-GLiDE anchor items on {device}...", flush=True)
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
        if len(scored_items) % 1000 < 16:
            print(f"  [v5-anchors] {len(scored_items)}/{len(order)} scored", flush=True)

    del glide_obj, net
    torch.cuda.empty_cache()
    print(f"[v5-anchors] Done scoring {len(scored_items)} Base-GLiDE anchor rows.", flush=True)
    return scored_items


def main() -> None:
    p = argparse.ArgumentParser(description="Build v5 public additions + 9K Base-GLiDE anchor replay")
    p.add_argument("--v4-dir", default="data_v4")
    p.add_argument("--out-dir", default="data_v5")
    p.add_argument("--model-dir", default="/home/ubuntu/models/fastino/GLiDE-2B")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--n-ood-pos", type=int, default=2000)
    p.add_argument("--n-anli", type=int, default=3500)
    p.add_argument("--n-gsm8k", type=int, default=1400)
    p.add_argument("--n-anchors", type=int, default=9000)
    p.add_argument("--seed", type=int, default=5051)
    args = p.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    existing_ids: set[str] = set()
    existing_states: set[str] = set()
    v4_dir = Path(args.v4_dir)
    for fn in ("train.jsonl", "val.jsonl"):
        fp = v4_dir / fn
        if fp.exists():
            for r in load_jsonl(fp):
                if r.get("id"):
                    existing_ids.add(str(r["id"]))
                st = r.get("state")
                st_str = st if isinstance(st, str) else json.dumps(st, sort_keys=True, ensure_ascii=False)
                existing_states.add(hashlib.md5(st_str.encode("utf-8")).hexdigest())
    print(f"[v5-public] Loaded {len(existing_ids)} existing IDs / {len(existing_states)} states from {v4_dir}.", flush=True)

    ood_pos = build_ood_additive_positives(rng, existing_ids, n_total=args.n_ood_pos)
    anli_extra = build_extra_anli(rng, existing_ids, existing_states, n_total=args.n_anli)
    gsm_extra = build_gsm8k_train_choice(rng, existing_ids, n_total=args.n_gsm8k)
    council_candidates = ood_pos + anli_extra + gsm_extra

    anchors = build_extra_base_anchors(
        args.model_dir,
        rng,
        existing_ids=existing_ids,
        existing_states=existing_states,
        device=args.device,
        n_total=args.n_anchors,
    )

    # Split deterministically by group_key (90% train / 10% val)
    pub_train, pub_val = [], []
    for row in council_candidates + anchors:
        gk = str(row.get("group_key") or row["id"])
        if is_val_key(gk, 0.10):
            pub_val.append(row)
        else:
            pub_train.append(row)

    write_jsonl(out_dir / "v5_public_council_raw.jsonl", council_candidates)
    write_jsonl(out_dir / "v5_public_train.jsonl", pub_train)
    write_jsonl(out_dir / "v5_public_val.jsonl", pub_val)

    stats = collections.Counter(r["task"] for r in pub_train + pub_val)
    print(
        f"[v5-public] Done! train={len(pub_train)}, val={len(pub_val)}, "
        f"council_raw={len(council_candidates)}, tasks={dict(sorted(stats.items()))}",
        flush=True,
    )


if __name__ == "__main__":
    main()
