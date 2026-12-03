"""Build zero-contamination public train-split-only datasets + base-GLiDE anchor replay.

Strictly uses ONLY HuggingFace `train` splits (never `validation` or `test`) and partitions
them deterministically into internal train vs held-out dev/val sets.

Tasks covered:
1. sufficient (score 0/1/2): HotpotQA train (0, 1, or 2 supporting facts) + SQuAD 2.0 train (impossible vs answerable)
2. consolidation_nli / consolidation_triage: MNLI train + ANLI train (entailment->restates, contradiction->changes, neutral->new)
3. rank (choice c0..cN) & depth (score 0..5) & keep_noul: HotpotQA train multi-candidate pools
4. replay (general Decision Index protection): BoolQ train, SciQ train, AG News train, OpenBookQA train
   anchored with base GLiDE-2B soft probability distributions!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

from datasets import load_dataset

from prompts import (
    make_consolidation_relation,
    make_consolidation_touches,
    make_depth,
    make_fact_change_noul,
    make_keep_noul,
    make_rank,
    make_sufficiency,
)


def is_val_key(key: str, val_frac: float = 0.10) -> bool:
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < val_frac


def build_hotpot_tasks(rng: random.Random, n_sufficient: int = 2400, n_rank: int = 1200, n_depth: int = 600, n_keep: int = 800):
    print("[public] Loading hotpot_qa (distractor, train split only)...", flush=True)
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
    indices = list(range(len(ds)))
    rng.shuffle(indices)

    train_out, val_out = [], []
    suf_cnt = rank_cnt = depth_cnt = keep_cnt = 0

    for idx in indices:
        if suf_cnt >= n_sufficient and rank_cnt >= n_rank and depth_cnt >= n_depth and keep_cnt >= n_keep:
            break
        row = ds[idx]
        q = row["question"].strip()
        titles = row["context"]["title"]
        sents_list = row["context"]["sentences"]
        sup_titles = set(row["supporting_facts"]["title"])

        title_to_text = {t: f"{t}: " + " ".join(s).strip() for t, s in zip(titles, sents_list)}
        sup_docs = [title_to_text[t] for t in titles if t in sup_titles and t in title_to_text]
        dist_docs = [title_to_text[t] for t in titles if t not in sup_titles and t in title_to_text]
        if len(sup_docs) < 2 or len(dist_docs) < 3:
            continue

        target_list = val_out if is_val_key(f"hotpot:{row['id']}", 0.11) else train_out

        # 1. 3-way Sufficiency (0=not, 1=partly, 2=fully)
        if suf_cnt < n_sufficient:
            mode = suf_cnt % 3
            if mode == 0:
                chosen = rng.sample(dist_docs, k=min(4, len(dist_docs)))
                label = 0
            elif mode == 1:
                chosen = [rng.choice(sup_docs)] + rng.sample(dist_docs, k=min(3, len(dist_docs)))
                rng.shuffle(chosen)
                label = 1
            else:
                chosen = sup_docs[:2] + rng.sample(dist_docs, k=min(2, len(dist_docs)))
                rng.shuffle(chosen)
                label = 2
            ev_text = "\n\n".join(chosen)
            state, question = make_sufficiency(q, ev_text)
            target_list.append({
                "id": f"hotpot_suf_{row['id']}_{mode}",
                "task": "sufficient_hotpot",
                "state": state,
                "question": question,
                "label": label,
                "shuffle_options": False,
                "weight": 1.25,
            })
            suf_cnt += 1
            continue

        # 2. Listwise rank (pick supporting paragraph among 10 candidates)
        if rank_cnt < n_rank:
            cands = sup_docs[:2] + dist_docs[:8]
            rng.shuffle(cands)
            pos = [i for i, c in enumerate(cands) if c in sup_docs[:2]]
            state, question = make_rank(q, cands)
            target_list.append({
                "id": f"hotpot_rank_{row['id']}",
                "task": "rank",
                "state": state,
                "question": question,
                "label": pos[0],
                "positive_indices": pos,
                "shuffle_options": True,
                "weight": 1.0,
            })
            rank_cnt += 1
            continue

        # 3. Depth cutoff (score 0..5 -> CUT_DEPTHS = [1, 2, 3, 5, 10, all])
        if depth_cnt < n_depth:
            # HotpotQA has 2 supporting docs; construct clean depth 0 (1 rel), 1 (2 rel), or 2 (3 rel with dup/split)
            d_mode = depth_cnt % 3
            if d_mode == 0:
                # 1 relevant at top + 7 distractors -> depth level 0 ("Only the first candidate is relevant")
                ranked = [sup_docs[0]] + dist_docs[:7]
                d_label = 0
            elif d_mode == 1:
                # 2 relevant at top + 6 distractors -> depth level 1 ("The first two are relevant")
                ranked = sup_docs[:2] + dist_docs[:6]
                d_label = 1
            else:
                # Only 2 candidates and both relevant -> level 5 ("All of the listed candidates are relevant")
                ranked = sup_docs[:2]
                d_label = 5
            state, question = make_depth(q, ranked)
            target_list.append({
                "id": f"hotpot_depth_{row['id']}",
                "task": "depth",
                "state": state,
                "question": question,
                "label": d_label,
                "shuffle_options": False,
                "weight": 0.9,
            })
            depth_cnt += 1
            continue

        # 4. Pointwise keep_noul
        if keep_cnt < n_keep:
            is_pos = (keep_cnt % 2 == 0)
            mem = rng.choice(sup_docs) if is_pos else rng.choice(dist_docs)
            state, question = make_keep_noul(q, mem)
            target_list.append({
                "id": f"hotpot_keep_{row['id']}",
                "task": "keep_noul",
                "state": state,
                "question": question,
                "label": 0 if is_pos else 1,  # noul options: 0=true, 1=false
                "shuffle_options": False,
                "weight": 0.8,
            })
            keep_cnt += 1

    print(f"[public] HotpotQA: train={len(train_out)}, val={len(val_out)}", flush=True)
    return train_out, val_out


def build_squad2_sufficiency(rng: random.Random, n_total: int = 1600):
    print("[public] Loading squad_v2 (train split only)...", flush=True)
    ds = load_dataset("rajpurkar/squad_v2", split="train")
    pos_idx, neg_idx = [], []
    for i, row in enumerate(ds):
        if row["answers"]["text"]:
            pos_idx.append(i)
        else:
            neg_idx.append(i)
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    half = n_total // 2
    chosen = [(i, 2) for i in pos_idx[:half]] + [(i, 0) for i in neg_idx[:half]]
    rng.shuffle(chosen)

    train_out, val_out = [], []
    for i, label in chosen:
        row = ds[i]
        state, question = make_sufficiency(row["question"].strip(), row["context"].strip())
        target_list = val_out if is_val_key(f"squad2:{row['id']}", 0.11) else train_out
        target_list.append({
            "id": f"squad2_suf_{row['id']}",
            "task": "sufficient_squad2",
            "state": state,
            "question": question,
            "label": label,
            "shuffle_options": False,
            "weight": 1.2,
        })
    print(f"[public] SQuAD 2.0 sufficiency: train={len(train_out)}, val={len(val_out)}", flush=True)
    return train_out, val_out


def build_nli_consolidation(rng: random.Random, n_mnli: int = 1800, n_anli: int = 1500):
    train_out, val_out = [], []

    # MNLI train: 0=entailment -> restates (0), 1=neutral -> new (1), 2=contradiction -> changes (2)
    print("[public] Loading multi_nli (train split only)...", flush=True)
    mnli = load_dataset("nyu-mll/multi_nli", split="train")
    idxs = list(range(len(mnli)))
    rng.shuffle(idxs)
    counts = {0: 0, 1: 0, 2: 0}
    per_cls = n_mnli // 3
    for i in idxs:
        row = mnli[i]
        lbl = int(row["label"])
        if lbl not in counts or counts[lbl] >= per_cls:
            continue
        prem = row["premise"].strip()
        hyp = row["hypothesis"].strip()
        if not prem or not hyp:
            continue
        counts[lbl] += 1
        target_list = val_out if is_val_key(f"mnli:{i}", 0.11) else train_out

        # Alternate between Hindsight triage relation, touches, and Dialogue-NLI-style fact_change noul
        fmt = counts[lbl] % 3
        if fmt == 0:
            state, question = make_consolidation_relation(hyp, [prem])
            # RELATION_CRITERIA order: 0=restates, 1=new, 2=changes, 3=chatter
            target_list.append({
                "id": f"mnli_rel_{i}",
                "task": "consolidation_triage",
                "state": state,
                "question": question,
                "label": lbl,
                "shuffle_options": True,
                "weight": 1.0,
            })
        elif fmt == 1:
            state, question = make_fact_change_noul(prem, hyp)
            target_list.append({
                "id": f"mnli_noul_{i}",
                "task": "consolidation_nli",
                "state": state,
                "question": question,
                "label": 0 if lbl == 2 else 1,  # 0=true (contradicts/changes), 1=false
                "shuffle_options": False,
                "weight": 1.15,
            })
        else:
            state, question = make_consolidation_touches(hyp, [prem], key="o0")
            target_list.append({
                "id": f"mnli_touch_{i}",
                "task": "consolidation_triage",
                "state": state,
                "question": question,
                "label": 0 if lbl == 2 else 1,  # 0=yes (touches/changes), 1=no
                "shuffle_options": False,
                "weight": 1.0,
            })
        if all(v >= per_cls for v in counts.values()):
            break

    # ANLI train_r1 + train_r2 + train_r3 (harder adversarial contradictions/updates)
    print("[public] Loading facebook/anli (train_r1/r2/r3 splits only)...", flush=True)
    anli_rows = []
    for sp in ("train_r1", "train_r2", "train_r3"):
        d = load_dataset("facebook/anli", split=sp)
        for row in d:
            anli_rows.append((sp, row))
    rng.shuffle(anli_rows)
    acounts = {0: 0, 1: 0, 2: 0}
    aper = n_anli // 3
    for sp, row in anli_rows:
        lbl = int(row["label"])
        if lbl not in acounts or acounts[lbl] >= aper:
            continue
        prem = row["premise"].strip()
        hyp = row["hypothesis"].strip()
        acounts[lbl] += 1
        uid = row["uid"]
        target_list = val_out if is_val_key(f"anli:{uid}", 0.11) else train_out
        if acounts[lbl] % 2 == 0:
            state, question = make_fact_change_noul(prem, hyp)
            target_list.append({
                "id": f"anli_noul_{uid}",
                "task": "consolidation_nli",
                "state": state,
                "question": question,
                "label": 0 if lbl == 2 else 1,
                "shuffle_options": False,
                "weight": 1.2,
            })
        else:
            state, question = make_consolidation_relation(hyp, [prem])
            target_list.append({
                "id": f"anli_rel_{uid}",
                "task": "consolidation_triage",
                "state": state,
                "question": question,
                "label": lbl,
                "shuffle_options": True,
                "weight": 1.1,
            })
        if all(v >= aper for v in acounts.values()):
            break

    print(f"[public] NLI Consolidation (MNLI+ANLI): train={len(train_out)}, val={len(val_out)}", flush=True)
    return train_out, val_out


def build_general_replay(rng: random.Random, n_per_ds: int = 500):
    """General decision tasks (BoolQ, SciQ, AG News, OpenBookQA train splits) for Decision Index anchoring."""
    train_out, val_out = [], []

    # 1. BoolQ train (noul)
    print("[public] Loading google/boolq (train split)...", flush=True)
    bq = load_dataset("google/boolq", split="train")
    idxs = list(range(len(bq)))
    rng.shuffle(idxs)
    for i in idxs[:n_per_ds]:
        r = bq[i]
        target_list = val_out if is_val_key(f"boolq:{i}", 0.12) else train_out
        target_list.append({
            "id": f"replay_boolq_{i}",
            "task": "replay_general",
            "state": r["passage"].strip(),
            "question": {"type": "noul", "instructions": r["question"].strip() + "?"},
            "label": 0 if r["answer"] else 1,
            "shuffle_options": False,
            "weight": 0.9,
        })

    # 2. SciQ train (4-way choice)
    print("[public] Loading allenai/sciq (train split)...", flush=True)
    sciq = load_dataset("allenai/sciq", split="train")
    idxs = list(range(len(sciq)))
    rng.shuffle(idxs)
    for i in idxs[:n_per_ds]:
        r = sciq[i]
        opts = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]
        order = list(range(4))
        rng.shuffle(order)
        crit = {f"opt{j}": opts[o] for j, o in enumerate(order)}
        lbl = order.index(0)
        target_list = val_out if is_val_key(f"sciq:{i}", 0.12) else train_out
        target_list.append({
            "id": f"replay_sciq_{i}",
            "task": "replay_general",
            "state": r["support"].strip() or "General science knowledge question.",
            "question": {"type": "choice", "instructions": r["question"].strip(), "criteria": crit},
            "label": lbl,
            "shuffle_options": True,
            "weight": 0.9,
        })

    # 3. AG News train (4-way topic classification)
    print("[public] Loading fancyzhx/ag_news (train split)...", flush=True)
    ag = load_dataset("fancyzhx/ag_news", split="train")
    idxs = list(range(len(ag)))
    rng.shuffle(idxs)
    ag_crit = {
        "World": "International news, politics, diplomacy, or global events",
        "Sports": "Athletics, games, teams, players, or tournaments",
        "Business": "Finance, markets, companies, economy, or earnings",
        "SciTech": "Science, software, hardware, space, or technology",
    }
    for i in idxs[:n_per_ds]:
        r = ag[i]
        target_list = val_out if is_val_key(f"agnews:{i}", 0.12) else train_out
        target_list.append({
            "id": f"replay_ag_{i}",
            "task": "replay_general",
            "state": r["text"].strip(),
            "question": {"type": "choice", "instructions": "Which news category best fits this article?", "criteria": ag_crit},
            "label": int(r["label"]),
            "shuffle_options": True,
            "weight": 0.9,
        })

    # 4. OpenBookQA train (4-way science reasoning)
    print("[public] Loading allenai/openbookqa (main, train split)...", flush=True)
    obqa = load_dataset("allenai/openbookqa", "main", split="train")
    idxs = list(range(len(obqa)))
    rng.shuffle(idxs)
    for i in idxs[:n_per_ds]:
        r = obqa[i]
        labels = r["choices"]["label"]
        texts = r["choices"]["text"]
        crit = {l: t for l, t in zip(labels, texts)}
        lbl = labels.index(r["answerKey"])
        target_list = val_out if is_val_key(f"obqa:{i}", 0.12) else train_out
        target_list.append({
            "id": f"replay_obqa_{i}",
            "task": "replay_general",
            "state": "Answer the science question using commonsense and scientific knowledge.",
            "question": {"type": "choice", "instructions": r["question_stem"].strip(), "criteria": crit},
            "label": lbl,
            "shuffle_options": True,
            "weight": 0.9,
        })

    print(f"[public] General Replay: train={len(train_out)}, val={len(val_out)}", flush=True)
    return train_out, val_out


def anchor_replay_with_base_glide(rows: list[dict[str, Any]], model_dir: str, device: str = "cuda:0") -> None:
    """Populate `target_probs` on replay examples using unmodified GLiDE-2B to anchor Decision Index skill."""
    replay_rows = [r for r in rows if r.get("task") == "replay_general"]
    if not replay_rows:
        return
    print(f"[anchor] Scoring {len(replay_rows)} general replay rows with base GLiDE-2B on {device}...", flush=True)
    import torch
    sys.path.insert(0, os.path.abspath(model_dir))
    from glide.model import Glide

    g = Glide.from_pretrained(model_dir, device=device, dtype=torch.bfloat16, vision=False)
    batch_sz = 32
    for start in range(0, len(replay_rows), batch_sz):
        chunk = replay_rows[start : start + batch_sz]
        reqs = [{"state": r["state"], "questions": {"q": r["question"]}} for r in chunk]
        outs = g.decide_batch(reqs)
        for r, out in zip(chunk, outs):
            if not isinstance(out, dict):
                continue
            ans = out["answers"]["q"]
            if r["question"]["type"] == "noul":
                p_yes = float(ans["noul"])
                r["target_probs"] = [p_yes, 1.0 - p_yes]
            else:
                pmap = ans["probabilities"]
                crit = r["question"]["criteria"]
                keys = list(crit.keys()) if isinstance(crit, dict) else [str(i) for i in range(len(crit))]
                r["target_probs"] = [float(pmap[k]) for k in keys]
    del g
    torch.cuda.empty_cache()
    print("[anchor] Done anchoring replay distributions.", flush=True)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model-dir", default="", help="If set, anchor general replay rows with base GLiDE-2B probs")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = random.Random(args.seed)
    tr_all, va_all = [], []
    for builder in [
        lambda: build_hotpot_tasks(rng),
        lambda: build_squad2_sufficiency(rng),
        lambda: build_nli_consolidation(rng),
        lambda: build_general_replay(rng),
    ]:
        tr, va = builder()
        tr_all.extend(tr)
        va_all.extend(va)

    if args.model_dir:
        anchor_replay_with_base_glide(tr_all, args.model_dir)
        anchor_replay_with_base_glide(va_all, args.model_dir)

    out_dir = Path(args.out_dir)
    write_jsonl(out_dir / "public_train.jsonl", tr_all)
    write_jsonl(out_dir / "public_val.jsonl", va_all)
    print(f"[public] Wrote {len(tr_all)} train and {len(va_all)} val rows to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
