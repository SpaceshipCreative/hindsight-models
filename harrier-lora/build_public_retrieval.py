"""Build zero-contamination public train-split retrieval + long-context needle datasets for Harrier-0.6B.

Strictly uses ONLY HF `train` splits (never `validation` or `test`):
1. hotpot_multihop (HotpotQA train): Multi-hop question -> supporting paragraph with hard
   same-question distractors (targets NanoBEIR, MTEB v2, LongEmbed 2WikiMultihop, cause-chain).
2. squad2_retrieval (SQuAD 2.0 train): Answerable question -> exact paragraph with
   same-article distractors (targets general English retrieval & high precision).
3. long_needle (Long-context needle/passkey in 1.5K-5K token haystacks): Buries a unique
   passkey/fact at random depths (10%-90%) inside long filler documents built from SQuAD/Hotpot
   train contexts, paired with same-haystack different-needle hard negatives (targets LongEmbed
   needle & passkey up to 32K and LongEmbed long documents!).
4. general_replay: Anchored general retrieval pairs (preserved via cosine teacher regularization
   against unmodified Harrier-0.6B so MTEB/NanoBEIR/MIRACL/Belebele never regress).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from datasets import load_dataset


def is_val_key(key: str, frac: float = 0.10) -> bool:
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < frac


def build_hotpot_retrieval(rng: random.Random, n_total: int = 3200) -> tuple[list[dict], list[dict], list[str]]:
    print("[pub-ret] Loading hotpotqa/hotpot_qa (distractor, train split only)...", flush=True)
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)

    train_out, val_out = [], []
    filler_pool: list[str] = []
    cnt = 0
    for i in idxs:
        if cnt >= n_total and len(filler_pool) >= 4000:
            break
        row = ds[i]
        titles = row["context"]["title"]
        sents_list = row["context"]["sentences"]
        sup_titles = set(row["supporting_facts"]["title"])
        t2p = {t: f"{t}: " + " ".join(s).strip() for t, s in zip(titles, sents_list)}
        sup_docs = [t2p[t] for t in titles if t in sup_titles and t in t2p]
        dist_docs = [t2p[t] for t in titles if t not in sup_titles and t in t2p]

        if len(filler_pool) < 4000:
            filler_pool.extend(dist_docs[:3])

        if cnt >= n_total or len(sup_docs) < 2 or len(dist_docs) < 3:
            continue

        q = row["question"].strip()
        pos = sup_docs[cnt % 2]
        negs = rng.sample(dist_docs, k=min(4, len(dist_docs)))
        item = {
            "id": f"hp_ret_{row['id']}",
            "group_id": f"hp:{row['id']}",
            "task": "hotpot_multihop",
            "query": q,
            "positive": pos,
            "positives": [pos],
            "negatives": negs,
            "weight": 1.0,
        }
        (val_out if is_val_key(f"hp:{row['id']}", 0.10) else train_out).append(item)
        cnt += 1

    print(f"[pub-ret] HotpotQA retrieval: train={len(train_out)}, val={len(val_out)}", flush=True)
    return train_out, val_out, filler_pool


def build_squad_retrieval(rng: random.Random, n_total: int = 2400) -> tuple[list[dict], list[dict]]:
    print("[pub-ret] Loading rajpurkar/squad_v2 (train split only)...", flush=True)
    ds = load_dataset("rajpurkar/squad_v2", split="train")

    # Group unique contexts by article title so we can sample hard same-article distractors!
    by_title: dict[str, list[str]] = {}
    answerable_rows = []
    for row in ds:
        t = row["title"]
        ctx = row["context"].strip()
        by_title.setdefault(t, [])
        if ctx not in by_title[t]:
            by_title[t].append(ctx)
        if row["answers"]["text"]:
            answerable_rows.append(row)

    rng.shuffle(answerable_rows)
    train_out, val_out = [], []
    seen_ctx = set()
    for row in answerable_rows:
        if len(train_out) + len(val_out) >= n_total:
            break
        t = row["title"]
        ctx = row["context"].strip()
        # Avoid near-duplicate queries on the same paragraph
        key = (t, ctx[:80])
        if key in seen_ctx:
            continue
        other_same = [c for c in by_title[t] if c != ctx]
        if len(other_same) < 3:
            continue
        seen_ctx.add(key)
        negs = rng.sample(other_same, k=min(4, len(other_same)))
        item = {
            "id": f"sq_ret_{row['id']}",
            "group_id": f"sq:{row['id']}",
            "task": "general_en_replay",
            "query": row["question"].strip(),
            "positive": ctx,
            "positives": [ctx],
            "negatives": negs,
            "weight": 1.0,
        }
        # Split by article title so no article leaks from train to val!
        (val_out if is_val_key(f"sq_title:{t}", 0.11) else train_out).append(item)

    print(f"[pub-ret] SQuAD2 same-article retrieval: train={len(train_out)}, val={len(val_out)}", flush=True)
    return train_out, val_out


def _format_needle_and_query(
    needle_type: int,
    proj: str,
    city: str,
    metric: str,
    passkey: str,
    date: str,
) -> tuple[str, str]:
    """Build matched (needle, query) pair across 4 diverse templates.

    Crucially, hard negatives MUST use the same `needle_type` so the model cannot
    cheat via template-matching instead of finding the actual buried needle.
    """
    if needle_type == 0:
        return (
            f"Important record: The {metric} for Project {proj} in {city} is {passkey}.",
            f"What is the {metric} for Project {proj} in {city}?",
        )
    if needle_type == 1:
        return (
            f"Audit log [{date}]: Project {proj} moved its primary archive facility to {city} with verification token {passkey}.",
            f"Where did Project {proj} move its primary archive facility and what is its verification token?",
        )
    if needle_type == 2:
        return (
            f"Operations summary ({date}): Site engineers in {city} rotated the {metric} for {proj} to {passkey} after scheduled maintenance.",
            f"What value was the {metric} for {proj} rotated to in {city}?",
        )
    return (
        f"Compliance memo dated {date}: Before decommissioning the legacy node, {proj} recorded its {metric} at the {city} annex as {passkey}.",
        f"Which {metric} did {proj} record at the {city} annex?",
    )


def build_long_needle_dataset(rng: random.Random, filler_pool: list[str], n_total: int = 800) -> tuple[list[dict], list[dict]]:
    """Build LongEmbed-style needle & passkey retrieval inside 1.5K-3.5K token haystacks (no template shortcut)."""
    cities = [
        "Reykjavik", "Valparaiso", "Ljubljana", "Chiang Mai", "Bergen", "Arequipa",
        "Tallinn", "Kanazawa", "Oaxaca", "Ghent", "Salzburg", "Funchal", "Tartu",
        "Ushuaia", "Coimbra", "Plovdiv", "Inverness", "Kotor", "Sapporo", "Hoi An",
    ]
    projects = [
        "Helios", "Cinder", "Kestrel", "Boreal", "Obsidian", "Vesper", "Tundra",
        "Mariner", "Solstice", "Cobalt", "Quarry", "Zephyr", "Aegis", "Loom",
    ]
    metrics = [
        "backup verification passkey", "vault override code", "telemetry calibration key",
        "emergency failover PIN", "batch archive token", "cold-storage unlock string",
    ]

    rng.shuffle(filler_pool)
    split_cut = int(len(filler_pool) * 0.85)
    tr_fillers = filler_pool[:split_cut]
    va_fillers = filler_pool[split_cut:]

    train_out, val_out = [], []
    for i in range(n_total):
        is_v = (i % 9 == 0)
        fpool = va_fillers if is_v else tr_fillers
        proj = rng.choice(projects) + f"-{rng.randint(10, 99)}"
        city = rng.choice(cities)
        metric = rng.choice(metrics)
        passkey = f"{rng.randint(100000, 999999)}"
        date = f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"
        needle_type = i % 4
        needle, query = _format_needle_and_query(needle_type, proj, city, metric, passkey, date)

        # Pack 12-22 filler paragraphs (~1,500-3,000 tokens) and insert needle at random depth (0%..100%)
        n_paras = rng.randint(12, 22)
        paras = rng.sample(fpool, k=min(n_paras, len(fpool)))
        pos_slot = rng.randint(0, len(paras))
        pos_doc = "\n\n".join(paras[:pos_slot] + [needle] + paras[pos_slot:])

        # 4 hard negative long docs: SAME template (`needle_type`) and similar length, DIFFERENT project/city/key!
        negs = []
        used_projs = {proj}
        for _ in range(4):
            nparas = rng.sample(fpool, k=min(n_paras, len(fpool)))
            wrong_proj = rng.choice(projects) + f"-{rng.randint(10, 99)}"
            while wrong_proj in used_projs:
                wrong_proj = rng.choice(projects) + f"-{rng.randint(10, 99)}"
            used_projs.add(wrong_proj)
            wrong_city = rng.choice([c for c in cities if c != city])
            wrong_key = f"{rng.randint(100000, 999999)}"
            wrong_date = f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"
            wrong_needle, _ = _format_needle_and_query(
                needle_type, wrong_proj, wrong_city, metric, wrong_key, wrong_date
            )
            nslot = rng.randint(0, len(nparas))
            negs.append("\n\n".join(nparas[:nslot] + [wrong_needle] + nparas[nslot:]))

        item = {
            "id": f"long_needle_{i}",
            "group_id": f"long_needle:{i}",
            "task": "long_needle",
            "query": query,
            "positive": pos_doc,
            "positives": [pos_doc],
            "negatives": negs,
            "weight": 1.0,
        }
        (val_out if is_v else train_out).append(item)

    print(f"[pub-ret] Long-context needle/passkey: train={len(train_out)}, val={len(val_out)}", flush=True)
    return train_out, val_out


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = random.Random(args.seed)
    tr_all, va_all = [], []

    tr_h, va_h, filler_pool = build_hotpot_retrieval(rng)
    tr_all.extend(tr_h); va_all.extend(va_h)

    tr_s, va_s = build_squad_retrieval(rng)
    tr_all.extend(tr_s); va_all.extend(va_s)

    tr_l, va_l = build_long_needle_dataset(rng, filler_pool)
    tr_all.extend(tr_l); va_all.extend(va_l)

    out_dir = Path(args.out_dir)
    write_jsonl(out_dir / "pub_train.jsonl", tr_all)
    write_jsonl(out_dir / "pub_val.jsonl", va_all)
    print(f"[pub-ret] Wrote {len(tr_all)} train and {len(va_all)} val rows to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
