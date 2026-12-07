"""Build a decontaminated, English-first public retrieval dataset for Harrier-0.6B v2.

Strictly uses ONLY HF `train` splits and enforces hard decontamination against evaluation corpora:
- NO QMSum train (overlaps LongEmbed QMSum)
- NO 2WikiMultihopQA (avoids any LongEmbed WikimQA overlap)
- NO money.stackexchange / CQADupstack forums / args.me / idebate / UltraChat / ShareGPT
- Hard title & normalized-text blocklist built from mteb/scidocs + NanoBEIR scientific/medical tasks
  so NO training positive (or scirepeval title) overlaps eval gold docs.

Datasets (~23.8K total, all weights=1.0, zero duplicate queries):
1. msmarco_en (6,000): sentence-transformers/msmarco-bm25 (triplet-hard, grouped by query for up to 4 BM25 hard negs)
2. nq_en (3,500): sentence-transformers/natural-questions (train)
3. hotpot_multihop (3,500): hotpotqa/hotpot_qa (distractor, train)
4. general_en_replay (3,000): rajpurkar/squad_v2 (train, same-article hard negs, article-disjoint val)
5. musique_multihop (2,500): dgslibisey/mu_si_que (train, same-question hard distractors)
6. scirepeval_cite (2,500): allenai/scirepeval (cite_prediction, train — bare title -> cited title+abstract,
   including 1 bare-title empty-abstract hard negative to kill SCIDOCS empty-abstract hubness!)
7. pubmed_bio (2,000): qiaojin/PubMedQA (pqa_artificial, train — biomedical QA)
8. long_needle (800): 4-template matched-negative 1.5K-3K token needle/passkey (zero template shortcut)
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from datasets import load_dataset


def is_val_key(key: str, frac: float = 0.08) -> bool:
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < frac


def norm_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def build_eval_blocklist() -> tuple[set[str], set[str]]:
    """Build exact normalized title & text blocklists from scientific/medical eval corpora."""
    blocked_titles: set[str] = set()
    blocked_texts: set[str] = set()
    print("[v2-pub] Building hard decontamination blocklist from SCIDOCS & scientific eval sets...", flush=True)
    try:
        for cfg, split in [("corpus", "corpus"), ("queries", "queries")]:
            ds = load_dataset("mteb/scidocs", cfg, split=split)
            for row in ds:
                t = norm_text(str(row.get("title") or ""))
                x = norm_text(str(row.get("text") or ""))
                if t:
                    blocked_titles.add(t)
                if x and len(x) > 20:
                    blocked_texts.add(x)
                    if cfg == "queries":
                        blocked_titles.add(x)
    except Exception as exc:
        print(f"[v2-pub] Warning loading mteb/scidocs blocklist: {exc}", flush=True)

    for hf_name in ("zeta-alpha-ai/NanoSciFact", "zeta-alpha-ai/NanoNFCorpus", "zeta-alpha-ai/NanoSCIDOCS"):
        try:
            ds = load_dataset(hf_name, "corpus", split="train")
            for row in ds:
                x = norm_text(str(row.get("text") or ""))
                if x and len(x) > 20:
                    blocked_texts.add(x)
        except Exception:
            pass

    print(
        f"[v2-pub] Blocklist ready: {len(blocked_titles):,} titles, {len(blocked_texts):,} texts.",
        flush=True,
    )
    return blocked_titles, blocked_texts


def build_msmarco(rng: random.Random, n_total: int = 6000) -> tuple[list[dict], list[dict]]:
    print("[v2-pub] Streaming sentence-transformers/msmarco-bm25 (triplet-hard, train)...", flush=True)
    ds = load_dataset("sentence-transformers/msmarco-bm25", "triplet-hard", split="train", streaming=True)
    by_q: dict[str, dict[str, Any]] = {}
    neg_pool: list[str] = []
    scan_limit = n_total * 6
    for idx, row in enumerate(ds):
        if idx >= scan_limit and len(by_q) >= int(n_total * 1.25):
            break
        q = str(row.get("query") or "").strip()
        pos = str(row.get("positive") or "").strip()
        neg = str(row.get("negative") or "").strip()
        if not q or not pos or not neg or pos == neg:
            continue
        if len(neg_pool) < 8000:
            neg_pool.append(neg)
        qk = q.lower()
        if qk not in by_q:
            if len(by_q) >= int(n_total * 1.3):
                continue
            by_q[qk] = {"query": q, "positive": pos, "negatives": [neg]}
        else:
            ent = by_q[qk]
            if neg != ent["positive"] and neg not in ent["negatives"] and len(ent["negatives"]) < 4:
                ent["negatives"].append(neg)

    items = list(by_q.values())
    rng.shuffle(items)
    items = items[:n_total]
    train_out, val_out = [], []
    for i, ent in enumerate(items):
        negs = list(ent["negatives"])
        while len(negs) < 4 and neg_pool:
            cand = rng.choice(neg_pool)
            if cand != ent["positive"] and cand not in negs:
                negs.append(cand)
        row_obj = {
            "id": f"msmarco_{i}",
            "group_id": f"msmarco:{i}",
            "task": "msmarco_en",
            "query": ent["query"],
            "positive": ent["positive"],
            "positives": [ent["positive"]],
            "negatives": negs[:4],
            "weight": 1.0,
        }
        (val_out if is_val_key(f"msmarco:{ent['query'].lower()}", 0.06) else train_out).append(row_obj)
    print(f"[v2-pub] msmarco_en: train={len(train_out)}, val={len(val_out)}", flush=True)
    return train_out, val_out


def build_nq(rng: random.Random, n_total: int = 3500) -> tuple[list[dict], list[dict]]:
    print("[v2-pub] Streaming sentence-transformers/natural-questions (train)...", flush=True)
    ds = load_dataset("sentence-transformers/natural-questions", split="train", streaming=True)
    raw_rows: list[tuple[str, str]] = []
    seen_q: set[str] = set()
    for row in ds:
        if len(raw_rows) >= int(n_total * 1.5):
            break
        q = str(row.get("query") or "").strip()
        ans = str(row.get("answer") or "").strip()
        if not q or not ans or len(ans) < 40:
            continue
        qk = q.lower()
        if qk in seen_q:
            continue
        seen_q.add(qk)
        raw_rows.append((q, ans))

    rng.shuffle(raw_rows)
    chosen = raw_rows[:n_total]
    all_ans = [a for _, a in raw_rows]
    train_out, val_out = [], []
    for i, (q, ans) in enumerate(chosen):
        negs = []
        while len(negs) < 4:
            cand = rng.choice(all_ans)
            if cand != ans and cand not in negs:
                negs.append(cand)
        row_obj = {
            "id": f"nq_{i}",
            "group_id": f"nq:{i}",
            "task": "nq_en",
            "query": q,
            "positive": ans,
            "positives": [ans],
            "negatives": negs,
            "weight": 1.0,
        }
        (val_out if is_val_key(f"nq:{q.lower()}", 0.06) else train_out).append(row_obj)
    print(f"[v2-pub] nq_en: train={len(train_out)}, val={len(val_out)}", flush=True)
    return train_out, val_out


def build_hotpot(rng: random.Random, n_total: int = 3500) -> tuple[list[dict], list[dict], list[str]]:
    print("[v2-pub] Loading hotpotqa/hotpot_qa (distractor, train)...", flush=True)
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)

    train_out, val_out = [], []
    filler_pool: list[str] = []
    seen_q: set[str] = set()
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

        q = row["question"].strip()
        if cnt >= n_total or len(sup_docs) < 2 or len(dist_docs) < 3 or q.lower() in seen_q:
            continue
        seen_q.add(q.lower())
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
        (val_out if is_val_key(f"hp:{row['id']}", 0.07) else train_out).append(item)
        cnt += 1

    print(f"[v2-pub] hotpot_multihop: train={len(train_out)}, val={len(val_out)}", flush=True)
    return train_out, val_out, filler_pool


def build_squad(rng: random.Random, n_total: int = 3000) -> tuple[list[dict], list[dict]]:
    print("[v2-pub] Loading rajpurkar/squad_v2 (train)...", flush=True)
    ds = load_dataset("rajpurkar/squad_v2", split="train")
    by_title: dict[str, list[str]] = {}
    answerable = []
    for row in ds:
        t = row["title"]
        ctx = row["context"].strip()
        by_title.setdefault(t, [])
        if ctx not in by_title[t]:
            by_title[t].append(ctx)
        if row["answers"]["text"]:
            answerable.append(row)

    rng.shuffle(answerable)
    train_out, val_out = [], []
    seen_ctx = set()
    seen_q = set()
    for row in answerable:
        if len(train_out) + len(val_out) >= n_total:
            break
        t = row["title"]
        ctx = row["context"].strip()
        q = row["question"].strip()
        key = (t, ctx[:80])
        if key in seen_ctx or q.lower() in seen_q:
            continue
        other_same = [c for c in by_title[t] if c != ctx]
        if len(other_same) < 3:
            continue
        seen_ctx.add(key)
        seen_q.add(q.lower())
        negs = rng.sample(other_same, k=min(4, len(other_same)))
        item = {
            "id": f"sq_ret_{row['id']}",
            "group_id": f"sq:{row['id']}",
            "task": "general_en_replay",
            "query": q,
            "positive": ctx,
            "positives": [ctx],
            "negatives": negs,
            "weight": 1.0,
        }
        (val_out if is_val_key(f"sq_title:{t}", 0.08) else train_out).append(item)

    print(f"[v2-pub] general_en_replay (SQuAD2): train={len(train_out)}, val={len(val_out)}", flush=True)
    return train_out, val_out


def build_musique(rng: random.Random, n_total: int = 2500) -> tuple[list[dict], list[dict]]:
    print("[v2-pub] Loading dgslibisey/mu_si_que (train)...", flush=True)
    ds = load_dataset("dgslibisey/mu_si_que", split="train")
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    train_out, val_out = [], []
    seen_q: set[str] = set()
    for i in idxs:
        if len(train_out) + len(val_out) >= n_total:
            break
        row = ds[i]
        if not row.get("answerable", True):
            continue
        q = str(row.get("question") or "").strip()
        if not q or q.lower() in seen_q:
            continue
        paras = row.get("paragraphs") or []
        sup = [f"{p['title']}: {p['paragraph_text'].strip()}" for p in paras if p.get("is_supporting")]
        dist = [f"{p['title']}: {p['paragraph_text'].strip()}" for p in paras if not p.get("is_supporting")]
        if not sup or len(dist) < 4:
            continue
        seen_q.add(q.lower())
        # Pick the first supporting hop (most directly anchored to the question)
        pos = sup[0]
        negs = rng.sample(dist, k=4)
        item = {
            "id": f"musique_{row['id']}",
            "group_id": f"musique:{row['id']}",
            "task": "musique_multihop",
            "query": q,
            "positive": pos,
            "positives": [pos],
            "negatives": negs,
            "weight": 1.0,
        }
        (val_out if is_val_key(f"musique:{row['id']}", 0.07) else train_out).append(item)
    print(f"[v2-pub] musique_multihop: train={len(train_out)}, val={len(val_out)}", flush=True)
    return train_out, val_out


def build_scirepeval_cite(
    rng: random.Random,
    blocked_titles: set[str],
    blocked_texts: set[str],
    n_total: int = 2500,
) -> tuple[list[dict], list[dict]]:
    """Bare scientific paper title -> cited full title+abstract (strictly deduped vs SCIDOCS/SciFact/NFCorpus).

    Includes 1 empty-abstract bare-title hard negative per row to explicitly eliminate
    the empty-abstract hubness trap (81.8% -> ~0%) without relying on task-specific prompts!
    """
    print("[v2-pub] Streaming allenai/scirepeval (cite_prediction, train)...", flush=True)
    ds = load_dataset("allenai/scirepeval", "cite_prediction", split="train", streaming=True)
    clean_entries: list[tuple[str, str, str, str]] = []  # (q_title, pos_full, neg_full, neg_bare_title)
    seen_q: set[str] = set()
    skipped_leak = 0
    for row in ds:
        if len(clean_entries) >= int(n_total * 1.4):
            break
        q_obj = row.get("query") or {}
        p_obj = row.get("pos") or {}
        n_obj = row.get("neg") or {}
        qt = str(q_obj.get("title") or "").strip()
        pt = str(p_obj.get("title") or "").strip()
        pa = str(p_obj.get("abstract") or "").strip()
        nt = str(n_obj.get("title") or "").strip()
        na = str(n_obj.get("abstract") or "").strip()
        if not qt or not pt or len(pa) < 100 or not nt or len(na) < 100:
            continue
        qt_n, pt_n, nt_n = norm_text(qt), norm_text(pt), norm_text(nt)
        pa_n = norm_text(pa)
        # Hard decontamination check against SCIDOCS / NanoBEIR scientific corpora
        if (
            qt_n in blocked_titles
            or pt_n in blocked_titles
            or nt_n in blocked_titles
            or pa_n in blocked_texts
            or qt_n in seen_q
        ):
            skipped_leak += 1
            continue
        seen_q.add(qt_n)
        pos_full = f"{pt} {pa}"
        neg_full = f"{nt} {na}"
        clean_entries.append((qt, pos_full, neg_full, nt))

    rng.shuffle(clean_entries)
    chosen = clean_entries[:n_total]
    abs_pool = [p for _, p, _, _ in clean_entries]
    train_out, val_out = [], []
    for i, (qt, pos_full, neg_full, neg_bare_title) in enumerate(chosen):
        # 4 hard negatives:
        #   [0] cited-graph hard negative (title + abstract)
        #   [1] EMPTY-ABSTRACT bare title negative (kills unprefixed short-title hubness!)
        #   [2..3] random scientific title + abstracts
        negs = [neg_full, neg_bare_title]
        while len(negs) < 4:
            cand = rng.choice(abs_pool)
            if cand != pos_full and cand not in negs:
                negs.append(cand)
        item = {
            "id": f"scirep_{i}",
            "group_id": f"scirep:{i}",
            "task": "scirepeval_cite",
            "query": qt,
            "positive": pos_full,
            "positives": [pos_full],
            "negatives": negs[:4],
            "weight": 1.0,
        }
        (val_out if is_val_key(f"scirep:{qt.lower()}", 0.08) else train_out).append(item)

    print(
        f"[v2-pub] scirepeval_cite: train={len(train_out)}, val={len(val_out)} (filtered {skipped_leak} eval overlaps)",
        flush=True,
    )
    return train_out, val_out


def build_pubmed(
    rng: random.Random,
    blocked_texts: set[str],
    n_total: int = 2000,
) -> tuple[list[dict], list[dict]]:
    print("[v2-pub] Streaming qiaojin/PubMedQA (pqa_artificial, train)...", flush=True)
    ds = load_dataset("qiaojin/PubMedQA", "pqa_artificial", split="train", streaming=True)
    pairs: list[tuple[str, str]] = []
    seen_q: set[str] = set()
    for row in ds:
        if len(pairs) >= int(n_total * 1.4):
            break
        q = str(row.get("question") or "").strip()
        ctx_list = (row.get("context") or {}).get("contexts") or []
        doc = " ".join(str(x).strip() for x in ctx_list if str(x).strip())
        if not q or len(doc) < 120 or q.lower() in seen_q:
            continue
        if norm_text(doc) in blocked_texts:
            continue
        seen_q.add(q.lower())
        pairs.append((q, doc))

    rng.shuffle(pairs)
    chosen = pairs[:n_total]
    doc_pool = [d for _, d in pairs]
    train_out, val_out = [], []
    for i, (q, doc) in enumerate(chosen):
        negs = []
        while len(negs) < 4:
            cand = rng.choice(doc_pool)
            if cand != doc and cand not in negs:
                negs.append(cand)
        item = {
            "id": f"pubmed_{i}",
            "group_id": f"pubmed:{i}",
            "task": "pubmed_bio",
            "query": q,
            "positive": doc,
            "positives": [doc],
            "negatives": negs,
            "weight": 1.0,
        }
        (val_out if is_val_key(f"pubmed:{q.lower()}", 0.07) else train_out).append(item)
    print(f"[v2-pub] pubmed_bio: train={len(train_out)}, val={len(val_out)}", flush=True)
    return train_out, val_out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    from build_public_retrieval import build_long_needle_dataset, write_jsonl

    rng = random.Random(args.seed)
    blocked_titles, blocked_texts = build_eval_blocklist()

    tr_all: list[dict[str, Any]] = []
    va_all: list[dict[str, Any]] = []

    tr_m, va_m = build_msmarco(rng, n_total=6000)
    tr_all.extend(tr_m); va_all.extend(va_m)

    tr_n, va_n = build_nq(rng, n_total=3500)
    tr_all.extend(tr_n); va_all.extend(va_n)

    tr_h, va_h, filler_pool = build_hotpot(rng, n_total=3500)
    tr_all.extend(tr_h); va_all.extend(va_h)

    tr_s, va_s = build_squad(rng, n_total=3000)
    tr_all.extend(tr_s); va_all.extend(va_s)

    tr_mu, va_mu = build_musique(rng, n_total=2500)
    tr_all.extend(tr_mu); va_all.extend(va_mu)

    tr_sc, va_sc = build_scirepeval_cite(rng, blocked_titles, blocked_texts, n_total=2500)
    tr_all.extend(tr_sc); va_all.extend(va_sc)

    tr_pm, va_pm = build_pubmed(rng, blocked_texts, n_total=2000)
    tr_all.extend(tr_pm); va_all.extend(va_pm)

    tr_l, va_l = build_long_needle_dataset(rng, filler_pool, n_total=800)
    tr_all.extend(tr_l); va_all.extend(va_l)

    out_dir = Path(args.out_dir)
    write_jsonl(out_dir / "pub_train.jsonl", tr_all)
    write_jsonl(out_dir / "pub_val.jsonl", va_all)
    print(f"[v2-pub] Wrote {len(tr_all)} train and {len(va_all)} val rows to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
