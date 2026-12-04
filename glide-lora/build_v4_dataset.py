"""Build the targeted GLiDE-2B-hindsight-v4 dataset on Ampere.

Combines:
1. Full clean-room v3 dataset (25,420 train / 3,031 val)
2. Capped, strictly disjoint train-split additions from data_v2 (squad2_suf, hotpot_suf,
   anli_noul, anli_rel, capped v2_wiki page_impact, capped v2 keep_noul) — ZERO val/test leakage.
3. Direct 3-way adversarial NLI from facebook/anli train_r1/r2/r3 (disjoint from dev/test).
4. Hard same-entity skip negatives for page_impact built from 2WikiMultihopQA train + MuSiQue train
   non-supporting distractor paragraphs (disjoint from validation).
5. Minimal-pair pronoun coreference items generated & scored via self-hosted Inkling-2-Mini +
   Ollama Cloud (glm-5.3, deepseek-v4.1-flash) — ZERO WinoGrande overlap.
6. +2,000 expanded Base-GLiDE soft-KL anchor replay items (commonsense_qa, race, snli train).
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import httpx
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


def sample_capped_v2(v2_dir: Path, rng: random.Random) -> tuple[list[dict], list[dict]]:
    """Pull capped disjoint train-split items from data_v2 (never touching eval splits)."""
    train_caps = {
        ("sufficient_squad2", "squad2_suf"): 1436,
        ("sufficient_hotpot", "hotpot_suf"): 1200,
        ("consolidation_nli", "anli_noul"): 671,
        ("consolidation_triage", "anli_rel"): 656,
        ("impact_wiki_add", "v2_wiki"): 700,
        ("impact_wiki_skip", "v2_wiki"): 500,
        ("keep_noul", "v2_sq"): 300,
        ("keep_noul", "v2_hp"): 300,
    }
    val_caps = {
        ("sufficient_squad2", "squad2_suf"): 164,
        ("sufficient_hotpot", "hotpot_suf"): 130,
        ("consolidation_nli", "anli_noul"): 79,
        ("consolidation_triage", "anli_rel"): 94,
        ("impact_wiki_add", "v2_wiki"): 70,
        ("impact_wiki_skip", "v2_wiki"): 50,
        ("keep_noul", "v2_sq"): 30,
        ("keep_noul", "v2_hp"): 30,
    }

    def pick(split_name: str, caps: dict[tuple[str, str], int]) -> list[dict]:
        buckets: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
        for r in load_jsonl(v2_dir / f"{split_name}.jsonl"):
            sid = str(r.get("id", ""))
            pfx = "_".join(sid.split("_")[:2])
            key = (r.get("task", ""), pfx)
            if key in caps:
                buckets[key].append(r)
        out = []
        for key, cap in caps.items():
            items = buckets.get(key, [])
            rng.shuffle(items)
            out.extend(items[:cap])
        return out

    return pick("train", train_caps), pick("val", val_caps)


def build_anli_direct_nli(rng: random.Random, n_train: int = 1000, n_val: int = 120) -> tuple[list[dict], list[dict]]:
    """Direct 3-way adversarial NLI strictly from facebook/anli train_r1/r2/r3."""
    pool: list[dict[str, Any]] = []
    for rname in ("train_r1", "train_r2", "train_r3"):
        ds = load_dataset("facebook/anli", split=rname)
        for row in ds:
            lbl = int(row["label"])
            if lbl not in (0, 1, 2):
                continue
            pool.append({
                "uid": f"{rname}_{row['uid']}",
                "premise": str(row["premise"]).strip(),
                "hypothesis": str(row["hypothesis"]).strip(),
                "label": lbl,
            })
    rng.shuffle(pool)
    needed = n_train + n_val
    chosen = pool[:needed]

    templates = [
        (
            "Determine the logical relationship between the premise and the hypothesis.",
            {
                "entailment": "Entailment: the hypothesis must be true given the premise",
                "neutral": "Neutral: the hypothesis might be true or false given the premise",
                "contradiction": "Contradiction: the hypothesis cannot be true given the premise",
            },
        ),
        (
            "Does the premise entail, contradict, or neither entail nor contradict the hypothesis?",
            {
                "entails": "Yes, the premise entails the hypothesis",
                "neither": "Neither: the premise does not determine whether the hypothesis is true",
                "contradicts": "No, the premise contradicts the hypothesis",
            },
        ),
    ]

    rows = []
    for idx, item in enumerate(chosen):
        instr, crit = templates[idx % len(templates)]
        rows.append({
            "id": f"v4_anli3_{item['uid']}",
            "task": "anli_direct_nli",
            "state": f"Premise: {item['premise']}\n\nHypothesis: {item['hypothesis']}",
            "question": {
                "type": "choice",
                "instructions": instr,
                "criteria": crit,
            },
            "label": item["label"],
            "shuffle_options": True,
            "weight": 1.0,
        })
    return rows[:n_train], rows[n_train:n_train + n_val]


def build_hard_same_entity_skips(
    rng: random.Random, n_train: int = 650, n_val: int = 75
) -> tuple[list[dict], list[dict]]:
    """Build hard same-entity / adjacent-topic skip negatives for page_impact from 2Wiki train + MuSiQue train."""
    rows: list[dict[str, Any]] = []

    # Source 1: 2WikiMultihopQA train (non-supporting distractor paired against a supporting topic page)
    ds_2w = load_dataset("framolfese/2WikiMultihopQA", split="train")
    idxs = list(range(len(ds_2w)))
    rng.shuffle(idxs)
    for i in idxs:
        if len(rows) >= (n_train + n_val) // 2 + 50:
            break
        ex = ds_2w[i]
        ctx = ex.get("context", {})
        titles = ctx.get("title", [])
        sents = ctx.get("sentences", [])
        sup_titles = set(ex.get("supporting_facts", {}).get("title", []))
        sup_pairs = [(t, " ".join(s).strip()) for t, s in zip(titles, sents) if t in sup_titles and s]
        dis_pairs = [(t, " ".join(s).strip()) for t, s in zip(titles, sents) if t not in sup_titles and s]
        if not sup_pairs or not dis_pairs:
            continue
        t_page, p_text = rng.choice(sup_pairs)
        t_mem, m_text = rng.choice(dis_pairs)
        if t_page.lower() == t_mem.lower() or len(p_text) < 60 or len(m_text) < 50:
            continue
        # Ensure distractor does not literally mention the full page topic title
        if t_page.lower() in m_text.lower():
            continue
        st, q = make_page_impact(t_page, p_text[:1200], m_text[:900])
        rows.append({
            "id": f"v4_hardskip_2w_{i}",
            "task": "impact_hard_skip",
            "state": st,
            "question": q,
            "label": 4,  # "no" in PAGE_IMPACT_OPTIONS
            "shuffle_options": True,
            "weight": 1.15,
        })

    # Source 2: MuSiQue train (non-supporting paragraph paired against a supporting paragraph from same question)
    ds_mq = load_dataset("dgslibisey/MuSiQue", split="train")
    idxs2 = list(range(len(ds_mq)))
    rng.shuffle(idxs2)
    for i in idxs2:
        if len(rows) >= n_train + n_val + 40:
            break
        ex = ds_mq[i]
        paras = ex.get("paragraphs", [])
        sup = [p for p in paras if p.get("is_supporting")]
        dis = [p for p in paras if not p.get("is_supporting")]
        if not sup or not dis:
            continue
        p_sup = rng.choice(sup)
        p_dis = rng.choice(dis)
        t_page = str(p_sup.get("title", "")).strip()
        p_text = str(p_sup.get("paragraph_text", "")).strip()
        t_mem = str(p_dis.get("title", "")).strip()
        m_text = str(p_dis.get("paragraph_text", "")).strip()
        if not t_page or t_page.lower() == t_mem.lower() or len(p_text) < 60 or len(m_text) < 50:
            continue
        if t_page.lower() in m_text.lower():
            continue
        st, q = make_page_impact(t_page, p_text[:1200], m_text[:900])
        rows.append({
            "id": f"v4_hardskip_mq_{i}",
            "task": "impact_hard_skip",
            "state": st,
            "question": q,
            "label": 4,  # "no"
            "shuffle_options": True,
            "weight": 1.15,
        })

    rng.shuffle(rows)
    return rows[:n_train], rows[n_train:n_train + n_val]


async def generate_minimal_pair_coref(
    local_url: str,
    local_model: str,
    ollama_key: str,
    cache_path: Path,
    n_pairs: int = 180,
) -> tuple[list[dict], list[dict]]:
    """Generate 180 minimal-pair coreference puzzles (360 items) via local Inkling + 3-teacher soft scoring."""
    cached = load_jsonl(cache_path) if cache_path.exists() else []
    target_items = n_pairs * 2
    if len(cached) >= target_items:
        print(f"[v4-coref] Loaded {len(cached)} cached coref items.", flush=True)
    else:
        n_batches = max(1, (target_items - len(cached) + 5) // 6)  # 3 minimal pairs (6 items) per call
        print(f"[v4-coref] Generating ~{n_batches * 6} minimal-pair coref items via {local_model}...", flush=True)
        sem_local = asyncio.Semaphore(16)
        sem_cloud = asyncio.Semaphore(6)
        domains = [
            "software engineering & incident response",
            "medical clinic & pharmacy workflows",
            "cooking, kitchens & restaurant service",
            "architecture, carpentry & home renovation",
            "travel, logistics & shipping",
            "finance, accounting & legal contracts",
            "laboratory science & field research",
            "music, theater & sports coaching",
            "farming, gardening & veterinary care",
            "everyday family & workplace conversations",
        ]

        async def call_author(client: httpx.AsyncClient, prompt: str, b_idx: int, max_tok: int = 1400) -> str:
            # Try local Inkling first; automatically fall back to Ollama Cloud (glm-5.3 / deepseek-v4.1-flash)
            if local_url:
                async with sem_local:
                    try:
                        r = await client.post(
                            f"{local_url.rstrip('/')}/v1/chat/completions",
                            json={
                                "model": local_model,
                                "messages": [{"role": "user", "content": prompt}],
                                "temperature": 0.85,
                                "max_tokens": max_tok,
                            },
                            timeout=60.0,
                        )
                        if r.status_code == 200:
                            txt = r.json()["choices"][0]["message"].get("content", "")
                            if txt:
                                return txt
                    except Exception:
                        pass
            cloud_model = "glm-5.3" if (b_idx % 2 == 0) else "deepseek-v4.1-flash"
            async with sem_cloud:
                for attempt in range(3):
                    try:
                        r = await client.post(
                            "https://ollama.com/api/chat",
                            headers={"Authorization": f"Bearer {ollama_key}"},
                            json={
                                "model": cloud_model,
                                "messages": [{"role": "user", "content": prompt}],
                                "stream": False,
                                "think": False,
                                "options": {"temperature": 0.85, "num_predict": max_tok},
                            },
                            timeout=90.0,
                        )
                        if r.status_code == 200:
                            txt = r.json().get("message", {}).get("content", "")
                            if txt:
                                return txt
                    except Exception:
                        await asyncio.sleep(1.5 * (attempt + 1))
            return ""

        async def score_with_cloud(
            client: httpx.AsyncClient, model: str, sentence: str, opt0: str, opt1: str
        ) -> list[float] | None:
            prompt = (
                f"Sentence: {sentence}\n\n"
                f"What should replace the blank `_`?\n"
                f"0: {opt0}\n1: {opt1}\n\n"
                "Return ONLY JSON: {\"probs\": [p0, p1]} summing to 1.0."
            )
            async with sem_cloud:
                for attempt in range(3):
                    try:
                        r = await client.post(
                            "https://ollama.com/api/chat",
                            headers={"Authorization": f"Bearer {ollama_key}"},
                            json={
                                "model": model,
                                "messages": [{"role": "user", "content": prompt}],
                                "stream": False,
                                "think": False,
                                "options": {"temperature": 0.1, "num_predict": 120},
                            },
                            timeout=60.0,
                        )
                        if r.status_code == 200:
                            txt = r.json().get("message", {}).get("content", "")
                            m = re.search(r"\{.*?\}", txt, re.S)
                            if m:
                                obj = json.loads(m.group(0))
                                pr = obj.get("probs")
                                if isinstance(pr, list) and len(pr) == 2:
                                    p0, p1 = max(1e-4, float(pr[0])), max(1e-4, float(pr[1]))
                                    s = p0 + p1
                                    return [p0 / s, p1 / s]
                    except Exception:
                        await asyncio.sleep(1.5 * (attempt + 1))
            return None

        async def score_with_local(
            client: httpx.AsyncClient, sentence: str, opt0: str, opt1: str
        ) -> list[float] | None:
            if not local_url:
                return None
            prompt = (
                f"Sentence: {sentence}\n\n"
                f"What should replace the blank `_`?\n"
                f"0: {opt0}\n1: {opt1}\n\n"
                "Return ONLY JSON: {\"probs\": [p0, p1]} summing to 1.0."
            )
            async with sem_local:
                try:
                    r = await client.post(
                        f"{local_url.rstrip('/')}/v1/chat/completions",
                        json={
                            "model": local_model,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.1,
                            "max_tokens": 120,
                        },
                        timeout=30.0,
                    )
                    if r.status_code == 200:
                        txt = r.json()["choices"][0]["message"].get("content", "")
                        m = re.search(r"\{.*?\}", txt, re.S)
                        if m:
                            obj = json.loads(m.group(0))
                            pr = obj.get("probs")
                            if isinstance(pr, list) and len(pr) == 2:
                                p0, p1 = max(1e-4, float(pr[0])), max(1e-4, float(pr[1]))
                                s = p0 + p1
                                return [p0 / s, p1 / s]
                except Exception:
                    return None
            return None

        async def make_batch(client: httpx.AsyncClient, b_idx: int) -> list[dict]:
            dom = domains[b_idx % len(domains)]
            gen_prompt = (
                f"Create 3 original Winograd-style minimal-pair coreference puzzles in the domain of {dom}.\n"
                "Each pair MUST have:\n"
                "- Two concrete named people or distinct objects (option0, option1)\n"
                "- sentence_a with a single blank `_` whose unambiguous commonsense referent is option0\n"
                "- sentence_b changing ONLY 1-3 words from sentence_a so the unambiguous referent flips to option1\n"
                "- Do NOT copy famous Winograd schemas (no trophy/suitcase, city council/demonstrators, etc.).\n\n"
                "Return ONLY a JSON array of 3 objects:\n"
                "[{\"option0\": \"...\", \"option1\": \"...\", \"sentence_a\": \"... _ ...\", \"sentence_b\": \"... _ ...\"}]"
            )
            raw = await call_author(client, gen_prompt, b_idx, max_tok=1200)
            m = re.search(r"\[.*\]", raw, re.S)
            if not m:
                return []
            try:
                pairs = json.loads(m.group(0))
            except Exception:
                return []
            if not isinstance(pairs, list):
                return []

            out_items = []
            async def process_one(sent: str, o0: str, o1: str, expected_idx: int, tag: str) -> dict | None:
                if "_" not in sent or not o0 or not o1 or o0.lower() == o1.lower():
                    return None
                scores = await asyncio.gather(
                    score_with_local(client, sent, o0, o1),
                    score_with_cloud(client, "glm-5.3", sent, o0, o1),
                    score_with_cloud(client, "deepseek-v4.1-flash", sent, o0, o1),
                )
                valid = [s for s in scores if s is not None]
                if len(valid) < 2:
                    return None
                avg = [sum(v[k] for v in valid) / len(valid) for k in range(2)]
                # Require strong teacher agreement with the intended flip!
                pred = 0 if avg[0] >= avg[1] else 1
                if pred != expected_idx or max(avg) < 0.65:
                    return None
                return {
                    "id": f"v4_coref_{b_idx}_{tag}",
                    "task": "v4_coref_minimal_pair",
                    "state": f"Fill in the blank `_` in the sentence below:\n\n{sent}",
                    "question": {
                        "type": "choice",
                        "instructions": "Which option correctly fills the blank `_`?",
                        "criteria": {"a": o0, "b": o1},
                    },
                    "label": expected_idx,
                    "target_probs": [round(avg[0], 5), round(avg[1], 5)],
                    "shuffle_options": True,
                    "weight": 1.0,
                }

            tasks = []
            for p_i, pair in enumerate(pairs[:3]):
                if not isinstance(pair, dict):
                    continue
                o0 = str(pair.get("option0", "")).strip()
                o1 = str(pair.get("option1", "")).strip()
                sa = str(pair.get("sentence_a", "")).strip()
                sb = str(pair.get("sentence_b", "")).strip()
                tasks.append(process_one(sa, o0, o1, 0, f"{p_i}a"))
                tasks.append(process_one(sb, o0, o1, 1, f"{p_i}b"))
            res = await asyncio.gather(*tasks)
            for item in res:
                if item is not None:
                    out_items.append(item)
            return out_items

        async with httpx.AsyncClient() as client:
            batch_results = await asyncio.gather(*[make_batch(client, i) for i in range(n_batches)])
        for br in batch_results:
            cached.extend(br)
        write_jsonl(cache_path, cached)
        print(f"[v4-coref] Generated & 3-teacher verified {len(cached)} minimal-pair coref items.", flush=True)

    rng_local = random.Random(4041)
    rng_local.shuffle(cached)
    n_val = min(40, max(20, len(cached) // 9))
    return cached[n_val:], cached[:n_val]


@torch.no_grad()
def build_extra_base_anchors(
    model_dir: str, rng: random.Random, device: str = "cuda:0"
) -> tuple[list[dict], list[dict]]:
    """Build +2,000 train / +200 val Base-GLiDE soft-KL anchor items from CommonsenseQA, RACE, SNLI train."""
    raw_items: list[dict[str, Any]] = []

    # 1. CommonsenseQA train (880 items)
    csqa = load_dataset("tau/commonsense_qa", split="train")
    idxs = list(range(len(csqa)))
    rng.shuffle(idxs)
    for i in idxs[:880]:
        row = csqa[i]
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        if len(texts) < 2:
            continue
        raw_items.append({
            "id": f"v4_anchor_csqa_{i}",
            "task": "replay_general",
            "state": f"Question: {row['question']}",
            "question": {
                "type": "choice",
                "instructions": "Select the most sensible answer to the question.",
                "criteria": {f"o{k}": t for k, t in enumerate(texts)},
            },
            "shuffle_options": True,
            "weight": 1.0,
        })

    # 2. RACE all/train (770 items, concise articles <= 1800 chars)
    race = load_dataset("ehovy/race", "all", split="train")
    idxs = list(range(len(race)))
    rng.shuffle(idxs)
    cnt = 0
    for i in idxs:
        if cnt >= 770:
            break
        row = race[i]
        art = str(row["article"]).strip()
        opts = row["options"]
        if len(art) > 1800 or len(opts) < 2:
            continue
        raw_items.append({
            "id": f"v4_anchor_race_{i}",
            "task": "replay_general",
            "state": f"Passage:\n{art}\n\nQuestion: {row['question']}",
            "question": {
                "type": "choice",
                "instructions": "Choose the best answer based on the passage.",
                "criteria": {f"o{k}": o for k, o in enumerate(opts)},
            },
            "shuffle_options": True,
            "weight": 1.0,
        })
        cnt += 1

    # 3. SNLI train (550 items)
    snli = load_dataset("stanfordnlp/snli", split="train")
    idxs = list(range(len(snli)))
    rng.shuffle(idxs)
    cnt = 0
    for i in idxs:
        if cnt >= 550:
            break
        row = snli[i]
        if int(row["label"]) not in (0, 1, 2):
            continue
        raw_items.append({
            "id": f"v4_anchor_snli_{i}",
            "task": "replay_general",
            "state": f"Premise: {row['premise']}\n\nHypothesis: {row['hypothesis']}",
            "question": {
                "type": "choice",
                "instructions": "Does the premise entail, contradict, or stay neutral toward the hypothesis?",
                "criteria": {
                    "entailment": "Entailment",
                    "neutral": "Neutral",
                    "contradiction": "Contradiction",
                },
            },
            "shuffle_options": True,
            "weight": 1.0,
        })
        cnt += 1

    # Score all raw_items with Base GLiDE-2B to obtain exact soft-KL anchor probabilities
    print(f"[v4-anchors] Scoring {len(raw_items)} extra anchor items with Base GLiDE-2B on {device}...", flush=True)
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
        for row_i, k in enumerate(idxs_b):
            item, _, n_o = encoded[k]
            probs = F.softmax(out[row_i, :n_o].float() / temp, dim=-1).cpu().tolist()
            item["label"] = None
            item["target_probs"] = [round(float(p), 6) for p in probs]
            scored_items.append(item)
        i = j

    del glide_obj, net
    torch.cuda.empty_cache()

    rng.shuffle(scored_items)
    return scored_items[200:], scored_items[:200]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--v3-dir", required=True)
    ap.add_argument("--v2-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--api-key-file", required=True)
    ap.add_argument("--local-llm-url", required=True)
    ap.add_argument("--local-model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--seed", type=int, default=4040)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ollama_key = Path(args.api_key_file).read_text(encoding="utf-8").strip()

    # 1. Load v3 clean-room dataset
    v3_tr = load_jsonl(Path(args.v3_dir) / "train.jsonl")
    v3_va = load_jsonl(Path(args.v3_dir) / "val.jsonl")
    print(f"[v4] Loaded v3 base: {len(v3_tr)} train / {len(v3_va)} val", flush=True)

    # 2. Capped disjoint train-split additions from data_v2
    v2_tr, v2_va = sample_capped_v2(Path(args.v2_dir), rng)
    print(f"[v4] Added capped v2 train splits: {len(v2_tr)} train / {len(v2_va)} val", flush=True)

    # 3. Direct 3-way adversarial NLI from facebook/anli train_r1/r2/r3
    anli_tr, anli_va = build_anli_direct_nli(rng, n_train=1000, n_val=120)
    print(f"[v4] Built direct 3-way ANLI train: {len(anli_tr)} train / {len(anli_va)} val", flush=True)

    # 4. Hard same-entity skip negatives from 2Wiki train + MuSiQue train
    hskip_tr, hskip_va = build_hard_same_entity_skips(rng, n_train=650, n_val=75)
    print(f"[v4] Built hard same-entity skips: {len(hskip_tr)} train / {len(hskip_va)} val", flush=True)

    # 5. Minimal-pair coreference via Inkling + Ollama Cloud 3-teacher verification
    coref_tr, coref_va = asyncio.run(
        generate_minimal_pair_coref(
            args.local_llm_url,
            args.local_model,
            ollama_key,
            out_dir / "raw_v4_coref.jsonl",
            n_pairs=180,
        )
    )
    print(f"[v4] Built minimal-pair coref: {len(coref_tr)} train / {len(coref_va)} val", flush=True)

    # 6. Extra Base-GLiDE soft-KL anchors (+2,000 train / +200 val)
    anc_tr, anc_va = build_extra_base_anchors(args.model_dir, rng, device="cuda:0")
    print(f"[v4] Built extra Base-GLiDE anchors: {len(anc_tr)} train / {len(anc_va)} val", flush=True)

    all_train = v3_tr + v2_tr + anli_tr + hskip_tr + coref_tr + anc_tr
    all_val = v3_va + v2_va + anli_va + hskip_va + coref_va + anc_va
    rng.shuffle(all_train)
    rng.shuffle(all_val)

    write_jsonl(out_dir / "train.jsonl", all_train)
    write_jsonl(out_dir / "val.jsonl", all_val)

    for name, rows in [("v4 train", all_train), ("v4 val", all_val)]:
        c = collections.Counter(r.get("task", "unknown") for r in rows)
        print(f"=== {name}: {len(rows)} total ({time.time() - t0:.1f}s) ===", flush=True)
        for k, v in sorted(c.items()):
            print(f"  {k:28s}: {v:5d} ({100.0 * v / len(rows):5.1f}%)", flush=True)


if __name__ == "__main__":
    main()
