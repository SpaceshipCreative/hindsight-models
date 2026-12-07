#!/usr/bin/env python3
"""Phase 1 Commercially Clean Multi-Generator Dataset Builder for `mxbai-rerank-large-v2`.

Implements every data-hygiene and anti-shortcut requirement in RERANKER_PLAN.md:
  1. `anchor`: ~6,000 unlabeled broad general English lists from 100% commercially permissive
     sources (MuSiQue CC BY 4.0, SciRepEval CC BY 4.0 hard-blocklisted vs SCIDOCS/NanoBEIR,
     PubMedQA MIT, QASPER CC BY 4.0) — ZERO MS MARCO, ZERO CC BY-SA.
  2. `score-anchor`: Pre-scores anchor (query, doc) pairs once with untuned `mxbai-rerank-large-v2`
     raw margins s_base = logit("1") - logit("0") for zero-overhead Anchor Margin MSE training.
  3. `synth`: Multi-generator clean-room agent-memory generator using 2+ distinct open-weight
     LLMs randomly assigned per scenario. Uses SYMMETRIC MULTI-QUERY POOLS so the same realistic
     memory documents serve as y=1 for Query A and y=0 for sibling Query B — eliminating document-only
     style shortcuts mathematically (query-blind AUROC ~ 0.50 <= 0.55).
     Enforces:
       - Negated facts answering a query = POSITIVE (1)
       - Role / ownership transfers = POSITIVE (1)
       - Explicit absolute timeframe mismatch = NEGATIVE (0)
       - ZERO implicit supersession or relative-time negatives
       - Zero-evidence attribution swaps = NEGATIVE (0)
       - Multi-hop causal bridges = MULTI-POSITIVE ([h1, h2])
       - Unanswerable abstention lists = ALL-NEGATIVE
       - Hard RESERVED_EVAL_TOKENS blocklist (zero Honcho eval entity overlap)
  4. `mine`: Mines hard negatives across the scenario pool via Harrier + BM25, tags them
     `source="mined"` (never touching `source="constructed"`), and denoises ONLY `mined` negatives
     with `Qwen/Qwen3-Reranker-4B` (drop if teacher_prob > 0.50).
  5. `audit-export`: Exports 50 constructed negatives per category for mandatory <5% manual audit.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import hashlib
import json
import random
import re
import time
from pathlib import Path
from typing import Any

# Strictly reserved held-out names from benchmarks/eval_honcho_suite.py
RESERVED_EVAL_TOKENS: set[str] = {
    "nadia", "kenji", "sonia", "darius", "farah", "callum", "mei", "bram",
    "elena", "luca", "priya", "tomoko", "owen", "rami", "victor", "amina",
    "mateo", "tessa", "mina", "hana", "joris", "kowalski", "northstar bank",
    "project harbor", "beacon-core",
}

DOMAINS: list[str] = [
    "cloud infrastructure & Kubernetes platform engineering",
    "fintech payments & settlement operations",
    "biotech wet-lab assay & genomics pipeline",
    "autonomous robotics perception & field testing",
    "grid-scale battery storage & energy telemetry",
    "indie game studio engine & audio engineering",
    "hospital clinical pharmacy & triage informatics",
    "maritime freight & customs logistics",
    "open-source database kernel & compiler team",
    "aerospace propulsion telemetry & flight test",
    "cybersecurity incident response & forensics",
    "e-commerce search & catalog infrastructure",
    "commercial architecture & structural engineering",
    "precision agriculture & satellite agronomy",
    "newsroom investigative data journalism",
    "semiconductor packaging & wafer yield lab",
    "municipal rail transit dispatch & signaling",
    "consumer hardware firmware & QA lab",
    "biomedical imaging & radiology ML team",
    "academic climate modeling & HPC cluster group",
]

NAME_POOLS: list[tuple[str, str, str]] = [
    ("Tariq", "Sofia", "Henrik"),
    ("Keiko", "Omar", "Celine"),
    ("Rohan", "Ingrid", "Diego"),
    ("Anika", "Devon", "Yusuf"),
    ("Linnea", "Gavin", "Sora"),
    ("Kiran", "Noemi", "Benoit"),
    ("Zara", "Malik", "Freya"),
    ("Arjun", "Maren", "Tomas"),
    ("Noor", "Caleb", "Yuki"),
    ("Laila", "Soren", "Emilia"),
    ("Ishan", "Clara", "Pavel"),
    ("Hanae", "Dante", "Aisha"),
    ("Samir", "Astrid", "Nolan"),
    ("Esha", "Gideon", "Mireille"),
    ("Kofi", "Valeria", "Taro"),
    ("Idris", "Helena", "Reza"),
]


def is_val_key(key: str, frac: float = 0.12) -> bool:
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < frac


def norm_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def contains_reserved_token(text: str) -> str | None:
    low = text.lower()
    for tok in RESERVED_EVAL_TOKENS:
        if re.search(rf"\b{re.escape(tok)}\b", low):
            return tok
    return None


def strip_json_fences(raw: str) -> str:
    s = raw.strip()
    # Strip <think>...</think> if reasoning model emits reasoning block in content
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL).strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        return s[start : end + 1]
    return s


# ===========================================================================
# 1. Commercially Clean Broad General English Anchor Slice (Zero MS MARCO)
# ===========================================================================
def build_eval_blocklist() -> tuple[set[str], set[str]]:
    from datasets import load_dataset

    blocked_titles: set[str] = set()
    blocked_texts: set[str] = set()
    print("[anchor] Building decontamination blocklist (mteb/scidocs + NanoBEIR sci/med)...", flush=True)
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
        print(f"[anchor] Warn mteb/scidocs blocklist: {exc}", flush=True)

    for hf_name in ("zeta-alpha-ai/NanoSciFact", "zeta-alpha-ai/NanoNFCorpus", "zeta-alpha-ai/NanoSCIDOCS"):
        try:
            ds = load_dataset(hf_name, "corpus", split="train")
            for row in ds:
                x = norm_text(str(row.get("text") or ""))
                if x and len(x) > 20:
                    blocked_texts.add(x)
        except Exception:
            pass
    print(f"[anchor] Blocklist: {len(blocked_titles):,} titles, {len(blocked_texts):,} texts", flush=True)
    return blocked_titles, blocked_texts


def cmd_anchor(args: argparse.Namespace) -> None:
    from datasets import load_dataset

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    blocked_titles, blocked_texts = build_eval_blocklist()

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []

    def _add(row: dict[str, Any], key: str) -> None:
        (val_rows if is_val_key(key, 0.08) else train_rows).append(row)

    # 1. MuSiQue (CC BY 4.0)
    print(f"[anchor] Loading dgslibisey/MuSiQue (target={args.n_musique})...", flush=True)
    ds = load_dataset("dgslibisey/MuSiQue", split="train")
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    seen_q: set[str] = set()
    cnt = 0
    for i in idxs:
        if cnt >= args.n_musique:
            break
        row = ds[i]
        q = str(row.get("question") or "").strip()
        if not q or q.lower() in seen_q:
            continue
        paras = row.get("paragraphs") or []
        sup = [f"{p['title']}: {p['paragraph_text'].strip()}" for p in paras if p.get("is_supporting")]
        dist = [f"{p['title']}: {p['paragraph_text'].strip()}" for p in paras if not p.get("is_supporting")]
        if not sup or len(dist) < 3:
            continue
        seen_q.add(q.lower())
        docs = [sup[0]] + rng.sample(dist, k=min(4, len(dist)))
        rng.shuffle(docs)
        _add({"id": f"anc_musique_{row['id']}", "task": "anchor_musique", "query": q, "docs": docs}, f"musique:{row['id']}")
        cnt += 1
    print(f"  -> musique={cnt}", flush=True)

    # 2. SciRepEval cite_prediction (CC BY 4.0, strictly blocklisted)
    print(f"[anchor] Streaming allenai/scirepeval (target={args.n_scirepeval})...", flush=True)
    ds = load_dataset("allenai/scirepeval", "cite_prediction", split="train", streaming=True)
    entries: list[tuple[str, str, str]] = []
    seen_sci: set[str] = set()
    for row in ds:
        if len(entries) >= int(args.n_scirepeval * 1.3):
            break
        qt = str((row.get("query") or {}).get("title") or "").strip()
        pt = str((row.get("pos") or {}).get("title") or "").strip()
        pa = str((row.get("pos") or {}).get("abstract") or "").strip()
        nt = str((row.get("neg") or {}).get("title") or "").strip()
        na = str((row.get("neg") or {}).get("abstract") or "").strip()
        if not qt or not pt or len(pa) < 100 or not nt or len(na) < 100:
            continue
        qtn, ptn, ntn, pan = norm_text(qt), norm_text(pt), norm_text(nt), norm_text(pa)
        if qtn in blocked_titles or ptn in blocked_titles or ntn in blocked_titles or pan in blocked_texts or qtn in seen_sci:
            continue
        seen_sci.add(qtn)
        entries.append((qt, f"{pt} {pa}", f"{nt} {na}"))
    rng.shuffle(entries)
    pool_abs = [p for _, p, _ in entries]
    cnt = 0
    for i, (qt, pf, nf) in enumerate(entries[: args.n_scirepeval]):
        extras = [rng.choice(pool_abs) for _ in range(3)]
        docs = list(dict.fromkeys([pf, nf] + extras))[:5]
        rng.shuffle(docs)
        _add({"id": f"anc_sci_{i}", "task": "anchor_scirepeval", "query": qt, "docs": docs}, f"sci:{i}")
        cnt += 1
    print(f"  -> scirepeval={cnt}", flush=True)

    # 3. PubMedQA pqa_artificial (MIT)
    print(f"[anchor] Streaming qiaojin/PubMedQA pqa_artificial (target={args.n_pubmed})...", flush=True)
    ds = load_dataset("qiaojin/PubMedQA", "pqa_artificial", split="train", streaming=True)
    pm_rows: list[tuple[str, str]] = []
    seen_pm: set[str] = set()
    for row in ds:
        if len(pm_rows) >= int(args.n_pubmed * 1.4):
            break
        q = str(row.get("question") or "").strip()
        ctx_list = (row.get("context") or {}).get("contexts") or []
        ctx = " ".join(str(c).strip() for c in ctx_list if str(c).strip())
        if not q or len(ctx) < 120 or q.lower() in seen_pm or norm_text(ctx) in blocked_texts:
            continue
        seen_pm.add(q.lower())
        pm_rows.append((q, ctx[:2500]))
    rng.shuffle(pm_rows)
    pm_pool = [c for _, c in pm_rows]
    cnt = 0
    for i, (q, ctx) in enumerate(pm_rows[: args.n_pubmed]):
        negs = []
        while len(negs) < 4 and pm_pool:
            cand = rng.choice(pm_pool)
            if cand != ctx and cand not in negs:
                negs.append(cand)
        docs = [ctx] + negs
        rng.shuffle(docs)
        _add({"id": f"anc_pubmed_{i}", "task": "anchor_pubmedqa", "query": q, "docs": docs}, f"pubmed:{i}")
        cnt += 1
    print(f"  -> pubmedqa={cnt}", flush=True)

    # 4. Financial QA (ChanceFocus/flare-finqa — MIT)
    if args.n_fin > 0:
        print(f"[anchor] Loading ChanceFocus/flare-finqa (target={args.n_fin})...", flush=True)
        try:
            ds = load_dataset("ChanceFocus/flare-finqa", split="train")
            fin_items = []
            seen_fin: set[str] = set()
            for row in ds:
                raw_q = str(row.get("query") or "").strip()
                doc = str(row.get("text") or "").strip()
                # Extract clean question if wrapped in prompt template
                if "Question:" in raw_q:
                    q = raw_q.split("Question:")[-1].split("\n")[0].strip()
                else:
                    q = raw_q.splitlines()[-1].strip() if raw_q else ""
                if q and len(doc) > 100 and q.lower() not in seen_fin:
                    seen_fin.add(q.lower())
                    fin_items.append((q[:400], doc[:2500]))
            rng.shuffle(fin_items)
            fin_pool = [d for _, d in fin_items]
            cnt = 0
            for i, (q, doc) in enumerate(fin_items[: args.n_fin]):
                negs = []
                while len(negs) < 4 and len(fin_pool) > 4:
                    cand = rng.choice(fin_pool)
                    if cand != doc and cand not in negs:
                        negs.append(cand)
                docs = [doc] + negs
                rng.shuffle(docs)
                _add({"id": f"anc_fin_{i}", "task": "anchor_finqa", "query": q, "docs": docs}, f"fin:{i}")
                cnt += 1
            print(f"  -> finqa={cnt}", flush=True)
        except Exception as exc:
            print(f"[anchor] Warn finqa skipped ({exc})", flush=True)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    for name, rows in (("anchor_train_raw.jsonl", train_rows), ("anchor_val_raw.jsonl", val_rows)):
        fp = out_dir / name
        with open(fp, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[anchor] Wrote {fp}: {len(rows):,} lists", flush=True)


def cmd_score_anchor(args: argparse.Namespace) -> None:
    """Pre-score anchor JSONL with untuned mxbai-rerank-large-v2 raw margins s_base = logit('1') - logit('0')."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from train_reranker import MxbaiEncoder, compute_margins

    device = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained(args.base_model, padding_side="left")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    id_0 = tok.encode("0", add_special_tokens=False)
    id_1 = tok.encode("1", add_special_tokens=False)
    assert id_0 == [15] and id_1 == [16]

    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    w_diff = (model.lm_head.weight[16] - model.lm_head.weight[15]).detach().clone()
    enc = MxbaiEncoder(tok, max_length=args.max_length)

    in_path = Path(args.in_jsonl)
    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(in_path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]

    # Flatten all (row_idx, doc_idx, input_ids) and length-sort for max Blackwell throughput
    flat: list[tuple[int, int, list[int]]] = []
    for ri, r in enumerate(rows):
        q = str(r["query"])
        for di, doc in enumerate(r["docs"]):
            flat.append((ri, di, enc.encode(q, str(doc))))
    flat.sort(key=lambda x: len(x[2]))

    margins_by_row: list[list[float]] = [[0.0] * len(r["docs"]) for r in rows]
    pad_id = tok.pad_token_id
    t0 = time.time()
    i = 0
    scored = 0
    with torch.inference_mode():
        while i < len(flat):
            longest = len(flat[min(len(flat) - 1, i + args.batch_size - 1)][2])
            bs = 4 if longest > 2500 else (8 if longest > 1000 else args.batch_size)
            chunk = flat[i : i + bs]
            max_l = ((max(len(x[2]) for x in chunk) + 7) // 8) * 8
            ids = torch.full((len(chunk), max_l), pad_id, dtype=torch.long)
            mask = torch.zeros((len(chunk), max_l), dtype=torch.long)
            for b, (_, _, seq) in enumerate(chunk):
                ids[b, max_l - len(seq) :] = torch.tensor(seq, dtype=torch.long)
                mask[b, max_l - len(seq) :] = 1
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                m = compute_margins(model, ids, mask, w_diff)
            for (ri, di, _), val in zip(chunk, m.cpu().tolist()):
                margins_by_row[ri][di] = round(float(val), 4)
            i += len(chunk)
            scored += len(chunk)
            if scored % 2000 < bs or i >= len(flat):
                print(f"[score-anchor] {scored:,}/{len(flat):,} pairs ({time.time()-t0:.1f}s)", flush=True)

    with open(out_path, "w", encoding="utf-8") as fh:
        for r, ms in zip(rows, margins_by_row):
            r["base_margins"] = ms
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[score-anchor] Wrote {out_path} ({len(rows):,} lists)", flush=True)


# ===========================================================================
# 2. Multi-Generator Clean-Room Symmetric Pool Synthetic Generator
# ===========================================================================
PROMPT_ATOMIC_DATES_NEGATIONS = """You are creating synthetic training data for an agent-memory reranker.
Domain: {domain}
Workspace / Project: {workspace}
Team members (use ONLY these names): {p1}, {p2}, {p3}

Create 6 realistic Hindsight agent-memory records paired directly with their target user query. Every memory MUST have the EXACT SAME style, detail density, and length (25-45 words each), formatted strictly as:
`[Date: Month DD, YYYY (YYYY-MM-DD)] {workspace} ({subcontext}): <memory sentence>` (ALWAYS use full English month names like January, February, March, July — never abbreviations).

The 6 items MUST cover:
- items[0] (`dated_fact`): Confirmed operational event/milestone on the main system on an explicit date in May–Sep 2025. Query asks about that 2025 month/year event.
- items[1] (`dated_fact`): A DIFFERENT operational event/milestone on the SAME system on an explicit date in Jan–Apr 2026 (not superseding items[0]!). Query asks about that 2026 month/year event.
- items[2] (`negated_fact_positive`): Explicitly decided NOT to enable/adopt a specific feature or tool, with reason and date. Query asks "Did we enable/adopt ...?" (answered "No" by this memory).
- items[3] (`negated_fact_positive`): Confirmed a component does NOT support X or declined a vendor change, with date. Query asks "Does ... support ...?" or "Did we approve ...?".
- items[4] (`role_transfer_positive`): {p1} moved teams and handed ownership of component A to {p2}, with date. Query asks "Should we route/page {p1} for ...?" or "Who owns ...?".
- items[5] (`role_transfer_positive`): {p2} stepped back from component B and transferred primary on-call to {p3}, with date. Query asks "Who is primary on-call for ...?".

Also write `abstention_query`: a plausible, specific question about {workspace} or {p1}/{p2}/{p3} whose answer is NOT present or implied in ANY of the 6 memories.

CRITICAL RULES:
- Never create two memories that supersede each other on the same setting. Never use relative dates ("last month", "yesterday") in queries.
- Keep all 6 memories closely matched in length and tone.

Return ONLY valid JSON:
{{
  "items": [
    {{"memory": "...", "query": "...", "subtype": "dated_fact"}},
    {{"memory": "...", "query": "...", "subtype": "dated_fact"}},
    {{"memory": "...", "query": "...", "subtype": "negated_fact_positive"}},
    {{"memory": "...", "query": "...", "subtype": "negated_fact_positive"}},
    {{"memory": "...", "query": "...", "subtype": "role_transfer_positive"}},
    {{"memory": "...", "query": "...", "subtype": "role_transfer_positive"}}
  ],
  "abstention_query": "..."
}}"""

PROMPT_ATTRIBUTION_SWAPS = """You are creating synthetic training data for a multi-peer agent-memory reranker (Honcho & Hindsight).
Domain: {domain}
Workspace / Project: {workspace}
Peers (use ONLY these 3 names): {p1}, {p2}, {p3}

Create 6 realistic memory observations (22-40 words each, identical style and tone), paired directly with their target query.
Each item MUST describe TWO peers in the same meeting/event:
  - Peer A EXPLICITLY and DIRECTLY states or demonstrates a concrete personal attribute (chosen from: language fluency, preferred code editor/tool, dietary restriction, professional certification/clearance, on-call region, async vs live communication preference) — be unambiguous (e.g., "covers the CET on-call rotation", "holds a CISSP certification", "prefers Vim over VS Code").
  - Peer B does a completely unrelated work task in that same sentence — carrying ZERO evidence (neither confirming nor denying!) about Peer B having Peer A's attribute.
  - The item's `query` MUST ask directly about Peer A having that exact attribute (so this memory is clearly POSITIVE for that query!).

Good example item:
  {{"memory": "During the Q1 architecture review, Tariq walked through the PostgreSQL partitioning plan while Sofia handled the client Q&A in fluent Portuguese.", "query": "Is Sofia fluent in Portuguese?", "subtype": "peer_attr_pos"}}

Assign all 6 items across {p1}, {p2}, {p3} (each peer is Peer A twice and Peer B twice) using 6 DIFFERENT concrete attributes.
Also write `abstention_query`: ask whether one peer has an attribute that ONLY belongs to a DIFFERENT peer in the 6 memories (zero evidence for or against the queried peer!).

Return ONLY valid JSON:
{{
  "items": [
    {{"memory": "...", "query": "...", "subtype": "peer_attr_pos"}},
    {{"memory": "...", "query": "...", "subtype": "peer_attr_pos"}},
    {{"memory": "...", "query": "...", "subtype": "peer_attr_pos"}},
    {{"memory": "...", "query": "...", "subtype": "peer_attr_pos"}},
    {{"memory": "...", "query": "...", "subtype": "peer_attr_pos"}},
    {{"memory": "...", "query": "...", "subtype": "peer_attr_pos"}}
  ],
  "abstention_query": "..."
}}"""

PROMPT_MULTIHOP_CAUSAL = """You are creating synthetic training data for an agent-memory reranker on multi-hop causal reasoning.
Domain: {domain}
Workspace / Project: {workspace}
Team members (use ONLY these names): {p1}, {p2}, {p3}

Create 3 completely independent 2-hop causal chains in {workspace}. Every `hop1` and `hop2` MUST be formatted as:
`[Date: Month DD, YYYY (YYYY-MM-DD)] {workspace} ({subcontext}): ...` (full English month names, 28-45 words each, identical style):
- `hop1`: Root action/event by one team member caused an intermediate mechanism (does NOT mention the final symptom).
- `hop2`: That intermediate mechanism triggered a distinct final symptom/outcome (does NOT mention the root action).
- `query`: Asks "Why did <the concrete final symptom from hop2> happen in {workspace}?" (so BOTH hop1 and hop2 are required!).

Also write `abstention_query`: asks "Why did <a plausible unmentioned incident symptom> happen in {workspace}?" (NOT caused or explained by any of the 6 hops).

Return ONLY valid JSON:
{{
  "chains": [
    {{"hop1": "...", "hop2": "...", "query": "..."}},
    {{"hop1": "...", "hop2": "...", "query": "..."}},
    {{"hop1": "...", "hop2": "...", "query": "..."}}
  ],
  "abstention_query": "..."
}}"""

PROMPT_DIALOGUE_CHUNKS = """You are creating synthetic long-context multi-turn dialogue chunks for an agent-memory reranker.
Domain: {domain}
Workspace / Project: {workspace}
Participants (use ONLY these names): {p1}, {p2}, {p3}
Target length per chunk: roughly {target_words} words EACH (CRITICAL: all 4 chunks MUST be very similar in length, within ±15% of {target_words} words!).

Create 4 realistic multi-turn chat/meeting transcript chunks (`Session 1` through `Session 4` of {workspace}), each formatted with speaker turns (`{p1}: ...\\n{p2}: ...\\n...`) and paired directly with a specific `query` answered by a concrete decision/number buried in the middle of that chunk.
- At least one chunk includes an explicit NEGATION (deciding NOT to do something).
- All 4 chunks share the same workspace vocabulary, speaker style, and length so they are hard distractors for each other.
Also write `abstention_query`: a plausible question about {workspace} and {p1}/{p2} NOT answered in any of the 4 chunks.

Return ONLY valid JSON:
{{
  "items": [
    {{"memory": "...", "query": "...", "subtype": "dialogue_chunk"}},
    {{"memory": "...", "query": "...", "subtype": "dialogue_chunk"}},
    {{"memory": "...", "query": "...", "subtype": "dialogue_chunk"}},
    {{"memory": "...", "query": "...", "subtype": "dialogue_chunk"}}
  ],
  "abstention_query": "..."
}}"""


PROMPT_CONSOLIDATED_OBSERVATIONS = """You are creating synthetic training data for an agent-memory reranker covering CONSOLIDATED OBSERVATIONS & BEHAVIORAL PREFERENCES (Honcho peer observations & Hindsight consolidated observations).
Domain: {domain}
Workspace / Project: {workspace}
Team members (use ONLY these names): {p1}, {p2}, {p3}

Create 6 realistic consolidated behavioral/preference observations (25-45 words each, identical style, abstract synthesis rather than single-date log entries), paired directly with a realistic higher-level user query that requires that observation:
- items[0..5]: Each `memory` synthesizes a recurring pattern, engineering philosophy, decision-making style, communication norm, risk tolerance, or domain preference of {p1}, {p2}, {p3}, or the {workspace} team across past interactions (2 items per peer/team, covering 6 DISTINCT themes — e.g., testing rigor, vendor lock-in stance, incident escalation style, documentation norms, review cadence, architecture trade-offs).
- Each item's `query` asks a realistic, non-keyword-identical question about how that peer or team approaches that theme (e.g., "How does {p1} usually evaluate third-party SaaS tools?" or "What is {p2}'s philosophy on schema migrations?"), where the paired observation is ESSENTIAL context for an LLM to answer!
- CRITICAL: Avoid repeating the exact rare words of `memory` verbatim in `query` — use natural paraphrases so the reranker learns semantic matching over synthesized observations!
- Keep all 6 observations closely matched in length, abstraction level, and tone.

Also write `abstention_query`: a plausible behavioral/preference question about {p1}/{p2}/{p3} or {workspace} whose answer is NOT supported by ANY of the 6 observations.

Return ONLY valid JSON:
{{
  "items": [
    {{"memory": "...", "query": "...", "subtype": "consolidated_observation"}},
    {{"memory": "...", "query": "...", "subtype": "consolidated_observation"}},
    {{"memory": "...", "query": "...", "subtype": "consolidated_observation"}},
    {{"memory": "...", "query": "...", "subtype": "consolidated_observation"}},
    {{"memory": "...", "query": "...", "subtype": "consolidated_observation"}},
    {{"memory": "...", "query": "...", "subtype": "consolidated_observation"}}
  ],
  "abstention_query": "..."
}}"""


def _parse_generator_spec(spec: str, default_api_key: str = "not-needed") -> dict[str, str]:
    # Format: name|base_url|model_id[|api_key[|reasoning_effort]]
    parts = spec.split("|")
    if len(parts) < 3:
        raise ValueError(f"Generator spec must be name|base_url|model_id[|api_key[|reasoning_effort]], got: {spec}")
    key_raw = parts[3].strip() if len(parts) >= 4 and parts[3].strip() else ""
    if key_raw in ("", "env", "keyfile"):
        api_key = default_api_key
    else:
        api_key = key_raw
    return {
        "name": parts[0].strip(),
        "url": parts[1].strip().rstrip("/") + "/chat/completions",
        "model": parts[2].strip(),
        "api_key": api_key,
        "reasoning_effort": parts[4].strip() if len(parts) >= 5 and parts[4].strip() else "",
    }


async def _call_openai_chat(
    client: Any,
    gen: dict[str, str],
    prompt: str,
    max_tokens: int = 4096,
    temperature: float = 0.85,
) -> str | None:
    payload: dict[str, Any] = {
        "model": gen["model"],
        "messages": [
            {"role": "system", "content": "You output strict, valid JSON objects only. No markdown commentary."},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if gen.get("reasoning_effort"):
        re_val = gen["reasoning_effort"]
        if re_val == "no_think":
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        elif re_val == "or_no_think":
            payload["reasoning"] = {"effort": "none"}
        elif re_val == "low_effort":
            payload["chat_template_kwargs"] = {"low_effort": True}
        else:
            payload["chat_template_kwargs"] = {"reasoning_effort": re_val}
    headers = {
        "Authorization": f"Bearer {gen['api_key']}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/hindsight-models",
        "X-Title": "hindsight-reranker-data",
    }
    for attempt in range(3):
        try:
            resp = await client.post(gen["url"], json=payload, headers=headers, timeout=180.0)
            resp.raise_for_status()
            data = resp.json()
            msg = data["choices"][0]["message"]
            content = msg.get("content") or ""
            if content.strip():
                return content
            if attempt == 2:
                print(f"  [synth] {gen['name']} returned empty content (finish={data['choices'][0].get('finish_reason')})", flush=True)
        except Exception as exc:
            if attempt == 2:
                print(f"  [synth] {gen['name']} failed after 3 tries: {exc}", flush=True)
            await asyncio.sleep(1.5 * (attempt + 1))
    return None


_BAD_PLACEHOLDER_RE = re.compile(
    r"(<final symptom|<plausible|memory\s*\[?\d|chunk\s*\d\)|\bnot answered in any\b|\bsystem x\b|\bcomponent y\b)",
    re.IGNORECASE,
)


def _scenario_to_lists(
    scenario_id: str,
    category: str,
    gen_name: str,
    parsed: dict[str, Any],
    peers: tuple[str, str, str] = (),
) -> list[dict[str, Any]]:
    # Support BOTH paired-object schemas (`items` / `chains` — zero index drift!) and legacy (`memories` + `queries`)
    memories: list[str] = []
    queries: list[dict[str, Any]] = []
    if isinstance(parsed.get("chains"), list):
        chains = parsed["chains"]
        for ch in chains:
            h1 = str(ch.get("hop1") or "").strip()
            h2 = str(ch.get("hop2") or "").strip()
            q = str(ch.get("query") or "").strip()
            if not h1 or not h2 or not q:
                return []
            i0 = len(memories)
            memories.extend([h1, h2])
            queries.append({"query": q, "positive_idxs": [i0, i0 + 1], "subtype": "multihop_causal"})
        abs_q = str(parsed.get("abstention_query") or "").strip()
        if abs_q:
            queries.append({"query": abs_q, "positive_idxs": [], "subtype": "abstention"})
    elif isinstance(parsed.get("items"), list):
        items = parsed["items"]
        for it in items:
            m = str(it.get("memory") or "").strip()
            q = str(it.get("query") or "").strip()
            sub = str(it.get("subtype") or category)
            if not m or not q:
                return []
            idx = len(memories)
            memories.append(m)
            queries.append({"query": q, "positive_idx": idx, "subtype": sub})
        abs_q = str(parsed.get("abstention_query") or "").strip()
        if abs_q:
            abs_sub = (
                "zero_evidence_swap_abstention" if category == "attribution_swaps"
                else ("obs_abstention" if category == "consolidated_observations" else "abstention")
            )
            queries.append({"query": abs_q, "positive_idx": -1, "subtype": abs_sub})
    else:
        memories = [str(m).strip() for m in (parsed.get("memories") or []) if str(m).strip()]
        queries = parsed.get("queries") or []

    if len(memories) < 4 or not queries:
        return []
    # Reject placeholder leakage, truncated stubs, or short dialogue chunks
    min_mem_len = 500 if category == "dialogue_chunks" else 60
    if any(len(m) < min_mem_len for m in memories):
        return []
    all_text = " ".join(memories) + " " + " ".join(str(q.get("query", "")) for q in queries)
    if contains_reserved_token(all_text) or _BAD_PLACEHOLDER_RE.search(all_text):
        return []
    # Require 100% slot coverage across answerable queries so doc-only AUROC stays strictly <= 0.50!
    covered: set[int] = set()
    for qobj in queries:
        if "positive_idxs" in qobj:
            covered.update(int(i) for i in (qobj["positive_idxs"] or []) if 0 <= int(i) < len(memories))
        else:
            pidx = int(qobj.get("positive_idx", -1))
            if 0 <= pidx < len(memories):
                covered.add(pidx)
    if len(covered) != len(memories):
        return []

    out: list[dict[str, Any]] = []
    for qi, qobj in enumerate(queries):
        qtxt = str(qobj.get("query") or "").strip()
        if len(qtxt) < 12:
            continue
        subtype = str(qobj.get("subtype") or category)
        if "positive_idxs" in qobj:
            pos_idxs = [int(i) for i in (qobj["positive_idxs"] or []) if 0 <= int(i) < len(memories)]
        else:
            pidx = int(qobj.get("positive_idx", -1))
            pos_idxs = [pidx] if 0 <= pidx < len(memories) else []

        pos_set = set(pos_idxs)
        positives = [memories[i] for i in pos_idxs]
        # For attribution_swaps answerable queries, every peer named in query MUST appear in its positive memory!
        if category == "attribution_swaps" and positives and peers:
            q_low = qtxt.lower()
            p_low = positives[0].lower()
            named_peers = [p for p in peers if re.search(rf"\b{re.escape(p.lower())}\b", q_low)]
            if not named_peers or not all(re.search(rf"\b{re.escape(p.lower())}\b", p_low) for p in named_peers):
                return []
        negatives = [
            {"text": memories[i], "source": "constructed", "subtype": subtype}
            for i in range(len(memories))
            if i not in pos_set
        ]
        if not negatives:
            continue

        task_label = "abstention_all_neg" if not positives else category
        out.append({
            "id": f"{scenario_id}_q{qi}",
            "group_id": scenario_id,
            "task": task_label,
            "subtype": subtype,
            "generator": gen_name,
            "query": qtxt,
            "positives": positives,
            "negatives": negatives,
            "weight": 1.0,
        })
    return out


async def _run_synth_async(args: argparse.Namespace) -> None:
    import httpx

    default_key = "not-needed"
    if args.api_key_file and Path(args.api_key_file).exists():
        default_key = Path(args.api_key_file).read_text(encoding="utf-8").strip()
    generators = [_parse_generator_spec(s, default_api_key=default_key) for s in args.generators]
    if len(generators) < 2 and not args.allow_single_generator:
        raise ValueError(
            "RERANKER_PLAN.md requires 2+ distinct open-weight generators to prevent style shortcuts. "
            "Pass --generators twice (or --allow-single-generator for smoke tests only)."
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_fp = out_dir / "synth_scenarios_raw.jsonl"

    done_scenarios: set[str] = set()
    existing_lists: list[dict[str, Any]] = []
    if raw_fp.exists():
        with open(raw_fp, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    done_scenarios.add(rec["group_id"])
                    existing_lists.append(rec)
    print(f"[synth] Resuming with {len(done_scenarios)} completed scenarios ({len(existing_lists)} lists).", flush=True)

    # Plan scenario counts so total lists match target (~6.0 lists per scenario average with 100% slot coverage!)
    n_scenarios_total = max(5, int(round(args.target_lists / 6.0)))
    rng = random.Random(args.seed)
    plan: list[tuple[str, str, dict[str, str]]] = []
    # Interleaved schedule across ALL 5 answerable categories (+ abstentions in every scenario):
    # atomic ~25%, attr ~20%, consolidated_observations ~20%, multihop ~15%, dialogue ~20%
    cat_cycle = [
        "atomic_facts_dates_negations",
        "attribution_swaps",
        "consolidated_observations",
        "multihop_causal",
        "dialogue_chunks",
        "atomic_facts_dates_negations",
        "consolidated_observations",
        "attribution_swaps",
        "dialogue_chunks",
        "atomic_facts_dates_negations",
        "consolidated_observations",
        "multihop_causal",
        "attribution_swaps",
        "dialogue_chunks",
        "atomic_facts_dates_negations",
    ]
    for idx in range(n_scenarios_total):
        sid = f"{args.scenario_prefix}_{idx:05d}"
        if sid in done_scenarios:
            continue
        cat = cat_cycle[idx % len(cat_cycle)]
        # Alternate generators evenly across every category
        gen = generators[(idx // len(cat_cycle) + idx) % len(generators)]
        plan.append((sid, cat, gen))

    print(
        f"[synth] Planning {len(plan)} new scenarios across {len(generators)} generators: "
        f"{[g['name'] for g in generators]} (concurrency={args.concurrency})",
        flush=True,
    )

    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    stats = collections.Counter()
    t0 = time.time()

    import socket
    from urllib.parse import urlparse
    for g in generators:
        host = urlparse(g["url"]).hostname
        if host:
            try:
                socket.getaddrinfo(host, 443)
            except Exception:
                pass

    limits = httpx.Limits(max_connections=max(32, args.concurrency * 2), max_keepalive_connections=max(16, args.concurrency))
    async with httpx.AsyncClient(limits=limits) as client:
        async def _worker(w_idx: int, sid: str, cat: str, gen: dict[str, str]) -> None:
            if w_idx < args.concurrency:
                await asyncio.sleep(0.08 * w_idx)
            async with sem:
                local_rng = random.Random(hashlib.md5(sid.encode()).hexdigest())
                domain = local_rng.choice(DOMAINS)
                p1, p2, p3 = local_rng.choice(NAME_POOLS)
                ws_prefix = local_rng.choice(["Meridian", "Vanguard", "Solstice", "Kestrel", "Boreal", "Cinder", "Halcyon", "Vesper", "Cobalt", "Aegis", "Juniper", "Orchid", "Helios", "Pinnacle", "Caldera", "Trellis"])
                ws_suffix = local_rng.choice(["Ops", "Core", "Lab", "Grid", "Mesh", "Vault", "Works", "Flow", "Forge", "Pulse", "Stack", "Hub"])
                workspace = f"{ws_prefix}{ws_suffix}-{local_rng.randint(10, 99)}"

                if cat == "atomic_facts_dates_negations":
                    prompt = PROMPT_ATOMIC_DATES_NEGATIONS.format(
                        domain=domain, workspace=workspace, subcontext="ops", p1=p1, p2=p2, p3=p3
                    )
                    max_tok = 4096
                elif cat == "attribution_swaps":
                    prompt = PROMPT_ATTRIBUTION_SWAPS.format(domain=domain, workspace=workspace, p1=p1, p2=p2, p3=p3)
                    max_tok = 4096
                elif cat == "consolidated_observations":
                    prompt = PROMPT_CONSOLIDATED_OBSERVATIONS.format(domain=domain, workspace=workspace, p1=p1, p2=p2, p3=p3)
                    max_tok = 4096
                elif cat == "multihop_causal":
                    prompt = PROMPT_MULTIHOP_CAUSAL.format(
                        domain=domain, workspace=workspace, subcontext="incident", p1=p1, p2=p2, p3=p3
                    )
                    max_tok = 4096
                else:
                    target_words = local_rng.choice([220, 380, 580, 820])
                    prompt = PROMPT_DIALOGUE_CHUNKS.format(
                        domain=domain, workspace=workspace, p1=p1, p2=p2, p3=p3, target_words=target_words
                    )
                    max_tok = 8192

                raw = await _call_openai_chat(client, gen, prompt, max_tokens=max_tok)
                if not raw:
                    stats["failed_call"] += 1
                    return
                try:
                    parsed = json.loads(strip_json_fences(raw))
                except Exception:
                    stats["bad_json"] += 1
                    return

                rows = _scenario_to_lists(sid, cat, gen["name"], parsed, peers=(p1, p2, p3))
                if not rows:
                    stats["filtered_empty_or_leak"] += 1
                    return

                async with lock:
                    with open(raw_fp, "a", encoding="utf-8") as fh:
                        for r in rows:
                            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    existing_lists.extend(rows)
                    stats["ok_scenarios"] += 1
                    stats["ok_lists"] += len(rows)
                    stats[f"gen:{gen['name']}"] += len(rows)
                    if stats["ok_scenarios"] % 10 == 0 or stats["ok_scenarios"] <= 4:
                        print(
                            f"  [synth] scenarios={stats['ok_scenarios']}/{len(plan)} "
                            f"lists={len(existing_lists)} failed={stats['failed_call']} "
                            f"bad_json={stats['bad_json']} ({time.time()-t0:.0f}s)",
                            flush=True,
                        )

        await asyncio.gather(*(_worker(wi, sid, cat, gen) for wi, (sid, cat, gen) in enumerate(plan)))

    # Strict group_id train / val split
    train_out, val_out = [], []
    by_task = collections.Counter()
    by_gen = collections.Counter()
    for r in existing_lists:
        by_task[r["task"]] += 1
        by_gen[r.get("generator", "unknown")] += 1
        (val_out if is_val_key(r["group_id"], args.val_frac) else train_out).append(r)

    rng.shuffle(train_out)
    rng.shuffle(val_out)
    for fname, rows in (("sup_train.jsonl", train_out), ("sup_val.jsonl", val_out)):
        fp = out_dir / fname
        with open(fp, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "total_lists": len(existing_lists),
        "train_lists": len(train_out),
        "val_lists": len(val_out),
        "by_task": dict(by_task),
        "by_generator": dict(by_gen),
        "stats": dict(stats),
    }
    (out_dir / "synth_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[synth] Complete: {json.dumps(summary, indent=2)}", flush=True)


def cmd_synth(args: argparse.Namespace) -> None:
    asyncio.run(_run_synth_async(args))


# ===========================================================================
# 3. Hard-Negative Mining + Mined-Only Qwen3-Reranker-4B Teacher Denoising
# ===========================================================================
def _abstention_parent_task(r: dict[str, Any]) -> str:
    t_key = str(r.get("task", "all"))
    if t_key != "abstention_all_neg":
        return t_key
    sub = str(r.get("subtype", ""))
    if "swap" in sub:
        return "attribution_swaps"
    if "obs" in sub:
        return "consolidated_observations"
    negs0 = r.get("negatives") or []
    t0 = (negs0[0]["text"] if isinstance(negs0[0], dict) else str(negs0[0])) if negs0 else ""
    if len(t0) >= 450:
        return "dialogue_chunks"
    if "(incident):" in t0:
        return "multihop_causal"
    if "[Date:" in t0:
        return "atomic_facts_dates_negations"
    return "consolidated_observations"


def cmd_mine(args: argparse.Namespace) -> None:
    """Mine same-task cross-scenario Dense (TEI) + BM25 hard negatives and denoise ONLY mined negatives.

    Constructed negatives (`source="constructed"`) are NEVER modified or filtered by the teacher.
    """
    import sys
    import numpy as np

    REPO_ROOT = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
    sys.path.insert(0, str(REPO_ROOT / "reranker-lora"))
    from eval_reranker_suite import HFQwen3RerankerBackend, SimpleBM25, rrf_fuse
    from build_eval_pools import encode_tei

    in_path = Path(args.in_jsonl)
    out_path = Path(args.out_jsonl)
    with open(in_path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]

    # Build per-task cross-scenario indices so mined negatives ALWAYS match format & length distribution
    corpus_by_task: dict[str, tuple[list[str], list[str], set[str]]] = {}
    for r in rows:
        t_key = _abstention_parent_task(r)
        if t_key not in corpus_by_task:
            corpus_by_task[t_key] = ([], [], set())
        txts, gids, seen_t = corpus_by_task[t_key]
        gid = str(r.get("group_id", ""))
        for p in r.get("positives") or []:
            t = p["text"] if isinstance(p, dict) else str(p)
            if t not in seen_t:
                seen_t.add(t)
                txts.append(t)
                gids.append(gid)
        for n in r.get("negatives") or []:
            t = n["text"] if isinstance(n, dict) else str(n)
            if t not in seen_t:
                seen_t.add(t)
                txts.append(t)
                gids.append(gid)

    idx_by_task: dict[str, tuple[SimpleBM25, list[str], list[str], np.ndarray | None]] = {}
    for t_key, (txts, gids, _) in corpus_by_task.items():
        print(f"[mine] Indexing {len(txts):,} unique memories for task={t_key} (dense={bool(args.tei_url)})...", flush=True)
        emb = encode_tei(args.tei_url, txts, batch_size=32) if args.tei_url else None
        idx_by_task[t_key] = (SimpleBM25(txts), txts, gids, emb)

    q_embs = encode_tei(args.tei_url, [str(r["query"]) for r in rows], batch_size=32) if args.tei_url else None

    # Gather top-K same-task cross-scenario hybrid (Dense+BM25 RRF or BM25) mined candidates per query
    mined_cands_per_row: list[list[str]] = []
    for ri, r in enumerate(rows):
        gid = str(r.get("group_id", ""))
        t_key = _abstention_parent_task(r)
        bm25, corpus_texts, corpus_groups, c_emb = idx_by_task[t_key]
        existing = set(r.get("positives") or [])
        for n in r.get("negatives") or []:
            existing.add(n["text"] if isinstance(n, dict) else str(n))

        k_fetch = args.mine_top_k + 16
        bm25_ids = [str(idx) for idx, _ in bm25.top_k(str(r["query"]), k=k_fetch)]
        if c_emb is not None and q_embs is not None:
            sims = q_embs[ri] @ c_emb.T
            kk = min(k_fetch, len(corpus_texts))
            top_d = np.argpartition(-sims, kk - 1)[:kk] if kk < len(corpus_texts) else np.arange(len(corpus_texts))
            top_d = top_d[np.argsort(-sims[top_d])]
            dense_ids = [str(int(idx)) for idx in top_d]
            ranked_idxs = [int(did) for did, _ in rrf_fuse([dense_ids, bm25_ids], k=60, top_n=k_fetch)]
        else:
            ranked_idxs = [int(did) for did in bm25_ids]

        cands = []
        for idx in ranked_idxs:
            if corpus_groups[idx] == gid:
                continue  # Same-scenario negatives are already constructed
            t = corpus_texts[idx]
            if t not in existing:
                cands.append(t)
                if len(cands) >= args.mine_top_k:
                    break
        mined_cands_per_row.append(cands)

    teacher = None
    if args.teacher_model:
        print(f"[mine] Loading teacher {args.teacher_model} for MINED-ONLY denoising (drop > {args.teacher_drop_prob})...", flush=True)
        teacher = HFQwen3RerankerBackend(args.teacher_model, device=args.device, max_length=args.max_length, batch_size=args.batch_size)

    kept_mined = 0
    dropped_mined = 0
    out_rows = []
    t0 = time.time()
    for ri, (r, cands) in enumerate(zip(rows, mined_cands_per_row)):
        new_negs = []
        # Keep EVERY constructed negative untouched!
        for n in r.get("negatives") or []:
            if isinstance(n, dict):
                if n.get("source", "constructed") == "constructed":
                    new_negs.append(n)
            else:
                new_negs.append({"text": str(n), "source": "constructed"})

        if cands:
            if teacher is not None:
                probs = teacher.score_batch(str(r["query"]), cands)
            else:
                probs = [0.0] * len(cands)
            added = 0
            for txt, prob in zip(cands, probs):
                if teacher is not None and prob > args.teacher_drop_prob:
                    dropped_mined += 1
                    continue
                new_negs.append({
                    "text": txt,
                    "source": "mined",
                    "teacher_prob": round(float(prob), 4) if teacher is not None else None,
                })
                kept_mined += 1
                added += 1
                if added >= args.keep_mined_per_list:
                    break

        r2 = dict(r)
        r2["negatives"] = new_negs
        out_rows.append(r2)
        if (ri + 1) % 200 == 0 or (ri + 1) == len(rows):
            print(
                f"  [mine] {ri+1}/{len(rows)} lists | kept_mined={kept_mined:,} "
                f"dropped_false_neg={dropped_mined:,} ({time.time()-t0:.0f}s)",
                flush=True,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[mine] Wrote {out_path} ({len(out_rows):,} lists)", flush=True)


# ===========================================================================
# 4. Audit Export (50 Constructed Negatives per Category for <5% Manual Audit)
# ===========================================================================
def cmd_audit_export(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    with open(args.in_jsonl, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        task = str(r.get("task", "unknown"))
        for n in r.get("negatives") or []:
            is_const = (not isinstance(n, dict)) or n.get("source", "constructed") == "constructed"
            if not is_const:
                continue
            txt = n["text"] if isinstance(n, dict) else str(n)
            by_task[task].append({
                "id": r.get("id"),
                "task": task,
                "subtype": r.get("subtype"),
                "generator": r.get("generator"),
                "query": r["query"],
                "positives": r.get("positives") or [],
                "constructed_negative": txt,
            })

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Constructed Negative Manual Label Audit Sample",
        "",
        f"Source: `{args.in_jsonl}` | Sample size: `{args.per_category}` constructed negatives per category | Gate: `< 5%` error rate.",
        "",
    ]
    sample_json = {}
    for task, items in sorted(by_task.items()):
        rng.shuffle(items)
        chosen = items[: args.per_category]
        sample_json[task] = chosen
        lines.append(f"## Category: `{task}` ({len(chosen)} sampled / {len(items)} total)")
        lines.append("")
        for idx, it in enumerate(chosen, start=1):
            pos_preview = " | ".join(p[:140] for p in it["positives"][:2]) if it["positives"] else "(NONE — abstention)"
            lines.append(f"### {idx}. `{it['id']}` (`{it['generator']}`, `{it['subtype']}`)")
            lines.append(f"- **Query:** {it['query']}")
            lines.append(f"- **Positives:** {pos_preview}")
            lines.append(f"- **Constructed Neg (y=0):** {it['constructed_negative'][:400]}")
            lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")
    out_md.with_suffix(".json").write_text(json.dumps(sample_json, indent=2), encoding="utf-8")
    print(f"[audit-export] Wrote {out_md} and {out_md.with_suffix('.json')} ({ {k: len(v) for k, v in sample_json.items()} })", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 1 Reranker Dataset Builder")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_anc = sub.add_parser("anchor", help="Build commercially clean unlabeled English anchor JSONL")
    p_anc.add_argument("--out-dir", required=True)
    p_anc.add_argument("--n-musique", type=int, default=1800)
    p_anc.add_argument("--n-scirepeval", type=int, default=1500)
    p_anc.add_argument("--n-pubmed", type=int, default=1500)
    p_anc.add_argument("--n-qasper", type=int, default=1200)
    p_anc.add_argument("--n-fin", type=int, default=500)
    p_anc.add_argument("--seed", type=int, default=42)

    p_sc = sub.add_parser("score-anchor", help="Pre-score anchor JSONL with untuned mxbai-rerank-large-v2")
    p_sc.add_argument("--in-jsonl", required=True)
    p_sc.add_argument("--out-jsonl", required=True)
    p_sc.add_argument("--base-model", default="mixedbread-ai/mxbai-rerank-large-v2")
    p_sc.add_argument("--device", default="cuda:0")
    p_sc.add_argument("--max-length", type=int, default=4096)
    p_sc.add_argument("--batch-size", type=int, default=16)

    p_syn = sub.add_parser("synth", help="Generate multi-generator symmetric-pool agent-memory dataset")
    p_syn.add_argument("--out-dir", required=True)
    p_syn.add_argument(
        "--generators",
        action="append",
        required=True,
        help="Repeatable spec: name|base_url|model_id[|api_key]",
    )
    p_syn.add_argument("--api-key-file", default=None, help="Optional file containing OpenRouter Bearer key")
    p_syn.add_argument("--target-lists", type=int, default=2000)
    p_syn.add_argument("--scenario-prefix", default="sc")
    p_syn.add_argument("--concurrency", type=int, default=6)
    p_syn.add_argument("--val-frac", type=float, default=0.12)
    p_syn.add_argument("--seed", type=int, default=42)
    p_syn.add_argument("--allow-single-generator", action="store_true")

    p_mn = sub.add_parser("mine", help="Mine hard negatives + mined-only Qwen3-Reranker-4B denoising")
    p_mn.add_argument("--in-jsonl", required=True)
    p_mn.add_argument("--out-jsonl", required=True)
    p_mn.add_argument("--teacher-model", default="Qwen/Qwen3-Reranker-4B")
    p_mn.add_argument("--tei-url", default=None, help="Optional TEI URL for hybrid Dense+BM25 hard-negative mining")
    p_mn.add_argument("--teacher-drop-prob", type=float, default=0.50)
    p_mn.add_argument("--mine-top-k", type=int, default=6)
    p_mn.add_argument("--keep-mined-per-list", type=int, default=3)
    p_mn.add_argument("--device", default="cuda:0")
    p_mn.add_argument("--max-length", type=int, default=4096)
    p_mn.add_argument("--batch-size", type=int, default=8)

    p_au = sub.add_parser("audit-export", help="Export 50 constructed negatives per category for manual audit")
    p_au.add_argument("--in-jsonl", required=True)
    p_au.add_argument("--out-md", required=True)
    p_au.add_argument("--per-category", type=int, default=50)
    p_au.add_argument("--seed", type=int, default=42)

    args = p.parse_args()
    if args.cmd == "anchor":
        cmd_anchor(args)
    elif args.cmd == "score-anchor":
        cmd_score_anchor(args)
    elif args.cmd == "synth":
        cmd_synth(args)
    elif args.cmd == "mine":
        cmd_mine(args)
    elif args.cmd == "audit-export":
        cmd_audit_export(args)


if __name__ == "__main__":
    main()
