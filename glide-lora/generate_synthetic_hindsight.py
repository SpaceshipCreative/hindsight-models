"""Synthetic Hindsight training & validation data generator using local Inkling-2-Mini.

Generates strictly non-contaminating, domain-diverse, multilingual Hindsight System One
examples targeting the exact observed failure modes:
1. Page Refresh (`impact`): entity/service renames, post-rename alias references, transitive
   upstream dependencies, direct updates, plausible indirect impacts, and hard same-domain
   negatives (to maximize both `New facts caught` and `Refreshes skipped`).
2. Consolidation (`relation`, `touches`, `fact_change_noul`): temporal supersession,
   contradictions, entity renames, vague-reference resolution, paraphrases, new facts, chatter.
3. Multi-hop & Temporal Recall (`rank`, `sufficient`, `depth`): outdated vs current facts
   and multi-hop 0/1/2 sufficiency.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import httpx

from prompts import (
    make_consolidation_relation,
    make_consolidation_touches,
    make_depth,
    make_fact_change_noul,
    make_page_impact,
    make_rank,
    make_sufficiency,
)

DOMAINS = [
    "cloud microservices and SRE infrastructure",
    "SaaS billing, payments, and enterprise subscriptions",
    "industrial manufacturing equipment and preventive maintenance",
    "biotech lab operations and clinical trial logistics",
    "supply chain, freight logistics, and warehouse automation",
    "cybersecurity, IAM, and compliance audits",
    "personal assistant memory (travel, family, health, hobbies, career)",
    "open-source software project governance and release engineering",
    "Wikipedia-style company, city, university, and biography articles",
    "fintech risk modeling, banking integrations, and regulatory deadlines",
    "e-commerce catalog search, fulfillment, and vendor APIs",
    "aerospace / robotics hardware testing and firmware releases",
    "hospital clinical scheduling, EHR integrations, and pharmacy supply",
    "renewable energy grid operations, solar inverters, and battery storage",
]

LANGUAGES = [
    ("English", 0.78),
    ("Chinese (Simplified or Traditional)", 0.06),
    ("Spanish", 0.04),
    ("French", 0.03),
    ("German", 0.03),
    ("Portuguese", 0.02),
    ("Japanese", 0.02),
    ("Korean", 0.02),
]


def pick_language(rng: random.Random) -> str:
    r = rng.random()
    acc = 0.0
    for lang, p in LANGUAGES:
        acc += p
        if r <= acc:
            return lang
    return "English"


def is_val_id(key: str, frac: float = 0.12) -> bool:
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < frac


def extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    # Strip thinking blocks if any leaked
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    # Strip markdown code fences
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.S)
    if m:
        text = m.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        text = text[start : end + 1]
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


async def call_llm(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.85,
    max_tokens: int = 4096,
) -> dict[str, Any] | None:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
        "response_format": {"type": "json_object"},
    }
    for attempt in range(3):
        try:
            r = await client.post(f"{base_url}/v1/chat/completions", json=payload)
            if r.status_code == 200:
                content = r.json()["choices"][0]["message"].get("content") or ""
                parsed = extract_json_object(content)
                if parsed is not None:
                    return parsed
        except Exception:
            await asyncio.sleep(1.0 * (attempt + 1))
    return None


IMPACT_SYSTEM = (
    "You generate realistic, grounded synthetic training scenarios for an AI agent memory system. "
    "Invent original fictional company, service, project, product, equipment, and person names—never "
    "reuse names from well-known benchmarks (do not use Corvid, Blue Heron, payments-api, etc.). "
    "Output ONLY valid JSON with no extra commentary."
)


def impact_user_prompt(domain: str, language: str, seed_num: int) -> str:
    return f"""Create 1 realistic knowledge-base page and 7 candidate new memories for domain: "{domain}".
Language for ALL text fields: {language}. Variation seed: #{seed_num}.

Requirements for the JSON object:
- "page_topic": concise title of the knowledge page (e.g. a specific service, project launch, equipment maintenance guide, person profile, or wiki topic).
- "page_content": 150-300 words structured prose/bullets containing concrete details: owners, dates, metrics, an alias/codename or former name, and 2-3 specific dependencies (vendors, libraries, upstream services, suppliers, infrastructure regions, or key people).
- "memories": object with EXACTLY these 7 distinct, realistic 1-3 sentence new memory strings:
  1. "rename_announce": Announces that the page's main service/project/product/entity has been renamed, rebranded, or replaced by a new name (mentioning old and new names).
  2. "rename_alias_followup": Reports a substantive change, outage, port/owner/spec update, or incident referencing ONLY the alias, codename, former name, or replacement service noted on the page—NEVER using the page's primary title string!
  3. "transitive_dependency": Reports a deprecation, outage, price hike, deadline slip, recall, or departure affecting one of the upstream vendors, libraries, suppliers, regions, or people the page relies on—NEVER naming the page's topic!
  4. "direct_update": Directly updates a metric, schedule, owner, or requirement of the page's topic.
  5. "plausible_maybe": Reports a broader org/industry/adjacent-team policy or budget change that might plausibly affect the page's topic or its dependencies.
  6. "hard_negative_1": From the SAME organization/domain/vocabulary, but clearly about a completely DIFFERENT service, product, team, or entity that the page does NOT cover or depend on.
  7. "hard_negative_2": Another tricky same-domain distraction (e.g., shares a common keyword or same company/city/category) that genuinely has NOTHING to do with the page's topic or dependencies.

Return strictly JSON:
{{"page_topic": "...", "page_content": "...", "memories": {{"rename_announce": "...", "rename_alias_followup": "...", "transitive_dependency": "...", "direct_update": "...", "plausible_maybe": "...", "hard_negative_1": "...", "hard_negative_2": "..."}}}}"""


CONSOL_SYSTEM = (
    "You generate realistic dated agent-memory consolidation scenarios. "
    "Invent fresh fictional names, organizations, dates (2024-2026), and facts. "
    "Output ONLY valid JSON."
)


def consolidation_user_prompt(domain: str, language: str, seed_num: int) -> str:
    return f"""Create 1 realistic memory-consolidation scenario in domain: "{domain}".
Language: {language}. Variation seed: #{seed_num}.

Requirements:
- "existing_observations": list of 3 objects, each with "text" (a concise stored fact; make observation 2 contain a slightly vague reference like "her home city", "the legacy gateway", or "the Q3 contractor"), "occurred_start" (YYYY-MM-DD), and "stated_on" (YYYY-MM-DD).
- "new_facts": object with 6 objects, each having "text", "occurred_start" (YYYY-MM-DD), "stated_on" (YYYY-MM-DD), and "target_obs_idx" (0, 1, or 2):
  1. "changes_update": Supersedes/contradicts/updates a value, status, owner, or count in existing_observations[0] at a newer date (target_obs_idx=0).
  2. "changes_rename": Renames or migrates an entity/service mentioned in existing_observations[1] (target_obs_idx=1).
  3. "changes_resolve_ref": Resolves the vague reference in existing_observations[2] by naming the exact place/person/system it hinted at (target_obs_idx=2).
  4. "restates": Paraphrases existing_observations[0] in different words without adding any new information (target_obs_idx=0).
  5. "new_fact": States a genuinely separate new fact/attribute about a different entity or unrelated attribute that does NOT alter any existing observation (target_obs_idx=0).
  6. "chatter": Passing ephemeral chatter (greeting, thanks, momentary status like "joining zoom in 2 mins") with no lasting knowledge (target_obs_idx=0).

Return strictly JSON:
{{"existing_observations": [...], "new_facts": {{"changes_update": {{...}}, "changes_rename": {{...}}, "changes_resolve_ref": {{...}}, "restates": {{...}}, "new_fact": {{...}}, "chatter": {{...}}}}}}"""


TIMELINE_SYSTEM = (
    "You generate realistic multi-session agent memory timelines with temporal updates and multi-hop facts. "
    "Invent fresh fictional names and dates. Output ONLY valid JSON."
)


def timeline_user_prompt(domain: str, language: str, seed_num: int) -> str:
    return f"""Create 1 multi-session memory timeline in domain: "{domain}".
Language: {language}. Variation seed: #{seed_num}.

Requirements:
- "question": A concrete 2-part or current-state question (e.g., asking for BOTH current owner/value AND a linked detail, or current value after a change).
- "outdated_fact": A timestamped memory (e.g. "[2025-04-12] ...") giving an OLD value/status that was later superseded.
- "current_fact_1": A newer timestamped memory (e.g. "[2026-02-18] ...") updating/answering part 1 of the question.
- "current_fact_2": A timestamped memory answering part 2 of the question (so current_fact_1 alone only PARTLY answers the question, while current_fact_1 + current_fact_2 FULLY answers it).
- "distractors": list of 10 timestamped memories from the same organization/person/domain with high keyword/entity overlap that do NOT answer the question.

Return strictly JSON:
{{"question": "...", "outdated_fact": "...", "current_fact_1": "...", "current_fact_2": "...", "distractors": ["...", ...]}}"""


def expand_impact_packet(pkt: dict[str, Any], idx: int) -> list[dict[str, Any]]:
    topic = str(pkt.get("page_topic") or "").strip()
    page = str(pkt.get("page_content") or "").strip()
    mems = pkt.get("memories") or {}
    if not topic or not page or not isinstance(mems, dict):
        return []

    # Option order in PAGE_IMPACT_OPTIONS: 0=yes, 1=maybe, 2=unsure, 3=depends, 4=no
    mapping = [
        ("rename_announce", "impact_rename", 0, 1.4),
        ("rename_alias_followup", "impact_rename", 0, 1.5),
        ("transitive_dependency", "impact_depends", 3, 1.35),
        ("direct_update", "impact_direct", 0, 1.2),
        ("plausible_maybe", "impact_maybe", 1, 1.0),
        ("hard_negative_1", "impact_skip", 4, 1.35),
        ("hard_negative_2", "impact_skip", 4, 1.35),
    ]
    rows = []
    for mkey, task_name, lbl, w in mapping:
        mtxt = str(mems.get(mkey) or "").strip()
        if len(mtxt) < 12:
            continue
        state, q = make_page_impact(topic, page, mtxt)
        rows.append({
            "id": f"synth_impact_{idx}_{mkey}",
            "group_id": f"impact_pkt_{idx}",
            "task": task_name,
            "state": state,
            "question": q,
            "label": lbl,
            "shuffle_options": True,
            "weight": w,
        })
    return rows


def expand_consolidation_packet(pkt: dict[str, Any], idx: int) -> list[dict[str, Any]]:
    obs = pkt.get("existing_observations")
    nfs = pkt.get("new_facts")
    if not isinstance(obs, list) or len(obs) < 3 or not isinstance(nfs, dict):
        return []
    obs = [o for o in obs if isinstance(o, dict) and o.get("text")]
    if len(obs) < 3:
        return []

    # RELATION_CRITERIA order: 0=restates, 1=new, 2=changes, 3=chatter
    spec = [
        ("changes_update", 2, True),
        ("changes_rename", 2, True),
        ("changes_resolve_ref", 2, True),
        ("restates", 0, False),
        ("new_fact", 1, False),
        ("chatter", 3, False),
    ]
    rows = []
    for fkey, rel_lbl, is_change in spec:
        nf = nfs.get(fkey)
        if not isinstance(nf, dict) or not nf.get("text"):
            continue
        t_idx = int(nf.get("target_obs_idx", 0))
        if t_idx < 0 or t_idx >= len(obs):
            t_idx = 0
        clean_nf = {k: v for k, v in nf.items() if k in ("text", "occurred_start", "stated_on") and v}

        # 1. Hindsight triage relation (4-way choice)
        st, q = make_consolidation_relation(clean_nf, obs)
        rows.append({
            "id": f"synth_con_rel_{idx}_{fkey}",
            "group_id": f"consol_pkt_{idx}",
            "task": "consolidation_triage",
            "state": st,
            "question": q,
            "label": rel_lbl,
            "shuffle_options": True,
            "weight": 1.25,
        })

        # 2. Hindsight touches check on the target observation (for change/non-change pairs)
        if fkey in ("changes_update", "changes_rename", "changes_resolve_ref", "restates", "new_fact"):
            st2, q2 = make_consolidation_touches(clean_nf, obs, key=f"o{t_idx}")
            rows.append({
                "id": f"synth_con_touch_{idx}_{fkey}",
                "group_id": f"consol_pkt_{idx}",
                "task": "consolidation_triage",
                "state": st2,
                "question": q2,
                "label": 0 if is_change else 1,
                "shuffle_options": False,
                "weight": 1.15,
            })

        # 3. Direct Dialogue-NLI-style fact_change_noul
        if fkey in ("changes_update", "changes_rename", "restates", "new_fact"):
            st3, q3 = make_fact_change_noul(obs[t_idx]["text"], clean_nf["text"])
            rows.append({
                "id": f"synth_con_noul_{idx}_{fkey}",
                "group_id": f"consol_pkt_{idx}",
                "task": "consolidation_nli",
                "state": st3,
                "question": q3,
                "label": 0 if is_change else 1,
                "shuffle_options": False,
                "weight": 1.2,
            })
    return rows


def expand_timeline_packet(pkt: dict[str, Any], idx: int, rng: random.Random) -> list[dict[str, Any]]:
    question_txt = str(pkt.get("question") or "").strip()
    old_f = str(pkt.get("outdated_fact") or "").strip()
    cur1 = str(pkt.get("current_fact_1") or "").strip()
    cur2 = str(pkt.get("current_fact_2") or "").strip()
    dists = [str(x).strip() for x in (pkt.get("distractors") or []) if str(x).strip()]
    if not (question_txt and old_f and cur1 and cur2 and len(dists) >= 6):
        return []

    rows = []
    # 1. Temporal rank: current_fact_1 & current_fact_2 must beat outdated_fact & distractors
    pool = [cur1, cur2, old_f] + dists[:10]
    rng.shuffle(pool)
    pos = [i for i, c in enumerate(pool) if c in (cur1, cur2)]
    st, q = make_rank(question_txt, pool)
    rows.append({
        "id": f"synth_tl_rank_{idx}",
        "group_id": f"tl_pkt_{idx}",
        "task": "rank",
        "state": st,
        "question": q,
        "label": pos[0],
        "positive_indices": pos,
        "shuffle_options": True,
        "weight": 1.25,
    })

    # 2. 3-way Sufficiency: 0=distractors only, 1=only cur1 (+ outdated), 2=cur1 + cur2
    for mode, ev_list, lbl in [
        ("none", [old_f] + dists[:3], 0),
        ("part", [cur1] + dists[:3], 1),
        ("full", [cur1, cur2] + dists[:2], 2),
    ]:
        ev_copy = list(ev_list)
        rng.shuffle(ev_copy)
        st_s, q_s = make_sufficiency(question_txt, "\n".join(ev_copy))
        rows.append({
            "id": f"synth_tl_suf_{idx}_{mode}",
            "group_id": f"tl_pkt_{idx}",
            "task": "sufficient_synth",
            "state": st_s,
            "question": q_s,
            "label": lbl,
            "shuffle_options": False,
            "weight": 1.25,
        })

    # 3. Depth cutoff (2 relevant at top + 6 distractors -> level 1)
    ranked = [cur1, cur2, old_f] + dists[:5]
    st_d, q_d = make_depth(question_txt, ranked)
    rows.append({
        "id": f"synth_tl_depth_{idx}",
        "group_id": f"tl_pkt_{idx}",
        "task": "depth",
        "state": st_d,
        "question": q_d,
        "label": 1,  # "The first two are relevant"
        "shuffle_options": False,
        "weight": 1.0,
    })
    return rows


async def run_generation(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    sem = asyncio.Semaphore(args.concurrency)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_log = out_dir / "synthetic_packets.jsonl"

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []

    async with httpx.AsyncClient(timeout=120.0) as client:
        async def gen_one(kind: str, idx: int) -> tuple[str, int, dict[str, Any] | None]:
            dom = DOMAINS[(idx + rng.randint(0, len(DOMAINS) - 1)) % len(DOMAINS)]
            lang = pick_language(rng)
            async with sem:
                if kind == "impact":
                    pkt = await call_llm(
                        client, args.llm_url, args.llm_model, IMPACT_SYSTEM, impact_user_prompt(dom, lang, idx)
                    )
                elif kind == "consol":
                    pkt = await call_llm(
                        client, args.llm_url, args.llm_model, CONSOL_SYSTEM, consolidation_user_prompt(dom, lang, idx)
                    )
                else:
                    pkt = await call_llm(
                        client, args.llm_url, args.llm_model, TIMELINE_SYSTEM, timeline_user_prompt(dom, lang, idx)
                    )
                return kind, idx, pkt

        jobs = (
            [("impact", i) for i in range(args.n_impact_packets)]
            + [("consol", i) for i in range(args.n_consol_packets)]
            + [("timeline", i) for i in range(args.n_timeline_packets)]
        )
        print(
            f"[synth] Launching {len(jobs)} synthetic world-packet calls to {args.llm_url} "
            f"(impact={args.n_impact_packets}, consol={args.n_consol_packets}, timeline={args.n_timeline_packets}, "
            f"concurrency={args.concurrency})...",
            flush=True,
        )
        t0 = time.time()
        done = ok = 0
        with open(raw_log, "w", encoding="utf-8") as rf:
            tasks = [asyncio.create_task(gen_one(k, i)) for k, i in jobs]
            for fut in asyncio.as_completed(tasks):
                kind, idx, pkt = await fut
                done += 1
                if pkt is not None:
                    ok += 1
                    rf.write(json.dumps({"kind": kind, "idx": idx, "pkt": pkt}, ensure_ascii=False) + "\n")
                    if kind == "impact":
                        expanded = expand_impact_packet(pkt, idx)
                    elif kind == "consol":
                        expanded = expand_consolidation_packet(pkt, idx)
                    else:
                        expanded = expand_timeline_packet(pkt, idx, rng)
                    if expanded:
                        gid = expanded[0]["group_id"]
                        dest = val_rows if is_val_id(gid, 0.13) else train_rows
                        dest.extend(expanded)
                if done % 25 == 0 or done == len(jobs):
                    print(
                        f"  [synth] {done}/{len(jobs)} packets ({ok} valid) -> "
                        f"train={len(train_rows)}, val={len(val_rows)} ({time.time()-t0:.0f}s)",
                        flush=True,
                    )

    for name, rows in [("synth_train.jsonl", train_rows), ("synth_val.jsonl", val_rows)]:
        with open(out_dir / name, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[synth] Done! Wrote {len(train_rows)} train and {len(val_rows)} val synthetic rows to {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--llm-url", default="http://127.0.0.1:30000")
    p.add_argument("--llm-model", default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--n-impact-packets", type=int, default=260)
    p.add_argument("--n-consol-packets", type=int, default=120)
    p.add_argument("--n-timeline-packets", type=int, default=100)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()
    asyncio.run(run_generation(args))


if __name__ == "__main__":
    main()
