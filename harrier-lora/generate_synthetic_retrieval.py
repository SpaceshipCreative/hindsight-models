"""Synthetic Hindsight retrieval & hard-negative generator for Harrier-0.6B LoRA (v2a English-first).

Fixes from v1 audit:
1. error_code: Includes the same-cause/same-fix different-code negative FIRST (never dropped by slicing),
   normalized weight=1.0, reduced count (Postgres FTS already covers exact codes in Hindsight).
2. rare_surname: 100+ disjoint surnames split into train / val-gold / val-neg pools; unambiguous
   (surname, topic)-unique queries so val negatives never collide with val positives.
3. cause_chain: Collapsed to ONE multi-gold row per scenario (positives=[h1, h2]) — eliminates
   3-way duplicate-query false in-batch negatives and val R@1 ceiling.
4. beam_chunks & beam_turns: Separate distinct queries (no shared query collision), guaranteed
   non-truncated needle placement (budgeted fillers before insertion), and cross-scenario
   negative chunks (no cyclic-rotation duplicate fillers).
5. hindsight_facts: NEW — short LLM-extracted agent memory facts matching what Hindsight's
   retain pipeline actually stores (preferences, knowledge updates, decisions, temporal anchors).
6. English-first default: --n-multiling-packets defaults to 0 (opt-in), all weights normalized to 1.0.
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

SYSTEM_PROMPT = (
    "You generate realistic, grounded synthetic retrieval training tuples (query, positive passage, "
    "hard negative passages) for an AI agent memory search engine. Invent fresh fictional companies, "
    "services, people, dates, and codes—never copy names from public benchmarks. "
    "Output ONLY valid JSON."
)

RARE_SURNAMES = [
    "Przybylski", "Kaczmarczyk", "Szczepanski", "Bhattacharyya", "Chattopadhyay",
    "Okafor-Nwachukwu", "Mhlophe", "Ljubicic", "Kovalchuk", "Skowronski",
    "Tchaikovskaya", "Ziolkowski", "Wojciechowski", "Pietrzak", "Grzegorczyk",
    "Subramanian", "Thiruvengadam", "Ramaswamy", "Krishnamurthy", "Venkataraman",
    "Al-Mansouri", "El-Khoury", "Benjelloun", "Hadjipavlou", "Papadimitriou",
    "Vandenberghe", "Van Der Merwe", "Vermeulen", "Hoogendoorn", "Brouwers",
    "Kalliojarvi", "Lindqvist-Holm", "Soderstrom", "Aasgaard", "Bjornson",
    "Xochitl-Ramos", "Iturralde", "Echeverria", "Villalobos", "Aguinaga",
    "Takahashi-Sato", "Watanabe-Kubo", "Nakamura-Hori", "Hasegawa", "Fujimoto",
    "Gwang-Hyeon", "Seong-Min", "Hwangbo", "Namgung", "Jegal",
    "Kowalewski", "Chmielewski", "Dabrowski-Krol", "Wierzbicki", "Jastrzebski",
    "Mukhopadhyay", "Bandopadhyay", "Raghavendran", "Balasubramanian", "Chandrasekhar",
    "Adebayo-Ogunleye", "Chukwuemeka", "Ndlovu-Khumalo", "Mokoena", "Tshabalala",
    "Karamanlis", "Stavropoulos", "Georgiadis", "Dimitriadou", "Nikolaidis",
    "Schwarzenegger-Kahn", "Biedenkopf", "Krieger-Vogel", "Oberholzer", "Bruckner-Mayr",
    "Peeters-Claessens", "De Vries-Bakker", "Van Leeuwenhoek", "Hendrikse", "Schoonhoven",
    "Hietanen-Koski", "Jarvinen", "Miettinen", "Korhonen-Laine", "Vanhanen",
    "Arrizabalaga", "Urruticoechea", "Bengoetxea", "Etxebarria", "Zubieta",
    "Morimoto-Kato", "Shimizu-Ota", "Kobayashi-Ito", "Matsumoto", "Yamaguchi-Abe",
    "Yeon-Jae", "Byung-Chul", "Sunwoo", "Sagong", "Seonu",
]

CODE_PREFIXES = [
    "ERR", "FLT", "INC", "EXC", "SQL", "AUTH", "GW", "TLS", "RPC", "SYNC",
    "K8S", "DB", "PAY", "TXN", "BUS", "CAN", "MOD", "PLC", "MED", "LAB",
]

DOMAINS = [
    "cloud infrastructure and SRE incident response",
    "enterprise SaaS billing, payments, and customer support",
    "industrial pump, turbine, and HVAC maintenance logs",
    "biotech laboratory operations and clinical sample tracking",
    "supply chain, warehouse robotics, and freight customs",
    "personal assistant multi-session life and family memory",
    "financial risk compliance, banking gateways, and audits",
    "hospital clinical scheduling, EHR integration, and pharmacy",
]

MULTILINGUAL_SPECS = [
    ("Portuguese", "pt"),
    ("Traditional Chinese (zh-Hant, Taiwan/HK usage)", "zh-Hant"),
    ("Simplified Chinese (zh-Hans)", "zh-Hans"),
    ("Spanish", "es"),
    ("French", "fr"),
    ("German", "de"),
    ("Japanese", "ja"),
    ("Korean", "ko"),
]


def is_val_id(key: str, frac: float = 0.12) -> bool:
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < frac


def mutate_code(code: str, rng: random.Random) -> str:
    """Create a 1-character mutated hard-negative code (e.g. ERR-4821 -> ERR-4827)."""
    chars = list(code)
    alnum_pos = [i for i, c in enumerate(chars) if c.isdigit() or (i >= len(chars) - 3 and c.isupper())]
    if not alnum_pos:
        alnum_pos = [len(chars) - 1]
    pos = rng.choice(alnum_pos)
    orig = chars[pos]
    if orig.isdigit():
        choices = [d for d in "0123456789" if d != orig]
        chars[pos] = rng.choice(choices)
    else:
        choices = [c for c in "ABCDEFGHJKLMNPQRSTUVWXYZ" if c != orig]
        chars[pos] = rng.choice(choices)
    return "".join(chars)


def make_code(rng: random.Random) -> str:
    p = rng.choice(CODE_PREFIXES)
    style = rng.randint(0, 3)
    if style == 0:
        return f"{p}-{rng.randint(1000, 9999)}"
    if style == 1:
        return f"{p}_{rng.randint(100, 999)}{rng.choice('ABCDEFGHJKLMNPQRST')}"
    if style == 2:
        return f"E-{rng.randint(10, 99)}{rng.choice('ABCDEFGH')}{rng.randint(10, 99)}"
    return f"{p}0x{rng.randint(0x100, 0xFFF):03X}"


def build_programmatic_error_code_examples(rng: random.Random, n_total: int = 1200) -> tuple[list[dict], list[dict]]:
    """Fast programmatic + diverse exact alphanumeric code retrieval pairs with 1-char hard negatives."""
    templates = [
        ("During the {month} {year} rollout of {svc}, workers logged {code} when {cause}. Resolution required {fix}.",
         "What caused error {code} in {svc} and how was it fixed?"),
        ("[{date}] Incident report for {svc}: alert {code} fired on cluster {region} due to {cause}; mitigated by {fix}.",
         "Which incident triggered {code}?"),
        ("Runbook note ({svc}): if telemetry reports fault code {code}, check {cause} and apply {fix}.",
         "How do we troubleshoot fault code {code}?"),
        ("Customer ticket summary: enterprise tenant {org} hit {code} during {op}; root cause traced to {cause}, resolved via {fix}.",
         "What does {code} mean for {org} during {op}?"),
        ("Firmware v{ver} release notes for {svc}: fixed rare condition {code} caused by {cause} by introducing {fix}.",
         "Which release fixed {code}?"),
    ]
    services = [
        "ledger-sync", "vault-proxy", "ingest-worker", "telemetry-hub", "dispatch-core",
        "turbine-ctrl", "valve-monitor", "fhir-bridge", "settlement-bus", "quota-enforcer",
        "warehouse-nav", "auth-broker", "invoice-engine", "sensor-gateway", "route-planner",
    ]
    causes = [
        "TLS session ticket rotation mismatch", "connection pool exhaustion under burst traffic",
        "stale schema cache after blue-green cutover", "CRC checksum mismatch on packet frame 4",
        "clock skew exceeding 250ms across replicas", "deadlock on advisory lock table",
        "buffer underrun during cold restart", "expired OAuth signing key in secondary region",
        "integer overflow in batch sequence counter", "truncated UTF-8 payload from legacy client",
    ]
    fixes = [
        "flushing the local key cache and restarting pods", "raising max_connections from 200 to 600",
        "pinning protocol version 2.4 in the gateway config", "enabling exponential backoff with jitter",
        "rebuilding the partition index concurrently", "rolling back driver build 4.18.2",
        "switching the upstream pool to read-committed isolation", "increasing heartbeat timeout to 15s",
    ]
    orgs = ["Northstar Bio", "Kestrel Freight", "Aldercrest Health", "Redwood Grid", "Boreal Robotics", "Meridian Bank"]
    ops = ["nightly reconciliation", "webhook replay", "batch invoice export", "cold firmware flash", "failover drill"]
    regions = ["us-east-2", "eu-central-1", "ap-northeast-1", "us-west-2", "eu-west-1"]
    months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]

    train_out, val_out = [], []
    for i in range(n_total):
        code = make_code(rng)
        svc = rng.choice(services)
        cause = rng.choice(causes)
        fix = rng.choice(fixes)
        org = rng.choice(orgs)
        op = rng.choice(ops)
        region = rng.choice(regions)
        month = rng.choice(months)
        year = rng.choice([2024, 2025, 2026])
        date = f"{year}-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"
        ver = f"{rng.randint(1,5)}.{rng.randint(0,19)}.{rng.randint(0,9)}"

        doc_tpl, q_tpl = rng.choice(templates)
        pos = doc_tpl.format(code=code, svc=svc, cause=cause, fix=fix, org=org, op=op, region=region, month=month, year=year, date=date, ver=ver)
        query = q_tpl.format(code=code, svc=svc, org=org, op=op)

        # Build 4 ultra-hard negatives:
        # Put the SAME-cause/SAME-fix different-code negative FIRST so even n_hard_negs=3 ALWAYS trains on it!
        negs = [
            doc_tpl.format(
                code=make_code(rng), svc=svc, cause=cause, fix=fix,
                org=org, op=op, region=region, month=month, year=year, date=date, ver=ver
            )
        ]
        used = {code}
        for _ in range(3):
            mc = mutate_code(code, rng)
            while mc in used:
                mc = mutate_code(code, rng)
            used.add(mc)
            negs.append(doc_tpl.format(
                code=mc, svc=svc, cause=rng.choice(causes), fix=rng.choice(fixes),
                org=org, op=op, region=region, month=month, year=year, date=date, ver=ver
            ))

        row = {
            "id": f"prog_errcode_{i}",
            "group_id": f"errcode:{i}",
            "task": "error_code",
            "query": query,
            "positive": pos,
            "positives": [pos],
            "negatives": negs,
            "weight": 1.0,
        }
        (val_out if is_val_id(f"errcode:{code}:{i}", 0.12) else train_out).append(row)
    return train_out, val_out


def build_programmatic_rare_surname_examples(rng: random.Random, n_total: int = 300) -> tuple[list[dict], list[dict]]:
    """Unambiguous rare-surname retrieval pairs with disjoint train / val-gold / val-neg surname pools."""
    first_names = [
        "Elena", "Marcus", "Priya", "Tomasz", "Nadia", "Kenji", "Soren", "Camila",
        "Tariq", "Hannah", "Mateo", "Amina", "Lukas", "Mei-Ling", "Darius", "Ananya",
    ]
    roles = [
        "principal architect", "on-call lead", "clinical trial coordinator", "compliance auditor",
        "maintenance supervisor", "vendor account manager", "firmware release owner", "security reviewer",
    ]
    topics = [
        "Q3 telemetry migration", "battery inverter warranty audit", "FHIR R4 cutover",
        "warehouse conveyor calibration", "multi-region failover drill", "PCI-DSS evidence sign-off",
        "cold-chain sensor replacement", "settlement batch reconciliation",
        "zero-downtime Postgres upgrade", "regional cold-storage expansion",
        "OAuth token rotation rollout", "clinical sample barcode standardization",
        "HVAC chiller load balancing", "customs EDI schema transition",
        "invoice ledger partitioning", "satellite uplink redundancy test",
    ]
    notes = [
        "approved extending the retention window to 180 days",
        "flagged a subtle memory leak in the ingestion daemon",
        "moved the weekly review from Tuesday to Thursday morning",
        "negotiated a 15% volume discount with the backup vendor",
        "recommended pausing automated rollouts during peak billing",
        "authored the revised incident escalation checklist",
    ]
    # Every query uniquely identifies BOTH surname AND topic (no underspecified "Find the note mentioning {surname}")
    q_templates = [
        "What did {full} recommend or decide regarding {topic}?",
        "What action did {surname} take on {topic}?",
        "Summarize {surname}'s update from the {topic} meeting note on {date}.",
    ]

    train_out, val_out = [], []
    # Partition surnames into 3 DISJOINT pools:
    # - train_surnames: train positives + train negatives
    # - val_gold_surnames: unseen val positives
    # - val_neg_surnames: val hard negatives (never collide with any val query's gold surname!)
    all_surnames = list(RARE_SURNAMES)
    rng.shuffle(all_surnames)
    val_gold_surnames = all_surnames[:20]
    val_neg_surnames = all_surnames[20:40]
    train_surnames = all_surnames[40:]

    used_pairs: set[tuple[str, str]] = set()
    attempts = 0
    i = 0
    while i < n_total and attempts < n_total * 20:
        attempts += 1
        is_v = (i % 8 == 0)
        pos_pool = val_gold_surnames if is_v else train_surnames
        neg_pool = val_neg_surnames if is_v else train_surnames

        surname = rng.choice(pos_pool)
        topic = rng.choice(topics)
        if (surname, topic) in used_pairs:
            continue
        used_pairs.add((surname, topic))

        fn = rng.choice(first_names)
        full = f"{fn} {surname}"
        role = rng.choice(roles)
        note = rng.choice(notes)
        date = f"2026-{rng.randint(1,11):02d}-{rng.randint(1,28):02d}"

        pos = f"[{date}] Meeting note ({topic}): {full} ({role}) {note}."
        query = rng.choice(q_templates).format(full=full, surname=surname, topic=topic, date=date)

        # 4 hard negatives: exact same topic & date with DIFFERENT surnames from the disjoint negative pool
        other_surnames = [s for s in neg_pool if s != surname]
        negs = []
        for neg_s in rng.sample(other_surnames, k=min(4, len(other_surnames))):
            neg_fn = rng.choice(first_names)
            negs.append(f"[{date}] Meeting note ({topic}): {neg_fn} {neg_s} ({rng.choice(roles)}) {rng.choice(notes)}.")

        row = {
            "id": f"prog_surname_{i}",
            "group_id": f"surname:{surname}:{topic}",
            "task": "rare_surname",
            "query": query,
            "positive": pos,
            "positives": [pos],
            "negatives": negs,
            "weight": 1.0,
        }
        (val_out if is_v else train_out).append(row)
        i += 1
    return train_out, val_out


def extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.S)
    if m:
        text = m.group(1)
    else:
        s, e = text.find("{"), text.rfind("}")
        if s == -1 or e == -1 or e <= s:
            return None
        text = text[s : e + 1]
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


async def call_llm(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    user_prompt: str,
    temperature: float = 0.85,
    max_tokens: int = 4096,
) -> dict[str, Any] | None:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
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


def cause_chain_prompt(domain: str, seed_num: int) -> str:
    return f"""Create 1 realistic multi-hop causal chain memory scenario in domain: "{domain}". Seed #{seed_num}.
Return JSON with:
- "query": A natural question asking for the root cause, upstream trigger, or downstream consequence of a final symptom/outcome C (DO NOT mention the root cause A's name in the query!).
- "hop1_memory": A timestamped memory describing root cause A triggering intermediate event B.
- "hop2_memory": A timestamped memory describing intermediate event B causing visible outcome C.
- "hard_negatives": list of 4 timestamped memories from the SAME system/organization mentioning outcome C or adjacent components that are NOT part of the true causal chain.
Strictly JSON: {{"query": "...", "hop1_memory": "...", "hop2_memory": "...", "hard_negatives": ["...", "...", "...", "..."]}}"""


def temporal_and_chunk_prompt(domain: str, seed_num: int) -> str:
    return f"""Create 1 realistic multi-session agent-memory retrieval scenario in domain: "{domain}". Seed #{seed_num}.
Return JSON with:
- "query_temporal": A query asking about a specific month/quarter/event timeframe (e.g. "What happened in February 2026..." or "Which vendor change took effect last month in October 2026?").
- "positive_temporal": A timestamped memory (2-4 sentences) answering query_temporal for that exact date/month.
- "temporal_hard_negatives": list of 4 memories about the EXACT SAME entity/service/person from DIFFERENT months/years that do NOT match the requested timeframe.
- "chunk_query": A specific factual question about a detail buried inside a long multi-turn conversation.
- "chunk_needle_turns": A realistic 4-6 turn user/assistant dialogue excerpt containing the exact answer to chunk_query.
- "turn_query": A DIFFERENT factual question (unrelated to chunk_query!) about another detail from a separate session in this domain.
- "turn_needle": A concise 2-4 turn user/assistant dialogue excerpt directly answering turn_query.
- "dialogue_filler_blocks": list of 4 realistic 6-8 turn user/assistant dialogue excerpts (each ~650-800 chars) in the SAME domain/persona that answer NEITHER chunk_query NOR turn_query.
Strictly JSON: {{"query_temporal": "...", "positive_temporal": "...", "temporal_hard_negatives": [...], "chunk_query": "...", "chunk_needle_turns": "...", "turn_query": "...", "turn_needle": "...", "dialogue_filler_blocks": [...]}}"""


def hindsight_facts_prompt(domain: str, seed_num: int) -> str:
    return f"""Create 3 realistic Hindsight agent-memory retrieval pairs in domain: "{domain}". Seed #{seed_num}.
Hindsight's retain pipeline stores SHORT, standalone LLM-extracted memory facts (1-2 sentences each, often with a date or entity), NOT raw multi-page transcripts.
Cover 3 distinct recall patterns across the 3 items:
  Item 0: User/team preference or standing policy (subtle phrasing in query that does not reuse keywords verbatim).
  Item 1: Knowledge update / superseded decision (query asks for the CURRENT or UPDATED state; hard negatives are earlier superseded facts about the same entity).
  Item 2: Indirect episodic or causal memory (query describes a symptom, person, or project goal without naming the exact tool/vendor in the fact).
Return JSON with key "items": list of 3 objects, each having:
- "query": natural user recall query (1 sentence)
- "positive": concise 1-2 sentence extracted Hindsight memory fact that answers the query
- "hard_negatives": list of 4 concise 1-2 sentence extracted memory facts about the SAME person/project/domain that do NOT answer the query (e.g. superseded state, adjacent team, wrong timeframe).
Strictly JSON: {{"items": [{{"query": "...", "positive": "...", "hard_negatives": ["...", "...", "...", "..."]}}, ...]}}"""


def assemble_chunk_with_needle(
    needle: str,
    fillers: list[str],
    max_chars: int = 3600,
    rng: random.Random | None = None,
) -> str:
    """Insert `needle` at a random slot inside filler blocks while GUARANTEEING the needle is never truncated."""
    r = rng or random
    clean_needle = needle.strip()
    sep = "\n\n"
    # Reserve space for needle + separators so slicing can NEVER chop off the needle!
    budget = max(0, max_chars - len(clean_needle) - len(sep) * (len(fillers) + 1))
    trimmed_fillers: list[str] = []
    used = 0
    for f in fillers:
        f = f.strip()
        if not f or used >= budget:
            continue
        rem = budget - used
        if len(f) <= rem:
            trimmed_fillers.append(f)
            used += len(f)
        elif rem >= 200:
            trimmed_fillers.append(f[:rem].rstrip())
            used = budget
            break
    ins = r.randint(0, len(trimmed_fillers))
    parts = trimmed_fillers[:ins] + [clean_needle] + trimmed_fillers[ins:]
    chunk = sep.join(parts)
    assert clean_needle in chunk, "Bug: needle was lost during chunk assembly!"
    return chunk


def multilingual_prompt(lang_name: str, domain: str, seed_num: int) -> str:
    return f"""Create 2 realistic retrieval examples strictly in {lang_name} for domain: "{domain}". Seed #{seed_num}.
Return JSON with key "items": list of 2 objects, each having:
- "query": concise natural search query in {lang_name}
- "positive": 2-4 sentence informative passage/memory in {lang_name} that directly answers the query
- "hard_negatives": list of 3 passages in {lang_name} on the SAME topic/entity that do NOT answer the query.
Strictly JSON: {{"items": [{{"query": "...", "positive": "...", "hard_negatives": ["...", "...", "..."]}}, ...]}}"""


async def run_llm_synthesis(args: argparse.Namespace, rng: random.Random) -> tuple[list[dict], list[dict]]:
    sem = asyncio.Semaphore(args.concurrency)
    train_out: list[dict] = []
    val_out: list[dict] = []

    jobs: list[tuple[str, int, Any]] = []
    for i in range(args.n_cause_packets):
        jobs.append(("cause", i, DOMAINS[i % len(DOMAINS)]))
    for i in range(args.n_chunk_packets):
        jobs.append(("chunk", i, DOMAINS[i % len(DOMAINS)]))
    for i in range(args.n_hindsight_fact_packets):
        jobs.append(("hs_fact", i, DOMAINS[i % len(DOMAINS)]))
    for i in range(args.n_multiling_packets):
        if i % 5 == 0:
            lang_name, lang_code = MULTILINGUAL_SPECS[0]  # pt
        elif i % 5 == 1:
            lang_name, lang_code = MULTILINGUAL_SPECS[1]  # zh-Hant
        else:
            lang_name, lang_code = MULTILINGUAL_SPECS[i % len(MULTILINGUAL_SPECS)]
        jobs.append(("ml", i, (lang_name, lang_code, DOMAINS[i % len(DOMAINS)])))

    print(
        f"[synth-ret] Launching {len(jobs)} packets to {args.llm_url} "
        f"(cause={args.n_cause_packets}, chunk/temporal={args.n_chunk_packets}, "
        f"hindsight_facts={args.n_hindsight_fact_packets}, multiling={args.n_multiling_packets})...",
        flush=True,
    )
    t0 = time.time()
    done = ok = 0
    # Defer chunk negative assembly until we have filler blocks across scenarios (no cyclic-rotation duplicates!)
    pending_chunks: list[tuple[bool, int, str, str, list[str]]] = []
    filler_bank: dict[bool, list[tuple[int, str]]] = {False: [], True: []}

    async with httpx.AsyncClient(timeout=120.0) as client:
        async def run_one(kind: str, idx: int, meta: Any):
            async with sem:
                if kind == "cause":
                    pkt = await call_llm(client, args.llm_url, args.llm_model, cause_chain_prompt(meta, idx))
                elif kind == "chunk":
                    pkt = await call_llm(client, args.llm_url, args.llm_model, temporal_and_chunk_prompt(meta, idx))
                elif kind == "hs_fact":
                    pkt = await call_llm(client, args.llm_url, args.llm_model, hindsight_facts_prompt(meta, idx))
                else:
                    lang_name, _, dom = meta
                    pkt = await call_llm(client, args.llm_url, args.llm_model, multilingual_prompt(lang_name, dom, idx))
                return kind, idx, meta, pkt

        tasks = [asyncio.create_task(run_one(k, i, m)) for k, i, m in jobs]
        for fut in asyncio.as_completed(tasks):
            kind, idx, meta, pkt = await fut
            done += 1
            if pkt is not None:
                ok += 1
                is_val = is_val_id(f"ret_{kind}_{idx}", 0.12)
                dest = val_out if is_val else train_out
                if kind == "cause":
                    q = str(pkt.get("query") or "").strip()
                    h1 = str(pkt.get("hop1_memory") or "").strip()
                    h2 = str(pkt.get("hop2_memory") or "").strip()
                    negs = [str(x).strip() for x in (pkt.get("hard_negatives") or []) if str(x).strip()]
                    if q and h1 and h2 and len(negs) >= 2:
                        # Collapsed to ONE multi-gold row per scenario (eliminates 3-way duplicate-query collisions!)
                        dest.append({
                            "id": f"cause_{idx}",
                            "group_id": f"cause:{idx}",
                            "task": "cause_chain",
                            "query": q,
                            "positive": h1,
                            "positives": [h1, h2],
                            "negatives": negs[:4],
                            "weight": 1.0,
                        })
                elif kind == "chunk":
                    qt = str(pkt.get("query_temporal") or "").strip()
                    pt = str(pkt.get("positive_temporal") or "").strip()
                    tnegs = [str(x).strip() for x in (pkt.get("temporal_hard_negatives") or []) if str(x).strip()]
                    if qt and pt and len(tnegs) >= 2:
                        dest.append({
                            "id": f"temporal_{idx}",
                            "group_id": f"temporal:{idx}",
                            "task": "temporal_memory",
                            "query": qt,
                            "positive": pt,
                            "positives": [pt],
                            "negatives": tnegs[:4],
                            "weight": 1.0,
                        })
                    cq = str(pkt.get("chunk_query") or pkt.get("dialogue_query") or "").strip()
                    cneedle = str(pkt.get("chunk_needle_turns") or pkt.get("dialogue_needle_turns") or "").strip()
                    tq = str(pkt.get("turn_query") or "").strip()
                    tneedle = str(pkt.get("turn_needle") or "").strip()
                    fillers = [str(x).strip() for x in (pkt.get("dialogue_filler_blocks") or []) if str(x).strip()]
                    if cq and cneedle and len(fillers) >= 3:
                        pending_chunks.append((is_val, idx, cq, cneedle, fillers))
                        for fb in fillers:
                            filler_bank[is_val].append((idx, fb))
                    # Only emit beam_turns when it has its OWN distinct query (never collides with beam_chunks!)
                    if tq and tneedle and tq.lower() != cq.lower() and len(fillers) >= 3:
                        dest.append({
                            "id": f"beam_turn_{idx}",
                            "group_id": f"beam_turn:{idx}",
                            "task": "beam_turns",
                            "query": tq,
                            "positive": tneedle,
                            "positives": [tneedle],
                            "negatives": fillers[:4],
                            "weight": 1.0,
                        })
                elif kind == "hs_fact":
                    items = pkt.get("items") or []
                    for j, it in enumerate(items):
                        if not isinstance(it, dict):
                            continue
                        q = str(it.get("query") or "").strip()
                        pos = str(it.get("positive") or "").strip()
                        negs = [str(x).strip() for x in (it.get("hard_negatives") or []) if str(x).strip()]
                        if q and pos and len(negs) >= 2:
                            dest.append({
                                "id": f"hs_fact_{idx}_{j}",
                                "group_id": f"hs_fact:{idx}:{j}",
                                "task": "hindsight_facts",
                                "query": q,
                                "positive": pos,
                                "positives": [pos],
                                "negatives": negs[:4],
                                "weight": 1.0,
                            })
                else:
                    _, lang_code, _ = meta
                    items = pkt.get("items") or []
                    for j, it in enumerate(items):
                        if not isinstance(it, dict):
                            continue
                        q = str(it.get("query") or "").strip()
                        pos = str(it.get("positive") or "").strip()
                        negs = [str(x).strip() for x in (it.get("hard_negatives") or []) if str(x).strip()]
                        if q and pos and len(negs) >= 2:
                            dest.append({
                                "id": f"ml_{lang_code}_{idx}_{j}",
                                "group_id": f"ml:{lang_code}:{idx}:{j}",
                                "task": f"multilingual_{lang_code}",
                                "query": q,
                                "positive": pos,
                                "positives": [pos],
                                "negatives": negs[:4],
                                "weight": 1.0,
                            })
            if done % 25 == 0 or done == len(jobs):
                print(
                    f"  [synth-ret] {done}/{len(jobs)} ({ok} valid) -> train={len(train_out)}, val={len(val_out)} ({time.time()-t0:.0f}s)",
                    flush=True,
                )

    # Pass 2: assemble beam_chunks with guaranteed non-truncated needles and DISTINCT cross-scenario negative chunks
    for is_val, idx, cq, cneedle, fillers in pending_chunks:
        dest = val_out if is_val else train_out
        pos_chunk = assemble_chunk_with_needle(cneedle, fillers[:3], max_chars=3600, rng=rng)
        # First negative: same-domain filler blocks (without the needle)
        neg_chunks = ["\n\n".join(fillers[:4])[:3600]]
        # Remaining 3 negatives: distinct filler combinations drawn from OTHER scenarios in the same split
        other_fillers = [fb for sc_idx, fb in filler_bank[is_val] if sc_idx != idx]
        for k in range(3):
            if len(other_fillers) >= 3:
                # Mix 1 local filler (same domain/persona!) + 2 distinct cross-scenario fillers
                chosen = [fillers[k % len(fillers)]] + rng.sample(other_fillers, k=2)
                rng.shuffle(chosen)
                neg_chunks.append("\n\n".join(chosen)[:3600])
        dest.append({
            "id": f"beam_chunk_{idx}",
            "group_id": f"beam_chunk:{idx}",
            "task": "beam_chunks",
            "query": cq,
            "positive": pos_chunk,
            "positives": [pos_chunk],
            "negatives": neg_chunks[:4],
            "weight": 1.0,
        })

    return train_out, val_out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--llm-url", default="http://127.0.0.1:30000")
    p.add_argument("--llm-model", default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--n-error-code", type=int, default=300)
    p.add_argument("--n-rare-surname", type=int, default=300)
    p.add_argument("--n-cause-packets", type=int, default=200)
    p.add_argument("--n-chunk-packets", type=int, default=200)
    p.add_argument("--n-hindsight-fact-packets", type=int, default=200)
    p.add_argument("--n-multiling-packets", type=int, default=0, help="English-first default=0 (opt-in if needed)")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    rng = random.Random(args.seed)
    tr_all, va_all = [], []

    tr_e, va_e = build_programmatic_error_code_examples(rng, args.n_error_code)
    print(f"[synth-ret] error_code: train={len(tr_e)}, val={len(va_e)}", flush=True)
    tr_all.extend(tr_e); va_all.extend(va_e)

    tr_s, va_s = build_programmatic_rare_surname_examples(rng, args.n_rare_surname)
    print(f"[synth-ret] rare_surname: train={len(tr_s)}, val={len(va_s)}", flush=True)
    tr_all.extend(tr_s); va_all.extend(va_s)

    tr_l, va_l = asyncio.run(run_llm_synthesis(args, rng))
    tr_all.extend(tr_l); va_all.extend(va_l)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, rows in [("synth_train.jsonl", tr_all), ("synth_val.jsonl", va_all)]:
        with open(out_dir / fname, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[synth-ret] Wrote {len(tr_all)} train and {len(va_all)} val rows to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
