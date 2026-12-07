"""Clean-room v5 synthetic generator for Honcho Multi-Peer Memory & General DI Weak Spots.

Generates clean, realistic, multi-turn & single-turn scenarios using Blackwell SGLang
(`thinkingmachines/Inkling-2-Mini` on :30000) + Ollama Cloud (`glm-5.3`, `deepseek-v4.1-flash`),
resumable packet-by-packet, and saves BOTH:
  - `data_v5/v5_synth_council_raw.jsonl` — clean `/v1/systemone` rows ready for Option-B Council
    soft-KL scoring (`score_council.py`: `bison-1` + `karpo-decision-31B` + `pplx-decider-v1.3`)
  - `data_v5/v5_synth_train.jsonl` & `data_v5/v5_synth_val.jsonl` — scenario-hash-split datasets

STRICT LEAKAGE GUARD:
  Automatically rejects any generated item containing reserved peer/project names from
  `benchmarks/eval_honcho_suite.py` (Nadia, Kenji, Sonia, Darius, Farah, Callum, Mei, Bram,
  Elena, Luca, Priya, Tomoko, Owen, Rami, Victor, Amina, Mateo, Tessa, Mina, Hana, Joris,
  Dr. Kowalski, Northstar Bank, Project Harbor, Beacon-Core).

Default v5 targets (~28,000 clean-room items total):
  1. Honcho Multi-Peer Memory (~18,000 items across ~1,500 multi-peer packets):
     - `honcho_peer_attribution`   (~5,000: balanced 5-class incl. hard speaker vs addressee traps)
     - `honcho_dream_verify`       (~5,000: balanced 4-level ordinal incl. 0-vs-1 & 2-vs-3 nuance)
     - `honcho_impact_peer_card`   (~4,000: 50% pos [direct + transitive depends] / 50% hard neg)
     - `honcho_dialectic_rank` + `honcho_dialectic_sufficiency` (~4,000)
  2. General DI Weak-Spot Expansion (~10,000 items):
     - `v5_coref_minimal_pair`     (~3,600: minimal-pair coreference & pragmatics, zero WinoGrande)
     - `v5_code_trace_and_logic`   (~3,200: Python trace output & 6-way STEM/deductive reasoning)
     - `v5_abstention_and_tools`   (~3,200: epistemic abstention, When2Call tool routing, sarcasm NLI)
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import httpx

from prompts import (
    PEER_ATTRIBUTION_OPTIONS,
    make_dialectic_rank,
    make_dialectic_sufficiency,
    make_dream_verify,
    make_peer_attribution,
    make_peer_card_impact,
)

OLLAMA_CHAT_URL = "https://ollama.com/api/chat"

# Strictly reserved held-out names from benchmarks/eval_honcho_suite.py — NEVER allowed in training data
RESERVED_EVAL_TOKENS: set[str] = {
    "nadia", "kenji", "sonia", "darius", "farah", "callum", "mei", "bram",
    "elena", "luca", "priya", "tomoko", "owen", "rami", "victor", "amina",
    "mateo", "tessa", "mina", "hana", "joris", "kowalski", "northstar bank",
    "project harbor", "beacon-core",
}

HONCHO_DOMAINS: list[str] = [
    "distributed systems & SRE platform team",
    "biotech drug discovery & wet-lab informatics group",
    "consumer fintech & fraud risk engineering squad",
    "autonomous robotics & perception research lab",
    "climate grid modeling & battery telemetry startup",
    "independent indie game studio & audio/shader artists",
    "B2B enterprise sales engineering & solutions architects",
    "hospital clinical decision support & nursing informatics",
    "supply-chain logistics & customs compliance team",
    "editorial newsroom & investigative data journalism desk",
    "open-source database kernel & compiler maintainers",
    "architecture & sustainable urban structural engineering firm",
    "aerospace propulsion telemetry & flight test group",
    "legal patent prosecution & corporate M&A practice",
    "music production collective & live touring crew",
    "graduate neuroscience lab & behavioral study coordinators",
    "e-commerce search ranking & merchandising team",
    "cybersecurity red-team & incident forensics unit",
    "agricultural remote sensing & agronomy field advisors",
    "AI companion household & family scheduling group",
]

COREF_DOMAINS: list[str] = [
    "cloud incident debugging & database failovers",
    "surgical clinic & hospital pharmacy handoffs",
    "commercial kitchen prep & fine-dining service",
    "woodworking, cabinetry & structural renovation",
    "maritime freight, rail yards & air cargo customs",
    "venture term sheets, audits & regulatory filings",
    "molecular biology & chemistry lab benches",
    "symphony rehearsal, film sets & athletic coaching",
    "orchard farming, livestock & equine veterinary care",
    "multi-generational family trips & school logistics",
    "automotive powertrain repair & avionics maintenance",
    "urban transit dispatch & emergency triage",
]

CODE_AND_LOGIC_TOPICS: list[str] = [
    "Python list slicing, comprehensions, and mutability traps",
    "Python dict/set merging, default arguments, and closure binding",
    "String parsing, regex edge cases, and Unicode indexing",
    "Recursion, dynamic programming, and stateful iterators",
    "Boolean algebra, De Morgan's laws, and quantifier negation",
    "Conditional probability, Bayes updates, and base-rate traps",
    "Rate-time-work scheduling, ratios, and compound percentages",
    "Graph reachability, dependency cycles, and topological ordering",
    "Formal syllogisms, necessary vs sufficient conditions, and contrapositives",
    "Thermodynamics, optics, genetics, and stoichiometry multi-step reasoning",
]

TOOL_AND_ABSTAIN_DOMAINS: list[str] = [
    "calendar, email, and Slack workspace assistant tools",
    "Kubernetes cluster inspection, rollback, and alerting tools",
    "CRM deal lookup, invoice issuance, and refund policy tools",
    "git repository search, CI trigger, and deployment gate tools",
    "medical appointment booking and prescription refill tools",
    "travel itinerary rebooking, flight status, and expense tools",
    "SQL warehouse query, schema inspection, and dashboard tools",
    "smart-home thermostat, security lock, and energy tariff tools",
]

PA_KEYS = list(PEER_ATTRIBUTION_OPTIONS.keys())


def has_eval_leak(obj: Any) -> bool:
    blob = (obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)).lower()
    for tok in RESERVED_EVAL_TOKENS:
        if re.search(rf"\b{re.escape(tok)}\b", blob):
            return True
    return False


def is_val_key(key: str, frac: float = 0.10) -> bool:
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < frac


def extract_json(text: str) -> Any | None:
    if not text:
        return None
    text = re.sub(r"<think>.*?</think>", "", text.strip(), flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*([\{\[].*[\}\]])\s*```", text, flags=re.S)
    if m:
        text = m.group(1)
    else:
        s1, s2 = text.find("{"), text.find("[")
        starts = [x for x in (s1, s2) if x != -1]
        if not starts:
            return None
        s = min(starts)
        end_ch = "}" if text[s] == "{" else "]"
        e = text.rfind(end_ch)
        if e <= s:
            return None
        text = text[s : e + 1]
    try:
        return json.loads(text)
    except Exception:
        return None


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line))
    return out


class DualLLMClient:
    """Balances async generation across local Blackwell SGLang (:30000) + Ollama Cloud."""

    def __init__(
        self,
        local_url: str,
        local_model: str,
        ollama_key: str,
        local_conc: int = 16,
        cloud_conc: int = 8,
        cloud_ratio: float = 0.35,
    ) -> None:
        self.local_url = local_url.rstrip("/") if local_url else ""
        self.local_model = local_model
        self.ollama_key = ollama_key
        self.sem_local = asyncio.Semaphore(local_conc)
        self.sem_cloud = asyncio.Semaphore(cloud_conc)
        self.cloud_ratio = cloud_ratio if ollama_key else 0.0

    async def generate(
        self,
        client: httpx.AsyncClient,
        prompt: str,
        seed_idx: int,
        max_tokens: int = 2400,
        temperature: float = 0.85,
    ) -> str:
        use_cloud_first = (
            bool(self.ollama_key)
            and ((seed_idx % 100) / 100.0 < self.cloud_ratio or not self.local_url)
        )
        order = ["cloud", "local"] if use_cloud_first else ["local", "cloud"]
        for backend in order:
            if backend == "local" and self.local_url:
                async with self.sem_local:
                    for attempt in range(2):
                        try:
                            r = await client.post(
                                f"{self.local_url}/v1/chat/completions",
                                json={
                                    "model": self.local_model,
                                    "messages": [{"role": "user", "content": prompt}],
                                    "temperature": temperature,
                                    "max_tokens": max_tokens,
                                },
                                timeout=120.0,
                            )
                            if r.status_code == 200:
                                msg = r.json()["choices"][0]["message"]
                                txt = (msg.get("content") or "").strip()
                                if txt:
                                    return txt
                        except Exception:
                            await asyncio.sleep(1.0 * (attempt + 1))
            elif backend == "cloud" and self.ollama_key:
                cloud_model = "glm-5.3" if (seed_idx % 2 == 0) else "deepseek-v4.1-flash"
                async with self.sem_cloud:
                    for attempt in range(3):
                        try:
                            r = await client.post(
                                OLLAMA_CHAT_URL,
                                headers={"Authorization": f"Bearer {self.ollama_key}"},
                                json={
                                    "model": cloud_model,
                                    "messages": [{"role": "user", "content": prompt}],
                                    "stream": False,
                                    "think": False,
                                    "options": {"temperature": temperature, "num_predict": max_tokens},
                                },
                                timeout=120.0,
                            )
                            if r.status_code == 200:
                                txt = (r.json().get("message", {}).get("content") or "").strip()
                                if txt:
                                    return txt
                        except Exception:
                            await asyncio.sleep(1.5 * (attempt + 1))
        return ""


def honcho_packet_prompt(pkt_idx: int, domain: str) -> str:
    return f"""Create ONE rich, realistic, completely fictional multi-peer workplace/life scenario #{pkt_idx} in the domain: "{domain}".

Use 3 to 4 distinct, everyday fictional first names (and 1 fictional project/vendor name). NEVER use any of these reserved names: Nadia, Kenji, Sonia, Darius, Farah, Callum, Mei, Bram, Elena, Luca, Priya, Tomoko, Owen, Rami, Victor, Amina, Mateo, Tessa, Mina, Hana, Joris, Kowalski, Northstar Bank, Project Harbor, Beacon-Core.

Return ONLY valid JSON with this exact schema:
{{
  "peers": ["Name1", "Name2", "Name3"],
  "project": "FictionalProjectName",
  "primary_peer": "Name1",
  "peer_card": "3-4 concise sentences summarizing primary_peer's current role, preferences, schedule/diet/tool constraints, and dependencies on the project/team.",
  "attribution_turns": [
    {{"speaker": "Name1", "addressee": "Name2", "context": "brief context", "turn": "utterance revealing a durable speaker trait/preference/constraint (avoid obvious cliché phrasing)", "label": "speaker_durable"}},
    {{"speaker": "Name2", "addressee": "Name1", "context": "brief context", "turn": "utterance confirming or noting a durable trait/role/constraint of the addressee", "label": "addressee_durable"}},
    {{"speaker": "Name1", "addressee": "Name2", "context": "brief context", "turn": "utterance revealing durable knowledge primarily about Name3 or the project (NOT speaker/addressee)", "label": "third_party_or_project"}},
    {{"speaker": "Name1", "addressee": "Name2", "context": "brief context", "turn": "utterance establishing a lasting standing norm or shared commitment between Name1 and Name2", "label": "relationship_dynamic"}},
    {{"speaker": "Name2", "addressee": "Name1", "context": "brief context", "turn": "passing chatter, momentary screen status, joke, or hypothetical with NO lasting peer signal", "label": "ephemeral_chatter"}}
  ],
  "dream_checks": [
    {{"observations": ["[2025-07] older fact about primary_peer", "[2026-03] newer fact overturning or contradicting the older fact"], "conclusion": "stale conclusion repeating the overturned fact", "level": 0}},
    {{"observations": ["two mundane explicit observations about primary_peer"], "conclusion": "plausible-sounding but UNWARRANTED psychological overreach or stereotype leap not justified by the observations", "level": 1}},
    {{"observations": ["two specific behavioral clues about primary_peer"], "conclusion": "careful tentative hypothesis ('likely/appears to') weakly implied by the clues without explicit confirmation", "level": 2}},
    {{"observations": ["two explicit confirming observations about primary_peer"], "conclusion": "direct faithful synthesis clearly entailed by the observations", "level": 3}}
  ],
  "card_impacts": [
    {{"observation": "direct update to primary_peer's role, constraint, tool, or preference", "label": "yes"}},
    {{"observation": "upstream change to a vendor, teammate, deadline, or system that primary_peer's card relies on (do NOT repeat primary_peer's name if possible)", "label": "depends"}},
    {{"observation": "hard negative: mentions primary_peer by name doing passing chatter or status that changes NOTHING on the card", "label": "no"}},
    {{"observation": "hard negative: same company/org announcement unrelated to primary_peer's card", "label": "no"}}
  ],
  "dialectic_rank": {{
    "query": "Specific practical question about how to work with or decide something regarding primary_peer",
    "candidates": [
      "exact grounded fact about primary_peer that answers the query",
      "plausible distractor fact about primary_peer (different topic)",
      "plausible distractor fact about primary_peer (different topic)",
      "plausible distractor fact about primary_peer (different topic)",
      "plausible distractor fact about primary_peer (different topic)",
      "plausible distractor fact about primary_peer (different topic)"
    ],
    "gold_index": 0
  }},
  "dialectic_sufficiencies": [
    {{"query": "2-part question about primary_peer", "conclusions": ["unrelated conclusion about primary_peer"], "observations": ["unrelated observation"], "level": 0}},
    {{"query": "2-part question asking both X and Y about primary_peer", "conclusions": ["answers X clearly"], "observations": ["unrelated detail, missing Y"], "level": 1}},
    {{"query": "2-part question asking both X and Y about primary_peer", "conclusions": ["answers X clearly"], "observations": ["answers Y clearly"], "level": 2}}
  ]
}}"""


def expand_honcho_packet(pkt: dict[str, Any], pkt_idx: int, rng: random.Random) -> list[dict[str, Any]]:
    if not isinstance(pkt, dict) or has_eval_leak(pkt):
        return []
    peers = [str(x).strip() for x in (pkt.get("peers") or []) if str(x).strip()]
    primary = str(pkt.get("primary_peer") or (peers[0] if peers else "")).strip()
    card = str(pkt.get("peer_card") or "").strip()
    if not primary or len(peers) < 2 or len(card) < 40:
        return []

    gk = f"v5_honcho_pkt_{pkt_idx}"
    out: list[dict[str, Any]] = []

    # 1. Peer Attribution (5 items)
    for ti, t in enumerate(pkt.get("attribution_turns") or []):
        if not isinstance(t, dict):
            continue
        lbl_str = str(t.get("label", "")).strip()
        if lbl_str not in PA_KEYS:
            continue
        sp = str(t.get("speaker", "")).strip()
        ad = str(t.get("addressee", "")).strip()
        turn = str(t.get("turn", "")).strip()
        ctx = str(t.get("context", "")).strip()
        if not sp or not ad or len(turn) < 15:
            continue
        st, q = make_peer_attribution(sp, ad, turn, peers=peers, context=ctx)
        out.append({
            "id": f"{gk}_pa_{ti}",
            "group_key": gk,
            "task": "honcho_peer_attribution",
            "state": st,
            "question": q,
            "label": PA_KEYS.index(lbl_str),
            "shuffle_options": True,
            "weight": 1.15 if lbl_str == "speaker_durable" else 1.0,
        })

    # 2. Dream Verification (4 ordinal items: 0, 1, 2, 3)
    for di, d in enumerate(pkt.get("dream_checks") or []):
        if not isinstance(d, dict):
            continue
        lvl = d.get("level")
        obs = [str(x).strip() for x in (d.get("observations") or []) if str(x).strip()]
        conc = str(d.get("conclusion", "")).strip()
        if lvl not in (0, 1, 2, 3) or not obs or len(conc) < 15:
            continue
        st, q = make_dream_verify(primary, obs, conc)
        out.append({
            "id": f"{gk}_dv_{di}",
            "group_key": gk,
            "task": "honcho_dream_verify",
            "state": st,
            "question": q,
            "label": int(lvl),
            "shuffle_options": False,
            "weight": 1.25,  # High priority: v4 scored 90.0% exact here
        })

    # 3. Peer-Card Impact (4 items: yes, depends, 2x hard no)
    impact_map = {"yes": 0, "maybe": 1, "unsure": 2, "depends": 3, "no": 4}
    for ci, c in enumerate(pkt.get("card_impacts") or []):
        if not isinstance(c, dict):
            continue
        lbl_str = str(c.get("label", "")).strip().lower()
        obs_txt = str(c.get("observation", "")).strip()
        if lbl_str not in impact_map or len(obs_txt) < 15:
            continue
        st, q = make_peer_card_impact(primary, card, obs_txt)
        out.append({
            "id": f"{gk}_pc_{ci}",
            "group_key": gk,
            "task": "impact_peer_card",  # starts with "impact" -> triggers no_idx gate auxiliary loss!
            "state": st,
            "question": q,
            "label": impact_map[lbl_str],
            "shuffle_options": True,
            "weight": 1.10,
        })

    # 4a. Dialectic Rank (1 6-way item, randomly permuted slots)
    dr = pkt.get("dialectic_rank")
    if isinstance(dr, dict):
        dq = str(dr.get("query", "")).strip()
        cands = [str(x).strip() for x in (dr.get("candidates") or []) if str(x).strip()]
        g_idx = dr.get("gold_index", 0)
        if dq and len(cands) >= 5 and isinstance(g_idx, int) and 0 <= g_idx < len(cands):
            cands = cands[:6]
            if g_idx < len(cands):
                order = list(range(len(cands)))
                rng.shuffle(order)
                shuf_cands = [cands[o] for o in order]
                st, q = make_dialectic_rank(primary, dq, shuf_cands)
                out.append({
                    "id": f"{gk}_dr",
                    "group_key": gk,
                    "task": "honcho_dialectic_rank",
                    "state": st,
                    "question": q,
                    "label": order.index(g_idx),
                    "shuffle_options": True,
                    "weight": 1.0,
                })

    # 4b. Dialectic Sufficiency (3 ordinal items: 0, 1, 2)
    for si, s in enumerate(pkt.get("dialectic_sufficiencies") or []):
        if not isinstance(s, dict):
            continue
        dq = str(s.get("query", "")).strip()
        concs = [str(x).strip() for x in (s.get("conclusions") or []) if str(x).strip()]
        obs = [str(x).strip() for x in (s.get("observations") or []) if str(x).strip()]
        lvl = s.get("level")
        if dq and (concs or obs) and lvl in (0, 1, 2):
            st, q = make_dialectic_sufficiency(primary, dq, concs, obs)
            out.append({
                "id": f"{gk}_ds_{si}",
                "group_key": gk,
                "task": "honcho_dialectic_sufficiency",
                "state": st,
                "question": q,
                "label": int(lvl),
                "shuffle_options": False,
                "weight": 1.10,
            })

    return out


def coref_batch_prompt(b_idx: int, domain: str) -> str:
    return f"""Generate 4 original, challenging Winograd-style MINIMAL-PAIR pronoun/coreference puzzles (batch #{b_idx}) in the domain: "{domain}".
Do NOT copy any existing public WinoGrande sentence. Each minimal pair has two nearly identical sentences differing by 1-2 trigger words so that the blank `_` resolves to `option0` in `sentence_a` and to `option1` in `sentence_b`. Both sentences MUST contain `_` exactly once and require commonsense causal/physical/pragmatic reasoning (not grammatical gender cues).

Return ONLY a JSON array of 4 objects:
[
  {{
    "option0": "entity A",
    "option1": "entity B",
    "sentence_a": "... _ ...",
    "sentence_b": "... _ ..."
  }}
]"""


def code_logic_batch_prompt(b_idx: int, topic: str) -> str:
    return f"""Generate 4 original, self-contained multiple-choice reasoning questions (batch #{b_idx}) on: "{topic}".
Mix 2 exact Python function execution tracing items (4-way output prediction with subtle distractor outputs) and 2 multi-step STEM/deductive logic items (6-way choice with plausible trap distractors). Do NOT copy any CRUXEval, GSM8K, or MMLU-Pro benchmark problem.

Return ONLY a JSON array of 4 objects:
[
  {{
    "kind": "code_trace" | "stem_logic",
    "state": "Full self-contained problem or Python function + call f(...)",
    "instructions": "Concise question asking for exact output or correct answer",
    "options": ["correct answer", "plausible trap 1", "plausible trap 2", "plausible trap 3"],
    "gold_index": 0
  }}
]"""


def tool_abstain_batch_prompt(b_idx: int, domain: str) -> str:
    return f"""Generate 4 original agent decision items (batch #{b_idx}) in domain: "{domain}":
- Item 0: Tool-call trigger (`choice` over 4 specific tool names + `no_tool_answer_directly` + `ask_clarifying_question`) where calling a specific tool IS required.
- Item 1: Tool-call abstention (same style) where `ask_clarifying_question` or `no_tool_answer_directly` is the right call because parameters are missing or no tool is needed.
- Item 2: Epistemic abstention (`choice` with 4 concrete answers + `"cannot_be_determined"`) where a passage subtly omits the exact fact asked, so `"cannot_be_determined"` is strictly correct.
- Item 3: Adversarial sarcasm/irony/negation NLI (`choice`: `entailment`, `neutral`, `contradiction`) where surface word overlap misleads a naive classifier.

Return ONLY a JSON array of 4 objects:
[
  {{
    "subtask": "tool_routing" | "epistemic_abstain" | "adversarial_sarcasm_nli",
    "state": "Full context / user message / available tools or premise+hypothesis",
    "instructions": "Exact decision question",
    "criteria": {{"key0": "description 0", "key1": "description 1", "...": "..."}},
    "gold_key": "key0"
  }}
]"""


async def run_stage(
    name: str,
    cache_path: Path,
    n_batches: int,
    prompt_fn,
    expand_fn,
    llm: DualLLMClient,
    concurrency: int,
    seed: int,
) -> list[dict[str, Any]]:
    existing_raw = load_jsonl(cache_path)
    done_batches = {int(r["batch_idx"]) for r in existing_raw if "batch_idx" in r}
    print(f"[{name}] Cache {cache_path}: {len(done_batches)}/{n_batches} batches already done.", flush=True)

    pending = [b for b in range(n_batches) if b not in done_batches]
    if pending:
        sem = asyncio.Semaphore(concurrency)
        write_lock = asyncio.Lock()
        t0 = time.time()
        ok_b = err_b = 0
        cache_path.parent.mkdir(parents=True, exist_ok=True)

        async with httpx.AsyncClient() as client:
            with open(cache_path, "a", encoding="utf-8") as fh:

                async def do_one(b_idx: int) -> None:
                    nonlocal ok_b, err_b
                    parsed = None
                    for retry in range(2):
                        async with sem:
                            txt = await llm.generate(
                                client,
                                prompt_fn(b_idx),
                                seed_idx=seed + b_idx + retry * 9973,
                                max_tokens=3200,
                            )
                        cand = extract_json(txt)
                        if cand is not None and not has_eval_leak(cand):
                            parsed = cand
                            break
                    if parsed is not None:
                        rec = {"batch_idx": b_idx, "payload": parsed}
                        async with write_lock:
                            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            ok_b += 1
                            if ok_b % 25 == 0 or (ok_b + err_b) == len(pending):
                                fh.flush()
                                dt = max(0.1, time.time() - t0)
                                print(
                                    f"  [{name}] +{ok_b}/{len(pending)} ok, {err_b} err ({ok_b/dt:.2f} batch/s)",
                                    flush=True,
                                )
                    else:
                        async with write_lock:
                            err_b += 1

                await asyncio.gather(*[do_one(b) for b in pending])
        existing_raw = load_jsonl(cache_path)

    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for rec in existing_raw:
        items.extend(expand_fn(rec["payload"], int(rec["batch_idx"]), rng))
    print(f"[{name}] Expanded {len(existing_raw)} packets -> {len(items)} clean rows.", flush=True)
    return items


def expand_coref(payload: Any, b_idx: int, rng: random.Random) -> list[dict[str, Any]]:
    if not isinstance(payload, list) or has_eval_leak(payload):
        return []
    gk = f"v5_coref_b{b_idx}"
    out: list[dict[str, Any]] = []
    for pi, pair in enumerate(payload[:4]):
        if not isinstance(pair, dict):
            continue
        o0 = str(pair.get("option0", "")).strip()
        o1 = str(pair.get("option1", "")).strip()
        sa = str(pair.get("sentence_a", "")).strip()
        sb = str(pair.get("sentence_b", "")).strip()
        if not o0 or not o1 or o0.lower() == o1.lower():
            continue
        for tag, sent, lbl in (("a", sa, 0), ("b", sb, 1)):
            if sent.count("_") != 1 or len(sent) < 25:
                continue
            out.append({
                "id": f"{gk}_{pi}{tag}",
                "group_key": gk,
                "task": "v5_coref_minimal_pair",
                "state": f"Fill in the blank `_` in the sentence below:\n\n{sent}",
                "question": {
                    "type": "choice",
                    "instructions": "Which option correctly fills the blank `_`?",
                    "criteria": {"a": o0, "b": o1},
                },
                "label": lbl,
                "shuffle_options": True,
                "weight": 1.15,
            })
    return out


def expand_code_logic(payload: Any, b_idx: int, rng: random.Random) -> list[dict[str, Any]]:
    if not isinstance(payload, list) or has_eval_leak(payload):
        return []
    gk = f"v5_codelogic_b{b_idx}"
    out: list[dict[str, Any]] = []
    for qi, item in enumerate(payload[:4]):
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind", "stem_logic")).strip()
        st = str(item.get("state", "")).strip()
        instr = str(item.get("instructions", "Select the correct answer.")).strip()
        opts = [str(x).strip() for x in (item.get("options") or []) if str(x).strip()]
        g_idx = item.get("gold_index", 0)
        if len(st) < 25 or len(opts) < 4 or not isinstance(g_idx, int) or not (0 <= g_idx < len(opts)):
            continue
        if len(set(opts)) < len(opts):
            continue
        order = list(range(len(opts)))
        rng.shuffle(order)
        task_name = "v5_code_trace" if kind == "code_trace" else "v5_stem_logic"
        out.append({
            "id": f"{gk}_{qi}",
            "group_key": gk,
            "task": task_name,
            "state": st,
            "question": {
                "type": "choice",
                "instructions": instr,
                "criteria": {f"o{j}": opts[o] for j, o in enumerate(order)},
            },
            "label": order.index(g_idx),
            "shuffle_options": True,
            "weight": 1.10,
        })
    return out


def expand_tool_abstain(payload: Any, b_idx: int, rng: random.Random) -> list[dict[str, Any]]:
    if not isinstance(payload, list) or has_eval_leak(payload):
        return []
    gk = f"v5_toolabs_b{b_idx}"
    out: list[dict[str, Any]] = []
    for qi, item in enumerate(payload[:4]):
        if not isinstance(item, dict):
            continue
        sub = str(item.get("subtask", "tool_routing")).strip()
        st = str(item.get("state", "")).strip()
        instr = str(item.get("instructions", "")).strip()
        crit = item.get("criteria")
        g_key = str(item.get("gold_key", "")).strip()
        if len(st) < 25 or not instr or not isinstance(crit, dict) or len(crit) < 3 or g_key not in crit:
            continue
        keys = list(crit.keys())
        task_map = {
            "tool_routing": "v5_tool_routing",
            "epistemic_abstain": "v5_epistemic_abstain",
            "adversarial_sarcasm_nli": "v5_adversarial_sarcasm_nli",
        }
        out.append({
            "id": f"{gk}_{qi}",
            "group_key": gk,
            "task": task_map.get(sub, "v5_tool_routing"),
            "state": st,
            "question": {
                "type": "choice",
                "instructions": instr,
                "criteria": {str(k): str(v) for k, v in crit.items()},
            },
            "label": keys.index(g_key),
            "shuffle_options": True,
            "weight": 1.10,
        })
    return out


async def main_async(args: argparse.Namespace) -> None:
    ollama_key = os.environ.get("OLLAMA_API_KEY", "").strip()
    if not ollama_key and args.api_key_file and Path(args.api_key_file).exists():
        ollama_key = Path(args.api_key_file).read_text(encoding="utf-8").strip()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    llm = DualLLMClient(
        local_url=args.local_url,
        local_model=args.local_model,
        ollama_key=ollama_key,
        local_conc=args.local_concurrency,
        cloud_conc=args.cloud_concurrency,
        cloud_ratio=args.cloud_ratio,
    )

    # Run all 4 clean-room generators concurrently
    honcho_items, coref_items, codelogic_items, toolabs_items = await asyncio.gather(
        run_stage(
            "honcho",
            out_dir / "raw_v5_honcho_packets.jsonl",
            args.honcho_packets,
            lambda b: honcho_packet_prompt(b, HONCHO_DOMAINS[b % len(HONCHO_DOMAINS)]),
            expand_honcho_packet,
            llm,
            concurrency=args.stage_concurrency,
            seed=5100,
        ),
        run_stage(
            "coref",
            out_dir / "raw_v5_coref_batches.jsonl",
            args.coref_batches,
            lambda b: coref_batch_prompt(b, COREF_DOMAINS[b % len(COREF_DOMAINS)]),
            expand_coref,
            llm,
            concurrency=args.stage_concurrency,
            seed=5200,
        ),
        run_stage(
            "code_logic",
            out_dir / "raw_v5_codelogic_batches.jsonl",
            args.codelogic_batches,
            lambda b: code_logic_batch_prompt(b, CODE_AND_LOGIC_TOPICS[b % len(CODE_AND_LOGIC_TOPICS)]),
            expand_code_logic,
            llm,
            concurrency=args.stage_concurrency,
            seed=5300,
        ),
        run_stage(
            "tool_abstain",
            out_dir / "raw_v5_toolabs_batches.jsonl",
            args.toolabs_batches,
            lambda b: tool_abstain_batch_prompt(b, TOOL_AND_ABSTAIN_DOMAINS[b % len(TOOL_AND_ABSTAIN_DOMAINS)]),
            expand_tool_abstain,
            llm,
            concurrency=args.stage_concurrency,
            seed=5400,
        ),
    )

    all_synth = honcho_items + coref_items + codelogic_items + toolabs_items
    # Final leakage assertion across every single emitted row
    clean_synth = [r for r in all_synth if not has_eval_leak(r)]
    leaked = len(all_synth) - len(clean_synth)
    if leaked:
        print(f"[v5-synth] Filtered {leaked} rows matching reserved Honcho eval tokens.", flush=True)

    train_rows, val_rows = [], []
    for r in clean_synth:
        if is_val_key(str(r.get("group_key") or r["id"]), 0.10):
            val_rows.append(r)
        else:
            train_rows.append(r)

    for fname, data in (
        ("v5_synth_council_raw.jsonl", clean_synth),
        ("v5_synth_train.jsonl", train_rows),
        ("v5_synth_val.jsonl", val_rows),
    ):
        with open(out_dir / fname, "w", encoding="utf-8") as fh:
            for r in data:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = collections.Counter(r["task"] for r in clean_synth)
    print(
        f"[v5-synth] DONE! total={len(clean_synth)} (train={len(train_rows)}, val={len(val_rows)})\n"
        f"  tasks={json.dumps(dict(sorted(stats.items())), indent=2)}",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Clean-room v5 Honcho + Hard-DI synthetic dataset generator")
    p.add_argument("--out-dir", default="data_v5")
    p.add_argument("--local-url", default="http://127.0.0.1:30000")
    p.add_argument("--local-model", default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--api-key-file", default=os.path.expanduser("~/.ollama_cloud_key"))
    p.add_argument("--local-concurrency", type=int, default=16)
    p.add_argument("--cloud-concurrency", type=int, default=8)
    p.add_argument("--cloud-ratio", type=float, default=0.35)
    p.add_argument("--stage-concurrency", type=int, default=8)
    # 1,050 Honcho packets (~17 rows/pkt -> ~17,850 rows), 450 coref (~3,600), 800 code/logic (~3,200), 800 tool/abstain (~3,200)
    p.add_argument("--honcho-packets", type=int, default=1050)
    p.add_argument("--coref-batches", type=int, default=450)
    p.add_argument("--codelogic-batches", type=int, default=800)
    p.add_argument("--toolabs-batches", type=int, default=800)
    args = p.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
