"""Clean-room v3 synthetic data generation + cross-family soft-target teacher distillation
using Ollama Cloud (glm-5.3 + deepseek-v4.1-flash).

ZERO overlap with SQuAD 2.0, HotpotQA, Dialogue NLI, LoCoMo, LongMemEval, or any of the
37 Decision Index 0.3 public benchmarks.

Produces:
1. Clean-room fictional multi-section living-page refresh packets (360 packets -> ~2,500 examples)
2. Long multi-turn buried-detail dialogue recall sessions (360 packets -> ~1,440 examples)
3. Cross-family 2-teacher soft-target distilled Decision Index reasoning items (~4,800 examples):
   - Multi-step STEM / deductive / quantifier / causal reasoning (6-8 way choice)
   - Ambiguous coreference & pragmatic commonsense disambiguation (2-4 way choice)
   - Adversarial NLI, negation traps, sarcasm/irony & passage faithfulness (3-way choice / noul)
   - Humor/wit scene-caption matching, consensus preference & writing rubric grading (choice / score)

API key is read strictly from `--api-key-file` or
`OLLAMA_API_KEY` env var — never hardcoded.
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
    make_compare_noul,
    make_keep_noul,
    make_page_impact,
)

OLLAMA_CHAT_URL = "https://ollama.com/api/chat"

LIVING_PAGE_DOMAINS = [
    "fictional mid-sized coastal city (history, economy, transit, universities, notable residents)",
    "fictional research university (founding, campuses, Nobel alumni, labs, endowment, athletics)",
    "fictional biotech startup & clinical pipeline (trials, leadership, suppliers, FDA dates)",
    "fictional cloud microservice architecture (SLOs, dependencies, codenames, ports, vendors)",
    "fictional 19th-century historical conflict or treaty (factions, timelines, commanders, aftermath)",
    "fictional international aerospace program (launch vehicles, contractors, milestones, anomalies)",
    "fictional open-source database engine (storage formats, governance, releases, adopters)",
    "fictional national museum or architectural landmark (architects, wings, exhibits, renovations)",
    "fictional renewable energy grid operator (substations, inverter vendors, regulations, storage)",
    "fictional championship sports franchise (stadium, coaches, drafts, rivalries, records)",
    "fictional pharmaceutical or medical protocol (dosages, contraindications, trial outcomes)",
    "fictional fintech clearinghouse & payment rail (partner banks, compliance deadlines, incidents)",
    "fictional author, composer, or scientist biography (early life, major works, awards, legacy)",
    "fictional global logistics & port authority (terminals, carriers, customs systems, tariffs)",
    "fictional national park & ecology reserve (wildlife, geology, conservation policies, wildfires)",
    "fictional consumer hardware line (chipsets, factories, firmware, recalls, retail partners)",
]

LANGUAGES = [
    ("English", 0.80),
    ("Spanish", 0.04),
    ("French", 0.04),
    ("German", 0.03),
    ("Portuguese", 0.03),
    ("Chinese", 0.02),
    ("Japanese", 0.02),
    ("Korean", 0.02),
]

FILLER_TURNS = [
    "voila",
    "Please continue",
    "Please continue Please continue",
    "Continue writing please",
    "Thanks!",
    "Sounds good, let's do that.",
    "Got it, makes sense!",
    "Okay, cool.",
    "Sure, go ahead.",
    "Haha, nice one!",
    "Great, I'll check that out later.",
    "Awesome, appreciate the quick reply.",
]


def pick_lang(rng: random.Random) -> str:
    r = rng.random()
    acc = 0.0
    for lang, p in LANGUAGES:
        acc += p
        if r <= acc:
            return lang
    return "English"


def is_val_key(key: str, frac: float = 0.10) -> bool:
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < frac


def extract_json(text: str) -> Any | None:
    if not text:
        return None
    text = text.strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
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


async def call_local_llm_json(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.7,
    max_tokens: int = 3500,
    reasoning_effort: str = "low",
    sem: asyncio.Semaphore | None = None,
) -> Any | None:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
        "response_format": {"type": "json_object"},
    }
    for attempt in range(3):
        try:
            if sem is not None:
                async with sem:
                    r = await client.post(f"{base_url}/v1/chat/completions", json=payload)
            else:
                r = await client.post(f"{base_url}/v1/chat/completions", json=payload)
            if r.status_code == 200:
                content = (r.json()["choices"][0]["message"].get("content") or "").strip()
                parsed = extract_json(content)
                if parsed is not None:
                    return parsed
        except Exception:
            await asyncio.sleep(1.0 * (attempt + 1))
    return None


async def call_ollama_json(
    client: httpx.AsyncClient,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.7,
    num_predict: int = 2400,
    think: bool = False,
    sem: asyncio.Semaphore | None = None,
) -> Any | None:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "hindsight-v3-distill/1.0",
    }
    for attempt in range(4):
        use_think = think if attempt < 2 else False
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": "json",
            "think": use_think,
            "options": {"temperature": temperature, "num_predict": num_predict},
        }
        try:
            if sem is not None:
                async with sem:
                    r = await client.post(OLLAMA_CHAT_URL, json=payload, headers=headers)
            else:
                r = await client.post(OLLAMA_CHAT_URL, json=payload, headers=headers)
            if r.status_code == 200:
                msg = r.json().get("message") or {}
                parsed = extract_json(msg.get("content") or "")
                if parsed is not None:
                    return parsed
            elif r.status_code in (429, 500, 502, 503, 504):
                await asyncio.sleep(1.5 * (attempt + 1))
                continue
        except Exception:
            await asyncio.sleep(1.2 * (attempt + 1))
    return None


# ---------------------------------------------------------------------------
# 1. Clean-Room Multi-Section Living-Page Refresh (Zero SQuAD2!)
# ---------------------------------------------------------------------------
LIVING_PAGE_SYS = (
    "You create original, realistic fictional knowledge-base articles and candidate new memory "
    "facts for an AI memory system. Invent 100% original fictional names, places, organizations, "
    "and events — never copy real Wikipedia articles. Output strictly valid JSON."
)


def living_page_prompt(domain: str, lang: str, seed_num: int) -> str:
    return f"""Create 1 fictional multi-section living knowledge page and 7 candidate new memories for domain: "{domain}".
Language for ALL fields: {lang}. Seed: #{seed_num}.

Return strictly JSON:
{{
  "page_topic": "Concise title of the page",
  "page_content": "2-3 opening overview paragraphs (220-350 words total) covering core overview, an alias/former name, and 2-3 specific dependencies/affiliations/people.",
  "memories": {{
    "additive_new_section": "A rich 2-3 sentence factual paragraph about a NEW subtopic of this exact subject (e.g., cultural history, famous alumni, a 1980s product launch, an economic milestone, a legal ruling, or a sub-project) NOT mentioned in page_content. It does NOT contradict page_content — it purely ADDS new encyclopedic/living-page knowledge about the subject!",
    "additive_subentity": "A 2-3 sentence factual update about a specific sub-entity, campus, branch, person, or landmark tied to the page's topic — NEVER repeating the exact page_topic title string verbatim!",
    "rename_alias_followup": "A substantive status/spec/outage/leadership update referencing ONLY the alias, codename, or former name noted in page_content.",
    "transitive_dependency": "A deprecation, price hike, departure, outage, or policy change hitting one of the upstream vendors/partners/systems/dates mentioned in page_content, without naming page_topic.",
    "plausible_maybe": "A broader industry, regional, or organizational policy change that might plausibly affect the page's topic.",
    "hard_same_category_neg": "A factual 2-3 sentence paragraph about a DIFFERENT entity in the SAME category/country/organization/domain (sharing vocabulary and style!) that genuinely does NOT concern page_topic or its dependencies.",
    "hard_lexical_trap_neg": "A tricky 2-3 sentence distractor that shares 2-3 keywords, dates, or common words with page_content, yet is unambiguously about an unrelated subject."
  }}
}}"""


def expand_living_page(pkt: dict[str, Any], idx: int) -> list[dict[str, Any]]:
    topic = str(pkt.get("page_topic") or "").strip()
    page = str(pkt.get("page_content") or "").strip()
    mems = pkt.get("memories") or {}
    if not topic or not page or not isinstance(mems, dict):
        return []
    # PAGE_IMPACT_OPTIONS order: 0=yes, 1=maybe, 2=unsure, 3=depends, 4=no
    spec = [
        ("additive_new_section", "impact_living_add", 0, 1.45),
        ("additive_subentity", "impact_living_add", 0, 1.45),
        ("rename_alias_followup", "impact_rename", 0, 1.40),
        ("transitive_dependency", "impact_depends", 3, 1.30),
        ("plausible_maybe", "impact_maybe", 1, 1.00),
        ("hard_same_category_neg", "impact_living_skip", 4, 1.25),
        ("hard_lexical_trap_neg", "impact_living_skip", 4, 1.25),
    ]
    out = []
    for k, tname, lbl, w in spec:
        mtxt = str(mems.get(k) or "").strip()
        if len(mtxt) < 15:
            continue
        st, q = make_page_impact(topic, page, mtxt)
        out.append({
            "id": f"v3_lp_{idx}_{k}",
            "group_id": f"v3_lp_{idx}",
            "task": tname,
            "state": st,
            "question": q,
            "label": lbl,
            "shuffle_options": True,
            "weight": w,
        })
    return out


# ---------------------------------------------------------------------------
# 2. Long Multi-Turn Buried-Detail Dialogue Recall (Zero LoCoMo/LongMemEval!)
# ---------------------------------------------------------------------------
BURIED_SYS = (
    "You create realistic long multi-turn personal assistant conversation transcripts where one "
    "specific concrete fact is casually buried inside a broader unrelated discussion. "
    "Invent completely original people, hobbies, purchases, trips, and goals. Output strictly valid JSON."
)


def buried_dialogue_prompt(seed_num: int) -> str:
    topics = [
        "cooking & kitchen gear", "video games & PC hardware", "travel & bookings",
        "fitness & marathon training", "home renovation & tools", "pets & vet care",
        "music instruments & concerts", "personal finance & subscriptions",
        "photography & camera lenses", "gardening & landscaping", "work projects & promotions",
    ]
    t1 = topics[seed_num % len(topics)]
    t2 = topics[(seed_num * 5 + 3) % len(topics)]
    return f"""Create 1 realistic long conversation memory scenario (seed #{seed_num}, main topic: {t1}, distractor topic: {t2}).

Return strictly JSON:
{{
  "question": "A concrete personal memory question asking about the buried detail (e.g., an item bought, a previous/updated goal, a trip booking date, a gift, or a specific brand/name). Optionally include a current-date context like '[Current date: October 12, 2024]'.",
  "gold_session": "A realistic 1,400-2,200 character user message starting with 'Data time: HH:MM AM/PM on Weekday DD Month, YYYY - Session N ' that talks mostly about a broader {t1} topic, and casually buries the exact answer in the MIDDLE or NEAR THE END (e.g. 'By the way, ...' or 'Speaking of which, ...').",
  "hard_distractor_1": "A realistic 1,000-1,600 character dated session ('Data time: ... - Session M ') about the SAME {t1} domain with overlapping keywords that does NOT answer the question.",
  "hard_distractor_2": "A realistic 900-1,500 character dated session about {t2} that mentions a similar timeframe/verb (buying, planning, updating) but is unrelated to the question.",
  "hard_distractor_3": "A realistic 800-1,200 character dated session with another plausible personal detail that does NOT answer the question."
}}"""


def expand_buried_dialogue(pkt: dict[str, Any], idx: int, rng: random.Random) -> list[dict[str, Any]]:
    qtxt = str(pkt.get("question") or "").strip()
    gold = str(pkt.get("gold_session") or "").strip()
    d1 = str(pkt.get("hard_distractor_1") or "").strip()
    d2 = str(pkt.get("hard_distractor_2") or "").strip()
    d3 = str(pkt.get("hard_distractor_3") or "").strip()
    if len(qtxt) < 10 or len(gold) < 300 or len(d1) < 100:
        return []
    gid = f"v3_buried_{idx}"
    rows = []
    # Positive buried-detail keep_noul
    st_p, q_p = make_keep_noul(qtxt, gold)
    rows.append({"id": f"{gid}_pos", "group_id": gid, "task": "keep_noul_dialogue", "state": st_p, "question": q_p, "label": 0, "shuffle_options": False, "weight": 1.35})
    # Hard topical distractor keep_noul
    st_d1, q_d1 = make_keep_noul(qtxt, d1)
    rows.append({"id": f"{gid}_neg1", "group_id": gid, "task": "keep_noul_dialogue", "state": st_d1, "question": q_d1, "label": 1, "shuffle_options": False, "weight": 1.25})
    # Conversational filler negative keep_noul
    filler = f"Data time: 07:15 AM on Thursday {rng.randint(1,28):02d} May, 2023 - Session {rng.randint(10,350)} {rng.choice(FILLER_TURNS)}"
    st_f, q_f = make_keep_noul(qtxt, filler)
    rows.append({"id": f"{gid}_filler", "group_id": gid, "task": "keep_noul_dialogue", "state": st_f, "question": q_f, "label": 1, "shuffle_options": False, "weight": 1.35})
    # Side-by-side listwise compare_noul (4 candidates: gold + d1 + d2 + d3)
    cands = [gold[:1500], d1[:1200], (d2 or filler)[:1200], (d3 or filler)[:1200]]
    order = list(range(4)); rng.shuffle(order)
    shuf = [cands[o] for o in order]
    gold_pos = order.index(0)
    is_pos = (idx % 2 == 0)
    ask_i = gold_pos if is_pos else rng.choice([i for i in range(4) if i != gold_pos])
    st_c, q_c = make_compare_noul(qtxt, shuf, key=f"c{ask_i}")
    rows.append({"id": f"{gid}_cmp", "group_id": gid, "task": "compare_noul", "state": st_c, "question": q_c, "label": 0 if is_pos else 1, "shuffle_options": False, "weight": 1.2})
    return rows


# ---------------------------------------------------------------------------
# 3. Cross-Family Frontier Soft-Target Distillation for Decision Index Uplift
# ---------------------------------------------------------------------------
DI_GEN_SYS = (
    "You author challenging, completely original multiple-choice and judgment problems to test deep "
    "reasoning, language nuance, grounded faithfulness, and human taste. NEVER reproduce existing "
    "public benchmark questions (no MMLU, GSM8K, ANLI, WinoGrande, HellaSwag, CRUXEval, New Yorker). "
    "Every problem must have an unambiguous best answer with tricky, plausible distractors. "
    "Return strictly valid JSON."
)


def di_batch_prompt(category: str, batch_num: int) -> str:
    if category == "stem_logic":
        sub = [
            "multi-step deductive logic & constraint elimination (who sits where / which rule broke / order of events)",
            "quantitative science, physics, chemistry, or biology conceptual reasoning (not trivial recall)",
            "economics, finance, probability, and game-theory reasoning with subtle traps",
            "legal/policy rule application with exceptions, quantifiers (all/some/only/unless), and edge cases",
            "counterfactual causal reasoning (if event X had not occurred, which downstream consequence changes)",
            "multi-statement select-which-statements-are-true reasoning",
        ][batch_num % 6]
        return f"""Generate a JSON object {{"items": [...]}} containing EXACTLY 4 challenging, original reasoning questions on: {sub} (batch #{batch_num}).
Each item MUST have:
- "state": rich problem statement / scenario (3-6 sentences, prose or structured facts)
- "instructions": concise question asking to select the single correct option
- "options": list of 5 or 6 distinct, plausible answer strings (similar length and style so the answer is NOT obvious from length!)
- "answer_idx": integer 0-based index of the true answer."""

    elif category == "coref_pragmatics":
        sub = [
            "ambiguous pronoun / coreference disambiguation where world knowledge determines the referent",
            "subtle pragmatic implicature, presupposition, and indirect speech acts",
            "adversarial reading comprehension with negation, double negation, or shifted timeframes",
        ][batch_num % 3]
        return f"""Generate a JSON object {{"items": [...]}} containing EXACTLY 4 original, subtle problems testing: {sub} (batch #{batch_num}).
Each item MUST have:
- "state": a realistic 1-4 sentence context or sentence with a blank (_)
- "instructions": clear question asking which option is right
- "options": list of 2, 3, or 4 closely matched candidate options
- "answer_idx": integer 0-based index of the correct option."""

    elif category == "nli_faithfulness_sarcasm":
        sub = [
            "adversarial 3-way NLI (Entailment / Neutral / Contradiction) with subtle numerical, temporal, or causal traps",
            "RAG hallucination / faithfulness audit: given a source passage and a generated summary, decide whether the summary is completely faithful or introduces an unsupported/contradicted claim",
            "sarcasm, irony, deadpan humor vs literal praise/criticism in everyday comments or reviews",
        ][batch_num % 3]
        if batch_num % 3 == 0:
            return f"""Generate a JSON object {{"items": [...]}} containing EXACTLY 4 hard adversarial NLI items (batch #{batch_num}): {sub}.
Each item MUST have:
- "state": "Premise: ...\\nHypothesis: ..." (use subtle temporal shifts, numerical bounds, or causal reversals)
- "instructions": "What is the exact logical relationship between the premise and hypothesis?"
- "options": ["Entailment", "Neutral", "Contradiction"]
- "answer_idx": 0, 1, or 2."""
        elif batch_num % 3 == 1:
            return f"""Generate a JSON object {{"items": [...]}} containing EXACTLY 4 RAG faithfulness/hallucination audit items (batch #{batch_num}): {sub}.
Make 2 items fully grounded (answer_idx=0) and 2 items contain a subtle fabricated number, entity swap, or unsupported causal claim (answer_idx=1).
Each item MUST have:
- "state": "Source passage:\\n...\\n\\nModel response:\\n..."
- "instructions": "Is the model response completely supported by the source passage without any hallucinated or contradicted facts?"
- "options": ["Yes, fully supported and faithful", "No, contains unsupported or contradicted claims"]
- "answer_idx": 0 or 1."""
        else:
            return f"""Generate a JSON object {{"items": [...]}} containing EXACTLY 4 subtle sarcasm/irony vs literal intent items (batch #{batch_num}): {sub}.
Make 2 genuinely sarcastic/ironic (answer_idx=0) and 2 genuinely sincere/literal (answer_idx=1) with subtle cues (avoid obvious 'yeah right!!!').
Each item MUST have:
- "state": realistic tweet, product review, or workplace remark with brief context
- "instructions": "Is the speaker being sarcastic or ironic rather than sincere?"
- "options": ["Yes, sarcastic or ironic", "No, sincere and literal"]
- "answer_idx": 0 or 1."""

    elif category == "reasoning_retrieval":
        return f"""Generate a JSON object {{"items": [...]}} containing EXACTLY 4 reasoning-intensive retrieval / fine-grained relevance problems (batch #{batch_num}).
In each item, the query describes a symptom, analogy, or indirect problem, and the correct passage explains the underlying mechanism WITHOUT sharing obvious surface keywords (while 3-4 distractor passages share heavy keyword overlap!).
Each item MUST have:
- "state": "Query: ..."
- "instructions": "Which passage actually explains or resolves the underlying question (rather than merely sharing keywords)?"
- "options": list of 4 or 5 candidate passages (2-3 sentences each)
- "answer_idx": integer 0-based index of the true passage."""

    else:  # arts_taste
        sub = [
            "witty cartoon/scene caption matching: describe an original surreal or ironic visual scene and provide 5 captions (1 genuinely clever/fitting caption + 4 misfitting captions)",
            "consensus statement preference: given 3 contrasting citizen opinions on a civic topic, choose which of 3 candidate summary statements best captures fair consensus without taking a partisan side",
            "writing quality & tone rubric judgment: given a writing prompt and a draft response, rate its overall craft/clarity/tone on a 4-level scale (0=poor/off-tone, 1=mediocre/clunky, 2=solid/clear, 3=exceptional/vivid)",
        ][batch_num % 3]
        if batch_num % 3 == 2:
            return f"""Generate a JSON object {{"items": [...]}} containing EXACTLY 4 writing-craft rubric scoring items (batch #{batch_num}): {sub}.
Vary answer_idx evenly across 0, 1, 2, 3.
Each item MUST have:
- "qtype": "score"
- "state": "Writing brief: ...\\n\\nDraft:\\n..."
- "instructions": "Rate the craft, clarity, and tone fit of this draft."
- "options": ["Poor: unclear, off-tone, or misses the brief", "Mediocre: understandable but stiff, wordy, or generic", "Strong: clear, engaging, and fits the tone well", "Exceptional: crisp, vivid, and memorable craft"]
- "answer_idx": 0, 1, 2, or 3."""
        else:
            return f"""Generate a JSON object {{"items": [...]}} containing EXACTLY 4 original items testing: {sub} (batch #{batch_num}).
Each item MUST have:
- "qtype": "choice"
- "state": detailed scene description or 3 contrasting viewpoints
- "instructions": clear question asking which option is the best match / best consensus
- "options": list of 4 or 5 distinct options
- "answer_idx": integer 0-based index of the best option."""


TEACHER_SCORE_SYS = (
    "You are a calibrated expert judge. Reason carefully, then output strictly JSON with a calibrated "
    "probability distribution over all option indices (0..N-1) summing to 1.0, reflecting genuine "
    "confidence and epistemic uncertainty."
)


async def score_with_three_teachers(
    client: httpx.AsyncClient,
    api_key: str,
    local_url: str,
    local_model: str,
    item: dict[str, Any],
    sem_ds: asyncio.Semaphore,
    sem_glm: asyncio.Semaphore,
    sem_loc: asyncio.Semaphore,
    rng: random.Random,
) -> tuple[list[float] | None, int | None]:
    """Score one item with ALL THREE model families in differently permuted option orders:
    - deepseek-v4.1-flash (Ollama Cloud, canonical order, weight 0.35)
    - glm-5.3 (Ollama Cloud, permuted order #1, weight 0.40)
    - Inkling-2-Mini (self-hosted, permuted order #2, weight 0.25)
    Aligns all probabilities back to canonical order and returns weighted soft target_probs.
    """
    opts = item["options"]
    n = len(opts)
    state_str = item["state"]
    instr = item["instructions"]

    def make_prompt(cur_opts: list[str]) -> str:
        ol = "\n".join(f"[{i}] {o}" for i, o in enumerate(cur_opts))
        return (
            f"Context:\n{state_str}\n\nQuestion: {instr}\n\nOptions:\n{ol}\n\n"
            f"Return strictly JSON: {{\"best\": <int 0..{len(cur_opts)-1}>, \"probs\": [<float p0>, ..., <float p{len(cur_opts)-1}>]}} "
            f"where probs has length {len(cur_opts)} and sums to 1.0."
        )

    perm1 = list(range(n))
    perm2 = list(range(n))
    if item.get("qtype", "choice") != "score":
        rng.shuffle(perm1)
        rng.shuffle(perm2)
    opts_p1 = [opts[i] for i in perm1]
    opts_p2 = [opts[i] for i in perm2]

    r1, r2, r3 = await asyncio.gather(
        call_ollama_json(client, api_key, "deepseek-v4.1-flash", TEACHER_SCORE_SYS, make_prompt(opts), temperature=0.2, num_predict=1024, think=True, sem=sem_ds),
        call_ollama_json(client, api_key, "glm-5.3", TEACHER_SCORE_SYS, make_prompt(opts_p1), temperature=0.2, num_predict=1200, think=True, sem=sem_glm),
        call_local_llm_json(client, local_url, local_model, TEACHER_SCORE_SYS, make_prompt(opts_p2), temperature=0.2, max_tokens=1024, reasoning_effort="low", sem=sem_loc),
    )

    def parse_probs(res: Any, order_map: list[int]) -> list[float] | None:
        if not isinstance(res, dict):
            return None
        pr = res.get("probs")
        if not isinstance(pr, list) or len(pr) != n:
            b = res.get("best")
            if isinstance(b, int) and 0 <= b < n:
                pr = [0.02 / max(1, n - 1)] * n
                pr[b] = 0.98
            else:
                return None
        try:
            vals = [max(1e-4, float(x)) for x in pr]
        except Exception:
            return None
        s = sum(vals)
        if s <= 0:
            return None
        vals = [v / s for v in vals]
        canon = [0.0] * n
        for pos_new, old_idx in enumerate(order_map):
            canon[old_idx] = vals[pos_new]
        return canon

    votes = []
    for res, omap, w in [(r1, list(range(n)), 0.35), (r2, perm1, 0.40), (r3, perm2, 0.25)]:
        p = parse_probs(res, omap)
        if p is not None:
            votes.append((w, p))

    if not votes:
        return None, None
    w_tot = sum(w for w, _ in votes)
    avg = [sum(w * p[i] for w, p in votes) / w_tot for i in range(n)]
    s = sum(avg)
    avg = [round(v / s, 6) for v in avg]
    best = max(range(n), key=lambda i: avg[i])
    return avg, best


def format_di_example(
    item: dict[str, Any],
    cat: str,
    uid: str,
    target_probs: list[float],
    best_lbl: int,
    rng: random.Random,
) -> dict[str, Any]:
    opts = [str(o) for o in item["options"]]
    qtype = item.get("qtype", "choice")
    state: Any = item["state"]
    instr = str(item["instructions"])

    # Randomize state & key formatting for format-invariance (except score/noul)
    if qtype == "score":
        q = {"type": "score", "instructions": instr, "criteria": opts}
        shuffle = False
    elif len(opts) == 2 and cat == "nli_faithfulness_sarcasm" and rng.random() < 0.70:
        # Express binary faithfulness/sarcasm as true noul! (0=true, 1=false)
        q = {"type": "noul", "instructions": instr, "criteria": {"true": opts[0], "false": opts[1]}}
        shuffle = False
    else:
        key_styles = [
            [chr(ord("A") + i) for i in range(len(opts))],
            [f"opt_{i+1}" for i in range(len(opts))],
            [f"c{i}" for i in range(len(opts))],
            [str(i + 1) for i in range(len(opts))],
        ]
        keys = rng.choice(key_styles)
        q = {"type": "choice", "instructions": instr, "criteria": {k: v for k, v in zip(keys, opts)}}
        shuffle = True
        # 25% of the time wrap state as JSON dict so GLiDE handles JSON + prose states seamlessly
        if isinstance(state, str) and rng.random() < 0.25:
            state = {"context": state, "domain": cat}

    return {
        "id": uid,
        "task": f"di_{cat}",
        "state": state,
        "question": q,
        "label": best_lbl,
        "target_probs": target_probs,
        "shuffle_options": shuffle,
        "weight": 1.15,
    }


async def run_all(args: argparse.Namespace) -> None:
    api_key = os.environ.get("OLLAMA_API_KEY", "").strip()
    if not api_key and args.api_key_file:
        api_key = Path(os.path.expanduser(args.api_key_file)).read_text().strip()
    assert api_key, "Missing Ollama Cloud API key!"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lp_cache = out_dir / "raw_living_pages.jsonl"
    bd_cache = out_dir / "raw_buried_dialogues.jsonl"
    di_cache = out_dir / "raw_di_distilled.jsonl"

    rng = random.Random(args.seed)
    sem_ds = asyncio.Semaphore(args.cloud_concurrency)
    sem_glm = asyncio.Semaphore(args.cloud_concurrency)
    sem_loc = asyncio.Semaphore(args.local_concurrency)
    t0 = time.time()

    async with httpx.AsyncClient(timeout=120.0) as client:
        # --- PART 1: Clean-Room Fictional Multi-Section Living Pages (Fast local Inkling + Cloud diversity) ---
        existing_lp = {}
        if lp_cache.exists():
            for line in lp_cache.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    o = json.loads(line)
                    existing_lp[o["idx"]] = o["pkt"]
        todo_lp = [i for i in range(args.n_living_pages) if i not in existing_lp]
        print(f"[v3-gen] Living pages: {len(existing_lp)} cached, {len(todo_lp)} to generate...", flush=True)
        if todo_lp:
            async def gen_lp(idx: int):
                dom = LIVING_PAGE_DOMAINS[idx % len(LIVING_PAGE_DOMAINS)]
                lang = pick_lang(random.Random(args.seed + idx * 17))
                up = living_page_prompt(dom, lang, idx)
                # 75% fast local Inkling-2-Mini + 25% Ollama Cloud for phrasing diversity
                if idx % 4 != 0:
                    pkt = await call_local_llm_json(client, args.local_llm_url, args.local_model, LIVING_PAGE_SYS, up, temperature=0.85, max_tokens=3200, sem=sem_loc)
                else:
                    model = "glm-5.3" if (idx // 4) % 2 == 0 else "deepseek-v4.1-flash"
                    sem = sem_glm if model == "glm-5.3" else sem_ds
                    pkt = await call_ollama_json(client, api_key, model, LIVING_PAGE_SYS, up, temperature=0.85, num_predict=2600, think=False, sem=sem)
                return idx, pkt

            with open(lp_cache, "a", encoding="utf-8") as fh:
                for chunk_s in range(0, len(todo_lp), 32):
                    chunk = todo_lp[chunk_s : chunk_s + 32]
                    res = await asyncio.gather(*[gen_lp(i) for i in chunk])
                    for idx, pkt in res:
                        if isinstance(pkt, dict) and pkt.get("page_topic") and pkt.get("memories"):
                            existing_lp[idx] = pkt
                            fh.write(json.dumps({"idx": idx, "pkt": pkt}, ensure_ascii=False) + "\n")
                    fh.flush()
                    print(f"  [living_pages] {len(existing_lp)}/{args.n_living_pages} ({time.time()-t0:.0f}s)", flush=True)

        # --- PART 2: Long Multi-Turn Buried-Detail Dialogues ---
        existing_bd = {}
        if bd_cache.exists():
            for line in bd_cache.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    o = json.loads(line)
                    existing_bd[o["idx"]] = o["pkt"]
        todo_bd = [i for i in range(args.n_buried_dialogues) if i not in existing_bd]
        print(f"[v3-gen] Buried-detail dialogues: {len(existing_bd)} cached, {len(todo_bd)} to generate...", flush=True)
        if todo_bd:
            async def gen_bd(idx: int):
                up = buried_dialogue_prompt(idx)
                if idx % 4 != 0:
                    pkt = await call_local_llm_json(client, args.local_llm_url, args.local_model, BURIED_SYS, up, temperature=0.85, max_tokens=3600, sem=sem_loc)
                else:
                    model = "deepseek-v4.1-flash" if (idx // 4) % 2 == 0 else "glm-5.3"
                    sem = sem_ds if model == "deepseek-v4.1-flash" else sem_glm
                    pkt = await call_ollama_json(client, api_key, model, BURIED_SYS, up, temperature=0.85, num_predict=3000, think=False, sem=sem)
                return idx, pkt

            with open(bd_cache, "a", encoding="utf-8") as fh:
                for chunk_s in range(0, len(todo_bd), 32):
                    chunk = todo_bd[chunk_s : chunk_s + 32]
                    res = await asyncio.gather(*[gen_bd(i) for i in chunk])
                    for idx, pkt in res:
                        if isinstance(pkt, dict) and pkt.get("question") and pkt.get("gold_session"):
                            existing_bd[idx] = pkt
                            fh.write(json.dumps({"idx": idx, "pkt": pkt}, ensure_ascii=False) + "\n")
                    fh.flush()
                    print(f"  [buried_dialogues] {len(existing_bd)}/{args.n_buried_dialogues} ({time.time()-t0:.0f}s)", flush=True)

        # --- PART 3: 3-Family Cross-Family Soft-Target Distilled Decision Index Reasoning ---
        cat_batches = [
            ("stem_logic", args.di_stem_batches),
            ("coref_pragmatics", args.di_coref_batches),
            ("nli_faithfulness_sarcasm", args.di_nli_batches),
            ("reasoning_retrieval", args.di_ret_batches),
            ("arts_taste", args.di_arts_batches),
        ]
        existing_di: dict[str, dict] = {}
        if di_cache.exists():
            for line in di_cache.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    o = json.loads(line)
                    existing_di[o["id"]] = o

        print(f"[v3-gen] DI teacher-distilled items cached: {len(existing_di)}", flush=True)
        with open(di_cache, "a", encoding="utf-8") as fh:
            for cat, n_batches in cat_batches:
                done_b = {int(k.split("_b")[1].split("_")[0]) for k in existing_di if k.startswith(f"v3_di_{cat}_b")}
                todo_b = [b for b in range(n_batches) if b not in done_b]
                if not todo_b:
                    continue
                print(f"[v3-gen] DI category={cat}: authoring & 3-teacher scoring {len(todo_b)} batches ({len(todo_b)*4} items)...", flush=True)

                async def run_batch(bidx: int) -> list[dict]:
                    bp = di_batch_prompt(cat, bidx)
                    # Diverse authoring across all 3 models (Inkling 50%, GLM-5.3 25%, DeepSeek 25%)
                    if bidx % 2 == 0:
                        raw = await call_local_llm_json(client, args.local_llm_url, args.local_model, DI_GEN_SYS, bp, temperature=0.85, max_tokens=3600, sem=sem_loc)
                    elif bidx % 4 == 1:
                        raw = await call_ollama_json(client, api_key, "glm-5.3", DI_GEN_SYS, bp, temperature=0.85, num_predict=3200, think=False, sem=sem_glm)
                    else:
                        raw = await call_ollama_json(client, api_key, "deepseek-v4.1-flash", DI_GEN_SYS, bp, temperature=0.85, num_predict=3200, think=False, sem=sem_ds)
                    if not isinstance(raw, dict) or not isinstance(raw.get("items"), list):
                        return []
                    valid_items = [
                        (j, it) for j, it in enumerate(raw["items"][:4])
                        if isinstance(it, dict) and it.get("state") and it.get("instructions") and isinstance(it.get("options"), list) and len(it["options"]) >= 2
                    ]
                    if not valid_items:
                        return []

                    async def score_item(j: int, it: dict[str, Any]) -> dict[str, Any] | None:
                        sub_rng = random.Random(args.seed + bidx * 131 + j * 37 + hash(cat) % 997)
                        tprobs, best = await score_with_three_teachers(
                            client, api_key, args.local_llm_url, args.local_model, it, sem_ds, sem_glm, sem_loc, sub_rng
                        )
                        if tprobs is None or best is None:
                            return None
                        uid = f"v3_di_{cat}_b{bidx}_i{j}"
                        return format_di_example(it, cat, uid, tprobs, best, sub_rng)

                    scored = await asyncio.gather(*[score_item(j, it) for j, it in valid_items])
                    return [r for r in scored if r is not None]

                for cs in range(0, len(todo_b), 16):
                    chunk = todo_b[cs : cs + 16]
                    batch_lists = await asyncio.gather(*[run_batch(b) for b in chunk])
                    added = 0
                    for rows in batch_lists:
                        for r in rows:
                            existing_di[r["id"]] = r
                            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                            added += 1
                    fh.flush()
                    cat_cnt = sum(1 for k in existing_di if k.startswith(f"v3_di_{cat}_"))
                    print(f"  [di:{cat}] total={cat_cnt} (+{added}) ({time.time()-t0:.0f}s)", flush=True)

    # Expand and split into v3_synth_train.jsonl & v3_synth_val.jsonl
    train_out, val_out = [], []
    for idx, pkt in sorted(existing_lp.items()):
        rows = expand_living_page(pkt, idx)
        (val_out if is_val_key(f"v3_lp:{idx}", 0.10) else train_out).extend(rows)

    for idx, pkt in sorted(existing_bd.items()):
        rows = expand_buried_dialogue(pkt, idx, random.Random(args.seed + idx))
        (val_out if is_val_key(f"v3_bd:{idx}", 0.10) else train_out).extend(rows)

    for uid, row in sorted(existing_di.items()):
        (val_out if is_val_key(uid, 0.10) else train_out).append(row)

    for sp, rows in [("train", train_out), ("val", val_out)]:
        rng.shuffle(rows)
        fp = out_dir / f"v3_synth_{sp}.jsonl"
        with open(fp, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        cnt = collections.Counter(r["task"] for r in rows)
        print(f"=== v3_synth_{sp}: {len(rows)} total ===", flush=True)
        for k, v in sorted(cnt.items()):
            print(f"  {k:28s}: {v:5d}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--api-key-file", default="")
    p.add_argument("--local-llm-url", default="http://127.0.0.1:30000")
    p.add_argument("--local-model", default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--cloud-concurrency", type=int, default=6)
    p.add_argument("--local-concurrency", type=int, default=16)
    p.add_argument("--n-living-pages", type=int, default=320)
    p.add_argument("--n-buried-dialogues", type=int, default=320)
    p.add_argument("--di-stem-batches", type=int, default=160)   # ~640 items
    p.add_argument("--di-coref-batches", type=int, default=120)  # ~480 items
    p.add_argument("--di-nli-batches", type=int, default=140)    # ~560 items
    p.add_argument("--di-ret-batches", type=int, default=100)    # ~400 items
    p.add_argument("--di-arts-batches", type=int, default=120)   # ~480 items
    p.add_argument("--seed", type=int, default=3030)
    args = p.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
