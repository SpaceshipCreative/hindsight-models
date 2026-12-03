"""Exact Hindsight System One prompt builders for GLiDE-2B training & evaluation.

Verbatim prompt strings and state schemas extracted from:
- hindsightai/hindsight: hindsight_api/engine/decision_model.py
- hindsightai/hindsight: hindsight_api/engine/consolidation/triage.py
- hindsightai/hindsight: hindsight_api/engine/decision_rerank_interface.py
"""
from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# 1. Page Refresh / Impact Gate (decision_model.py: could_change_page)
# ---------------------------------------------------------------------------
PAGE_IMPACT_INSTRUCTIONS = (
    "Is the new memory about the page's topic, or about anything the topic depends on (a "
    "dependency, vendor, date, person or system the topic relies on)? A memory that could "
    "threaten, block, delay or change what the topic is about counts, even when it never names "
    "the topic. Answer no only when it concerns a different subject altogether."
)

PAGE_IMPACT_OPTIONS: dict[str, str] = {
    "yes": "Yes, it concerns the page's topic or something it depends on",
    "maybe": "Possibly, it might affect the topic or something it relies on",
    "unsure": "Unclear whether it bears on the topic",
    "depends": "It concerns something the topic relies on (a vendor, dependency, date, person or system)",
    "no": "No, a different subject altogether: nothing this page covers or relies on",
}


def make_page_impact(topic: str, page: str, memory: str) -> tuple[str, dict[str, Any]]:
    state = f"Page topic: {topic}\n\nNew memory: {memory}\n\nThe page as it reads now:\n{page}"
    question = {
        "type": "choice",
        "instructions": PAGE_IMPACT_INSTRUCTIONS,
        "criteria": dict(PAGE_IMPACT_OPTIONS),
    }
    return state, question


# ---------------------------------------------------------------------------
# 2. Reflect Evidence Sufficiency (decision_model.py: evidence_is_sufficient)
# ---------------------------------------------------------------------------
SUFFICIENCY_INSTRUCTIONS = (
    "Does the evidence above answer the question? Judge only what the evidence states, "
    "not what could be guessed from it."
)

SUFFICIENCY_LEVELS: list[str] = [
    "The evidence does not answer the question",
    "The evidence answers part of the question; something it asks is missing",
    "The evidence fully answers the question",
]


def make_sufficiency(query: str, evidence: str) -> tuple[str, dict[str, Any]]:
    state = f"Question: {query}\n\nEvidence:\n{evidence}"
    question = {
        "type": "score",
        "instructions": SUFFICIENCY_INSTRUCTIONS,
        "criteria": list(SUFFICIENCY_LEVELS),
    }
    return state, question


# ---------------------------------------------------------------------------
# 3. Recall Listwise Rank & Depth Cut (decision_model.py: _rank_once, _cut)
# ---------------------------------------------------------------------------
RANK_INSTRUCTIONS_PREFIX = "Which candidate answers the question: "

CUT_INSTRUCTIONS = (
    "How far down this ranked list does genuine relevance to the question extend? "
    "Count a candidate as relevant only if it helps answer the question."
)

CUT_LEVELS: list[str] = [
    "Only the first candidate is relevant",
    "The first two are relevant",
    "The first three are relevant",
    "The first five are relevant",
    "The first ten are relevant",
    "All of the listed candidates are relevant",
]

CUT_DEPTHS: list[int | None] = [1, 2, 3, 5, 10, None]


def make_rank(query: str, candidates: list[str]) -> tuple[str, dict[str, Any]]:
    state = f"Question: {query}"
    question = {
        "type": "choice",
        "instructions": f"{RANK_INSTRUCTIONS_PREFIX}{query}",
        "criteria": {f"c{i}": text for i, text in enumerate(candidates)},
    }
    return state, question


def make_depth(query: str, ranked_candidates: list[str]) -> tuple[str, dict[str, Any]]:
    listing = "\n\n".join(f"[{i + 1}] {text}" for i, text in enumerate(ranked_candidates))
    state = f"Question: {query}\n\nCandidates, already ranked best first:\n{listing}"
    question = {
        "type": "score",
        "instructions": CUT_INSTRUCTIONS,
        "criteria": list(CUT_LEVELS),
    }
    return state, question


# ---------------------------------------------------------------------------
# 4. Recall Pointwise & Listwise Rerank (decision_rerank_interface.py)
# ---------------------------------------------------------------------------
KEEP_INSTRUCTIONS = (
    "Showing this memory to someone answering the question would help them, rather than distract them."
)

COMPARE_INSTRUCTIONS = (
    "Compared with the other candidates, does candidate `candidates.{key}` hold what the question asks for?"
)
COMPARE_CRITERIA: dict[str, str] = {
    "true": "Yes: it holds facts, figures or passages the question asks for.",
    "false": (
        "No: it is off-topic, only loosely related, or only names the topic (a title, a contents list) "
        "without the facts asked for."
    ),
}


def make_keep_noul(query: str, memory: str) -> tuple[dict[str, Any], dict[str, Any]]:
    state = {"query": query, "memory": memory}
    question = {
        "type": "noul",
        "instructions": KEEP_INSTRUCTIONS,
    }
    return state, question


def make_compare_noul(
    query: str,
    candidates: list[str],
    key: str = "c0",
) -> tuple[dict[str, Any], dict[str, Any]]:
    state = {
        "query": query,
        "candidates": {f"c{i}": text for i, text in enumerate(candidates)},
    }
    question = {
        "type": "noul",
        "instructions": COMPARE_INSTRUCTIONS.format(key=key),
        "criteria": dict(COMPARE_CRITERIA),
    }
    return state, question


# ---------------------------------------------------------------------------
# 5. Consolidation Triage & Fact-Change NLI (consolidation/triage.py)
# ---------------------------------------------------------------------------
RELATION_CRITERIA: dict[str, str] = {
    "restates": (
        "Some existing observation already says what `new_fact` says, about the same entity, even if in other "
        "words: a paraphrase, a synonym, a shorter or vaguer version of it. Storing `new_fact` would add nothing."
    ),
    "new": (
        "`new_fact` says something no existing observation says: a new entity, or a new attribute of a known "
        "one. It does not touch anything an observation says: it does not change it, and does not make a vague "
        "part of it specific."
    ),
    "changes": (
        "`new_fact` touches what an existing observation says: it changes, corrects, reverses or retires it; "
        "updates a count, member, status or value in it; makes a vague part of it specific (it names who, "
        "where or what the observation only hints at, like 'her home country'); or tells an earlier state of it."
    ),
    "chatter": (
        "`new_fact` is passing chatter (a greeting, thanks, a momentary activity, what is on a screen right now) "
        "with no lasting knowledge in it."
    ),
}

TOUCHES_INSTRUCTIONS = (
    "Knowing `new_fact`, should `existing_observations.{key}` now be worded differently or more precisely?"
)
TOUCHES_YES = (
    "`new_fact` makes something in `existing_observations.{key}` out of date or wrong, or tells what a vague "
    "part of it refers to (who 'he' is, where 'her home country' is, what 'the project' is), so the "
    "observation should now say it."
)
TOUCHES_NO = (
    "`existing_observations.{key}` stays right and complete as it is; `new_fact` is about something else, or "
    "adds only a separate detail."
)

COVERS_INSTRUCTIONS = (
    "Does `existing_observations.{key}` already say what `new_fact` says, even in other words?"
)
COVERS_YES = (
    "Everything `new_fact` says is already in `existing_observations.{key}`, for the same entity, possibly paraphrased."
)
COVERS_NO = (
    "`new_fact` says something `existing_observations.{key}` does not, or is about a different entity."
)


def make_consolidation_relation(
    new_fact: dict[str, Any] | str,
    existing_observations: list[dict[str, Any] | str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    nf = {"text": new_fact} if isinstance(new_fact, str) else new_fact
    obs = {
        f"o{i}": ({"text": o} if isinstance(o, str) else o)
        for i, o in enumerate(existing_observations)
    }
    state = {"new_fact": nf, "existing_observations": obs}
    question = {
        "type": "choice",
        "instructions": "How does `new_fact` relate to `existing_observations`?",
        "criteria": dict(RELATION_CRITERIA),
    }
    return state, question


def make_consolidation_touches(
    new_fact: dict[str, Any] | str,
    existing_observations: list[dict[str, Any] | str],
    key: str = "o0",
) -> tuple[dict[str, Any], dict[str, Any]]:
    nf = {"text": new_fact} if isinstance(new_fact, str) else new_fact
    obs = {
        f"o{i}": ({"text": o} if isinstance(o, str) else o)
        for i, o in enumerate(existing_observations)
    }
    state = {"new_fact": nf, "existing_observations": obs}
    question = {
        "type": "choice",
        "instructions": TOUCHES_INSTRUCTIONS.format(key=key),
        "criteria": {
            "yes": TOUCHES_YES.format(key=key),
            "no": TOUCHES_NO.format(key=key),
        },
    }
    return state, question


def make_fact_change_noul(stored_fact: str, new_fact: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Binary consolidation check matching Dialogue NLI fact-change evaluation."""
    state = {"stored_fact": stored_fact, "new_fact": new_fact}
    question = {
        "type": "noul",
        "instructions": (
            "Does `new_fact` contradict, change, correct, or update `stored_fact`?"
        ),
        "criteria": {
            "true": "Yes, `new_fact` contradicts, updates, or changes what `stored_fact` states",
            "false": "No, `new_fact` is consistent with, restates, or is unrelated to `stored_fact`",
        },
    }
    return state, question
