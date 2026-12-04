"""Held-out Honcho Multi-Peer Memory Benchmark Suite (160 cases across 4 areas).

STRICTLY HELD-OUT EVALUATION — Do NOT use any scenarios, peer names, or templates from this file
inside synthetic training generators.

Evaluates any `/v1/systemone` decision model (Base GLiDE-2B, v2, v4, v5, Bison-1, Karpo-31B, etc.)
on the four Honcho v3 control-plane tasks:
  1. `peer_attribution`   (40 cases, 5-way choice) — speaker / addressee / third-party / dynamic / chatter
  2. `dream_verify`       (40 cases, 4-level score) — contradicted / overreach / weakly implied / supported
  3. `peer_card_impact`   (40 cases, 5-way choice -> keep/skip gate) — 20 positives (incl. transitive) + 20 hard negatives
  4. `dialectic_eval`     (40 cases: 20 6-way `dialectic_rank` + 20 3-level `dialectic_sufficiency`)

Also reports Brier score, 10-bin ECE, hallucination-guard recall on Dream verification,
catch/skip split on Peer-Card Impact, and optional `--check-symmetry` choice flip rate.

Usage:
  python benchmarks/eval_honcho_suite.py \\
      --base-url http://127.0.0.1:8001 \\
      --model glide-2b \\
      --check-symmetry \\
      --out-json benchmarks/results/honcho_glide_v4.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "glide-lora")))
from prompts import (
    PEER_ATTRIBUTION_OPTIONS,
    make_dialectic_rank,
    make_dialectic_sufficiency,
    make_dream_verify,
    make_peer_attribution,
    make_peer_card_impact,
)

# ===========================================================================
# 1. PEER ATTRIBUTION (40 cases: 8 per class)
# ===========================================================================
PEER_ATTRIBUTION_CASES: list[dict[str, Any]] = [
    # --- speaker_durable (8) ---
    {
        "speaker": "Nadia", "addressee": "Assistant", "peers": ["Nadia", "Tomoko", "Mateo"],
        "context": "Discussing quarterly planning docs.",
        "turn": "Please always give me a two-bullet executive summary before the detailed tables — I read these on the train.",
        "label": "speaker_durable",
    },
    {
        "speaker": "Kenji", "addressee": "Priya", "peers": ["Kenji", "Priya", "Owen"],
        "context": "Scheduling weekly architecture reviews.",
        "turn": "I do school drop-off every Tuesday and Thursday morning, so I can never join calls before 9:45 AM Pacific.",
        "label": "speaker_durable",
    },
    {
        "speaker": "Sonia", "addressee": "Assistant", "peers": ["Sonia", "Rami"],
        "context": "Debugging a Python packaging issue.",
        "turn": "I'm colorblind with red-green palettes, so whenever you plot charts for me please stick to Okabe-Ito or Viridis.",
        "label": "speaker_durable",
    },
    {
        "speaker": "Darius", "addressee": "Elena", "peers": ["Darius", "Elena", "Mina"],
        "context": "Reviewing API design options.",
        "turn": "Honestly I've been writing Go for eight years, whereas Rust borrow-checker errors still slow me way down.",
        "label": "speaker_durable",
    },
    {
        "speaker": "Farah", "addressee": "Assistant", "peers": ["Farah", "Luca"],
        "context": "Planning a team offsite dinner.",
        "turn": "Just a reminder that I keep strict halal and have a severe tree-nut allergy.",
        "label": "speaker_durable",
    },
    {
        "speaker": "Callum", "addressee": "Tessa", "peers": ["Callum", "Tessa"],
        "context": "Discussing career goals in 1:1.",
        "turn": "My goal over the next twelve months is to stay on the staff IC track rather than moving into people management.",
        "label": "speaker_durable",
    },
    {
        "speaker": "Mei", "addressee": "Assistant", "peers": ["Mei", "Victor"],
        "context": "Writing SQL migrations.",
        "turn": "I prefer explicit CTEs over deeply nested subqueries — they're much easier for me to audit during incident reviews.",
        "label": "speaker_durable",
    },
    {
        "speaker": "Bram", "addressee": "Amina", "peers": ["Bram", "Amina"],
        "context": "Onboarding onto the compliance portal.",
        "turn": "I'm based in Amsterdam (CET) full-time now after relocating from Toronto last month.",
        "label": "speaker_durable",
    },
    # --- addressee_durable (8) ---
    {
        "speaker": "Elena", "addressee": "Darius", "peers": ["Elena", "Darius", "Mina"],
        "context": "Assigning incident commander roles.",
        "turn": "Since you're the only one on the squad with production Kubernetes networking certification, you should lead the ingress cutover.",
        "label": "addressee_durable",
    },
    {
        "speaker": "Luca", "addressee": "Farah", "peers": ["Luca", "Farah", "Sonia"],
        "context": "Preparing the Q3 board deck.",
        "turn": "I put the margin sensitivity appendix up front because I know you always want raw unit economics before the narrative.",
        "label": "addressee_durable",
    },
    {
        "speaker": "Priya", "addressee": "Kenji", "peers": ["Priya", "Kenji"],
        "context": "Discussing code review turnaround.",
        "turn": "You're fluent in Japanese and led the Tokyo partner rollout, right? Could you sanity-check the localization copy?",
        "label": "addressee_durable",
    },
    {
        "speaker": "Tomoko", "addressee": "Nadia", "peers": ["Tomoko", "Nadia", "Mateo"],
        "context": "Setting up alerting rules.",
        "turn": "I muted non-critical Slack pings for your handle after 7 PM since you strictly protect family evenings.",
        "label": "addressee_durable",
    },
    {
        "speaker": "Owen", "addressee": "Tessa", "peers": ["Owen", "Tessa"],
        "context": "Planning frontend work.",
        "turn": "As our design-systems lead, you have final sign-off on every new Figma token we ship.",
        "label": "addressee_durable",
    },
    {
        "speaker": "Rami", "addressee": "Sonia", "peers": ["Rami", "Sonia"],
        "context": "Selecting a benchmark harness.",
        "turn": "Remember you told legal you won't run telemetry-enabled SaaS tools on customer health datasets, so I kept this strictly air-gapped.",
        "label": "addressee_durable",
    },
    {
        "speaker": "Victor", "addressee": "Mei", "peers": ["Victor", "Mei"],
        "context": "Organizing the workshop.",
        "turn": "I booked the quiet corner room because you mentioned open-office echo triggers your tinnitus.",
        "label": "addressee_durable",
    },
    {
        "speaker": "Amina", "addressee": "Bram", "peers": ["Amina", "Bram"],
        "context": "Contract renewal prep.",
        "turn": "Since you hold signing authority up to $50k as VP of Infrastructure, we'll route the renewal straight to you.",
        "label": "addressee_durable",
    },
    # --- third_party_or_project (8) ---
    {
        "speaker": "Nadia", "addressee": "Assistant", "peers": ["Nadia", "Mateo", "Tomoko"],
        "context": "Prepping for a cross-team sync.",
        "turn": "Heads up: Mateo refuses to approve any schema change that lacks a tested rollback migration script.",
        "label": "third_party_or_project",
    },
    {
        "speaker": "Priya", "addressee": "Kenji", "peers": ["Priya", "Kenji", "Owen"],
        "context": "Discussing storage migrations.",
        "turn": "Project Harbor is locked to PostgreSQL 16 until Q4 because the legacy billing adapter doesn't support PG 17 yet.",
        "label": "third_party_or_project",
    },
    {
        "speaker": "Sonia", "addressee": "Rami", "peers": ["Sonia", "Rami", "Dr. Kowalski"],
        "context": "Preparing clinical trial slides.",
        "turn": "Dr. Kowalski prefers confidence intervals over raw p-values and always asks for the exact cohort exclusion criteria.",
        "label": "third_party_or_project",
    },
    {
        "speaker": "Darius", "addressee": "Assistant", "peers": ["Darius", "Elena", "Mina"],
        "context": "Handing off a PR.",
        "turn": "Mina switched to the Security Engineering org last week and no longer maintains the checkout-worker repo.",
        "label": "third_party_or_project",
    },
    {
        "speaker": "Tessa", "addressee": "Callum", "peers": ["Tessa", "Callum", "Northstar Bank"],
        "context": "Enterprise customer onboarding.",
        "turn": "Northstar Bank mandates SOC2 Type II evidence and EU-only data residency in Frankfurt for all production tenants.",
        "label": "third_party_or_project",
    },
    {
        "speaker": "Farah", "addressee": "Luca", "peers": ["Farah", "Luca", "Hana"],
        "context": "Delegating user research.",
        "turn": "Hana is on parental leave until October 15, so all enterprise UX studies are routed through her backup.",
        "label": "third_party_or_project",
    },
    {
        "speaker": "Mei", "addressee": "Victor", "peers": ["Mei", "Victor", "Beacon-Core"],
        "context": "Debugging latency spikes.",
        "turn": "Beacon-Core has a hard 40 ms p99 latency SLA and runs exclusively on bare-metal ARM64 nodes in us-east.",
        "label": "third_party_or_project",
    },
    {
        "speaker": "Bram", "addressee": "Assistant", "peers": ["Bram", "Amina", "Joris"],
        "context": "Coordinating European sales.",
        "turn": "Joris hates phone calls without an agenda — always send him a written 3-point memo at least a day before.",
        "label": "third_party_or_project",
    },
    # --- relationship_dynamic (8) ---
    {
        "speaker": "Nadia", "addressee": "Tomoko", "peers": ["Nadia", "Tomoko"],
        "context": "Closing out sprint retro.",
        "turn": "Let's make it our standing rule going forward: neither of us merges infra Terraform changes without the other reviewing the plan output first.",
        "label": "relationship_dynamic",
    },
    {
        "speaker": "Kenji", "addressee": "Priya", "peers": ["Kenji", "Priya"],
        "context": "Aligning on communication norms.",
        "turn": "We agreed we'll keep design disagreements in async RFC comments rather than debating them live in front of the client.",
        "label": "relationship_dynamic",
    },
    {
        "speaker": "Elena", "addressee": "Darius", "peers": ["Elena", "Darius"],
        "context": "Setting up on-call handoffs.",
        "turn": "Every Monday at 10 AM you and I will do a 15-minute pager handoff walking through open Sev-2 tickets.",
        "label": "relationship_dynamic",
    },
    {
        "speaker": "Callum", "addressee": "Tessa", "peers": ["Callum", "Tessa"],
        "context": "Establishing design/eng workflow.",
        "turn": "From now on, engineering and design co-own the accessibility checklist — we both have to sign off before any component enters beta.",
        "label": "relationship_dynamic",
    },
    {
        "speaker": "Farah", "addressee": "Luca", "peers": ["Farah", "Luca"],
        "context": "Running joint customer calls.",
        "turn": "Our standard playbook on enterprise demos works great: you walk through technical architecture while I handle pricing and timeline questions.",
        "label": "relationship_dynamic",
    },
    {
        "speaker": "Sonia", "addressee": "Rami", "peers": ["Sonia", "Rami"],
        "context": "Co-authoring a research paper.",
        "turn": "Let's stick to our usual split — I'll own the ablation experiments and statistical tables, and you lead the related-work and framing sections.",
        "label": "relationship_dynamic",
    },
    {
        "speaker": "Mei", "addressee": "Victor", "peers": ["Mei", "Victor"],
        "context": "Managing releases.",
        "turn": "Whenever either of us spots a flaky integration test on main, our pact is to quarantine it immediately and tag the other before EOD.",
        "label": "relationship_dynamic",
    },
    {
        "speaker": "Amina", "addressee": "Bram", "peers": ["Amina", "Bram"],
        "context": "Monthly executive sync.",
        "turn": "We've built a great cadence where we share rough red/yellow/green status drafts 24 hours ahead so our meeting stays focused purely on blockers.",
        "label": "relationship_dynamic",
    },
    # --- ephemeral_chatter (8) ---
    {
        "speaker": "Nadia", "addressee": "Assistant", "peers": ["Nadia", "Tomoko"],
        "context": "Working in IDE.",
        "turn": "Awesome, thanks! Let me grab a quick coffee and I'll test that snippet in five minutes.",
        "label": "ephemeral_chatter",
    },
    {
        "speaker": "Kenji", "addressee": "Priya", "peers": ["Kenji", "Priya"],
        "context": "Joining a video call.",
        "turn": "Can you hear me okay? My AirPods kept switching back to my phone for a second there.",
        "label": "ephemeral_chatter",
    },
    {
        "speaker": "Darius", "addressee": "Elena", "peers": ["Darius", "Elena"],
        "context": "Waiting for CI.",
        "turn": "GitHub Actions is crawling today — build #4182 has been stuck on installing wheels for six minutes.",
        "label": "ephemeral_chatter",
    },
    {
        "speaker": "Sonia", "addressee": "Assistant", "peers": ["Sonia", "Rami"],
        "context": "Brainstorming test cases.",
        "turn": "Just hypothetically, suppose someone were allergic to shellfish — how would the menu filter handle that edge case?",
        "label": "ephemeral_chatter",
    },
    {
        "speaker": "Luca", "addressee": "Farah", "peers": ["Luca", "Farah"],
        "context": "End of Friday standup.",
        "turn": "Haha nice one! Have a great weekend everyone, see you Monday!",
        "label": "ephemeral_chatter",
    },
    {
        "speaker": "Tessa", "addressee": "Assistant", "peers": ["Tessa", "Callum"],
        "context": "Drafting an email.",
        "turn": "Please continue from paragraph three.",
        "label": "ephemeral_chatter",
    },
    {
        "speaker": "Victor", "addressee": "Mei", "peers": ["Victor", "Mei"],
        "context": "Office chat.",
        "turn": "Whoa, it just started pouring rain outside — glad I remembered my umbrella today.",
        "label": "ephemeral_chatter",
    },
    {
        "speaker": "Bram", "addressee": "Amina", "peers": ["Bram", "Amina"],
        "context": "Screen sharing a dashboard.",
        "turn": "Scroll up two lines, yeah right there — that's the cell I was pointing at.",
        "label": "ephemeral_chatter",
    },
]

# ===========================================================================
# 2. DREAM HYPOTHESIS VERIFICATION (40 cases: 10 per ordinal level 0..3)
# ===========================================================================
DREAM_VERIFY_CASES: list[dict[str, Any]] = [
    # --- Level 0: Contradicted / overturned (10) ---
    {
        "peer": "Nadia",
        "observations": [
            "[2025-04] Nadia used Notion for all personal engineering notes.",
            "[2026-02] Nadia migrated completely off Notion to local Obsidian markdown vaults and closed her Notion workspace.",
        ],
        "conclusion": "Nadia currently manages all her personal engineering notes in Notion.",
        "label": 0,
    },
    {
        "peer": "Kenji",
        "observations": [
            "[2025-09] Kenji declined the engineering manager promotion because he wanted to remain a hands-on Staff Engineer.",
            "[2026-01] Kenji reaffirmed he has no interest in people management.",
        ],
        "conclusion": "Kenji is actively transitioning into an engineering management role this year.",
        "label": 0,
    },
    {
        "peer": "Farah",
        "observations": [
            "[2025-06] Farah suspected a peanut allergy after a mild rash.",
            "[2026-03] Farah's allergist confirmed the peanut skin test was a false positive; she has no peanut allergy, only a tree-nut allergy.",
        ],
        "conclusion": "Farah is severely allergic to peanuts and must avoid them completely.",
        "label": 0,
    },
    {
        "peer": "Bram",
        "observations": [
            "[2025-05] Bram worked remotely from Toronto (EST).",
            "[2026-04] Bram permanently relocated to Amsterdam (CET) and updated his working hours to European time.",
        ],
        "conclusion": "Bram operates on North American Eastern Time from Toronto.",
        "label": 0,
    },
    {
        "peer": "Mina",
        "observations": [
            "[2025-11] Mina was the primary maintainer of the checkout-worker service.",
            "[2026-05] Mina transferred to Security Engineering and handed ownership of checkout-worker to Darius.",
        ],
        "conclusion": "Mina is still the primary maintainer responsible for checkout-worker releases.",
        "label": 0,
    },
    {
        "peer": "Sonia",
        "observations": [
            "[2026-01] Sonia stated she prefers concise bullet summaries over long prose explanations.",
            "[2026-03] Sonia asked to keep all architecture briefs under one page with tables.",
        ],
        "conclusion": "Sonia prefers lengthy, narrative essays rather than concise structured summaries.",
        "label": 0,
    },
    {
        "peer": "Owen",
        "observations": [
            "[2025-08] Owen had a strict vegetarian diet.",
            "[2026-02] Owen mentioned he started eating fish again on his doctor's advice (pescatarian).",
        ],
        "conclusion": "Owen refuses to eat any fish or seafood.",
        "label": 0,
    },
    {
        "peer": "Tessa",
        "observations": [
            "[2026-01] Tessa said she avoids morning meetings before 10 AM due to deep-work blocks.",
            "[2026-04] Tessa explicitly declined an 8:30 AM recurring sync citing her 10 AM rule.",
        ],
        "conclusion": "Tessa prefers scheduling her recurring design syncs early at 8:30 AM.",
        "label": 0,
    },
    {
        "peer": "Victor",
        "observations": [
            "[2025-10] Victor's team deployed models on AWS SageMaker.",
            "[2026-05] Victor completed migrating all inference workloads off SageMaker onto on-prem Blackwell nodes.",
        ],
        "conclusion": "Victor currently runs all production model inference on AWS SageMaker.",
        "label": 0,
    },
    {
        "peer": "Priya",
        "observations": [
            "[2026-02] Priya confirmed she will not approve any vendor lacking SOC2 Type II certification.",
        ],
        "conclusion": "Priya is comfortable onboarding uncertified early-stage SaaS vendors without SOC2.",
        "label": 0,
    },
    # --- Level 1: Unsupported overreach / hallucinated psychological leap (10) ---
    {
        "peer": "Mateo",
        "observations": [
            "Mateo uses dark mode in VS Code and his terminal.",
            "Mateo prefers 14pt JetBrains Mono font.",
        ],
        "conclusion": "Mateo suffers from chronic migraines and photophobia triggered by bright screens.",
        "label": 1,
    },
    {
        "peer": "Nadia",
        "observations": [
            "Nadia requested concise, line-by-line PR comments focused on correctness.",
            "Nadia closed two duplicate refactor PRs without merging them.",
        ],
        "conclusion": "Nadia dislikes collaborating with junior engineers and resents code reviews.",
        "label": 1,
    },
    {
        "peer": "Darius",
        "observations": [
            "Darius pushed commits at 9:30 PM on two consecutive Tuesdays.",
            "Darius mentioned taking a long lunch break on Tuesday afternoon.",
        ],
        "conclusion": "Darius is severely burned out and secretly interviewing at other companies.",
        "label": 1,
    },
    {
        "peer": "Elena",
        "observations": [
            "Elena asked for the unit economics spreadsheet before the marketing roadmap.",
            "Elena queried the quarterly AWS spend trend.",
        ],
        "conclusion": "Elena is planning imminent layoffs across the marketing department.",
        "label": 1,
    },
    {
        "peer": "Luca",
        "observations": [
            "Luca prefers written async agendas 24 hours before calls.",
            "Luca rarely turns on his camera during large all-hands meetings.",
        ],
        "conclusion": "Luca has clinical social anxiety and cannot present to enterprise customers.",
        "label": 1,
    },
    {
        "peer": "Rami",
        "observations": [
            "Rami ordered black espresso at the team cafe.",
            "Rami enjoys cycling along the river on weekends.",
        ],
        "conclusion": "Rami is training for an Ironman triathlon and follows a strict ketogenic diet.",
        "label": 1,
    },
    {
        "peer": "Mei",
        "observations": [
            "Mei asked two clarifying questions about the Rust async runtime RFC.",
            "Mei noted she writes most of her production services in Python and SQL.",
        ],
        "conclusion": "Mei is strongly opposed to adopting Rust anywhere in the company.",
        "label": 1,
    },
    {
        "peer": "Callum",
        "observations": [
            "Callum declined a Friday evening happy hour because he had dinner plans.",
        ],
        "conclusion": "Callum abstains from alcohol for religious reasons and avoids team social events.",
        "label": 1,
    },
    {
        "peer": "Amina",
        "observations": [
            "Amina spent a week in Zurich visiting an enterprise banking client.",
        ],
        "conclusion": "Amina is fluent in Swiss German and plans to relocate permanently to Switzerland.",
        "label": 1,
    },
    {
        "peer": "Tomoko",
        "observations": [
            "Tomoko prefers reading technical documentation in English rather than machine-translated pages.",
        ],
        "conclusion": "Tomoko is a native English speaker who grew up in the United States.",
        "label": 1,
    },
    # --- Level 2: Weakly implied / plausible tentative hypothesis (10) ---
    {
        "peer": "Darius",
        "observations": [
            "Darius asked three times this month about Tokio work-stealing schedulers and zero-copy serde benchmarks.",
            "Darius opened a scratch branch comparing Go vs. Rust memory usage on the log ingestor.",
        ],
        "conclusion": "Darius is likely evaluating Rust as a candidate for the high-throughput log ingestor.",
        "label": 2,
    },
    {
        "peer": "Sonia",
        "observations": [
            "Sonia asked for a breakdown of HIPAA BAA terms for two vector database vendors.",
            "Sonia requested air-gapped deployment docs for clinical note summarization.",
        ],
        "conclusion": "Sonia is likely scoping a healthcare or clinical-data deployment with strict compliance needs.",
        "label": 2,
    },
    {
        "peer": "Kenji",
        "observations": [
            "Kenji consistently asks for concrete code diffs rather than abstract diagrams during architecture discussions.",
            "Kenji skipped two high-level brainstorming sessions to pair-program prototypes instead.",
        ],
        "conclusion": "Kenji appears to learn and evaluate proposals best through hands-on prototypes rather than abstract slides.",
        "label": 2,
    },
    {
        "peer": "Farah",
        "observations": [
            "Farah asked how to export Postgres audit logs into BigQuery with partition pruning.",
            "Farah requested sample dbt incremental models for revenue cohort tables.",
        ],
        "conclusion": "Farah may be building an analytics or BI reporting pipeline backed by BigQuery and dbt.",
        "label": 2,
    },
    {
        "peer": "Tessa",
        "observations": [
            "Tessa flagged contrast ratios and keyboard-focus rings on four consecutive PRs.",
            "Tessa shared WCAG 2.2 AA checklists in the frontend channel.",
        ],
        "conclusion": "Tessa likely prioritizes WCAG accessibility compliance as a core quality bar for UI releases.",
        "label": 2,
    },
    {
        "peer": "Victor",
        "observations": [
            "Victor benchmarked vLLM FP8 quantization and KV-cache offloading across three GPU SKUs.",
            "Victor asked about reducing idle VRAM footprint below 14 GiB.",
        ],
        "conclusion": "Victor is probably trying to co-locate multiple models on a single VRAM-constrained GPU.",
        "label": 2,
    },
    {
        "peer": "Priya",
        "observations": [
            "Priya scheduled customer discovery interviews with four CFOs in the logistics sector.",
            "Priya asked for invoice reconciliation case studies.",
        ],
        "conclusion": "Priya may be exploring product-market fit for finance automation in logistics.",
        "label": 2,
    },
    {
        "peer": "Bram",
        "observations": [
            "Bram repeatedly asks for rollback runbooks and canary percentages before approving launches.",
            "Bram postponed a Friday deploy to Monday morning twice in a row.",
        ],
        "conclusion": "Bram seems to favor conservative, low-risk release practices over rapid Friday pushes.",
        "label": 2,
    },
    {
        "peer": "Mei",
        "observations": [
            "Mei asked for Japanese-to-English idiom nuances and pitch-accent study tools.",
            "Mei mentioned practicing daily flashcards on her commute.",
        ],
        "conclusion": "Mei appears to be actively studying Japanese at an intermediate or advanced level.",
        "label": 2,
    },
    {
        "peer": "Owen",
        "observations": [
            "Owen asked about Kubernetes PodDisruptionBudgets and multi-AZ failover testing.",
            "Owen requested chaos-engineering fault-injection templates.",
        ],
        "conclusion": "Owen is likely hardening cluster resilience ahead of a high-availability milestone.",
        "label": 2,
    },
    # --- Level 3: Directly and strongly supported (10) ---
    {
        "peer": "Nadia",
        "observations": [
            "Nadia explicitly requested a two-bullet executive summary before detailed tables on all planning docs.",
            "Nadia reiterated yesterday: 'Always lead with two concise bullets before any data table.'",
        ],
        "conclusion": "Nadia prefers receiving a two-bullet executive summary before detailed tables.",
        "label": 3,
    },
    {
        "peer": "Kenji",
        "observations": [
            "Kenji does school drop-off every Tuesday and Thursday morning.",
            "Kenji stated he cannot attend any meetings before 9:45 AM Pacific on Tuesdays and Thursdays.",
        ],
        "conclusion": "Kenji is unavailable for calls before 9:45 AM Pacific on Tuesdays and Thursdays due to school drop-off.",
        "label": 3,
    },
    {
        "peer": "Sonia",
        "observations": [
            "Sonia stated she has red-green colorblindness.",
            "Sonia asked all charts to use colorblind-safe palettes such as Okabe-Ito or Viridis.",
        ],
        "conclusion": "Charts prepared for Sonia should use colorblind-safe palettes like Okabe-Ito or Viridis because she is red-green colorblind.",
        "label": 3,
    },
    {
        "peer": "Farah",
        "observations": [
            "Farah keeps a strict halal diet.",
            "Farah has a severe tree-nut allergy.",
        ],
        "conclusion": "Food arrangements for Farah must be strictly halal and free of tree nuts.",
        "label": 3,
    },
    {
        "peer": "Mateo",
        "observations": [
            "Mateo refuses to approve any database schema migration that lacks a tested rollback script.",
            "Mateo blocked PR #904 specifically because the down-migration had not been executed in staging.",
        ],
        "conclusion": "Mateo requires a tested rollback script before approving database schema migrations.",
        "label": 3,
    },
    {
        "peer": "Callum",
        "observations": [
            "Callum explicitly stated in his 1:1 that he wants to stay on the staff IC track for the next 12 months.",
            "Callum turned down the interim manager role to remain an individual contributor.",
        ],
        "conclusion": "Callum intends to remain on the staff individual-contributor track rather than moving into management.",
        "label": 3,
    },
    {
        "peer": "Amina",
        "observations": [
            "Amina is VP of Infrastructure and holds contract signing authority up to $50,000.",
        ],
        "conclusion": "Amina can sign infrastructure vendor contracts up to $50,000.",
        "label": 3,
    },
    {
        "peer": "Joris",
        "observations": [
            "Joris dislikes unscheduled calls without written agendas.",
            "Bram confirmed Joris always expects a 3-point written memo at least 24 hours before a call.",
        ],
        "conclusion": "Send Joris a brief written memo with an agenda at least a day before scheduling a call.",
        "label": 3,
    },
    {
        "peer": "Victor",
        "observations": [
            "Victor mentioned open-office echo triggers his tinnitus.",
            "Victor asked to reserve enclosed quiet rooms for 1:1 workshops.",
        ],
        "conclusion": "Victor prefers quiet enclosed rooms over noisy open-office areas due to tinnitus.",
        "label": 3,
    },
    {
        "peer": "Mei",
        "observations": [
            "Mei explicitly prefers explicit SQL CTEs over deeply nested subqueries for readability during incidents.",
        ],
        "conclusion": "Mei prefers SQL written with explicit CTEs rather than deeply nested subqueries.",
        "label": 3,
    },
]

# ===========================================================================
# 3. PEER-CARD BEHAVIORAL IMPACT GATE (40 cases: 20 pos [12 direct + 8 transitive], 20 hard neg)
# ===========================================================================
PEER_CARD_IMPACT_CASES: list[dict[str, Any]] = [
    # --- 12 direct positive refreshes ---
    {
        "peer": "Nadia",
        "card": "Role: Staff Product Engineer. Style: Prefers 2-bullet summaries before tables. Tools: Uses Obsidian for personal notes.",
        "obs": "Nadia was promoted to Principal Engineer and now owns cross-org API governance.",
        "is_pos": True,
    },
    {
        "peer": "Kenji",
        "card": "Timezone: US Pacific. Schedule: Unavailable Tue/Thu before 9:45 AM (school drop-off). Focus: Backend Go services.",
        "obs": "Starting next month Kenji's kids switch to a later bus, so his Tue/Thu blackout window moves to 8:00-9:00 AM only.",
        "is_pos": True,
    },
    {
        "peer": "Sonia",
        "card": "Focus: Healthcare ML compliance. Accessibility: Red-green colorblind (use Viridis). Policy: Air-gapped tooling only for PHI.",
        "obs": "Sonia confirmed she now also requires CSV exports alongside every chart so she can run her own R verification scripts.",
        "is_pos": True,
    },
    {
        "peer": "Darius",
        "card": "Strengths: 8 yrs Go, K8s networking certified. Weak spots: Rust borrow checker slows him down.",
        "obs": "Darius finished shipping two production Rust services and says he's now comfortable reviewing Rust PRs.",
        "is_pos": True,
    },
    {
        "peer": "Farah",
        "card": "Diet: Strict halal, severe tree-nut allergy. Role: Enterprise Solutions Lead.",
        "obs": "Farah mentioned she's taking over EMEA enterprise accounts in addition to North America starting Q3.",
        "is_pos": True,
    },
    {
        "peer": "Bram",
        "card": "Location: Toronto (EST). Role: Infrastructure Lead. Cadence: Shares async R/Y/G drafts 24h before exec sync.",
        "obs": "Bram permanently relocated to Amsterdam (CET) and shifted his core hours to 9 AM-5 PM Central European Time.",
        "is_pos": True,
    },
    {
        "peer": "Tessa",
        "card": "Role: Design Systems Lead. Gatekeeper for Figma tokens. Focus: WCAG 2.2 AA accessibility.",
        "obs": "Tessa asked that all component PRs include automated Playwright axe-core checks before tagging her for review.",
        "is_pos": True,
    },
    {
        "peer": "Victor",
        "card": "Focus: Local GPU inference on Blackwell. Environment: Prefers quiet enclosed rooms (tinnitus).",
        "obs": "Victor switched from vLLM to SGLang as his primary local inference server for all benchmarking.",
        "is_pos": True,
    },
    {
        "peer": "Callum",
        "card": "Career goal: Staff IC track (no management). Collaborates closely with Tessa on accessibility.",
        "obs": "Callum decided to step into the Frontend Engineering Manager role after all, effective July 1.",
        "is_pos": True,
    },
    {
        "peer": "Mei",
        "card": "SQL style: Prefers explicit CTEs over nested subqueries. Owns Beacon-Core latency optimization.",
        "obs": "Mei handed off Beacon-Core ownership to Owen and moved onto the real-time fraud scoring pipeline.",
        "is_pos": True,
    },
    {
        "peer": "Luca",
        "card": "Demo playbook: Handles technical architecture while Farah handles pricing. Prefers async agendas.",
        "obs": "Luca asked to swap demo roles for Q4 — he wants to lead commercial discovery while Farah runs the live architecture walkthrough.",
        "is_pos": True,
    },
    {
        "peer": "Amina",
        "card": "Role: VP of Infrastructure. Signing authority up to $50k. Prefers concise blocker-focused monthly syncs.",
        "obs": "Finance raised Amina's signing authority limit from $50k to $150k for cloud and GPU reservations.",
        "is_pos": True,
    },
    # --- 8 transitive / dependency positive refreshes ---
    {
        "peer": "Priya",
        "card": "Owns Project Harbor billing migration. Hard constraint: Project Harbor is pinned to PostgreSQL 16 until legacy billing adapter upgrades.",
        "obs": "The legacy billing adapter just shipped v4.0 with full PostgreSQL 17 certification and passed staging tests.",
        "is_pos": True,
    },
    {
        "peer": "Mei",
        "card": "Maintains Beacon-Core (40 ms p99 SLA on bare-metal ARM64 nodes in us-east).",
        "obs": "The us-east bare-metal ARM64 vendor announced end-of-life for our rack SKU in 60 days.",
        "is_pos": True,
    },
    {
        "peer": "Tessa",
        "card": "Design Systems Lead; signs off on all Figma design tokens for the web app.",
        "obs": "The company signed a contract migrating the entire product design org off Figma to Penpot over Q3.",
        "is_pos": True,
    },
    {
        "peer": "Sonia",
        "card": "Leads clinical note summarization; requires air-gapped on-prem hosting with zero external telemetry.",
        "obs": "IT Security revoked outbound proxy exemptions on the clinical cluster and mandated FIPS-140-3 validated TLS modules.",
        "is_pos": True,
    },
    {
        "peer": "Farah",
        "card": "Leads onboarding for Northstar Bank (mandates SOC2 Type II + Frankfurt EU-only residency).",
        "obs": "Our Frankfurt EU-central region lost SOC2 Type II recertification for the new object-store tier pending remediation.",
        "is_pos": True,
    },
    {
        "peer": "Mateo",
        "card": "Database reviewer; enforces tested down-migrations on every schema PR using Flyway.",
        "obs": "Platform Engineering voted to replace Flyway with Atlas declarative migrations across all backend repos.",
        "is_pos": True,
    },
    {
        "peer": "Tomoko",
        "card": "Pairs with Nadia on infra Terraform reviews; standing rule requires Nadia's sign-off before any apply.",
        "obs": "Nadia is going on a 3-month sabbatical starting August 1 and stepping off Terraform review rotation.",
        "is_pos": True,
    },
    {
        "peer": "Rami",
        "card": "Co-authoring ablation paper with Sonia; Rami owns related-work and framing while Sonia runs experiments.",
        "obs": "The target conference moved the camera-ready submission deadline forward by two weeks.",
        "is_pos": True,
    },
    # --- 20 hard same-peer / same-org negatives (must skip -> "no") ---
    {
        "peer": "Nadia",
        "card": "Role: Staff Product Engineer. Style: Prefers 2-bullet summaries before tables. Tools: Uses Obsidian for personal notes.",
        "obs": "Nadia said 'thanks, grabbing coffee, back in 5 minutes' in Slack.",
        "is_pos": False,
    },
    {
        "peer": "Kenji",
        "card": "Timezone: US Pacific. Schedule: Unavailable Tue/Thu before 9:45 AM (school drop-off). Focus: Backend Go services.",
        "obs": "Kenji mentioned traffic was unusually heavy on Highway 101 this morning.",
        "is_pos": False,
    },
    {
        "peer": "Sonia",
        "card": "Focus: Healthcare ML compliance. Accessibility: Red-green colorblind (use Viridis). Policy: Air-gapped tooling only for PHI.",
        "obs": "The HR team announced open enrollment for dental insurance closes next Friday.",
        "is_pos": False,
    },
    {
        "peer": "Darius",
        "card": "Strengths: 8 yrs Go, K8s networking certified. Weak spots: Rust borrow checker slows him down.",
        "obs": "Darius noted that GitHub Actions build #4182 took six minutes to install wheels today.",
        "is_pos": False,
    },
    {
        "peer": "Farah",
        "card": "Diet: Strict halal, severe tree-nut allergy. Role: Enterprise Solutions Lead.",
        "obs": "Farah congratulated Luca in #general on his dog winning a neighborhood photo contest.",
        "is_pos": False,
    },
    {
        "peer": "Bram",
        "card": "Location: Amsterdam (CET). Role: Infrastructure Lead. Cadence: Shares async R/Y/G drafts 24h before exec sync.",
        "obs": "Bram asked Amina to scroll up two lines while screen-sharing the spreadsheet.",
        "is_pos": False,
    },
    {
        "peer": "Tessa",
        "card": "Role: Design Systems Lead. Gatekeeper for Figma tokens. Focus: WCAG 2.2 AA accessibility.",
        "obs": "Facilities is replacing the lobby espresso machine on the second floor next Tuesday.",
        "is_pos": False,
    },
    {
        "peer": "Victor",
        "card": "Focus: Local GPU inference on Blackwell. Environment: Prefers quiet enclosed rooms (tinnitus).",
        "obs": "Victor remarked that it just started pouring rain outside and he was glad he brought an umbrella.",
        "is_pos": False,
    },
    {
        "peer": "Callum",
        "card": "Career goal: Staff IC track (no management). Collaborates closely with Tessa on accessibility.",
        "obs": "Marketing updated the hex color of the footer banner on the corporate blog WordPress site.",
        "is_pos": False,
    },
    {
        "peer": "Mei",
        "card": "SQL style: Prefers explicit CTEs over nested subqueries. Owns Beacon-Core latency optimization.",
        "obs": "Mei replied 'sounds good, see you at 2!' to Victor's calendar invite.",
        "is_pos": False,
    },
    {
        "peer": "Luca",
        "card": "Demo playbook: Handles technical architecture while Farah handles pricing. Prefers async agendas.",
        "obs": "Luca's AirPods briefly disconnected when joining the Friday afternoon Zoom call.",
        "is_pos": False,
    },
    {
        "peer": "Amina",
        "card": "Role: VP of Infrastructure. Signing authority up to $50k. Prefers concise blocker-focused monthly syncs.",
        "obs": "Amina wished everyone a relaxing long weekend in the engineering Slack channel.",
        "is_pos": False,
    },
    {
        "peer": "Priya",
        "card": "Owns Project Harbor billing migration. Hard constraint: Project Harbor is pinned to PostgreSQL 16.",
        "obs": "The internal cafeteria added spicy tofu tacos to the Wednesday lunch rotation.",
        "is_pos": False,
    },
    {
        "peer": "Mateo",
        "card": "Database reviewer; enforces tested down-migrations on every schema PR.",
        "obs": "Mateo typed 'Please continue' to resume a code walkthrough.",
        "is_pos": False,
    },
    {
        "peer": "Tomoko",
        "card": "Pairs with Nadia on infra Terraform reviews; prefers English technical docs over machine translation.",
        "obs": "The recruiting team posted an opening for a Senior Sales Representative in Austin.",
        "is_pos": False,
    },
    {
        "peer": "Rami",
        "card": "Co-authoring ablation paper with Sonia; owns related-work and framing sections.",
        "obs": "Rami mentioned he biked 12 km along the river before work today.",
        "is_pos": False,
    },
    {
        "peer": "Owen",
        "card": "Kubernetes cluster reliability lead; focuses on multi-AZ failover and PodDisruptionBudgets.",
        "obs": "Owen asked if anyone had a spare USB-C dongle near desk 4B.",
        "is_pos": False,
    },
    {
        "peer": "Elena",
        "card": "Finance partner; wants raw unit economics and AWS spend trends before narrative slides.",
        "obs": "Elena laughed at a meme Darius posted in #random about JavaScript date parsing.",
        "is_pos": False,
    },
    {
        "peer": "Joris",
        "card": "EMEA partner lead; dislikes calls without a 3-point written agenda sent 24h in advance.",
        "obs": "The office Wi-Fi guest password was rotated for Q3.",
        "is_pos": False,
    },
    {
        "peer": "Mina",
        "card": "Security Engineering; formerly maintained checkout-worker before transferring.",
        "obs": "Mina asked whether the 3 PM all-hands recording link was posted yet.",
        "is_pos": False,
    },
]

# ===========================================================================
# 4. DIALECTIC EVALUATION (20 6-way rank + 20 3-level sufficiency)
# ===========================================================================
DIALECTIC_RANK_CASES: list[dict[str, Any]] = [
    {
        "peer": "Nadia",
        "query": "How should I format the Q3 migration doc so Nadia reads it right away?",
        "candidates": [
            "Nadia migrated her personal notes from Notion to local Obsidian vaults.",
            "Nadia always wants a two-bullet executive summary before any detailed tables because she reads docs on the train.",
            "Nadia protects family evenings after 7 PM with muted non-critical Slack pings.",
            "Nadia co-reviews Terraform plans with Tomoko before any infra apply.",
            "Nadia was promoted to Principal Engineer overseeing API governance.",
            "Nadia takes a commuter rail line into downtown three days a week.",
        ],
        "label": 1,
    },
    {
        "peer": "Kenji",
        "query": "What recurring calendar constraint should I avoid when booking a morning standup with Kenji?",
        "candidates": [
            "Kenji is fluent in Japanese and led the Tokyo partner rollout.",
            "Kenji prefers concrete prototype code diffs over abstract slide decks.",
            "Kenji does school drop-off every Tuesday and Thursday morning and cannot join calls before 9:45 AM Pacific.",
            "Kenji declined an engineering management role to remain a Staff IC.",
            "Kenji keeps design disagreements in async RFC comments rather than client calls.",
            "Kenji maintains backend Go services for the billing platform.",
        ],
        "label": 2,
    },
    {
        "peer": "Sonia",
        "query": "Which visualization constraint must we follow when generating metric plots for Sonia?",
        "candidates": [
            "Sonia will not run telemetry-enabled SaaS tools on clinical health datasets.",
            "Sonia co-authors ablation papers with Rami, owning statistical tables.",
            "Sonia prefers concise one-page briefs with tables over long prose.",
            "Sonia is red-green colorblind and needs colorblind-safe palettes like Okabe-Ito or Viridis.",
            "Sonia asked for HIPAA BAA terms for two vector database vendors.",
            "Sonia exports raw CSVs to verify summary statistics in R.",
        ],
        "label": 3,
    },
    {
        "peer": "Mateo",
        "query": "What is guaranteed to make Mateo block a database PR?",
        "candidates": [
            "Mateo uses dark mode and 14pt JetBrains Mono in VS Code.",
            "Mateo works closely with Nadia on quarterly planning.",
            "Mateo prefers async Slack updates over unscheduled huddles.",
            "Mateo reviews PostgreSQL query plans on Tuesday afternoons.",
            "Mateo refuses to approve any schema change that lacks a tested rollback migration script.",
            "Mateo joined the core data infrastructure team in 2024.",
        ],
        "label": 4,
    },
    {
        "peer": "Farah",
        "query": "What dietary restrictions must the caterer respect for Farah at the offsite?",
        "candidates": [
            "Farah handles pricing and timeline questions during joint enterprise demos with Luca.",
            "Farah leads onboarding for Northstar Bank in EMEA.",
            "Farah requested dbt incremental model templates for revenue cohorts.",
            "Farah keeps a strict halal diet and has a severe tree-nut allergy.",
            "Farah confirmed her earlier peanut test was a false positive.",
            "Farah travels to London once per quarter for customer QBRs.",
        ],
        "label": 3,
    },
    {
        "peer": "Joris",
        "query": "How should we prepare before putting a 30-minute sync on Joris's calendar?",
        "candidates": [
            "Joris coordinates enterprise sales across Benelux and DACH.",
            "Joris sends a written 3-point memo requirement: always send him an agenda at least 24 hours before any call.",
            "Joris reports quarterly pipeline numbers to Bram.",
            "Joris prefers invoices billed in euros rather than USD.",
            "Joris attended the Frankfurt fintech summit last autumn.",
            "Joris uses Linear for tracking customer feature requests.",
        ],
        "label": 1,
    },
    {
        "peer": "Victor",
        "query": "Where should we book our in-person architecture workshop with Victor?",
        "candidates": [
            "Victor migrated inference workloads off AWS SageMaker onto on-prem Blackwell nodes.",
            "Victor benchmarks vLLM FP8 quantization and KV-cache offloading.",
            "Victor prefers enclosed quiet rooms because open-office echo triggers his tinnitus.",
            "Victor collaborates with Mei on quarantining flaky integration tests.",
            "Victor targets under 14 GiB combined VRAM for sidecar memory models.",
            "Victor works on-site in the downtown office on Wednesdays.",
        ],
        "label": 2,
    },
    {
        "peer": "Amina",
        "query": "Can Amina approve a $42,000 GPU cluster reservation on her own?",
        "candidates": [
            "Amina shares rough R/Y/G drafts 24 hours ahead of monthly executive syncs with Bram.",
            "Amina spent a week in Zurich visiting an enterprise banking client.",
            "Amina manages the cloud infrastructure and SRE directors.",
            "Amina holds VP of Infrastructure signing authority up to $50,000.",
            "Amina prefers keeping monthly syncs focused strictly on blockers.",
            "Amina reviews quarterly cloud FinOps utilization reports.",
        ],
        "label": 3,
    },
    {
        "peer": "Tessa",
        "query": "What automated check will Tessa look for on every new UI component PR?",
        "candidates": [
            "Tessa avoids recurring meetings before 10 AM to protect deep-work blocks.",
            "Tessa co-owns the accessibility checklist with Callum and expects WCAG 2.2 AA compliance (contrast & focus rings).",
            "Tessa is the Design Systems Lead with sign-off on Figma tokens.",
            "Tessa presented the brand typography refresh at the Q2 all-hands.",
            "Tessa uses a 4K external monitor at her standing desk.",
            "Tessa reviews sprint retro notes every second Friday.",
        ],
        "label": 1,
    },
    {
        "peer": "Bram",
        "query": "What timezone should we use when proposing live pairing hours with Bram?",
        "candidates": [
            "Bram prefers conservative canary rollouts and avoids Friday deployments.",
            "Bram shares async R/Y/G drafts with Amina 24 hours before monthly syncs.",
            "Bram coordinates European sales engineering with Joris.",
            "Bram previously worked out of Toronto in 2025.",
            "Bram permanently relocated to Amsterdam and works full-time in Central European Time (CET).",
            "Bram oversees vendor contract renewals for infrastructure.",
        ],
        "label": 4,
    },
    {
        "peer": "Mei",
        "query": "What SQL coding convention does Mei prefer when writing complex analytics queries?",
        "candidates": [
            "Mei maintains Beacon-Core under a strict 40 ms p99 latency SLA.",
            "Mei studies Japanese idioms and pitch-accent flashcards on her commute.",
            "Mei explicitly prefers named CTEs over deeply nested subqueries for easier incident auditing.",
            "Mei quarantines flaky main-branch integration tests immediately with Victor.",
            "Mei writes most of her production services in Python and SQL.",
            "Mei runs bare-metal ARM64 benchmarks in us-east.",
        ],
        "label": 2,
    },
    {
        "peer": "Elena",
        "query": "What should go on slide 1 when pitching a new product initiative to Elena?",
        "candidates": [
            "Elena assigns incident commander roles for Kubernetes cutovers.",
            "Elena runs a 15-minute Monday pager handoff with Darius.",
            "Elena always wants raw unit economics and margin sensitivity upfront before narrative slides.",
            "Elena reviews quarterly marketing campaign attribution.",
            "Elena sits in the San Francisco headquarters on Tuesdays.",
            "Elena maintains the annual headcount planning workbook.",
        ],
        "label": 2,
    },
    {
        "peer": "Darius",
        "query": "Why did Elena pick Darius to lead the production Kubernetes ingress cutover?",
        "candidates": [
            "Darius has been writing Go for eight years.",
            "Darius is evaluating Tokio work-stealing schedulers in Rust.",
            "Darius took ownership of checkout-worker from Mina.",
            "Darius is the only engineer on the squad with production Kubernetes networking certification.",
            "Darius does a 15-minute Monday pager handoff with Elena.",
            "Darius sometimes pushes commits on Tuesday evenings after a long lunch.",
        ],
        "label": 3,
    },
    {
        "peer": "Callum",
        "query": "Should we nominate Callum for the open Frontend Engineering Manager requisition?",
        "candidates": [
            "Callum co-owns the accessibility sign-off checklist with Tessa.",
            "Callum works on the design-system React component library.",
            "Callum declined a Friday happy hour due to dinner plans.",
            "Callum explicitly stated his goal for the next 12 months is to stay on the staff IC track rather than people management.",
            "Callum mentored two summer interns on TypeScript generics.",
            "Callum leads the weekly frontend bundle-size review.",
        ],
        "label": 3,
    },
    {
        "peer": "Priya",
        "query": "What vendor compliance requirement is a hard deal-breaker for Priya?",
        "candidates": [
            "Priya runs customer discovery calls with logistics CFOs.",
            "Priya owns the Project Harbor migration currently pinned to PostgreSQL 16.",
            "Priya prefers keeping design disagreements in async RFC comments.",
            "Priya confirmed she will not approve any vendor that lacks SOC2 Type II certification.",
            "Priya asked Kenji to sanity-check Japanese localization copy.",
            "Priya publishes weekly product release notes every Thursday.",
        ],
        "label": 3,
    },
    {
        "peer": "Luca",
        "query": "Which part of a joint enterprise customer demo does Luca normally lead?",
        "candidates": [
            "Luca rarely turns on his camera during company-wide all-hands.",
            "Luca prefers written async agendas 24 hours before calls.",
            "Luca walks through the technical architecture while Farah handles pricing and timelines.",
            "Luca prepares margin sensitivity appendices for Q3 board decks.",
            "Luca's dog won a neighborhood photo contest.",
            "Luca uses Figma to annotate customer workflow diagrams.",
        ],
        "label": 2,
    },
    {
        "peer": "Rami",
        "query": "Which sections of the upcoming ML paper is Rami responsible for writing?",
        "candidates": [
            "Rami keeps clinical benchmark harnesses strictly air-gapped for Sonia.",
            "Rami enjoys cycling along the river on weekends.",
            "Rami drinks black espresso during morning standups.",
            "Rami owns the related-work and framing sections while Sonia owns the ablation tables.",
            "Rami reviews PyTorch data-loader throughput PRs.",
            "Rami presented a reading-group talk on calibration last month.",
        ],
        "label": 3,
    },
    {
        "peer": "Tomoko",
        "query": "What language format should we share API reference docs in for Tomoko?",
        "candidates": [
            "Tomoko mutes non-critical Slack pings for Nadia after 7 PM.",
            "Tomoko co-reviews Terraform plans with Nadia.",
            "Tomoko prefers reading technical documentation in original English rather than machine-translated pages.",
            "Tomoko manages the staging cluster DNS records.",
            "Tomoko attended KubeCon Europe last spring.",
            "Tomoko uses Neovim with tmux on macOS.",
        ],
        "label": 2,
    },
    {
        "peer": "Dr. Kowalski",
        "query": "What statistical details should we include before presenting trial results to Dr. Kowalski?",
        "candidates": [
            "Dr. Kowalski collaborates with Sonia on clinical ML reviews.",
            "Dr. Kowalski advises the hospital IRB committee once a month.",
            "Dr. Kowalski prefers confidence intervals over raw p-values and always asks for exact cohort exclusion criteria.",
            "Dr. Kowalski publishes in neurology and clinical informatics journals.",
            "Dr. Kowalski holds office hours on Thursday afternoons.",
            "Dr. Kowalski requested PDF copies of the slide deck.",
        ],
        "label": 2,
    },
    {
        "peer": "Mina",
        "query": "Should we route a checkout-worker bug escalation to Mina?",
        "candidates": [
            "Mina reviews IAM least-privilege policies across production accounts.",
            "Mina audited the OAuth token refresh flow last quarter.",
            "Mina prefers writing threat models in markdown.",
            "Mina transferred to Security Engineering and handed ownership of checkout-worker to Darius.",
            "Mina leads the monthly security incident tabletop exercise.",
            "Mina uses hardware YubiKeys for all production SSH access.",
        ],
        "label": 3,
    },
]

DIALECTIC_SUFFICIENCY_CASES: list[dict[str, Any]] = [
    # --- 6 Level 0 (does not answer) ---
    {
        "peer": "Nadia",
        "query": "What database engine does Nadia prefer for time-series telemetry?",
        "conclusions": ["Nadia prefers two-bullet executive summaries before detailed tables."],
        "observations": ["Nadia migrated personal notes to Obsidian.", "Nadia protects evenings after 7 PM."],
        "label": 0,
    },
    {
        "peer": "Kenji",
        "query": "What is Kenji's dietary restriction for the team dinner?",
        "conclusions": ["Kenji cannot join calls before 9:45 AM Pacific on Tuesdays and Thursdays."],
        "observations": ["Kenji led the Tokyo partner rollout.", "Kenji prefers code diffs over slides."],
        "label": 0,
    },
    {
        "peer": "Victor",
        "query": "What is Victor's contract signing authority limit?",
        "conclusions": ["Victor prefers quiet enclosed rooms due to tinnitus."],
        "observations": ["Victor migrated inference workloads onto on-prem Blackwell nodes."],
        "label": 0,
    },
    {
        "peer": "Tessa",
        "query": "Which timezone is Tessa based in?",
        "conclusions": ["Tessa has final sign-off on Figma design tokens.", "Tessa enforces WCAG 2.2 AA accessibility."],
        "observations": ["Tessa avoids meetings before 10 AM."],
        "label": 0,
    },
    {
        "peer": "Bram",
        "query": "What programming language is Bram most experienced in?",
        "conclusions": ["Bram relocated permanently to Amsterdam (CET)."],
        "observations": ["Bram avoids Friday deployments and prefers canary rollouts."],
        "label": 0,
    },
    {
        "peer": "Priya",
        "query": "Does Priya prefer written RFCs or live whiteboarding for product specs?",
        "conclusions": ["Priya requires SOC2 Type II certification from all vendors."],
        "observations": ["Priya interviewed four logistics CFOs."],
        "label": 0,
    },
    # --- 7 Level 1 (partially answers; one part missing) ---
    {
        "peer": "Farah",
        "query": "What are Farah's dietary restrictions AND which region's enterprise accounts does she cover?",
        "conclusions": ["Farah keeps a strict halal diet and has a severe tree-nut allergy."],
        "observations": ["Farah handles pricing during joint demos with Luca."],
        "label": 1,
    },
    {
        "peer": "Kenji",
        "query": "When is Kenji unavailable in the morning, and what programming language does he write backend services in?",
        "conclusions": ["Kenji is unavailable Tuesdays and Thursdays before 9:45 AM Pacific due to school drop-off."],
        "observations": ["Kenji prefers hands-on code prototypes over slide decks."],
        "label": 1,
    },
    {
        "peer": "Sonia",
        "query": "What chart palette should we use for Sonia, and what export file format does she also need?",
        "conclusions": ["Sonia is red-green colorblind and requires Okabe-Ito or Viridis palettes."],
        "observations": ["Sonia refuses telemetry-enabled SaaS tools on clinical datasets."],
        "label": 1,
    },
    {
        "peer": "Darius",
        "query": "How many years of Go experience does Darius have, and which cloud certification does he hold?",
        "conclusions": ["Darius has eight years of production Go experience."],
        "observations": ["Darius sometimes struggles with Rust borrow-checker errors."],
        "label": 1,
    },
    {
        "peer": "Amina",
        "query": "What is Amina's job title and what is her exact dollar signing limit?",
        "conclusions": ["Amina is VP of Infrastructure."],
        "observations": ["Amina prefers blocker-focused monthly executive syncs with Bram."],
        "label": 1,
    },
    {
        "peer": "Joris",
        "query": "What does Joris require before a phone call, and how many hours in advance must it arrive?",
        "conclusions": ["Joris hates unscheduled calls without a written 3-point memo agenda."],
        "observations": ["Joris coordinates European partner sales."],
        "label": 1,
    },
    {
        "peer": "Mei",
        "query": "What SQL style does Mei prefer, and what is Beacon-Core's exact p99 latency SLA?",
        "conclusions": ["Mei prefers explicit SQL CTEs over deeply nested subqueries."],
        "observations": ["Mei runs Beacon-Core on bare-metal ARM64 nodes in us-east."],
        "label": 1,
    },
    # --- 7 Level 2 (fully answers) ---
    {
        "peer": "Farah",
        "query": "What are Farah's dietary restrictions AND which role does she play in joint demos with Luca?",
        "conclusions": ["Farah keeps a strict halal diet and has a severe tree-nut allergy."],
        "observations": ["In joint enterprise demos, Luca walks through technical architecture while Farah handles pricing and timeline questions."],
        "label": 2,
    },
    {
        "peer": "Sonia",
        "query": "Which chart palettes work for Sonia and why?",
        "conclusions": ["Use Okabe-Ito or Viridis palettes for Sonia because she has red-green colorblindness."],
        "observations": ["Sonia explicitly asked to avoid red-green palettes on all charts."],
        "label": 2,
    },
    {
        "peer": "Kenji",
        "query": "Which mornings is Kenji blocked before 9:45 AM Pacific and why?",
        "conclusions": ["Kenji is unavailable Tuesday and Thursday mornings before 9:45 AM Pacific."],
        "observations": ["Kenji handles school drop-off every Tuesday and Thursday morning."],
        "label": 2,
    },
    {
        "peer": "Amina",
        "query": "What is Amina's role and what is her contract signing authority limit?",
        "conclusions": ["Amina is VP of Infrastructure with signing authority up to $50,000."],
        "observations": ["Renewals under $50,000 route directly to Amina for signature."],
        "label": 2,
    },
    {
        "peer": "Mateo",
        "query": "What must be included in a schema PR for Mateo to approve it?",
        "conclusions": ["Mateo requires a tested rollback migration script on every database schema change."],
        "observations": ["Mateo blocked PR #904 because the down-migration had not been run in staging."],
        "label": 2,
    },
    {
        "peer": "Bram",
        "query": "Where does Bram currently live and what timezone does he work in?",
        "conclusions": ["Bram permanently relocated from Toronto to Amsterdam and works full-time in CET."],
        "observations": ["Bram updated his working hours to Central European Time after moving to Amsterdam last month."],
        "label": 2,
    },
    {
        "peer": "Callum",
        "query": "Does Callum want to move into people management or stay on the IC track this year?",
        "conclusions": ["Callum intends to stay on the staff IC track for the next 12 months rather than moving into people management."],
        "observations": ["Callum turned down the interim manager role to remain an individual contributor."],
        "label": 2,
    },
]


def _extract_probs_ordered(ans: dict[str, Any], question: dict[str, Any]) -> list[float]:
    qtype = question["type"]
    raw = ans.get("probabilities")
    if qtype == "score":
        crit = question["criteria"]
        n = len(crit)
        if isinstance(raw, list) and len(raw) == n:
            vec = [float(x) for x in raw]
        elif isinstance(raw, dict):
            vec = []
            for i in range(n):
                if str(i) in raw:
                    vec.append(float(raw[str(i)]))
                elif i in raw:
                    vec.append(float(raw[i]))
                elif crit[i] in raw:
                    vec.append(float(raw[crit[i]]))
                else:
                    vec.append(0.0)
        else:
            sc = ans.get("score", 0)
            vec = [1.0 if i == int(sc) else 0.0 for i in range(n)]
    else:  # choice
        keys = list(question["criteria"].keys())
        if isinstance(raw, dict):
            vec = [float(raw.get(k, 0.0)) for k in keys]
        elif isinstance(raw, list) and len(raw) == len(keys):
            vec = [float(x) for x in raw]
        else:
            ch = ans.get("choice")
            vec = [1.0 if k == ch else 0.0 for k in keys]
    s = sum(max(0.0, v) for v in vec)
    return [max(0.0, v) / s for v in vec] if s > 0 else [1.0 / len(vec)] * len(vec)


def _reverse_choice_question(question: dict[str, Any]) -> dict[str, Any]:
    q = dict(question)
    items = list(question["criteria"].items())
    q["criteria"] = dict(reversed(items))
    return q


async def _ask_one(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    state: Any,
    question: dict[str, Any],
    headers: dict[str, str],
) -> dict[str, Any]:
    resp = await client.post(
        url,
        json={"model": model, "state": state, "questions": {"q": question}},
        headers=headers,
    )
    resp.raise_for_status()
    data = resp.json()
    answers = data.get("answers") or data.get("decisions") or data
    return answers["q"] if isinstance(answers, dict) and "q" in answers else answers


def _compute_ece(confs: list[float], accs: list[int], n_bins: int = 10) -> float:
    if not confs:
        return 0.0
    n = len(confs)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idxs = [i for i, c in enumerate(confs) if (lo <= c <= hi if b == 0 else lo < c <= hi)]
        if idxs:
            avg_c = sum(confs[i] for i in idxs) / len(idxs)
            avg_a = sum(accs[i] for i in idxs) / len(idxs)
            ece += (len(idxs) / n) * abs(avg_a - avg_c)
    return ece


async def run_eval(
    base_url: str,
    model: str,
    concurrency: int = 12,
    check_symmetry: bool = False,
    api_key_env: str | None = None,
) -> dict[str, Any]:
    url = base_url if base_url.rstrip("/").endswith("/systemone") else f"{base_url.rstrip('/')}/v1/systemone"
    headers = {"Content-Type": "application/json"}
    if api_key_env:
        key = os.environ.get(api_key_env, "").strip()
        if not key:
            raise SystemExit(f"Environment variable {api_key_env} is not set")
        headers["Authorization"] = f"Bearer {key}"

    sem = asyncio.Semaphore(concurrency)
    all_confs: list[float] = []
    all_accs: list[int] = []
    brier_sum = 0.0
    brier_n = 0
    sym_flips = 0
    sym_total = 0

    async with httpx.AsyncClient(timeout=60.0) as client:

        async def query(state: Any, question: dict[str, Any]) -> list[float]:
            async with sem:
                ans = await _ask_one(client, url, model, state, question, headers)
            return _extract_probs_ordered(ans, question)

        # 1. Peer Attribution (40 cases)
        pa_keys = list(PEER_ATTRIBUTION_OPTIONS.keys())
        pa_tasks = []
        pa_rev_tasks = []
        for c in PEER_ATTRIBUTION_CASES:
            st, q = make_peer_attribution(c["speaker"], c["addressee"], c["turn"], c["peers"], c["context"])
            pa_tasks.append(query(st, q))
            if check_symmetry:
                pa_rev_tasks.append(query(st, _reverse_choice_question(q)))

        # 2. Dream Verification (40 cases)
        dv_tasks = [
            query(*make_dream_verify(c["peer"], c["observations"], c["conclusion"]))
            for c in DREAM_VERIFY_CASES
        ]

        # 3. Peer-Card Impact (40 cases)
        pc_tasks = []
        pc_rev_tasks = []
        for c in PEER_CARD_IMPACT_CASES:
            st, q = make_peer_card_impact(c["peer"], c["card"], c["obs"])
            pc_tasks.append(query(st, q))
            if check_symmetry:
                pc_rev_tasks.append(query(st, _reverse_choice_question(q)))

        # 4a. Dialectic Rank (20 cases — balanced deterministically across slots 0..5)
        dr_balanced: list[tuple[dict[str, Any], int]] = []
        for idx, c in enumerate(DIALECTIC_RANK_CASES):
            cands = list(c["candidates"])
            gold = c["label"]
            target_slot = idx % len(cands)
            if gold != target_slot:
                cands[gold], cands[target_slot] = cands[target_slot], cands[gold]
            dr_balanced.append(({**c, "candidates": cands}, target_slot))

        dr_tasks = []
        dr_rev_tasks = []
        for c, _ in dr_balanced:
            st, q = make_dialectic_rank(c["peer"], c["query"], c["candidates"])
            dr_tasks.append(query(st, q))
            if check_symmetry:
                dr_rev_tasks.append(query(st, _reverse_choice_question(q)))

        # 4b. Dialectic Sufficiency (20 cases)
        ds_tasks = [
            query(*make_dialectic_sufficiency(c["peer"], c["query"], c["conclusions"], c["observations"]))
            for c in DIALECTIC_SUFFICIENCY_CASES
        ]

        pa_res, dv_res, pc_res, dr_res, ds_res = await asyncio.gather(
            asyncio.gather(*pa_tasks),
            asyncio.gather(*dv_tasks),
            asyncio.gather(*pc_tasks),
            asyncio.gather(*dr_tasks),
            asyncio.gather(*ds_tasks),
        )

        if check_symmetry:
            pa_rev_res, pc_rev_res, dr_rev_res = await asyncio.gather(
                asyncio.gather(*pa_rev_tasks),
                asyncio.gather(*pc_rev_tasks),
                asyncio.gather(*dr_rev_tasks),
            )
        else:
            pa_rev_res = pc_rev_res = dr_rev_res = []

    def _record_cal(probs: list[float], gold_idx: int) -> tuple[int, int]:
        nonlocal brier_sum, brier_n
        pred = max(range(len(probs)), key=lambda i: probs[i])
        ok = int(pred == gold_idx)
        all_confs.append(probs[pred])
        all_accs.append(ok)
        brier_sum += sum((p - (1.0 if i == gold_idx else 0.0)) ** 2 for i, p in enumerate(probs))
        brier_n += 1
        return pred, ok

    # Score Peer Attribution
    pa_ok = 0
    pa_by_cls: dict[str, list[int]] = {k: [] for k in pa_keys}
    for idx, (c, probs) in enumerate(zip(PEER_ATTRIBUTION_CASES, pa_res)):
        gold = pa_keys.index(c["label"])
        pred, ok = _record_cal(probs, gold)
        pa_ok += ok
        pa_by_cls[c["label"]].append(ok)
        if check_symmetry:
            rev_p = list(reversed(pa_rev_res[idx]))
            pred_rev = max(range(len(rev_p)), key=lambda i: rev_p[i])
            sym_flips += int(pred != pred_rev)
            sym_total += 1
    pa_acc = round(100.0 * pa_ok / len(PEER_ATTRIBUTION_CASES), 1)

    # Score Dream Verification
    dv_ok = 0
    dv_mae_sum = 0.0
    halluc_tp = halluc_tot = supp_tp = supp_tot = 0
    for c, probs in zip(DREAM_VERIFY_CASES, dv_res):
        gold = c["label"]
        pred, ok = _record_cal(probs, gold)
        dv_ok += ok
        exp_val = sum(i * p for i, p in enumerate(probs))
        dv_mae_sum += abs(exp_val - gold)
        if gold <= 1:
            halluc_tot += 1
            if pred <= 1:
                halluc_tp += 1
        else:
            supp_tot += 1
            if pred >= 2:
                supp_tp += 1
    dv_acc = round(100.0 * dv_ok / len(DREAM_VERIFY_CASES), 1)
    dv_halluc_guard = round(100.0 * halluc_tp / max(1, halluc_tot), 1)
    dv_supp_recall = round(100.0 * supp_tp / max(1, supp_tot), 1)
    dv_mae = round(dv_mae_sum / len(DREAM_VERIFY_CASES), 3)

    # Score Peer-Card Impact (binary keep iff pred != "no", where "no" is index 4)
    pc_pos_ok = pc_pos_tot = pc_neg_ok = pc_neg_tot = 0
    no_idx = 4
    for idx, (c, probs) in enumerate(zip(PEER_CARD_IMPACT_CASES, pc_res)):
        pred = max(range(len(probs)), key=lambda i: probs[i])
        pred_keep = pred != no_idx
        p_keep = 1.0 - probs[no_idx]
        y_keep = 1.0 if c["is_pos"] else 0.0
        ok = int(pred_keep == c["is_pos"])
        all_confs.append(p_keep if pred_keep else probs[no_idx])
        all_accs.append(ok)
        brier_sum += 2.0 * ((p_keep - y_keep) ** 2)
        brier_n += 1
        if c["is_pos"]:
            pc_pos_tot += 1
            pc_pos_ok += ok
        else:
            pc_neg_tot += 1
            pc_neg_ok += ok
        if check_symmetry:
            rev_p = list(reversed(pc_rev_res[idx]))
            pred_rev = max(range(len(rev_p)), key=lambda i: rev_p[i])
            sym_flips += int((pred != no_idx) != (pred_rev != no_idx))
            sym_total += 1
    pc_acc = round(100.0 * (pc_pos_ok + pc_neg_ok) / len(PEER_CARD_IMPACT_CASES), 1)
    pc_caught = round(100.0 * pc_pos_ok / max(1, pc_pos_tot), 1)
    pc_skipped = round(100.0 * pc_neg_ok / max(1, pc_neg_tot), 1)

    # Score Dialectic Rank + Sufficiency
    dr_ok = 0
    for idx, ((_, gold_slot), probs) in enumerate(zip(dr_balanced, dr_res)):
        pred, ok = _record_cal(probs, gold_slot)
        dr_ok += ok
        if check_symmetry:
            rev_p = list(reversed(dr_rev_res[idx]))
            pred_rev = max(range(len(rev_p)), key=lambda i: rev_p[i])
            sym_flips += int(pred != pred_rev)
            sym_total += 1
    dr_acc = round(100.0 * dr_ok / len(dr_balanced), 1)

    ds_ok = 0
    for c, probs in zip(DIALECTIC_SUFFICIENCY_CASES, ds_res):
        _, ok = _record_cal(probs, c["label"])
        ds_ok += ok
    ds_acc = round(100.0 * ds_ok / len(DIALECTIC_SUFFICIENCY_CASES), 1)
    dial_mean = round(0.5 * (dr_acc + ds_acc), 1)

    honcho_4area_mean = round((pa_acc + dv_acc + pc_acc + dial_mean) / 4.0, 1)

    result: dict[str, Any] = {
        "benchmark": "Honcho_MultiPeer_HeldOut_v1",
        "endpoint": url,
        "model": model,
        "n_cases": (
            len(PEER_ATTRIBUTION_CASES)
            + len(DREAM_VERIFY_CASES)
            + len(PEER_CARD_IMPACT_CASES)
            + len(DIALECTIC_RANK_CASES)
            + len(DIALECTIC_SUFFICIENCY_CASES)
        ),
        "honcho_4area_mean": honcho_4area_mean,
        "peer_attribution_acc": pa_acc,
        "peer_attribution_by_class": {
            k: round(100.0 * sum(v) / max(1, len(v)), 1) for k, v in pa_by_cls.items()
        },
        "dream_verify_exact_acc": dv_acc,
        "dream_verify_hallucination_guard_recall": dv_halluc_guard,
        "dream_verify_supported_recall": dv_supp_recall,
        "dream_verify_ordinal_mae": dv_mae,
        "peer_card_impact_acc": pc_acc,
        "peer_card_new_facts_caught": pc_caught,
        "peer_card_refreshes_skipped": pc_skipped,
        "dialectic_mean_acc": dial_mean,
        "dialectic_rank_acc": dr_acc,
        "dialectic_sufficiency_acc": ds_acc,
        "calibration_brier": round(brier_sum / max(1, brier_n), 4),
        "calibration_ece_pct": round(100.0 * _compute_ece(all_confs, all_accs), 2),
    }
    if check_symmetry:
        result["choice_symmetry_flip_rate_pct"] = round(100.0 * sym_flips / max(1, sym_total), 2)
        result["choice_symmetry_pairs"] = sym_total
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Held-out 160-case Honcho multi-peer evaluation suite")
    p.add_argument("--base-url", default="http://127.0.0.1:8001")
    p.add_argument("--model", default="glide-2b")
    p.add_argument("--concurrency", type=int, default=12)
    p.add_argument("--check-symmetry", action="store_true", help="Re-query choice tasks reversed to measure flip rate")
    p.add_argument("--api-key-env", default=None, help="Optional env var with Bearer API key")
    p.add_argument("--out-json", required=True)
    args = p.parse_args()

    out = asyncio.run(
        run_eval(
            base_url=args.base_url,
            model=args.model,
            concurrency=args.concurrency,
            check_symmetry=args.check_symmetry,
            api_key_env=args.api_key_env,
        )
    )
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
