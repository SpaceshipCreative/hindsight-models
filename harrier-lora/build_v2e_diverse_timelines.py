#!/usr/bin/env python3
"""
Generate 64 brand-new, 100% fictional, zero-PII diverse multi-session timelines
(`tr65`..`tr128`) strictly disjoint from `ev01..ev16` (held-out eval) and `tr01..tr64`.

Designed specifically to expand real Hindsight + Honcho diversity across:
  - coding_debug       (16 worlds: stacktraces, env vars, SQL/Docker/API bugs, CLI logs)
  - runbook_rfc        (16 worlds: ADRs, postmortems, rollbacks, config/port migrations)
  - behavioral_abstract(16 worlds: implicit working style, habits, decision patterns for dreaming/observations)
  - team_ops           (16 worlds: acronyms, cross-team handoffs, temporal before/after updates)

Every timeline includes 12 realistic queries explicitly mixing:
  - 3 short keyword queries (2-5 words, e.g. "pgvector ef_search value")
  - 3 abstract/implicit observation queries (low lexical overlap — Honcho dream + Hindsight observation)
  - 2 temporal before-vs-after / superseded-state queries
  - 2 causal root-cause queries
  - 2 exact identifier / error-code / port queries
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

NEW_SCENARIOS = [
    # 16 coding_debug worlds
    ("tr65", "coding_debug", "Nikhil Deshmukh", "FlintORM", "Rust/Postgres async ORM debugging (deadlock on advisory locks, sqlx pool timeouts, ERR_POOL_409, migration v19)"),
    ("tr66", "coding_debug", "Astrid Lind", "KiteWorker", "Python Celery/FastAPI worker debugging (memory leak in Pillow workers, OOMKilled exit 137, pydantic v2 validator bug)"),
    ("tr67", "coding_debug", "Owen McAllister", "SpruceUI", "TypeScript/React SSR hydration mismatch (Next.js cache tags, Safari flexbox bug, bundle chunk splitting, Vitest flake)"),
    ("tr68", "coding_debug", "Yara Mansour", "CairnML", "PyTorch DDP & FlashAttention debugging (NCCL watchdog timeout, bf16 NaN in layernorm, DataLoader num_workers shm)"),
    ("tr69", "coding_debug", "Benoit Girard", "LarkProxy", "Go HTTP/3 & gRPC reverse proxy (context.DeadlineExceeded, h2 stream reset, TLS 1.3 cipher mismatch, pprof goroutine leak)"),
    ("tr70", "coding_debug", "Mei-Hua Lin", "AmberSearch", "pgvector + HNSW index tuning (ef_search vs recall, vacuum bloat, halfvec cast error, parallel index build)"),
    ("tr71", "coding_debug", "Tobias Richter", "VektorCAD", "C++/CUDA geometry kernel debugging (warp divergence, illegal memory access 700, CMake ABI flag, Eigen alignment)"),
    ("tr72", "coding_debug", "Keisha Grant", "MarrowCLI", "Node.js CLI & SQLite WAL sync tool (SQLITE_BUSY_SNAPSHOT, ESM dual package hazard, macOS notarization script)"),
    ("tr73", "coding_debug", "Joon-Ho Park", "CobaltMQ", "Kafka/Redpanda consumer lag debugging (rebalance storm, max.poll.interval.ms, Avro schema evolution, DLQ replay)"),
    ("tr74", "coding_debug", "Lucia Fernandez", "BorealETL", "DuckDB + Parquet analytics pipeline (out-of-core spill dir, timestamp UTCtz coercion, S3 multipart retry 503)"),
    ("tr75", "coding_debug", "Alistair Reid", "ThornAuth", "OAuth2/OIDC PKCE & Passkey server (clock skew JWT nbf, SameSite cookie drop, Redis session TTL bug)"),
    ("tr76", "coding_debug", "Rina Patel", "PebbleServe", "vLLM & TEI inference wrapper (KV cache fragmentation, max_num_seqs tuning, tokenizer left-padding mismatch, CUDA graph OOM)"),
    ("tr77", "coding_debug", "Marek Zielinski", "GroveFS", "Linux FUSE & ZFS snapshot daemon (stale NFS filehandle ESTALE, inotify watch limit, ARC cap tuning)"),
    ("tr78", "coding_debug", "Nadine Haddad", "SolisPay", "Java/Kotlin payment ledger (idempotency race condition, HikariCP leak detection, BigDecimal rounding HALF_EVEN)"),
    ("tr79", "coding_debug", "Callum Stewart", "DriftSim", "WebGPU & WASM physics engine (SharedArrayBuffer COOP/COEP headers, float32 determinism drift, Safari shader compile)"),
    ("tr80", "coding_debug", "Sora Nakamura", "KestrelIngest", "ClickHouse & OpenTelemetry collector (Too many parts merge error, batch processor drop, ZSTD level tuning)"),

    # 16 runbook_rfc worlds
    ("tr81", "runbook_rfc", "Elena Popescu", "HarborGrid", "multi-cluster Postgres HA failover runbook (Patroni DCS, etcd quorum loss, split-brain fencing, 192.0.2.80)"),
    ("tr82", "runbook_rfc", "Gareth Hughes", "NorthstarCloud", "zero-downtime TLS & internal CA rotation ADR (Vault PKI intermediate TTL, Envoy SDS reload, mTLS strict cutover)"),
    ("tr83", "runbook_rfc", "Amara Diop", "CinderEdge", "CDN cache-stampede incident postmortem (singleflight coalescing, stale-if-error 300s, origin shield 198.51.100.44)"),
    ("tr84", "runbook_rfc", "Viktor Lindberg", "FjordStorage", "Ceph to NVMe-oF storage migration RFC (PG autoscaler, crush map weight shifts, 25GbE MTU 9000 rollback)"),
    ("tr85", "runbook_rfc", "Priyanka Joshi", "MeridianAI", "GPU cluster Slurm + containerd runbook (MIG profiles, ECC page retirement, NCCL_IB_DISABLE fallback, thermal throttle)"),
    ("tr86", "runbook_rfc", "Rafael Morales", "QuarryOps", "Kubernetes Cilium eBPF upgrade postmortem (kube-proxy replacement, BGP peering flap, DNS conntrack table exhaustion)"),
    ("tr87", "runbook_rfc", "Hannah O'Neill", "GraniteSec", "incident response runbook for compromised CI token (OIDC short-lived creds, artifact provenance SLSA L3, secret scanning)"),
    ("tr88", "runbook_rfc", "Kofi Mensah", "SolsticeNet", "dual-ISP WireGuard & BGP failover ADR (BFD timers, asymmetric routing fix, 203.0.113.20 gateway cutover)"),
    ("tr89", "runbook_rfc", "Clara Berg", "OakhavenData", "data lake Iceberg v2 compaction RFC (manifest rewrite cadence, orphan file GC window, partition evolution)"),
    ("tr90", "runbook_rfc", "Samir Khoury", "LoomCloud", "multi-tenant rate limiter architecture ADR (token bucket vs GCRA, Redis Lua atomicity, noisy-neighbor isolation)"),
    ("tr91", "runbook_rfc", "Talia Cohen", "VanguardOps", "alerting & SLO burn-rate overhaul RFC (multi-window 5m/1h alerts, paging fatigue cut, runbook auto-links)"),
    ("tr92", "runbook_rfc", "Declan Byrne", "RedwoodInfra", "immutable NixOS server fleet runbook (colmena deploys, rollback generation, LUKS TPM unlock, offsite Borg verify)"),
    ("tr93", "runbook_rfc", "Yuki Mori", "BeaconMesh", "observability cost reduction ADR (tail-based trace sampling, Prometheus relabel drops, Loki tiered S3 retention)"),
    ("tr94", "runbook_rfc", "Farid Al-Sayed", "CobaltBank", "disaster recovery game-day postmortem (RPO 60s verification, read-replica promotion lag, DNS TTL 30s pre-warm)"),
    ("tr95", "runbook_rfc", "Signe Holm", "TidewaterCompute", "air-gapped model registry & SBOM runbook (cosign verify, Harbor mirror sync, offline wheelhouse builds)"),
    ("tr96", "runbook_rfc", "Diego Navarro", "AnvilPlatform", "developer preview environment RFC (ephemeral Neon DB branches, PR TTL cleanup, wildcard TLS certs)"),

    # 16 behavioral_abstract worlds (rich implicit preferences, styles, recurring patterns for dreaming/observations!)
    ("tr97", "behavioral_abstract", "Maren Lind", "Personal & Work Coach", "recurring work habits (deep-work mornings before 11am, hates unscheduled calls, prefers written RFCs over slides, terse bullet feedback)"),
    ("tr98", "behavioral_abstract", "Devon Brooks", "Personal & Work Coach", "engineering philosophy (skeptical of premature microservices, always demands reproducible benchmarks before adopting tools, avoids magic ORMs)"),
    ("tr99", "behavioral_abstract", "Nadia Karim", "Personal & Work Coach", "learning & research style (learns best from small toy implementations before papers, keeps handwritten index cards, revisits mistakes weekly)"),
    ("tr100", "behavioral_abstract", "Henrik Olsen", "Personal & Work Coach", "leadership & review patterns (praises public wins, gives critical feedback 1-on-1, prioritizes on-call ergonomics over raw feature velocity)"),
    ("tr101", "behavioral_abstract", "Sofia Reyes", "Personal & Work Coach", "product design instincts (removes settings before adding them, obsesses over keyboard shortcuts, tests on slow 3G connections first)"),
    ("tr102", "behavioral_abstract", "Kwame Boateng", "Personal & Work Coach", "financial & travel habits (always books direct morning flights, prefers carry-on only, tracks recurring subscriptions quarterly, hates surge pricing)"),
    ("tr103", "behavioral_abstract", "Lina Bergqvist", "Personal & Work Coach", "health & training mindset (consistent Zone 2 base over HIIT, prioritizes 8h sleep over early workouts, switches to swimming when knees ache)"),
    ("tr104", "behavioral_abstract", "Arjun Nair", "Personal & Work Coach", "debugging & ops instincts (checks DNS and disk space first, always captures baseline metrics before changing flags, writes postmortems same day)"),
    ("tr105", "behavioral_abstract", "Chloe Dubois", "Personal & Work Coach", "writing & communication style (leads with bottom-line recommendation, dislikes corporate jargon, uses tables for tradeoffs, short paragraphs)"),
    ("tr106", "behavioral_abstract", "Tomas Novak", "Personal & Work Coach", "homelab & privacy values (self-hosts everything feasible, refuses cloud-locked IoT, values silent low-wattage hardware over noisy rack gear)"),
    ("tr107", "behavioral_abstract", "Aisha Okafor", "Personal & Work Coach", "cooking & hosting patterns (preps sauces a day ahead, avoids overly sweet desserts, loves cast-iron and fermentation, tracks guests' allergies)"),
    ("tr108", "behavioral_abstract", "Mateusz Kowal", "Personal & Work Coach", "creative workflow habits (blocks afternoons for sketching, never edits while drafting, archives rejected prototypes for reuse, dislikes meetings on Fridays)"),
    ("tr109", "behavioral_abstract", "Grace Liu", "Personal & Work Coach", "hiring & mentoring habits (favors work-sample pairing over whiteboard trivia, writes onboarding docs for every new hire, encourages saying 'I don't know')"),
    ("tr110", "behavioral_abstract", "Ibrahim Conteh", "Personal & Work Coach", "buying & gear philosophy (buys repairable BIFL tools, checks parts availability first, avoids v1 hardware releases, reads service manuals)"),
    ("tr111", "behavioral_abstract", "Freya Walsh", "Personal & Work Coach", "reading & note-taking style (alternates dense non-fiction with short fiction, summarizes chapters in own words, prunes unused bookmarks monthly)"),
    ("tr112", "behavioral_abstract", "Lucas Rossi", "Personal & Work Coach", "experimentation discipline (changes one variable per ablation, keeps held-out test sets untouched, archives raw JSON artifacts alongside reports)"),

    # 16 team_ops worlds (acronyms, cross-team handoffs, schedules, budgets, superseded decisions)
    ("tr113", "team_ops", "Miriam Vance", "Project Falcon (PF)", "mobile banking launch (PF-API handoff, QA freeze shifts, App Store review rejection, vendor SDK swap)"),
    ("tr114", "team_ops", "Kenji Tanaka", "Operation Cedar (OC)", "regional warehouse move (3PL contract renegotiation, pallet racking delay, cold-storage permit, truck fleet schedule)"),
    ("tr115", "team_ops", "Beatriz Costa", "Atlas Studio (AS)", "annual design summit planning (venue AV vendor swap, keynote speaker travel, catering headcount jump, badge printing)"),
    ("tr116", "team_ops", "Darius Sterling", "Helios Grid (HG)", "substation telemetry rollout (field crew assignments, LoRa gateway firmware, utility compliance signoff, winter access window)"),
    ("tr117", "team_ops", "Noor Al-Mansoor", "Veritas Health (VH)", "clinic EHR migration (HL7 interface testing, nurse training cohorts, cutover weekend shift, legacy archive read-only)"),
    ("tr118", "team_ops", "Callum Fraser", "Boreal Marine (BM)", "autonomous survey vessel trials (hull sensor fairing, coast guard notice, battery pack vendor change, telemetry buoy)"),
    ("tr119", "team_ops", "Zoe Katsaros", "Lantern Publishing (LP)", "fall book catalog launch (offset printer paper shortage, audiobook narrator booking, bookstore promo displays, embargo date)"),
    ("tr120", "team_ops", "Tariq Al-Jamil", "Strata Logistics (SL)", "customs brokerage automation (EDI parser rollout, tariff table updates, broker pilot team, SLA escalation path)"),
    ("tr121", "team_ops", "Ingrid Larsen", "Nordic Bio (NB)", "Phase-1 sample biobank expansion (cryo-tank delivery, barcode LIMS upgrade, audit checklist, backup generator test)"),
    ("tr122", "team_ops", "Mateo Silva", "Pyrite Robotics (PR)", "factory floor pilot deployment (safety cage inspection, PLC Modbus mapping, operator shift training, spare actuator kit)"),
    ("tr123", "team_ops", "Claire Henderson", "Canopy Civic (CC)", "city bike-share expansion (docking station permits, solar panel retrofit, rebalancing van routes, winter maintenance)"),
    ("tr124", "team_ops", "Rohan Verma", "Quasar Media (QM)", "live sports streaming migration (SRT ingest regions, captioning vendor cutover, ad-insertion marker bug, peak load test)"),
    ("tr125", "team_ops", "Eva Novak", "Danube Energy (DE)", "district heating sensor pilot (valve actuator firmware, apartment access notices, heat-loss baseline report, billing API)"),
    ("tr126", "team_ops", "Samuel Osei", "Savanna FinTech (SF)", "agent network POS rollout (NFC terminal firmware, offline queue sync, KYC onboarding limits, regional hub stocking)"),
    ("tr127", "team_ops", "Hannah Lindstrom", "Glacier Outdoors (GO)", "recycled shell jacket production (fabric mill dye lot, seam-tape waterproofing test, Vietnam factory audit, retail launch)"),
    ("tr128", "team_ops", "Victor Hugo", "Pulse Audio (PA)", "studio monitor speaker v2 launch (tweeter waveguide revision, anechoic chamber sweep, FCC certification lab, distributor preorders)"),
]

SYSTEM_PROMPT = """You generate realistic, 100% FICTIONAL multi-session user-assistant timelines for testing a long-term AI memory system (Hindsight + Honcho).

STRICT RULES:
1. Everything must be 100% FICTIONAL (zero real personal data; only RFC 5737 test IPs 192.0.2.x / 198.51.100.x / 203.0.113.x and .internal/.example domains).
2. Produce EXACTLY 6 chronological sessions spanning 6-14 months between 2025-01 and 2026-10.
3. Each session must be a realistic, dense 4-6 turn User/Assistant exchange (~150-220 words) appropriate to the domain:
   - For coding_debug: include realistic error codes, flags, function/config names, ports, SQL/CLI snippets, and bug fixes.
   - For runbook_rfc: include concrete architecture tradeoffs, incident timelines, rollback criteria, and config migrations.
   - For behavioral_abstract: show concrete episodes that reveal consistent implicit preferences, communication styles, habits, and decision principles WITHOUT stating them only as a single bullet list.
   - For team_ops: include project acronyms, stakeholder handoffs, revised budgets/dates, and vendor switches.
4. Across the 6 sessions, MUST include:
   - At least 2 SUPERSEDING UPDATES (something set in Session 1-2 explicitly changed in Session 4-6).
   - At least 1 CAUSAL CHAIN (symptom -> root cause -> permanent fix).
   - At least 1 ENTITY ALIAS or ACRONYM.
   - At least 2 RECURRING IMPLICIT PATTERNS / PREFERENCES across >=3 sessions.
5. Generate EXACTLY 12 realistic recall queries following this EXACT distribution:
   - 3 "keyword" queries: realistic SHORT 2-5 word search queries (e.g., "pgvector ef_search setting", "Patroni failover IP", "PF-API QA freeze date")
   - 3 "observation" queries: abstract/implicit behavioral, preference, or cross-session synthesis queries with LOW lexical overlap to raw turns (e.g., "How should I format technical updates for her?", "What is his usual instinct when an upgrade regresses?")
   - 2 "current_state" queries: asking about updated/superseded values (answer reflects latest state)
   - 2 "temporal" queries: asking what happened in a specific month/year or BEFORE a change
   - 2 "causal" queries: asking WHY something failed or what triggered a decision

Return ONLY valid JSON matching this schema:
{
  "sessions": [
    {
      "session_idx": 1,
      "timestamp": "2025-02-10T14:00:00Z",
      "context": "short context tag",
      "content": "User: ...\nAssistant: ...\nUser: ...\nAssistant: ..."
    }
  ],
  "queries": [
    {
      "query": "natural or short keyword query",
      "query_type": "keyword|observation|current_state|temporal|causal",
      "expected_answer": "concise factual answer string",
      "source_sessions": [1, 4],
      "key_terms": ["term1", "term2"]
    }
  ]
}"""


def call_llm(llm_url: str, model: str, scenario: tuple[str, str, str, str, str], max_retries: int = 5) -> dict[str, Any]:
    tid, domain, persona, org, desc = scenario
    user_msg = (
        f"Timeline ID: {tid}\n"
        f"Domain: {domain}\n"
        f"Primary Persona: {persona}\n"
        f"Project / Org: {org}\n"
        f"Setting & Details: {desc}\n\n"
        "Generate the 6 chronological sessions and 12 recall queries as strict valid JSON."
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.72,
        "max_tokens": 6144,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }
    url = llm_url.rstrip("/") + "/chat/completions"
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            txt = data["choices"][0]["message"]["content"].strip()
            if txt.startswith("```"):
                txt = re.sub(r"^```(?:json)?\s*", "", txt)
                txt = re.sub(r"\s*```$", "", txt)
            s0, s1 = txt.find("{"), txt.rfind("}")
            if s0 >= 0 and s1 > s0:
                txt = txt[s0 : s1 + 1]
            parsed = json.loads(txt, strict=False)
            sessions = parsed.get("sessions", [])
            queries = parsed.get("queries", [])
            if len(sessions) != 6 or len(queries) < 10:
                raise ValueError(f"Bad counts: {len(sessions)} sessions, {len(queries)} queries")
            for i, s in enumerate(sessions, 1):
                s["session_idx"] = i
                s["document_id"] = f"{tid}_s{i:02d}"
                if not s.get("content") or len(s["content"]) < 100:
                    raise ValueError(f"Session {i} too short")
                ts = str(s.get("timestamp", "")).strip()
                if not re.match(r"^\d{4}-\d{2}-\d{2}", ts):
                    raise ValueError(f"Bad timestamp: {ts}")
                if "T" not in ts:
                    ts = ts + "T12:00:00Z"
                elif not ts.endswith("Z") and "+" not in ts:
                    ts = ts + "Z"
                s["timestamp"] = ts
            return {
                "timeline_id": tid,
                "domain": domain,
                "persona": persona,
                "org": org,
                "sessions": sessions,
                "queries": queries,
            }
        except Exception as e:
            last_err = e
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed {tid}: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--llm-url", default="http://127.0.0.1:30000/v1")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--concurrency", type=int, default=6)
    args = ap.parse_args()

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        with out_path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    existing[rec["timeline_id"]] = rec
    todo = [sc for sc in NEW_SCENARIOS if sc[0] not in existing]
    print(f"[v2e-gen] total={len(NEW_SCENARIOS)}, cached={len(existing)}, todo={len(todo)}", flush=True)
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = {ex.submit(call_llm, args.llm_url, args.model, sc): sc[0] for sc in todo}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            existing[rec["timeline_id"]] = rec
            done += 1
            with out_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if done % 4 == 0 or done == len(todo):
                print(f"  [v2e-gen] {done}/{len(todo)} done ({time.time()-t0:.1f}s)", flush=True)
    ordered = [existing[sc[0]] for sc in NEW_SCENARIOS if sc[0] in existing]
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in ordered:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(
        f"[v2e-gen] SAVED {len(ordered)} timelines, {sum(len(r['sessions']) for r in ordered)} sessions, "
        f"{sum(len(r['queries']) for r in ordered)} queries -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
