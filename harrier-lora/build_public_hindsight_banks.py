#!/usr/bin/env python3
"""
Generate 100% fictional, zero-PII multi-session timelines and ingest them through
a live Hindsight server into two strictly isolated public banks:
  - harrier-public-eval   (16 timelines x 6 sessions = 96 sessions, HELD OUT)
  - harrier-public-train  (64 timelines x 6 sessions = 384 sessions, DISJOINT)

Safety guarantees:
  1. Never reads, modifies, or queries any existing bank on the Hindsight server.
     Hard allowlist: ALLOWED_BANKS = {"harrier-public-eval", "harrier-public-train"}.
  2. All generated episodes use completely fictional personas, companies, projects,
     and RFC 5737 test IPs (192.0.2.x / 198.51.100.x / 203.0.113.x) / .internal hosts.
  3. Zero overlap with external benchmarks (NanoBEIR, SCIDOCS, MTEB, BEAM, LMEB, LongEmbed).

Subcommands:
  generate --out-dir DIR --llm-url http://127.0.0.1:30000/v1 --model thinkingmachines/Inkling-2-Mini
  ingest   --in-dir DIR --hindsight-url http://127.0.0.1:9000 --env-file /opt/hindsight/.env
  export   --in-dir DIR --out-dir DIR --pg-cmd ~/pgq.sh
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

ALLOWED_BANKS = frozenset({"harrier-public-eval", "harrier-public-train"})

# 16 completely fictional worlds for HELD-OUT EVAL (8 domains x 2)
EVAL_SCENARIOS = [
    ("ev01", "homelab_infra", "Maren Solberg", "AtlasLab", "self-hosted GPU/monitoring cluster (lab-mon-01, 192.0.2.14, Prometheus, ZFS pools, WireGuard mesh, container upgrades)"),
    ("ev02", "homelab_infra", "Henrik Lindqvist", "FjordNet", "home automation & NAS lab (nas-core-02, 192.0.2.42, HomeAssistant, TrueNAS, Frigate NVR, UPS failover)"),
    ("ev03", "backend_eng", "Devon Sato", "KestrelDB", "distributed SQL query engine (KDB, gRPC router, WAL compaction, read replicas, latency regressions)"),
    ("ev04", "backend_eng", "Camille Moreau", "BramblePay", "event-driven billing service (ledger-api, Kafka partitions, idempotency keys, webhook retries, Postgres partitioning)"),
    ("ev05", "ml_research", "Priya Nair", "CinderAI", "embedding & reranker training lab (LoRA sweeps, hard-negative mining, FP8/NVFP4 quantization, eval decontamination)"),
    ("ev06", "ml_research", "Lucas Almeida", "Vespera Robotics", "vision-language navigation stack (sim-to-real transfer, LiDAR calibration, TensorRT export, edge Jetson thermals)"),
    ("ev07", "project_ops", "Tomasz Kowalski", "Hearthstone Renovations", "historic library restoration project (structural timber, HVAC retrofit, subcontractors, permit deadlines, budget shifts)"),
    ("ev08", "project_ops", "Amina Mensah", "Solstice Solar Co-op", "community microgrid rollout (inverter vendors, battery storage permits, site surveys, utility interconnection)"),
    ("ev09", "sre_security", "Nadia Okafor", "VanguardEdge", "edge WAF & zero-trust gateway (mTLS cert rotation, CVE-2025-99412 fictional patch, BGP failover, alert tuning)"),
    ("ev10", "sre_security", "Gideon Park", "CobaltVault", "secrets management & CI runner fleet (HSM failover, OIDC tokens, ephemeral build VMs, supply-chain signing)"),
    ("ev11", "bio_clinical", "Dr. Elena Ruiz", "Pelican Genomics", "wet-lab RNA sequencing workflow (NovaSeq runs, -80C freezer monitoring, reagent lot swaps, LIMS pipeline)"),
    ("ev12", "bio_clinical", "Dr. Samuel Boateng", "Tidewater Marine Lab", "coastal coral microbiome study (water salinity sensors, PCR primers, dive site logs, sample cold-chain)"),
    ("ev13", "creative_prod", "Owen Gallagher", "Lanternworks Studio", "indie 3D adventure game production (Vulkan shader pipeline, voice recording sessions, dialogue trees, QA triage)"),
    ("ev14", "creative_prod", "Yuki Takahashi", "Kumo Audio", "podcast & documentary post-production (Dolby Atmos mixes, archival licensing, studio mic chains, release schedule)"),
    ("ev15", "personal_ops", "Claire Beaumont", "Personal Assistant", "multi-month personal workflow (marathon training, dietary changes, Kyoto/Lisbon trip planning, cycling gear, reading goals)"),
    ("ev16", "personal_ops", "Mateo Delgado", "Personal Assistant", "multi-month personal workflow (woodworking shop build, espresso setup upgrades, Spanish tutor schedule, dog training, tax prep)"),
]

# 64 completely disjoint fictional worlds for TRAIN (8 domains x 8)
TRAIN_SCENARIOS = [
    # Homelab / Infra (8)
    ("tr01", "homelab_infra", "Soren Halvorsen", "BorealRack", "Proxmox cluster (pve-node-01..03, 198.51.100.10, Ceph OSD swaps, VLAN 40 migration, PBS backups)"),
    ("tr02", "homelab_infra", "Tessa Lindholm", "CedarCloud", "Kubernetes homelab (k3s-edge, 198.51.100.22, MetalLB, Longhorn storage, Traefik TLS certs)"),
    ("tr03", "homelab_infra", "Rohan Kulkarni", "MonsoonLab", "local LLM inference rig (dual GPU box, vLLM ports, Ollama fallback, Grafana alerts, fan curves)"),
    ("tr04", "homelab_infra", "Freya Brennan", "SkyeMesh", "multi-site Tailscale & OPNsense lab (203.0.113.15, Pi-hole DNS, Unbound overrides, Fiber failover)"),
    ("tr05", "homelab_infra", "Kieran Doyle", "ThistleNAS", "media & photo archive server (Immich ML worker, Jellyfin transcode GPU, mergerfs + SnapRAID)"),
    ("tr06", "homelab_infra", "Linnea Bergstrom", "GlacierNet", "NixOS fleet management (flake inputs, remote builders, BorgBackup repos, sops-nix keys)"),
    ("tr07", "homelab_infra", "Darius Novak", "CopperRack", "observability & log stack (VictoriaMetrics, Loki retention, OpenTelemetry collectors, alertmanager)"),
    ("tr08", "homelab_infra", "Mina Choi", "BanyanBox", "self-hosted dev forge (Forgejo, Woodpecker CI, MinIO artifacts, Caddy reverse proxy)"),
    # Backend Engineering (8)
    ("tr09", "backend_eng", "Arjun Mehta", "QuarrySearch", "hybrid vector + BM25 search API (Rust index daemon, HNSW ef_search tuning, shard rebalancing)"),
    ("tr10", "backend_eng", "Hannah Lindner", "LoomQueue", "multi-tenant job scheduler (Go workers, Redis Streams, dead-letter replay, rate-limit buckets)"),
    ("tr11", "backend_eng", "Cedric Laurent", "TrellisGraph", "knowledge graph backend (Postgres pgvector, adjacency caching, batch upsert deadlocks, schema v4)"),
    ("tr12", "backend_eng", "Beatriz Silva", "HarborSync", "offline-first mobile sync engine (CRDT deltas, SQLite WAL, conflict resolution, websocket heartbeats)"),
    ("tr13", "backend_eng", "Tariq Hassan", "MeridianAuth", "SSO & passkey identity platform (WebAuthn, JWT key rotation, SCIM provisioning, tenant isolation)"),
    ("tr14", "backend_eng", "Chloe Bennett", "PebbleStream", "real-time telemetry ingestion (ClickHouse tables, Kafka Avro schemas, backpressure shedding)"),
    ("tr15", "backend_eng", "Victor Petrov", "AnvilBuild", "remote build cache service (gRPC CAS, zstd compression, S3 tiering, eviction heuristics)"),
    ("tr16", "backend_eng", "Keiko Watanabe", "SaffronCart", "inventory & checkout microservice (optimistic locking, Stripe sandbox webhooks, promo rules)"),
    # ML Research & Eval (8)
    ("tr17", "ml_research", "Ananya Rao", "PyriteLabs", "long-context retrieval models (RoPE scaling, 32K needle evals, contrastive batch size scaling)"),
    ("tr18", "ml_research", "Jonas Weber", "StrataML", "tabular + text foundation models (feature pipelines, temporal validation splits, calibration curves)"),
    ("tr19", "ml_research", "Fatima Al-Mansoor", "MirageSpeech", "low-latency ASR & TTS pipeline (Whisper distillation, VAD thresholds, streaming chunk overlap)"),
    ("tr20", "ml_research", "Declan Murphy", "BrambleVision", "document OCR & layout parser (table extraction, synthetic PDF rendering, bbox IoU metrics)"),
    ("tr21", "ml_research", "Mei-Ling Zhou", "QuasarAgents", "tool-using coding agent evals (sandbox timeouts, trajectory filtering, reward hacking checks)"),
    ("tr22", "ml_research", "Rafael Costa", "LindenBioAI", "protein folding & docking sweeps (ESM embeddings, GPU memory profiling, MSA caching)"),
    ("tr23", "ml_research", "Zoe Papadopoulos", "HeliosRAG", "cross-encoder reranker distillation (listwise KL loss, latency budgets, score normalization)"),
    ("tr24", "ml_research", "Elias Lind", "NordicNLP", "multilingual & English filtering pipeline (MinHash dedup, perplexity cutoffs, domain mixtures)"),
    # Project Ops & Engineering Management (8)
    ("tr25", "project_ops", "Miriam Goldstein", "Oakhaven Civic Center", "municipal theater acoustic remodel (baffle fabrication, rigging inspection, lighting console swap)"),
    ("tr26", "project_ops", "Kwame Asante", "Redwood Freight", "warehouse automation rollout (barcode scanners, conveyor PLC firmware, shift training)"),
    ("tr27", "project_ops", "Sofia Castellanos", "Marigold Roasters", "coffee roastery expansion (Loring roaster venting, green bean contracts, packaging line)"),
    ("tr28", "project_ops", "Callum Fraser", "Highland Ferry Co", "electric ferry charging dock (shore power transformers, marine cabling, winter ice schedule)"),
    ("tr29", "project_ops", "Noor Al-Khaled", "Crescent Botanical", "greenhouse climate retrofit (drip irrigation valves, CO2 sensors, shade cloth motors)"),
    ("tr30", "project_ops", "petra Horvath", "Danube Press", "bookbindery equipment upgrade (offset press rollers, paper mill suppliers, ISBN catalog)"),
    ("tr31", "project_ops", "Liam O'Connor", "Bayside Marina", "floating dock replacement (pile driving permits, utility pedestals, slip assignments)"),
    ("tr32", "project_ops", "Hana Novakova", "Summit Trail Crew", "backcountry footbridge rebuild (helicopter sling loads, cedar decking, seasonal closures)"),
    # SRE & Security (8)
    ("tr33", "sre_security", "Ibrahim Diallo", "IroncladDNS", "authoritative anycast DNS fleet (DNSSEC KSK rollover, BGP route leaks, DDoS scrubbers)"),
    ("tr34", "sre_security", "Rachel Kim", "SentinelMesh", "service mesh & egress proxy (Envoy upgrades, SPIFFE identities, canary rollback criteria)"),
    ("tr35", "sre_security", "Bram Van Der Berg", "WindmillCloud", "multi-region disaster recovery drills (RPO/RTO targets, Patroni failover, DNS TTL cuts)"),
    ("tr36", "sre_security", "Sonia Patel", "PrismSOC", "detection engineering & SIEM rules (Sigma rules, false-positive suppression, incident playbooks)"),
    ("tr37", "sre_security", "Owen Morales", "KeystoneIAM", "cloud IAM & Terraform drift audits (SCP guardrails, break-glass roles, KMS key policies)"),
    ("tr38", "sre_security", "Ingrid Solheim", "FjordSec", "application pentest remediation (SSRF fixes, CSP headers, dependency SBOM gates)"),
    ("tr39", "sre_security", "Malik Brooks", "PulseCDN", "cache invalidation & edge workers (stale-while-revalidate bugs, origin shield routing)"),
    ("tr40", "sre_security", "Chiara Conti", "VeritasAudit", "SOC2 & ISO27001 readiness automation (evidence collectors, access reviews, vendor risk)"),
    # Science & Lab Operations (8)
    ("tr41", "bio_clinical", "Dr. Kenji Sato", "Aether Materials", "solid-state battery electrolyte testing (coin cells, impedance spectroscopy, glovebox O2 ppm)"),
    ("tr42", "bio_clinical", "Dr. Marta Zielinska", "Vistula Optics", "fiber-optic interferometer calibration (laser lock loops, vibration table, thermal drift)"),
    ("tr43", "bio_clinical", "Dr. Yusuf Demir", "Anatolia GeoLab", "seismic sensor array deployment (solar batteries, LoRa telemetry, station GPS clock drift)"),
    ("tr44", "bio_clinical", "Dr. Grace Adeyemi", "Savanna AgroTech", "drought-resistant sorghum field trials (soil moisture probes, plot randomization, yield assays)"),
    ("tr45", "bio_clinical", "Dr. Henrik Holm", "Borealis Astro", "radio telescope correlator upgrade (FPGA boards, cryo-LNA temps, RFI notch filters)"),
    ("tr46", "bio_clinical", "Dr. Valerie Chen", "Cascade HydroLab", "watershed nitrate sensor network (autosamplers, turbidity calibration, storm surge logs)"),
    ("tr47", "bio_clinical", "Dr. Mateo Vargas", "Andes Proteomics", "mass spectrometry workflow (LC column changes, Orbitrap tuning, buffer batch QC)"),
    ("tr48", "bio_clinical", "Dr. Fiona Campbell", "Caledonia Mycology", "fungal bioreactor fermentation runs (pH probes, dissolved oxygen loops, sterilization logs)"),
    # Creative & Media Production (8)
    ("tr49", "creative_prod", "Theo Papadakis", "Sunburst Animation", "2D animated short film pipeline (rigging revisions, color script lock, render farm queue)"),
    ("tr50", "creative_prod", "Aisha Bello", "Griot Interactive", "branching narrative RPG (quest state machine, localization strings, playtest telemetry)"),
    ("tr51", "creative_prod", "Sander De Vries", "Canal Sound", "modular synth sample library (tape saturation chain, multisample velocity layers, NKI patches)"),
    ("tr52", "creative_prod", "Clara Lind", "Paperwing Press", "illustrated field guide production (CMYK press proofs, botanical artists, index errata)"),
    ("tr53", "creative_prod", "Dante Rossi", "Vespa Films", "independent feature film editing (DaVinci Resolve LUTs, Foley sessions, festival deliverables)"),
    ("tr54", "creative_prod", "Nadia Benali", "Atlas Cartography", "hand-crafted relief map series (DEM hillshading, typography hierarchy, screenprint inks)"),
    ("tr55", "creative_prod", "Samira Haddad", "Loom & Clay", "ceramic exhibition curation (kiln firing schedules, glaze tests, gallery plinth dimensions)"),
    ("tr56", "creative_prod", "Gavin MacLeod", "Tartan Tabletop", "board game manufacturing run (die-cut punchboards, rulebook FAQ, ocean freight booking)"),
    # Personal Assistant & Life Ops (8)
    ("tr57", "personal_ops", "Nora Lindstrom", "Personal Assistant", "triathlon season prep, apartment lease renewal, sourdough starter schedule, Oslo family visit"),
    ("tr58", "personal_ops", "Julian Mercer", "Personal Assistant", "home darkroom build, vintage lens repairs, guitar lessons, Portugal hiking itinerary"),
    ("tr59", "personal_ops", "Leila Mansouri", "Personal Assistant", "balcony vegetable garden, allergy-friendly meal prep, French book club, electric bike maintenance"),
    ("tr60", "personal_ops", "Caleb Foster", "Personal Assistant", "amateur radio license study, sailing club races, solar camping setup, knee rehab physical therapy"),
    ("tr61", "personal_ops", "Isabella Romano", "Personal Assistant", "ceramic wheel classes, cat vet schedule, Sicilian cookbook project, home office ergonomics"),
    ("tr62", "personal_ops", "Daniel Osei", "Personal Assistant", "chess tournament prep, backyard smoker recipes, mechanical keyboard builds, Montreal conference"),
    ("tr63", "personal_ops", "Eva Johansson", "Personal Assistant", "cross-country ski waxing, cabin roof repairs, Swedish genealogy notes, piano tuning schedule"),
    ("tr64", "personal_ops", "Noah Alvarez", "Personal Assistant", "reef aquarium water chemistry, gravel bike build, Spanish film club, half-marathon pacing"),
]

SYSTEM_PROMPT = """You generate realistic, 100% FICTIONAL multi-session user-assistant conversation timelines for testing a long-term memory system.

STRICT RULES:
1. Everything must be 100% FICTIONAL (zero real personal data, zero real private IPs/emails/passwords; use only RFC 5737 test IPs like 192.0.2.x, 198.51.100.x, 203.0.113.x and .internal/.example domains).
2. Produce EXACTLY 6 chronological sessions spanning 6-14 months between 2025-01 and 2026-09.
3. Each session must be a realistic, dense 4-6 turn User/Assistant exchange (~150-240 words) containing concrete facts: specific ports/versions/dates/budgets/measurements/people/acronyms/error codes.
4. Across the 6 sessions, you MUST include ALL of these memory phenomena:
   - At least 2 SUPERSEDING UPDATES (a value/port/plan/preference set in Session 1-2 is explicitly changed or replaced in Session 4-6).
   - At least 1 CAUSAL CHAIN (a problem/bug/delay in one session -> root cause diagnosed -> fix applied in a later session).
   - At least 1 ENTITY ALIAS or ACRONYM (e.g., full project/person name in Session 1, short acronym/nickname in later sessions).
   - At least 2 RECURRING PATTERNS / PREFERENCES across multiple sessions (so a memory consolidator can synthesize a high-level observation).
5. Also generate EXACTLY 12 realistic Hindsight recall queries covering:
   - 3 current-state queries (asking about updated/superseded values — answer must reflect the latest state!)
   - 2 historical/temporal queries (asking what happened in a specific month/year or BEFORE a change)
   - 2 causal queries (asking WHY something failed or what triggered a change)
   - 2 entity-alias or identifier queries (using the acronym/nickname or asking for exact port/error/version)
   - 3 cross-session synthesis / observation queries (asking about recurring patterns, preferences, or multi-session habits)

Return ONLY valid JSON matching this exact schema (no markdown fences, no commentary):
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
      "query": "natural user recall query",
      "query_type": "current_state|temporal|causal|entity_exact|observation",
      "expected_answer": "concise factual answer string",
      "source_sessions": [1, 4],
      "key_terms": ["term1", "term2"]
    }
  ]
}"""


def call_llm(llm_url: str, model: str, scenario: tuple[str, str, str, str, str], max_retries: int = 4) -> dict[str, Any]:
    tid, domain, persona, org, desc = scenario
    user_msg = (
        f"Timeline ID: {tid}\n"
        f"Domain: {domain}\n"
        f"Primary Persona: {persona}\n"
        f"Project / Org: {org}\n"
        f"Setting & Technical Details: {desc}\n\n"
        "Generate the 6 chronological sessions and 12 recall queries as strict valid JSON."
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.7,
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
            # Strip accidental markdown fences
            if txt.startswith("```"):
                txt = re.sub(r"^```(?:json)?\s*", "", txt)
                txt = re.sub(r"\s*```$", "", txt)
            # Extract outermost JSON object if needed
            start = txt.find("{")
            end = txt.rfind("}")
            if start >= 0 and end > start:
                txt = txt[start : end + 1]
            parsed = json.loads(txt, strict=False)
            sessions = parsed.get("sessions", [])
            queries = parsed.get("queries", [])
            if len(sessions) != 6 or len(queries) < 10:
                raise ValueError(f"Bad counts: {len(sessions)} sessions, {len(queries)} queries")
            # Normalize timestamps and session indices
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
    raise RuntimeError(f"Failed {tid} after {max_retries} attempts: {last_err}")


def cmd_generate(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = []
    if args.split in ("all", "eval"):
        splits.append(("eval", EVAL_SCENARIOS, out_dir / "public_eval_timelines.jsonl"))
    if args.split in ("all", "train"):
        splits.append(("train", TRAIN_SCENARIOS, out_dir / "public_train_timelines.jsonl"))

    for split_name, scenarios, out_path in splits:
        existing: dict[str, dict[str, Any]] = {}
        if out_path.exists():
            for line in out_path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    existing[rec["timeline_id"]] = rec
        todo = [sc for sc in scenarios if sc[0] not in existing]
        print(f"[generate:{split_name}] total={len(scenarios)}, cached={len(existing)}, todo={len(todo)}", flush=True)
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = {ex.submit(call_llm, args.llm_url, args.model, sc): sc[0] for sc in todo}
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                tid = futs[fut]
                rec = fut.result()
                existing[tid] = rec
                done += 1
                with out_path.open("a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if done % 4 == 0 or done == len(todo):
                    print(f"  [{split_name}] {done}/{len(todo)} done ({time.time()-t0:.1f}s)", flush=True)
        # Rewrite sorted deterministically
        ordered = [existing[sc[0]] for sc in scenarios if sc[0] in existing]
        with out_path.open("w") as f:
            for rec in ordered:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n_sess = sum(len(r["sessions"]) for r in ordered)
        n_q = sum(len(r["queries"]) for r in ordered)
        print(f"[generate:{split_name}] SAVED {len(ordered)} timelines, {n_sess} sessions, {n_q} queries -> {out_path}", flush=True)


def read_tenant_token(env_file: str) -> str:
    with open(env_file) as f:
        for line in f:
            line = line.strip()
            if line.startswith("HINDSIGHT_API_TENANT_API_KEY="):
                return line.split("=", 1)[1].strip().strip("\"'")
    return ""


def hindsight_req(base_url: str, token: str, method: str, path: str, body: dict | None = None, timeout: int = 300) -> tuple[int, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    r = urllib.request.Request(base_url.rstrip("/") + path, data=data, method=method, headers=headers)
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return resp.status, (json.loads(raw) if raw.strip() else {})


def ingest_one_bank(
    base_url: str,
    token: str,
    bank_id: str,
    bank_name: str,
    timelines_path: Path,
    reset: bool,
    concurrency: int,
) -> None:
    if bank_id not in ALLOWED_BANKS:
        raise ValueError(f"REFUSED: bank_id={bank_id!r} not in ALLOWED_BANKS={sorted(ALLOWED_BANKS)}")

    if reset:
        try:
            st, _ = hindsight_req(base_url, token, "DELETE", f"/v1/default/banks/{bank_id}")
            print(f"[ingest:{bank_id}] Reset existing public bank (HTTP {st})", flush=True)
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise

    st, res = hindsight_req(
        base_url,
        token,
        "PUT",
        f"/v1/default/banks/{bank_id}",
        {"name": bank_name, "enable_observations": True},
    )
    print(f"[ingest:{bank_id}] Created/configured bank (HTTP {st}): {res.get('bank_id')}", flush=True)

    timelines = [json.loads(l) for l in timelines_path.read_text().splitlines() if l.strip()]
    # Retain each timeline's 6 sessions IN CHRONOLOGICAL ORDER (different timelines can run in parallel)
    def retain_timeline(tl: dict[str, Any]) -> tuple[str, int, float]:
        t0 = time.time()
        tid = tl["timeline_id"]
        for sess in sorted(tl["sessions"], key=lambda x: x["session_idx"]):
            payload = {
                "items": [{
                    "content": sess["content"],
                    "timestamp": sess["timestamp"],
                    "context": f"{tl['org']} ({tl['domain']}): {sess.get('context', '')}",
                    "document_id": sess["document_id"],
                }],
                "async": False,
            }
            for attempt in range(1, 4):
                try:
                    hindsight_req(base_url, token, "POST", f"/v1/default/banks/{bank_id}/memories", payload, timeout=300)
                    break
                except Exception as e:
                    if attempt == 3:
                        raise RuntimeError(f"Retain failed for {sess['document_id']}: {e}") from e
                    time.sleep(2 * attempt)
        return tid, len(tl["sessions"]), time.time() - t0

    t_start = time.time()
    done_tl = 0
    done_sess = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(retain_timeline, tl) for tl in timelines]
        for fut in concurrent.futures.as_completed(futs):
            tid, ns, dt = fut.result()
            done_tl += 1
            done_sess += ns
            if done_tl % 4 == 0 or done_tl == len(timelines):
                print(
                    f"  [ingest:{bank_id}] {done_tl}/{len(timelines)} timelines ({done_sess} sessions) "
                    f"elapsed={time.time()-t_start:.1f}s (last {tid}: {dt:.1f}s)",
                    flush=True,
                )

    # Trigger consolidation and poll until completed
    print(f"[ingest:{bank_id}] Triggering Hindsight consolidation...", flush=True)
    st, cres = hindsight_req(base_url, token, "POST", f"/v1/default/banks/{bank_id}/consolidate", {})
    print(f"[ingest:{bank_id}] Consolidate response (HTTP {st}): {cres}", flush=True)
    op_id = cres.get("operation_id")
    if op_id:
        for i in range(180):
            time.sleep(5)
            _, ops = hindsight_req(base_url, token, "GET", f"/v1/default/banks/{bank_id}/operations")
            op_list = ops.get("operations", ops) if isinstance(ops, dict) else ops
            match = [o for o in op_list if o.get("operation_id") == op_id or o.get("id") == op_id]
            if match:
                status = match[0].get("status", "")
                if i % 6 == 0 or status in ("completed", "failed", "error"):
                    print(f"  [consolidate:{bank_id}] op={op_id} status={status}", flush=True)
                if status in ("completed", "failed", "error"):
                    break
            else:
                # If no pending ops remain, stop
                pending = [o for o in op_list if o.get("status") in ("pending", "running", "in_progress")]
                if not pending:
                    print(f"  [consolidate:{bank_id}] no pending operations left", flush=True)
                    break


def cmd_ingest(args: argparse.Namespace) -> None:
    token = read_tenant_token(args.env_file) if args.env_file else ""
    in_dir = Path(args.in_dir)
    if args.split in ("all", "eval"):
        ingest_one_bank(
            args.hindsight_url,
            token,
            "harrier-public-eval",
            "Harrier v2 Public Benchmark Eval (Zero-PII)",
            in_dir / "public_eval_timelines.jsonl",
            reset=args.reset,
            concurrency=args.concurrency,
        )
    if args.split in ("all", "train"):
        ingest_one_bank(
            args.hindsight_url,
            token,
            "harrier-public-train",
            "Harrier v2 Public Training Bank (Zero-PII)",
            in_dir / "public_train_timelines.jsonl",
            reset=args.reset,
            concurrency=args.concurrency,
        )


def format_readable_date(iso_str: str | None) -> str | None:
    if not iso_str:
        return None
    # Postgres timestamptz like "2025-03-14 00:00:00+00" or ISO
    s = iso_str.strip().replace(" ", "T")
    if s.endswith("+00"):
        s = s + ":00"
    elif s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        return dt.strftime("%B %Y")
    except Exception:
        return None


def reconstruct_embedding_text(unit: dict[str, Any]) -> str:
    """Exact mirror of hindsight_api.engine.retain.embedding_processing.augment_texts_with_dates
    (observations use plain text; world/experience add date + sorted unique entities)."""
    text = unit["text"]
    if unit["fact_type"] == "observation":
        return text
    start = unit.get("occurred_start") or unit.get("mentioned_at")
    end = unit.get("occurred_end")
    start_str = format_readable_date(start)
    end_str = format_readable_date(end)
    if start_str is not None:
        if end and end != unit.get("occurred_start") and end_str and end_str != start_str:
            aug = f"{text} (happened from {start_str} to {end_str})"
        else:
            aug = f"{text} (happened in {start_str})"
    else:
        aug = text
    ents = sorted({e for e in (unit.get("entities") or []) if e})
    if ents:
        aug = f"{aug} [{', '.join(ents)}]"
    return aug


def run_pg_json(pg_cmd: str, sql: str) -> list[dict[str, Any]]:
    wrapped = f"SELECT COALESCE(json_agg(t), '[]'::json) FROM ({sql}) t;"
    res = subprocess.run([os.path.expanduser(pg_cmd), wrapped], capture_output=True, text=True, check=True)
    raw = res.stdout
    start = raw.find("[")
    end = raw.rfind("]")
    if start >= 0 and end > start:
        return json.loads(raw[start : end + 1])
    raise RuntimeError(f"Could not parse JSON from pgq.sh output:\n{raw[:500]}\nSTDERR:{res.stderr[:500]}")


def export_one_bank(pg_cmd: str, bank_id: str, timelines_path: Path, out_path: Path) -> None:
    if bank_id not in ALLOWED_BANKS:
        raise ValueError(f"REFUSED: bank_id={bank_id!r} not in ALLOWED_BANKS")

    units_sql = f"""
        SELECT
            mu.id::text AS id,
            mu.document_id,
            mu.fact_type,
            mu.text,
            mu.context,
            mu.occurred_start::text AS occurred_start,
            mu.occurred_end::text AS occurred_end,
            mu.mentioned_at::text AS mentioned_at,
            mu.proof_count,
            COALESCE(
                (SELECT array_agg(DISTINCT u::text) FROM unnest(mu.source_memory_ids) AS u),
                ARRAY[]::text[]
            ) AS source_memory_ids,
            COALESCE(
                (SELECT array_agg(DISTINCT e.canonical_name ORDER BY e.canonical_name)
                 FROM unit_entities ue
                 JOIN entities e ON e.id = ue.entity_id
                 WHERE ue.unit_id = mu.id AND e.bank_id = '{bank_id}'),
                ARRAY[]::text[]
            ) AS entities
        FROM memory_units mu
        WHERE mu.bank_id = '{bank_id}'
        ORDER BY mu.created_at, mu.id
    """
    links_sql = f"""
        SELECT
            ml.from_unit_id::text AS from_unit_id,
            ml.to_unit_id::text AS to_unit_id,
            ml.link_type,
            ml.weight,
            e.canonical_name AS entity_name
        FROM memory_links ml
        LEFT JOIN entities e ON e.id = ml.entity_id AND e.bank_id = '{bank_id}'
        WHERE ml.bank_id = '{bank_id}'
    """
    units = run_pg_json(pg_cmd, units_sql)
    links = run_pg_json(pg_cmd, links_sql)
    for u in units:
        u["embedding_text"] = reconstruct_embedding_text(u)
        doc_id = u.get("document_id") or ""
        u["timeline_id"] = doc_id.split("_s")[0] if "_s" in doc_id else ""

    timelines = [json.loads(l) for l in timelines_path.read_text().splitlines() if l.strip()]
    by_type: dict[str, int] = {}
    for u in units:
        by_type[u["fact_type"]] = by_type.get(u["fact_type"], 0) + 1
    by_link: dict[str, int] = {}
    for lk in links:
        by_link[lk["link_type"]] = by_link.get(lk["link_type"], 0) + 1

    payload = {
        "bank_id": bank_id,
        "exported_at": datetime.utcnow().isoformat() + "Z",
        "counts": {"units": len(units), "by_fact_type": by_type, "links": len(links), "by_link_type": by_link},
        "units": units,
        "links": links,
        "timelines": timelines,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"[export:{bank_id}] units={len(units)} {by_type} links={len(links)} {by_link} -> {out_path}", flush=True)


def cmd_export(args: argparse.Namespace) -> None:
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.split in ("all", "eval"):
        export_one_bank(args.pg_cmd, "harrier-public-eval", in_dir / "public_eval_timelines.jsonl", out_dir / "public_hindsight_eval_bank.json")
    if args.split in ("all", "train"):
        export_one_bank(args.pg_cmd, "harrier-public-train", in_dir / "public_train_timelines.jsonl", out_dir / "public_hindsight_train_bank.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--out-dir", required=True)
    p_gen.add_argument("--llm-url", default="http://127.0.0.1:30000/v1")
    p_gen.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    p_gen.add_argument("--split", choices=["all", "eval", "train"], default="all")
    p_gen.add_argument("--concurrency", type=int, default=6)

    p_ing = sub.add_parser("ingest")
    p_ing.add_argument("--in-dir", required=True)
    p_ing.add_argument("--hindsight-url", default="http://127.0.0.1:9000")
    p_ing.add_argument("--env-file", default="/opt/hindsight/.env")
    p_ing.add_argument("--split", choices=["all", "eval", "train"], default="all")
    p_ing.add_argument("--concurrency", type=int, default=2)
    p_ing.add_argument("--reset", action="store_true")

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--in-dir", required=True)
    p_exp.add_argument("--out-dir", required=True)
    p_exp.add_argument("--pg-cmd", default="~/pgq.sh")
    p_exp.add_argument("--split", choices=["all", "eval", "train"], default="all")

    args = ap.parse_args()
    if args.cmd == "generate":
        cmd_generate(args)
    elif args.cmd == "ingest":
        cmd_ingest(args)
    elif args.cmd == "export":
        cmd_export(args)


if __name__ == "__main__":
    main()
