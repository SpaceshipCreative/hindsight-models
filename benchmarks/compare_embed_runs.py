#!/usr/bin/env python3
"""Rule-compliant multi-model embedder comparison, Rule-1 card reproduction check,
Rule-4 re-chunking invariance audit, and paired / conversation-clustered 95% bootstrap CIs.

Implements EVALUATION_PROTOCOL.md strictly using Python stdlib only (no numpy/scipy required):
  - Enforces ONE harness (never mixes card numbers with harness numbers)
  - Validates hs-embed-1 reproduction against published model-card targets (Rule 1)
  - Separates Unshaped (headline) vs. Shaped (format-fit / dev) tables (Rules 2 & 3)
  - Drops all composite means across mixed metrics
  - Computes matched-intersection LMEB averages across all compared models
  - Checks Rule 4 re-chunking invariance (1500 / 3000 / 6000 chars)
  - Computes paired query-level and conversation-clustered 95% bootstrap CIs + MDE
    whenever per-query JSONL sidecars (`--save-per-query`) are available.

Usage:
  python3 benchmarks/compare_embed_runs.py \\
      --model hs-embed-1=benchmarks/results/harrier_phase0/dev_hs_embed_1.json,benchmarks/results/harrier_phase0/beam_hs_embed_1.json \\
      --model base-harrier=benchmarks/results/harrier_phase0/dev_base_none.json,benchmarks/results/harrier_phase0/long_base_none.json \\
      --model tuned-harrier=benchmarks/results/harrier_v2a_dev/mteb_v2a_best_a0_5.json,benchmarks/results/harrier_v2a_dev/beam100k_v2a_best_a0_5.json \\
      --hs-card-model hs-embed-1 \\
      --base-model base-harrier \\
      --candidate tuned-harrier \\
      --meta hs-embed-1="112M (~13M tfm) | CPU/GPU | 8K" \\
      --meta base-harrier="596M | Blackwell GPU | 32K" \\
      --meta tuned-harrier="596M | Blackwell GPU | 32K"
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
from pathlib import Path
from typing import Any

# Published hindsight-ai/hs-embed-1 card values (percentage points) and Rule-1 tolerances
HS_EMBED_CARD_TARGETS: dict[str, tuple[float, float, str]] = {
    # row_key: (card_val_pct, tolerance_pts, protocol_note)
    "nanobeir": (61.3, 1.0, "nDCG@10, 13 tasks"),
    "mteb_eng_v2_retrieval": (50.8, 1.0, "nDCG@10, 10 tasks"),
    "miracl": (52.0, 1.0, "nDCG@10, 7 langs"),
    "belebele_pt": (91.6, 1.0, "nDCG@10"),
    "belebele_zh_hant": (91.5, 1.0, "nDCG@10"),
    "longembed_long_docs": (58.6, 1.0, "nDCG@10, model max len (8K vs 32K)"),
    "longembed_needle_passkey": (75.1, 1.0, "nDCG@1, 256-32K"),
    "beam_100k_chunks_ev_unit": (46.5, 5.0, "evidence chunks in top 10 (%), 355 Qs"),
    "beam_1m_chunks_ev_unit": (32.7, 4.0, "evidence chunks in top 10 (%), 625 Qs"),
    "beam_1m_turns_ev_turn": (37.5, 4.0, "evidence turns in top 10 (%), 625 Qs"),
    "beam_10m_turns_ev_turn": (31.4, 7.0, "evidence turns in top 10 (%), 176 Qs"),
    "lmeb_matched": (52.3, 1.0, "nDCG@10 (card: 17 datasets)"),
}

DISJOINT_NANOBEIR6 = frozenset({
    "NanoMSMARCORetrieval",
    "NanoNQRetrieval",
    "NanoDBPediaRetrieval",
    "NanoQuoraRetrieval",
    "NanoSciFactRetrieval",
    "NanoNFCorpusRetrieval",
})


def load_model_bundle(paths: list[str]) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Merge one or more JSON result files and any referenced/explicit per-query JSONL files."""
    merged: dict[str, Any] = {}
    per_query_by_suite: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    seen_pq_files: set[Path] = set()

    def _ingest_pq(p: Path) -> None:
        rp = p.resolve()
        if rp in seen_pq_files or not rp.exists():
            return
        seen_pq_files.add(rp)
        with open(rp, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                suite = str(rec.get("suite") or "unknown")
                per_query_by_suite[suite].append(rec)

    for raw_p in paths:
        p = Path(raw_p)
        if not p.exists():
            raise FileNotFoundError(f"Result file not found: {p}")
        if p.suffix == ".jsonl":
            _ingest_pq(p)
            continue
        if p.stat().st_size == 0:
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for k, v in data.items():
            if v is not None:
                merged[k] = v
        # Auto-discover sibling per_query JSONL if referenced or present next to JSON
        if isinstance(data.get("per_query_file"), str):
            _ingest_pq(Path(data["per_query_file"]))
        sibling_pq = p.with_name(f"{p.stem}_per_query.jsonl")
        if sibling_pq.exists():
            _ingest_pq(sibling_pq)

    return merged, per_query_by_suite


def paired_bootstrap_ci(
    pairs: list[tuple[float, float]],
    clusters: list[str] | None = None,
    n_boot: int = 2000,
    seed: int = 42,
    scale: float = 100.0,
) -> dict[str, Any]:
    """Compute paired (or cluster-paired) bootstrap 95% CI on mean(cand - ref) * scale.

    Returns mean_diff, ci_lo, ci_hi, se, mde_80pct (minimum detectable effect at 80% power,
    alpha=0.05), n_queries, n_clusters, and excludes_zero flag.
    """
    n = len(pairs)
    if n == 0:
        return {}
    diffs = [(c - r) * scale for r, c in pairs]
    mean_diff = sum(diffs) / n
    rng = random.Random(seed)

    if clusters is not None and len(set(clusters)) < n and len(set(clusters)) >= 2:
        by_cluster: dict[str, list[float]] = collections.defaultdict(list)
        for cl, d in zip(clusters, diffs):
            by_cluster[cl].append(d)
        cl_keys = sorted(by_cluster.keys())
        k = len(cl_keys)
        boot_means: list[float] = []
        for _ in range(n_boot):
            tot = 0.0
            cnt = 0
            for _ in range(k):
                vals = by_cluster[cl_keys[rng.randrange(k)]]
                tot += sum(vals)
                cnt += len(vals)
            boot_means.append(tot / max(1, cnt))
        n_clusters = k
        clustered = True
    else:
        boot_means = []
        for _ in range(n_boot):
            tot = 0.0
            for _ in range(n):
                tot += diffs[rng.randrange(n)]
            boot_means.append(tot / n)
        n_clusters = n
        clustered = False

    boot_means.sort()
    lo_idx = max(0, int(0.025 * n_boot))
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    ci_lo = boot_means[lo_idx]
    ci_hi = boot_means[hi_idx]
    b_mean = sum(boot_means) / n_boot
    se = math.sqrt(sum((x - b_mean) ** 2 for x in boot_means) / max(1, n_boot - 1))
    # 80% power, two-sided alpha=0.05 -> (1.96 + 0.84) * SE = 2.80 * SE
    mde_80 = 2.80 * se
    disagree = sum(1 for r, c in pairs if abs(c - r) > 1e-9) / n

    return {
        "n_queries": n,
        "n_clusters": n_clusters,
        "clustered": clustered,
        "mean_diff": round(mean_diff, 2),
        "ci_lo": round(ci_lo, 2),
        "ci_hi": round(ci_hi, 2),
        "se": round(se, 2),
        "mde_80pct": round(mde_80, 2),
        "disagree_rate": round(disagree, 4),
        "excludes_zero": (ci_lo > 0.0) or (ci_hi < 0.0),
        "win": ci_lo > 0.0,
    }


def extract_paired_records(
    pq_ref: list[dict[str, Any]],
    pq_cand: list[dict[str, Any]],
    metric_key: str,
    task_filter: set[str] | None = None,
) -> tuple[list[tuple[float, float]], list[str]]:
    """Align per-query records by query_id and extract (ref_val, cand_val) pairs + cluster IDs."""
    ref_map: dict[str, tuple[float, str]] = {}
    for rec in pq_ref:
        if task_filter and rec.get("task") not in task_filter:
            continue
        if metric_key in rec and rec.get("query_id"):
            ref_map[str(rec["query_id"])] = (
                float(rec[metric_key]),
                str(rec.get("conv_id") or rec["query_id"]),
            )
    pairs: list[tuple[float, float]] = []
    clusters: list[str] = []
    for rec in pq_cand:
        if task_filter and rec.get("task") not in task_filter:
            continue
        qid = str(rec.get("query_id") or "")
        if qid in ref_map and metric_key in rec:
            r_val, conv_id = ref_map[qid]
            pairs.append((r_val, float(rec[metric_key])))
            clusters.append(conv_id)
    return pairs, clusters


def get_row_value(bundle: dict[str, Any], row_key: str, matched_lmeb_fams: list[str]) -> float | None:
    """Extract a single benchmark metric (in percentage points 0-100) from a merged model bundle."""
    if row_key == "nanobeir":
        return _opt_float(bundle.get("nanobeir"))
    if row_key == "nanobeir_disjoint6":
        if bundle.get("nanobeir_disjoint6") is not None:
            return _opt_float(bundle.get("nanobeir_disjoint6"))
        detail = bundle.get("nanobeir_detail") or {}
        vals = [float(v) for k, v in detail.items() if k in DISJOINT_NANOBEIR6]
        return round(sum(vals) / len(vals), 1) if vals else None
    if row_key in ("mteb_eng_v2_retrieval", "miracl", "belebele_pt", "belebele_zh_hant",
                   "longembed_long_docs", "longembed_needle_passkey"):
        return _opt_float(bundle.get(row_key))
    if row_key == "lmeb_matched":
        lmeb = bundle.get("lmeb") or {}
        fams = lmeb.get("families") or {}
        if matched_lmeb_fams:
            vals = [float(fams[f]) for f in matched_lmeb_fams if f in fams]
            return round(sum(vals) / len(vals), 1) if len(vals) == len(matched_lmeb_fams) else None
        return _opt_float(lmeb.get("overall_ndcg10"))
    if row_key == "lmeb_short":
        return _opt_float((bundle.get("lmeb") or {}).get("short_doc_ndcg10"))
    if row_key == "lmeb_long":
        return _opt_float((bundle.get("lmeb") or {}).get("long_doc_ndcg10"))

    # BEAM rows: <beam_key>:<metric_field>
    beam_map = {
        "beam_100k_chunks_ev_unit": ("beam_100k_chunks", "evidence_unit_recall_at_10"),
        "beam_100k_chunks_ev_turn": ("beam_100k_chunks", "evidence_turn_recall_at_10"),
        "beam_100k_chunks_any": ("beam_100k_chunks", "recall_at_10"),
        "beam_100k_chunks_1500_ev_unit": ("beam_100k_chunks_1500", "evidence_unit_recall_at_10"),
        "beam_100k_chunks_1500_any": ("beam_100k_chunks_1500", "recall_at_10"),
        "beam_100k_chunks_6000_ev_unit": ("beam_100k_chunks_6000", "evidence_unit_recall_at_10"),
        "beam_100k_chunks_6000_any": ("beam_100k_chunks_6000", "recall_at_10"),
        "beam_1m_chunks_ev_unit": ("beam_1m_chunks", "evidence_unit_recall_at_10"),
        "beam_1m_chunks_ev_turn": ("beam_1m_chunks", "evidence_turn_recall_at_10"),
        "beam_1m_chunks_any": ("beam_1m_chunks", "recall_at_10"),
        "beam_1m_chunks_1500_ev_unit": ("beam_1m_chunks_1500", "evidence_unit_recall_at_10"),
        "beam_1m_chunks_1500_any": ("beam_1m_chunks_1500", "recall_at_10"),
        "beam_1m_chunks_6000_ev_unit": ("beam_1m_chunks_6000", "evidence_unit_recall_at_10"),
        "beam_1m_chunks_6000_any": ("beam_1m_chunks_6000", "recall_at_10"),
        "beam_1m_turns_ev_turn": ("beam_1m_turns", "evidence_turn_recall_at_10"),
        "beam_1m_turns_any": ("beam_1m_turns", "recall_at_10"),
        "beam_10m_turns_ev_turn": ("beam_10m_turns", "evidence_turn_recall_at_10"),
        "beam_10m_turns_any": ("beam_10m_turns", "recall_at_10"),
    }
    if row_key in beam_map:
        bkey, mkey = beam_map[row_key]
        sub = bundle.get(bkey)
        return _opt_float(sub.get(mkey)) if isinstance(sub, dict) else None
    return None


def _opt_float(x: Any) -> float | None:
    if x is None:
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fmt_val(v: float | None) -> str:
    return f"{v:.1f}" if v is not None else "—"


def fmt_ci(ci: dict[str, Any] | None) -> str:
    if not ci:
        return "*(no per-query)*"
    cl = " [conv-clust]" if ci.get("clustered") else ""
    tag = "**WIN**" if ci.get("win") else ("LOSS" if ci.get("excludes_zero") else "ns")
    return f"`{ci['mean_diff']:+.2f}` [{ci['ci_lo']:+.2f}, {ci['ci_hi']:+.2f}] ({tag}, MDE={ci['mde_80pct']:.2f}{cl})"


def check_card_reproduction(hs_bundle: dict[str, Any], matched_lmeb_fams: list[str]) -> list[dict[str, Any]]:
    rows = []
    for key, (card_v, tol, note) in HS_EMBED_CARD_TARGETS.items():
        val = get_row_value(hs_bundle, key, matched_lmeb_fams)
        if val is None:
            status = "NOT RUN"
            delta = None
        else:
            delta = round(val - card_v, 2)
            status = "REPRODUCED" if abs(delta) <= tol else f"PROTOCOL DIFFERS ({delta:+.1f} > ±{tol:.1f})"
        rows.append({
            "row": key,
            "card": card_v,
            "harness": val,
            "delta": delta,
            "tol": tol,
            "status": status,
            "note": note,
        })
    return rows


def check_rule4_rechunking(
    bundles: dict[str, dict[str, Any]],
    base_name: str | None,
    cand_name: str | None,
) -> list[dict[str, Any]]:
    """Rule 4: Check whether tuned-over-base BEAM gain at 1500 & 6000 chars >= 50% of gain at 3000."""
    if not base_name or not cand_name or base_name not in bundles or cand_name not in bundles:
        return []
    b_base, b_cand = bundles[base_name], bundles[cand_name]
    findings = []
    for split_tag in ("100k", "1m"):
        for metric_suffix, label in (("ev_unit", "evidence_unit_R@10"), ("any", "any_hit_R@10")):
            v3_b = get_row_value(b_base, f"beam_{split_tag}_chunks_{metric_suffix}", [])
            v3_c = get_row_value(b_cand, f"beam_{split_tag}_chunks_{metric_suffix}", [])
            if v3_b is None or v3_c is None:
                continue
            g3000 = v3_c - v3_b
            for sz in (1500, 6000):
                vs_b = get_row_value(b_base, f"beam_{split_tag}_chunks_{sz}_{metric_suffix}", [])
                vs_c = get_row_value(b_cand, f"beam_{split_tag}_chunks_{sz}_{metric_suffix}", [])
                if vs_b is None or vs_c is None:
                    continue
                gsz = vs_c - vs_b
                if g3000 > 0.5:
                    ratio = gsz / g3000
                    verdict = "PASS (transfers)" if ratio >= 0.5 else "FAIL — FORMAT FITTING (<50% retained)"
                else:
                    ratio = None
                    verdict = "N/A (no >=0.5pt gain at 3000)"
                findings.append({
                    "split": f"BEAM {split_tag.upper()}",
                    "metric": label,
                    "chunk_chars": sz,
                    "gain_3000": round(g3000, 2),
                    "gain_alt": round(gsz, 2),
                    "retention_ratio": round(ratio, 2) if ratio is not None else None,
                    "verdict": verdict,
                })
    return findings


def main() -> None:
    p = argparse.ArgumentParser(description="EVALUATION_PROTOCOL.md compliant multi-model embedder comparator")
    p.add_argument(
        "--model",
        action="append",
        required=True,
        help="Model spec: NAME=path1.json[,path2.json,per_query.jsonl] (repeatable)",
    )
    p.add_argument(
        "--meta",
        action="append",
        default=[],
        help="Model metadata: NAME='params | hardware | latency' (repeatable)",
    )
    p.add_argument("--hs-card-model", default=None, help="Model name to verify against hs-embed-1 card (Rule 1)")
    p.add_argument("--base-model", default=None, help="Untuned base model name (e.g. base-harrier)")
    p.add_argument("--candidate", default=None, help="Candidate tuned model name (e.g. tuned-harrier)")
    p.add_argument("--n-boot", type=int, default=2000, help="Bootstrap resamples (default 2000)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-md", default=None, help="Optional Markdown report output path")
    p.add_argument("--out-json", default=None, help="Optional structured JSON output path")
    args = p.parse_args()

    model_order: list[str] = []
    bundles: dict[str, dict[str, Any]] = {}
    pq_stores: dict[str, dict[str, list[dict[str, Any]]]] = {}
    meta_map: dict[str, str] = {}

    for spec in args.model:
        if "=" not in spec:
            raise ValueError(f"--model must be NAME=path1[,path2], got: {spec}")
        name, raw_paths = spec.split("=", 1)
        paths = [x.strip() for x in raw_paths.split(",") if x.strip()]
        model_order.append(name)
        bundles[name], pq_stores[name] = load_model_bundle(paths)

    for mspec in args.meta:
        if "=" in mspec:
            k, v = mspec.split("=", 1)
            meta_map[k.strip()] = v.strip()

    # Compute exact matched LMEB family intersection across all models that ran LMEB
    lmeb_fam_sets = [
        set((bundles[m].get("lmeb") or {}).get("families", {}).keys())
        for m in model_order
        if (bundles[m].get("lmeb") or {}).get("families")
    ]
    matched_lmeb_fams = sorted(set.intersection(*lmeb_fam_sets)) if lmeb_fam_sets else []

    # Row specifications: (row_key, display_label, pq_suite_key, pq_metric_key, cluster_by_conv)
    unshaped_rows: list[tuple[str, str, str | None, str | None, bool]] = [
        ("mteb_eng_v2_retrieval", "MTEB Eng v2 Retrieval (10 tasks, nDCG@10)", None, None, False),
        ("miracl", "MIRACL (nDCG@10)", None, None, False),
        ("belebele_pt", "Belebele Portuguese (nDCG@10)", None, None, False),
        ("belebele_zh_hant", "Belebele Traditional Chinese (nDCG@10)", None, None, False),
        ("longembed_long_docs", "LongEmbed Long Docs (nDCG@10; each model at own max len)", None, None, False),
        ("longembed_needle_passkey", "LongEmbed Needle & Passkey (nDCG@1; 256-32K)", None, None, False),
        ("lmeb_matched", f"LMEB Matched ({len(matched_lmeb_fams)} shared families, nDCG@10)", "lmeb", "ndcg_10", True),
        ("lmeb_short", "LMEB Short Docs (<2048 chars, nDCG@10)", None, None, False),
        ("lmeb_long", "LMEB Long Docs (>=2048 chars, nDCG@10)", None, None, False),
    ]

    shaped_rows: list[tuple[str, str, str | None, str | None, bool]] = [
        ("nanobeir", "NanoBEIR (13 tasks, nDCG@10) [dev/shaped]", None, None, False),
        ("nanobeir_disjoint6", "Disjoint NanoBEIR-6 (nDCG@10) [dev/shaped]", None, None, False),
        ("beam_100k_chunks_ev_unit", "BEAM 100K 3K-chunks — Evidence Unit R@10 (%)", "beam_100k_chunks", "r10_unit_frac", True),
        ("beam_100k_chunks_ev_turn", "BEAM 100K 3K-chunks — Evidence Turn R@10 (%)", "beam_100k_chunks", "r10_turn_frac", True),
        ("beam_100k_chunks_any", "BEAM 100K 3K-chunks — Any-Hit R@10 (%) [legacy]", "beam_100k_chunks", "r10_any", True),
        ("beam_100k_chunks_1500_ev_unit", "BEAM 100K 1.5K-chunks — Evidence Unit R@10 (%) [Rule 4]", "beam_100k_chunks_1500", "r10_unit_frac", True),
        ("beam_100k_chunks_6000_ev_unit", "BEAM 100K 6K-chunks — Evidence Unit R@10 (%) [Rule 4]", "beam_100k_chunks_6000", "r10_unit_frac", True),
        ("beam_1m_chunks_ev_unit", "BEAM 1M 3K-chunks — Evidence Unit R@10 (%)", "beam_1m_chunks", "r10_unit_frac", True),
        ("beam_1m_chunks_ev_turn", "BEAM 1M 3K-chunks — Evidence Turn R@10 (%)", "beam_1m_chunks", "r10_turn_frac", True),
        ("beam_1m_chunks_any", "BEAM 1M 3K-chunks — Any-Hit R@10 (%) [legacy]", "beam_1m_chunks", "r10_any", True),
        ("beam_1m_chunks_1500_ev_unit", "BEAM 1M 1.5K-chunks — Evidence Unit R@10 (%) [Rule 4]", "beam_1m_chunks_1500", "r10_unit_frac", True),
        ("beam_1m_chunks_6000_ev_unit", "BEAM 1M 6K-chunks — Evidence Unit R@10 (%) [Rule 4]", "beam_1m_chunks_6000", "r10_unit_frac", True),
        ("beam_1m_turns_ev_turn", "BEAM 1M Turns — Evidence Turn R@10 (%)", "beam_1m_turns", "r10_turn_frac", True),
        ("beam_1m_turns_any", "BEAM 1M Turns — Any-Hit R@10 (%) [legacy]", "beam_1m_turns", "r10_any", True),
        ("beam_10m_turns_ev_turn", "BEAM 10M Turns — Evidence Turn R@10 (%)", "beam_10m_turns", "r10_turn_frac", True),
    ]

    # Rule 1 card check
    card_check = (
        check_card_reproduction(bundles[args.hs_card_model], matched_lmeb_fams)
        if args.hs_card_model and args.hs_card_model in bundles
        else []
    )
    rule4_check = check_rule4_rechunking(bundles, args.base_model, args.candidate)

    # Pairwise CI helper between candidate and a reference model
    ci_refs = [r for r in (args.hs_card_model, args.base_model) if r and r in bundles and r != args.candidate]
    computed_cis: dict[str, dict[str, Any]] = collections.defaultdict(dict)

    if args.candidate and args.candidate in bundles:
        for row_key, _, pq_suite, pq_metric, do_cluster in unshaped_rows + shaped_rows:
            if not pq_suite or not pq_metric:
                continue
            cand_pq = pq_stores[args.candidate].get(pq_suite, [])
            if not cand_pq:
                continue
            tfilter = set(matched_lmeb_fams) if row_key == "lmeb_matched" and matched_lmeb_fams else None
            for ref in ci_refs:
                ref_pq = pq_stores[ref].get(pq_suite, [])
                if not ref_pq:
                    continue
                pairs, clusters = extract_paired_records(ref_pq, cand_pq, pq_metric, task_filter=tfilter)
                if pairs:
                    computed_cis[row_key][f"{args.candidate} - {ref}"] = paired_bootstrap_ci(
                        pairs,
                        clusters=clusters if do_cluster else None,
                        n_boot=args.n_boot,
                        seed=args.seed,
                    )

    # Render Markdown report (no composite means!)
    lines: list[str] = []
    lines.append("# Embedder Comparison Report (`EVALUATION_PROTOCOL.md` Compliant)")
    lines.append("")
    lines.append("> **No composite means.** Every benchmark row is reported individually; headline claims may cite **Unshaped** rows and **Real Traces** only.")
    lines.append("")

    # Model specs table
    lines.append("## Models Compared")
    lines.append("| Model | Mode | Max Len | Pooling | Params / Hardware / Latency |")
    lines.append("| :--- | :--- | :---: | :---: | :--- |")
    for m in model_order:
        b = bundles[m]
        meta_str = meta_map.get(m, "*(specify via --meta)*").replace("|", "·")
        lines.append(
            f"| `{m}` | `{b.get('mode', '—')}` | `{b.get('max_seq_length', '—')}` | "
            f"`{b.get('pooling_mode', '—')}` | {meta_str} |"
        )
    lines.append("")

    # Rule 1 card reproduction section
    if card_check:
        lines.append(f"## Rule 1 — `hs-embed-1` Card Reproduction Audit (`{args.hs_card_model}`)")
        lines.append("| Row | Card | Harness | Δ | Tolerance | Status | Protocol Note |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :--- | :--- |")
        for rc in card_check:
            dstr = f"{rc['delta']:+.1f}" if rc["delta"] is not None else "—"
            lines.append(
                f"| `{rc['row']}` | `{rc['card']:.1f}` | `{fmt_val(rc['harness'])}` | `{dstr}` | "
                f"`±{rc['tol']:.1f}` | {rc['status']} | {rc['note']} |"
            )
        lines.append("")

    def _emit_table(title: str, rows_spec: list[tuple[str, str, str | None, str | None, bool]]) -> None:
        lines.append(f"## {title}")
        ci_cols = [f"Δ ({args.candidate} − {ref}) 95% CI" for ref in ci_refs] if args.candidate else []
        header = "| Benchmark Row | " + " | ".join(f"`{m}`" for m in model_order) + (
            (" | " + " | ".join(ci_cols)) if ci_cols else ""
        ) + " |"
        sep = "| :--- | " + " | ".join(":---:" for _ in model_order) + (
            (" | " + " | ".join(":---" for _ in ci_cols)) if ci_cols else ""
        ) + " |"
        lines.append(header)
        lines.append(sep)
        any_row = False
        for row_key, label, _, _, _ in rows_spec:
            vals = [get_row_value(bundles[m], row_key, matched_lmeb_fams) for m in model_order]
            if all(v is None for v in vals):
                continue
            any_row = True
            row_cells = [fmt_val(v) for v in vals]
            if ci_cols:
                for ref in ci_refs:
                    ckey = f"{args.candidate} - {ref}"
                    ci = computed_cis.get(row_key, {}).get(ckey)
                    if ci:
                        row_cells.append(fmt_ci(ci))
                    else:
                        vc = get_row_value(bundles[args.candidate], row_key, matched_lmeb_fams)
                        vr = get_row_value(bundles[ref], row_key, matched_lmeb_fams)
                        row_cells.append(f"`{vc - vr:+.1f}` *(no per-query CI)*" if vc is not None and vr is not None else "—")
            lines.append(f"| {label} | " + " | ".join(row_cells) + " |")
        if not any_row:
            total_cols = len(model_order) + len(ci_cols)
            lines.append("| *(no rows present in supplied JSONs)* | " + " | ".join("—" for _ in range(total_cols)) + " |")
        lines.append("")

    _emit_table("Unshaped Benchmarks (Headline Claims Allowed)", unshaped_rows)
    _emit_table("Shaped Benchmarks (Format Fit / Dev / Diagnostic — Not Headline Claims)", shaped_rows)

    if rule4_check:
        lines.append(f"## Rule 4 — BEAM Re-Chunking Invariance (`{args.candidate}` vs `{args.base_model}`)")
        lines.append("| Split | Metric | Alt Chunk | Gain @ 3,000 | Gain @ Alt | Retention | Verdict |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :--- |")
        for r4 in rule4_check:
            ret = f"{100.0 * r4['retention_ratio']:.0f}%" if r4["retention_ratio"] is not None else "—"
            lines.append(
                f"| {r4['split']} | `{r4['metric']}` | `{r4['chunk_chars']}` | `{r4['gain_3000']:+.2f}` | "
                f"`{r4['gain_alt']:+.2f}` | `{ret}` | {r4['verdict']} |"
            )
        lines.append("")

    report_md = "\n".join(lines)
    print(report_md)

    if args.out_md:
        out_md = Path(args.out_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(report_md + "\n", encoding="utf-8")

    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "models": model_order,
            "matched_lmeb_families": matched_lmeb_fams,
            "card_reproduction": card_check,
            "rule4_rechunking": rule4_check,
            "bootstrap_cis": computed_cis,
        }
        out_j.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
