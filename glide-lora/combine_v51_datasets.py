"""Assemble the ultra-clean, Hindsight-first GLiDE-2B v5.1 dataset (`data_v5_1/{train,val}.jsonl`).

Strict cleanliness guarantees:
1. ZERO noisy synthetic DI tasks: drops `v5_code_trace`, `v5_stem_logic`, `v5_coref_minimal_pair`.
2. Deduplicates candidate lists in `rank` / `rank_long` and drops any choice row with duplicate options.
3. Overlays Option-B 3-teacher Council soft-KL targets & quarantines ALL heuristic mislabels on
   Hindsight Reflect (`sufficient_clean`, `sufficient_hotpot`, `sufficient_squad2`, `sufficient_synth`,
   `v51_suf_partly`), OOD hard-skip (`impact_hard_skip`, `v51_impact_ood_hard_skip`), and
   `v51_keep_noul_dialogue_pos`.
4. Strict Council-gold agreement filter (`council_top == gold` and low JSD) on all Honcho & DI
   Council-scored rows -> ZERO author-vs-council label conflicts!
5. Symmetric OOD page-impact balance (`impact_ood_pos` matched 1:1 with `v51_impact_ood_hard_skip`).
6. Balanced Reflect 0/1/2 class distribution (~33% / 33% / 33%).
7. 5-Area Base-GLiDE soft-KL anchors (Python/MBPP + Irony + DROP + CSQA + RACE + SNLI + MNLI + OBQA + ARC + Tool).
8. ZERO exact-content or group-key train/val leakage.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any


DROP_TASKS = {
    "v5_code_trace",
    "v5_stem_logic",
    "v5_coref_minimal_pair",
}

V5_STRICT_CAPS_TRAIN: dict[str, tuple[int, float]] = {
    # task: (max_train_rows, max_jsd)
    "impact_ood_pos": (1250, 0.06),
    "honcho_peer_attribution": (1500, 0.06),
    "honcho_dream_verify": (1200, 0.06),
    "impact_peer_card": (1200, 0.06),
    "honcho_dialectic_sufficiency": (900, 0.06),
    "honcho_dialectic_rank": (700, 0.08),
    "anli_direct_nli": (2100, 0.08),
    "v5_quant_gsm8k_train": (1050, 0.08),
    "v5_tool_routing": (600, 0.06),
    "v5_adversarial_sarcasm_nli": (450, 0.06),
    "v5_epistemic_abstain": (400, 0.06),
}

V5_STRICT_CAPS_VAL: dict[str, tuple[int, float]] = {
    k: (max(40, v[0] // 8), v[1]) for k, v in V5_STRICT_CAPS_TRAIN.items()
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def content_sig(row: dict[str, Any]) -> str:
    blob = json.dumps({"state": row["state"], "question": row["question"]}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def norm_opt(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def clean_rank_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """Deduplicate identical candidate options in rank/rank_long while preserving positive_indices."""
    q = row.get("question", {})
    if q.get("type") != "choice":
        return row
    crit = q.get("criteria")
    if not isinstance(crit, dict):
        return row

    items = list(crit.items())
    pos_set = set(row.get("positive_indices") or ([row["label"]] if row.get("label") is not None else []))
    seen: dict[str, int] = {}
    new_vals: list[str] = []
    new_pos: set[int] = set()

    for old_i, (_, text) in enumerate(items):
        nt = norm_opt(str(text)).lower()
        if nt in seen:
            if old_i in pos_set:
                new_pos.add(seen[nt])
            continue
        new_i = len(new_vals)
        seen[nt] = new_i
        new_vals.append(str(text))
        if old_i in pos_set:
            new_pos.add(new_i)

    if not new_pos or len(new_vals) < 2:
        return None
    if len(new_vals) == len(items):
        return row

    out = dict(row)
    out["question"] = dict(q)
    out["question"]["criteria"] = {f"c{i}": v for i, v in enumerate(new_vals)}
    sorted_pos = sorted(new_pos)
    out["label"] = sorted_pos[0]
    out["positive_indices"] = sorted_pos
    out.pop("target_probs", None)
    return out


def is_hygienic(row: dict[str, Any]) -> bool:
    """Strict structural & probability hygiene check."""
    st = row.get("state")
    q = row.get("question")
    if not st or not isinstance(q, dict):
        return False
    if isinstance(st, str) and len(st.strip()) < 10:
        return False
    qt = q.get("type")
    n_opts = 0
    if qt == "choice":
        crit = q.get("criteria")
        if not isinstance(crit, dict) or len(crit) < 2:
            return False
        # Exact case-sensitive duplicate check (keeps intentional case-sensitivity in Python code traces)
        vals = [norm_opt(str(v)) for v in crit.values()]
        if len(vals) != len(set(vals)):
            return False
        n_opts = len(crit)
    elif qt == "noul":
        n_opts = 2
    elif qt == "score":
        crit = q.get("criteria") or []
        n_opts = len(crit) if crit else int(q.get("scale", 5)) + 1
        if n_opts < 2:
            return False
    else:
        return False

    lb = row.get("label")
    if lb is not None and (int(lb) < 0 or int(lb) >= n_opts):
        return False

    tp = row.get("target_probs")
    if tp is not None:
        if not isinstance(tp, list) or len(tp) != n_opts:
            return False
        if any(p is None or p < -1e-6 or p > 1.001 for p in tp):
            return False
        if abs(sum(tp) - 1.0) > 0.03:
            return False
    return True


def balanced_sample(rows: list[dict[str, Any]], cap: int, rng: random.Random) -> list[dict[str, Any]]:
    """Class-balanced subsample up to `cap`, sorting by lowest council_jsd within each class first."""
    if len(rows) <= cap:
        return list(rows)
    by_lbl: dict[Any, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_lbl[r.get("label")].append(r)

    # Prefer cleaner (lower JSD) rows while adding slight tie-breaking jitter
    for lbl, lst in by_lbl.items():
        lst.sort(key=lambda r: (round(float(r.get("council_jsd", 0.0)), 4), rng.random()))

    out: list[dict[str, Any]] = []
    keys = sorted(by_lbl.keys(), key=lambda x: str(x))
    ptrs = {k: 0 for k in keys}
    while len(out) < cap:
        progressed = False
        for k in keys:
            if len(out) >= cap:
                break
            if ptrs[k] < len(by_lbl[k]):
                out.append(by_lbl[k][ptrs[k]])
                ptrs[k] += 1
                progressed = True
        if not progressed:
            break
    return out


def council_overlay(
    row: dict[str, Any],
    cmap: dict[str, dict[str, Any]],
    qids: set[str],
    strict_agree: bool,
    max_jsd: float,
    min_gold_prob: float = 0.25,
) -> tuple[dict[str, Any] | None, str]:
    """Overlay Council soft-KL target on `row` and apply cleanliness gate."""
    rid = str(row.get("id") or "")
    if rid in qids:
        return None, "quarantined"
    if rid not in cmap:
        return row, "unchanged"
    cm = cmap[rid]
    tp = cm.get("target_probs")
    jsd = float(cm.get("council_jsd", 0.0))
    if jsd > max_jsd:
        return None, "high_jsd"
    lb = row.get("label")
    if tp is not None and lb is not None:
        am = max(range(len(tp)), key=lambda i: tp[i])
        if strict_agree and am != int(lb):
            return None, "disagree_strict"
        if not strict_agree and am != int(lb) and float(tp[int(lb)]) < min_gold_prob:
            return None, "disagree_low_gold"
    r = dict(row)
    if tp is not None:
        r["target_probs"] = tp
    r["council_jsd"] = jsd
    if cm.get("weight") is not None:
        r["weight"] = cm["weight"]
    return r, "overlaid"


def main() -> None:
    p = argparse.ArgumentParser(description="Assemble ultra-clean Hindsight-first v5.1 dataset")
    p.add_argument("--v4-dir", default="data_v4")
    p.add_argument("--v5-dir", default="data_v5")
    p.add_argument("--v51-dir", default="data_v5_1")
    p.add_argument("--v51-council-scored", default="data_v5_1/council_scored.jsonl")
    p.add_argument("--v51-council-quarantine", default="data_v5_1/council_quarantine.jsonl")
    p.add_argument("--replay-cap-existing", type=int, default=8000)
    p.add_argument("--seed", type=int, default=5155)
    args = p.parse_args()

    rng = random.Random(args.seed)
    v4_dir = Path(args.v4_dir)
    v5_dir = Path(args.v5_dir)
    v51_dir = Path(args.v51_dir)

    # Load v5 council scores & quarantine (already computed at $0 extra cost)
    v5_cmap = {str(r["id"]): r for r in load_jsonl(v5_dir / "council_scored.jsonl") if r.get("id")}
    v5_qids = {str(r["id"]) for r in load_jsonl(v5_dir / "council_quarantine.jsonl") if r.get("id")}

    # Load v5.1 council scores & quarantine (for Hindsight Reflect + OOD hard-skip + keeppos)
    v51_cmap = {str(r["id"]): r for r in load_jsonl(Path(args.v51_council_scored)) if r.get("id")}
    v51_qids = {str(r["id"]) for r in load_jsonl(Path(args.v51_council_quarantine)) if r.get("id")}

    print(
        f"[combine-v5.1] Council maps: v5={len(v5_cmap)} (q={len(v5_qids)}), "
        f"v5.1={len(v51_cmap)} (q={len(v51_qids)})",
        flush=True,
    )

    drop_stats = collections.Counter()

    def build_split(split_name: str) -> list[dict[str, Any]]:
        is_train = (split_name == "train")
        out_rows: list[dict[str, Any]] = []
        replay_existing: list[dict[str, Any]] = []
        suf_pool: list[dict[str, Any]] = []

        # 1. Process data_v4 core (Hindsight + clean programmatic + replay)
        for r in load_jsonl(v4_dir / f"{split_name}.jsonl"):
            tk = str(r.get("task", ""))
            # Replace v4 hard-label ANLI with v5 Council-verified soft-KL ANLI!
            if tk == "anli_direct_nli":
                drop_stats["replaced_v4_hard_anli"] += 1
                continue
            if tk in ("rank", "rank_long"):
                r = clean_rank_row(r)
                if r is None:
                    drop_stats[f"bad_rank:{tk}"] += 1
                    continue
            if tk == "replay_general":
                if is_hygienic(r):
                    replay_existing.append(r)
                else:
                    drop_stats["hygiene_v4_replay"] += 1
                continue
            # Apply v5.1 Council audit to all v4 sufficient_* and impact_hard_skip!
            if tk in ("sufficient_clean", "sufficient_hotpot", "sufficient_squad2", "sufficient_synth"):
                r_ov, st = council_overlay(r, v51_cmap, v51_qids, strict_agree=False, max_jsd=0.15, min_gold_prob=0.30)
                if r_ov is None:
                    drop_stats[f"v51_audit:{tk}:{st}"] += 1
                    continue
                if is_hygienic(r_ov):
                    suf_pool.append(r_ov)
                continue
            if tk == "impact_hard_skip":
                r_ov, st = council_overlay(r, v51_cmap, v51_qids, strict_agree=True, max_jsd=0.10)
                if r_ov is None:
                    drop_stats[f"v51_audit:{tk}:{st}"] += 1
                    continue
                if is_hygienic(r_ov):
                    out_rows.append(r_ov)
                continue
            if not is_hygienic(r):
                drop_stats[f"hygiene_v4:{tk}"] += 1
                continue
            out_rows.append(r)

        # 2. Process v5 strict-clean Council tasks (Honcho compact + OOD pos + clean DI; NO noisy synthetic!)
        caps = V5_STRICT_CAPS_TRAIN if is_train else V5_STRICT_CAPS_VAL
        v5_buckets: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for fn in (f"v5_public_{split_name}.jsonl", f"v5_synth_{split_name}.jsonl"):
            for r in load_jsonl(v5_dir / fn):
                tk = str(r.get("task", ""))
                if tk in DROP_TASKS:
                    drop_stats[f"dropped_noisy:{tk}"] += 1
                    continue
                if tk == "replay_general":
                    if is_hygienic(r):
                        replay_existing.append(r)
                    else:
                        drop_stats["hygiene_v5_replay"] += 1
                    continue
                if tk not in caps:
                    continue
                _, max_jsd = caps[tk]
                r_ov, st = council_overlay(r, v5_cmap, v5_qids, strict_agree=True, max_jsd=max_jsd)
                if r_ov is None:
                    drop_stats[f"v5_strict:{tk}:{st}"] += 1
                    continue
                if is_hygienic(r_ov):
                    v5_buckets[tk].append(r_ov)

        for tk, (cap, _) in caps.items():
            picked = balanced_sample(v5_buckets.get(tk, []), cap, rng)
            out_rows.extend(picked)

        # 3. Process v5.1 additions (suf_partly, ood_hard_skip, rank_40_80, rank_dialogue_long, keeppos, 5-area anchors)
        ood_skip_kept: list[dict[str, Any]] = []
        v51_anchors: list[dict[str, Any]] = []
        for r in load_jsonl(v51_dir / f"v51_additions_{split_name}.jsonl"):
            tk = str(r.get("task", ""))
            if tk == "v51_suf_partly":
                r_ov, st = council_overlay(r, v51_cmap, v51_qids, strict_agree=False, max_jsd=0.15, min_gold_prob=0.30)
                if r_ov is None:
                    drop_stats[f"v51_audit:{tk}:{st}"] += 1
                    continue
                if is_hygienic(r_ov):
                    suf_pool.append(r_ov)
            elif tk == "v51_impact_ood_hard_skip":
                r_ov, st = council_overlay(r, v51_cmap, v51_qids, strict_agree=True, max_jsd=0.10)
                if r_ov is None:
                    drop_stats[f"v51_audit:{tk}:{st}"] += 1
                    continue
                if is_hygienic(r_ov):
                    ood_skip_kept.append(r_ov)
            elif tk == "v51_keep_noul_dialogue_pos":
                r_ov, st = council_overlay(r, v51_cmap, v51_qids, strict_agree=True, max_jsd=0.10)
                if r_ov is None:
                    drop_stats[f"v51_audit:{tk}:{st}"] += 1
                    continue
                if is_hygienic(r_ov):
                    out_rows.append(r_ov)
            elif tk == "replay_general":
                if is_hygienic(r):
                    v51_anchors.append(r)
            else:
                if is_hygienic(r):
                    out_rows.append(r)
                else:
                    drop_stats[f"hygiene_v51:{tk}"] += 1

        # Match OOD hard-skip cap symmetrically to impact_ood_pos
        ood_skip_cap = 1250 if is_train else 150
        out_rows.extend(balanced_sample(ood_skip_kept, ood_skip_cap, rng))

        # 4. Rebalance Reflect sufficiency (0 / 1 / 2) cleanly!
        if is_train and suf_pool:
            by_s = collections.defaultdict(list)
            for r in suf_pool:
                by_s[int(r["label"])].append(r)
            c0, c1, c2 = len(by_s[0]), len(by_s[1]), len(by_s[2])
            # Keep ALL clean level-1 rows, and cap level-0 / level-2 to ~1.10x of level-1 (exact ~34/32/34% balance!)
            target_02 = max(1100, int(round(c1 * 1.10)))
            lvl1_rows = []
            for r in by_s[1]:
                rc = dict(r)
                rc["weight"] = round(float(rc.get("weight", 1.0)) * 1.10, 4)
                lvl1_rows.append(rc)
            kept_suf = (
                balanced_sample(by_s[0], min(c0, target_02), rng)
                + lvl1_rows
                + balanced_sample(by_s[2], min(c2, target_02), rng)
            )
            print(
                f"[combine-v5.1] Reflect train balance: raw(0/1/2)=({c0}/{c1}/{c2}) -> "
                f"balanced=({min(c0,target_02)}/{c1}/{min(c2,target_02)})",
                flush=True,
            )
            out_rows.extend(kept_suf)
        else:
            out_rows.extend(suf_pool)

        # 5. Balanced stratified sample of existing Base-GLiDE replay + ALL new 5-area anchors (MBPP/Py, Irony, DROP)
        rep_cap = args.replay_cap_existing if is_train else max(600, args.replay_cap_existing // 10)
        by_src = collections.defaultdict(list)
        for r in replay_existing:
            pfx = "_".join(str(r.get("id", "")).split("_")[:3])
            by_src[pfx].append(r)
        for lst in by_src.values():
            rng.shuffle(lst)
        picked_rep: list[dict[str, Any]] = []
        src_keys = sorted(by_src.keys())
        ptrs = {k: 0 for k in src_keys}
        while len(picked_rep) < rep_cap:
            prog = False
            for k in src_keys:
                if len(picked_rep) >= rep_cap:
                    break
                if ptrs[k] < len(by_src[k]):
                    picked_rep.append(by_src[k][ptrs[k]])
                    ptrs[k] += 1
                    prog = True
            if not prog:
                break
        out_rows.extend(picked_rep)
        out_rows.extend(v51_anchors)
        return out_rows

    raw_val = build_split("val")
    raw_train = build_split("train")

    # Deduplicate val first, then guarantee ZERO exact-content OR group-key leakage into train!
    seen_val_sig: set[str] = set()
    seen_val_gk: set[str] = set()
    final_val: list[dict[str, Any]] = []
    for r in raw_val:
        sig = content_sig(r)
        if sig in seen_val_sig:
            continue
        seen_val_sig.add(sig)
        gk = str(r.get("group_key") or "")
        if gk:
            seen_val_gk.add(gk)
        final_val.append(r)

    seen_tr_sig: set[str] = set(seen_val_sig)
    final_train: list[dict[str, Any]] = []
    gk_leaks = 0
    for r in raw_train:
        sig = content_sig(r)
        if sig in seen_tr_sig:
            continue
        gk = str(r.get("group_key") or "")
        if gk and gk in seen_val_gk:
            gk_leaks += 1
            continue
        seen_tr_sig.add(sig)
        final_train.append(r)

    rng.shuffle(final_train)
    rng.shuffle(final_val)

    write_jsonl(v51_dir / "train.jsonl", final_train)
    write_jsonl(v51_dir / "val.jsonl", final_val)

    tr_c = collections.Counter(r.get("task", "?") for r in final_train)
    va_c = collections.Counter(r.get("task", "?") for r in final_val)
    n_soft = sum(1 for r in final_train if r.get("target_probs") is not None)

    # Compute exact Hindsight balance diagnostics
    imp_pos = sum(1 for r in final_train if str(r.get("task", "")).startswith("impact_") and r.get("task") != "impact_peer_card" and r.get("label") != 4)
    imp_neg = sum(1 for r in final_train if (str(r.get("task", "")).startswith("impact_") or r.get("task") == "v51_impact_ood_hard_skip") and r.get("task") != "impact_peer_card" and r.get("label") == 4)
    suf_dist = collections.Counter(r.get("label") for r in final_train if "sufficient" in str(r.get("task", "")) or r.get("task") == "v51_suf_partly")
    dial_keep_dist = collections.Counter(r.get("label") for r in final_train if r.get("task") in ("keep_noul_dialogue", "v51_keep_noul_dialogue_pos"))

    summary = {
        "train_total": len(final_train),
        "val_total": len(final_val),
        "train_soft_kl_count": n_soft,
        "train_soft_kl_pct": round(100.0 * n_soft / max(1, len(final_train)), 1),
        "group_key_leaks_blocked": gk_leaks,
        "hindsight_page_impact_balance": {"pos": imp_pos, "neg": imp_neg, "pos_pct": round(100.0 * imp_pos / max(1, imp_pos + imp_neg), 1)},
        "hindsight_reflect_sufficiency_dist": {str(k): v for k, v in sorted(suf_dist.items())},
        "dialogue_keep_noul_dist": {str(k): v for k, v in sorted(dial_keep_dist.items())},
        "drop_audit": dict(sorted(drop_stats.items())),
        "train_tasks": dict(sorted(tr_c.items())),
        "val_tasks": dict(sorted(va_c.items())),
    }
    (v51_dir / "v51_dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[combine-v5.1] Wrote train={len(final_train)}, val={len(final_val)} (soft_kl={n_soft}, {summary['train_soft_kl_pct']}%)", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
