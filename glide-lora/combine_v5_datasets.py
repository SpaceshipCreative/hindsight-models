"""Assemble the final ~75K GLiDE-2B v5 training & validation datasets (Hindsight + Honcho + General DI).

Combines:
  1. `data_v4/{train,val}.jsonl` (~35K train / ~4.1K val — Hindsight core + v3 clean + v4 additions)
  2. `data_v5/v5_public_{train,val}.jsonl` (~15.9K total — OOD positive page_impact, extra ANLI, GSM8K train, +9K Base-GLiDE anchor replay)
  3. `data_v5/v5_synth_{train,val}.jsonl` (~27.8K total — clean-room Honcho multi-peer + Coref + Code/STEM + Tool/Abstain)

Optionally overlays Option-B Council soft-KL targets & `council_jsd` uncertainty scores produced by
`score_council.py aggregate --output data_v5/council_scored.jsonl` onto matching rows by `id`
(dropping any quarantined split-consensus rows listed in `--council-quarantine`).

Also writes `data_v5/council_queue.jsonl` (merging `v5_public_council_raw.jsonl` +
`v5_synth_council_raw.jsonl`) ready for one-shot Option-B Council scoring!
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path
from typing import Any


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
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:20]


def main() -> None:
    p = argparse.ArgumentParser(description="Combine v4 + v5 public/replay + v5 Honcho/DI (+ optional Council soft targets)")
    p.add_argument("--v4-dir", default="data_v4")
    p.add_argument("--v5-dir", default="data_v5")
    p.add_argument("--council-scored", default=None, help="Optional JSONL from `score_council.py aggregate`")
    p.add_argument("--council-quarantine", default=None, help="Optional quarantined JSONL to exclude from train")
    p.add_argument("--seed", type=int, default=5555)
    args = p.parse_args()

    v4_dir = Path(args.v4_dir)
    v5_dir = Path(args.v5_dir)

    # Merge council queue raw files for easy scoring
    pub_raw = load_jsonl(v5_dir / "v5_public_council_raw.jsonl")
    syn_raw = load_jsonl(v5_dir / "v5_synth_council_raw.jsonl")
    if pub_raw or syn_raw:
        write_jsonl(v5_dir / "council_queue.jsonl", pub_raw + syn_raw)
        print(f"[combine-v5] Wrote {len(pub_raw) + len(syn_raw)} items -> {v5_dir / 'council_queue.jsonl'}", flush=True)

    council_map: dict[str, dict[str, Any]] = {}
    if args.council_scored:
        for r in load_jsonl(Path(args.council_scored)):
            if r.get("id"):
                council_map[str(r["id"])] = r
        print(f"[combine-v5] Loaded {len(council_map)} council-scored soft-KL overlays.", flush=True)

    quarantine_ids: set[str] = set()
    if args.council_quarantine:
        for r in load_jsonl(Path(args.council_quarantine)):
            if r.get("id"):
                quarantine_ids.add(str(r["id"]))
        print(f"[combine-v5] Loaded {len(quarantine_ids)} quarantined row IDs to skip.", flush=True)

    def overlay(rows: list[dict[str, Any]], drop_quarantined: bool) -> list[dict[str, Any]]:
        out = []
        overlaid = dropped = 0
        for r in rows:
            rid = str(r.get("id") or "")
            if drop_quarantined and rid and rid in quarantine_ids:
                dropped += 1
                continue
            if rid and rid in council_map:
                cm = council_map[rid]
                r = dict(r)
                if cm.get("target_probs") is not None:
                    r["target_probs"] = cm["target_probs"]
                if cm.get("council_jsd") is not None:
                    r["council_jsd"] = cm["council_jsd"]
                if cm.get("weight") is not None:
                    r["weight"] = cm["weight"]
                overlaid += 1
            out.append(r)
        if overlaid or dropped:
            print(f"  overlay: {overlaid} soft-KL updated, {dropped} quarantined dropped", flush=True)
        return out

    raw_train = (
        load_jsonl(v4_dir / "train.jsonl")
        + load_jsonl(v5_dir / "v5_public_train.jsonl")
        + load_jsonl(v5_dir / "v5_synth_train.jsonl")
    )
    raw_val = (
        load_jsonl(v4_dir / "val.jsonl")
        + load_jsonl(v5_dir / "v5_public_val.jsonl")
        + load_jsonl(v5_dir / "v5_synth_val.jsonl")
    )

    raw_train = overlay(raw_train, drop_quarantined=True)
    raw_val = overlay(raw_val, drop_quarantined=False)

    # Deduplicate val first, then guarantee ZERO train/val overlap by exact content signature
    seen_val: set[str] = set()
    final_val: list[dict[str, Any]] = []
    for r in raw_val:
        sig = content_sig(r)
        if sig not in seen_val:
            seen_val.add(sig)
            final_val.append(r)

    seen_train: set[str] = set(seen_val)
    final_train: list[dict[str, Any]] = []
    for r in raw_train:
        sig = content_sig(r)
        if sig not in seen_train:
            seen_train.add(sig)
            final_train.append(r)

    rng = random.Random(args.seed)
    rng.shuffle(final_train)
    rng.shuffle(final_val)

    write_jsonl(v5_dir / "train.jsonl", final_train)
    write_jsonl(v5_dir / "val.jsonl", final_val)

    tr_c = collections.Counter(r.get("task", "?") for r in final_train)
    va_c = collections.Counter(r.get("task", "?") for r in final_val)
    n_soft = sum(1 for r in final_train if r.get("target_probs") is not None)
    summary = {
        "train_total": len(final_train),
        "val_total": len(final_val),
        "train_soft_kl_count": n_soft,
        "train_tasks": dict(sorted(tr_c.items())),
        "val_tasks": dict(sorted(va_c.items())),
    }
    (v5_dir / "v5_dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[combine-v5] Wrote train={len(final_train)}, val={len(final_val)} (soft_kl={n_soft})", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
