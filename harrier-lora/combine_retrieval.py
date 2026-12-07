"""Combine public and synthetic retrieval train/val JSONL files with quality & decontamination checks."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.strip().lower().split()).encode("utf-8")).hexdigest()


def row_positives(row: dict) -> list[str]:
    pos = row.get("positives")
    if isinstance(pos, list) and pos:
        return [str(p) for p in pos if p]
    p = row.get("positive")
    return [str(p)] if p else []


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--eval-gold-file",
        default=None,
        help="Optional JSONL/txt file of benchmark gold docs; any train row whose positive matches is dropped.",
    )
    p.add_argument(
        "--drop-train-val-overlap",
        action="store_true",
        help="Drop train rows whose positive exactly matches any val positive (default: warn & drop).",
    )
    args = p.parse_args()

    ddir = Path(args.data_dir)
    rng = random.Random(args.seed)

    blocked_hashes: set[str] = set()
    if args.eval_gold_file:
        ef = Path(args.eval_gold_file)
        with open(ef, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("{"):
                    obj = json.loads(line)
                    txt = str(obj.get("text") or obj.get("positive") or "")
                else:
                    txt = line
                if txt:
                    blocked_hashes.add(norm_hash(txt))
        print(f"[combine] Loaded {len(blocked_hashes)} blocked eval gold document hashes from {ef}")

    splits: dict[str, list[dict]] = {}
    for split in ("val", "train"):
        pub = read_jsonl(ddir / f"pub_{split}.jsonl")
        syn = read_jsonl(ddir / f"synth_{split}.jsonl")
        merged = pub + syn
        rng.shuffle(merged)
        splits[split] = merged

    val_pos_hashes = {norm_hash(p) for r in splits["val"] for p in row_positives(r)}
    all_blocked = blocked_hashes | val_pos_hashes

    clean_train = []
    dropped_overlap = 0
    for r in splits["train"]:
        p_hashes = [norm_hash(p) for p in row_positives(r)]
        if any(h in all_blocked for h in p_hashes):
            dropped_overlap += 1
            continue
        clean_train.append(r)
    if dropped_overlap:
        print(f"[combine] Dropped {dropped_overlap} train rows overlapping val/eval gold positives!")
    splits["train"] = clean_train

    for split in ("train", "val"):
        merged = splits[split]
        with open(ddir / f"{split}.jsonl", "w", encoding="utf-8") as fh:
            for r in merged:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        counts = collections.Counter(r.get("task", "?") for r in merged)
        w_sums: dict[str, float] = collections.defaultdict(float)
        q_counts: collections.Counter[str] = collections.Counter()
        low_negs = 0
        for r in merged:
            t = r.get("task", "?")
            w_sums[t] += float(r.get("weight", 1.0))
            q_counts[r.get("query", "").strip().lower()] += 1
            if len(r.get("negatives") or []) < 3:
                low_negs += 1

        tot_w = max(1e-9, sum(w_sums.values()))
        dup_qs = sum(1 for _, c in q_counts.items() if c > 1)
        print(
            f"=== {split}: {len(merged)} rows | dup_queries={dup_qs} | rows_lt3_negs={low_negs} ==="
        )
        for k, v in sorted(counts.items()):
            print(
                f"  {k:24s}: {v:5d} rows ({100.0 * v / max(1, len(merged)):5.1f}%) | "
                f"weight_share={100.0 * w_sums[k] / tot_w:5.1f}%"
            )


if __name__ == "__main__":
    main()
