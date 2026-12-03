"""Combine public and synthetic train/val JSONL files and print dataset diagnostics."""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    ddir = Path(args.data_dir)
    rng = random.Random(args.seed)

    for split in ("train", "val"):
        pub = read_jsonl(ddir / f"public_{split}.jsonl")
        syn = read_jsonl(ddir / f"synth_{split}.jsonl")
        merged = pub + syn
        rng.shuffle(merged)
        out = ddir / f"{split}.jsonl"
        with open(out, "w", encoding="utf-8") as fh:
            for r in merged:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts = collections.Counter(r.get("task", "?") for r in merged)
        print(f"=== {split}: {len(merged)} total (public={len(pub)}, synth={len(syn)}) ===")
        for k, v in sorted(counts.items()):
            print(f"  {k:24s}: {v:5d} ({100.0 * v / max(1, len(merged)):5.1f}%)")


if __name__ == "__main__":
    main()
