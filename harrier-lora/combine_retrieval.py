"""Combine public and synthetic retrieval train/val JSONL files and print diagnostics."""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    ddir = Path(args.data_dir)
    rng = random.Random(args.seed)

    for split in ("train", "val"):
        pub = read_jsonl(ddir / f"pub_{split}.jsonl")
        syn = read_jsonl(ddir / f"synth_{split}.jsonl")
        merged = pub + syn
        rng.shuffle(merged)
        with open(ddir / f"{split}.jsonl", "w", encoding="utf-8") as fh:
            for r in merged:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts = collections.Counter(r.get("task", "?") for r in merged)
        print(f"=== {split}: {len(merged)} total (pub={len(pub)}, synth={len(syn)}) ===")
        for k, v in sorted(counts.items()):
            print(f"  {k:24s}: {v:5d} ({100.0 * v / max(1, len(merged)):5.1f}%)")


if __name__ == "__main__":
    main()
