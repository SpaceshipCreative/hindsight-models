"""Combine all clean-room v3 train/val shards and enforce strict zero-benchmark-overlap audit."""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

FORBIDDEN_PREFIXES = (
    "squad2_",
    "v2_wiki_",
    "v2_sq_",
    "hotpot_",
    "v2_hp_",
    "anli_",
)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--v3-dir", required=True)
    p.add_argument("--v1-synth-dir", required=True, help="Existing v1 dir containing fictional synth_train/val.jsonl")
    p.add_argument("--seed", type=int, default=3030)
    args = p.parse_args()

    v3 = Path(args.v3_dir)
    v1 = Path(args.v1_synth_dir)
    rng = random.Random(args.seed)

    for sp in ("train", "val"):
        pub = read_jsonl(v3 / f"v3_public_{sp}.jsonl")
        syn3 = read_jsonl(v3 / f"v3_synth_{sp}.jsonl")
        syn1 = read_jsonl(v1 / f"synth_{sp}.jsonl")

        # Keep clean v1 fictional operational packets (zero squad2/hotpot/DI overlap), soften impact_skip to 1.1
        clean_syn1 = []
        for r in syn1:
            if r.get("task") == "impact_skip":
                r = dict(r)
                r["weight"] = 1.10
            clean_syn1.append(r)

        merged = pub + syn3 + clean_syn1

        # Strict clean-room assertion: ZERO SQuAD2, HotpotQA, or ANLI examples!
        for r in merged:
            rid = str(r.get("id", ""))
            for bad in FORBIDDEN_PREFIXES:
                assert not rid.startswith(bad), f"Clean-room violation detected: id={rid}"

        rng.shuffle(merged)
        out_fp = v3 / f"{sp}.jsonl"
        with open(out_fp, "w", encoding="utf-8") as fh:
            for r in merged:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        cnt = collections.Counter(r.get("task", "?") for r in merged)
        print(f"=== CLEAN-ROOM v3 {sp}: {len(merged)} total (pub={len(pub)}, syn3={len(syn3)}, syn1={len(clean_syn1)}) ===")
        for k, v in sorted(cnt.items()):
            print(f"  {k:28s}: {v:5d} ({100.0 * v / max(1, len(merged)):5.1f}%)")


if __name__ == "__main__":
    main()
