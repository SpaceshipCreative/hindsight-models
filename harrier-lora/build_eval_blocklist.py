"""Reproducible evaluation gold-document blocklist builder for Harrier v2 decontamination.

Collects normalized text of all gold/corpus documents from `mteb/scidocs` and all 13 NanoBEIR
corpora so `combine_retrieval.py --eval-gold-file` can enforce exact & normalized decontamination
across every training source (not just SciRepEval/PubMed).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset

NANOBEIR_CORPORA = [
    "zeta-alpha-ai/NanoArguAna",
    "zeta-alpha-ai/NanoClimateFEVER",
    "zeta-alpha-ai/NanoDBPedia",
    "zeta-alpha-ai/NanoFEVER",
    "zeta-alpha-ai/NanoFiQA2018",
    "zeta-alpha-ai/NanoHotpotQA",
    "zeta-alpha-ai/NanoMSMARCO",
    "zeta-alpha-ai/NanoNFCorpus",
    "zeta-alpha-ai/NanoNQ",
    "zeta-alpha-ai/NanoQuoraRetrieval",
    "zeta-alpha-ai/NanoSCIDOCS",
    "zeta-alpha-ai/NanoSciFact",
    "zeta-alpha-ai/NanoTouche2020",
]


def norm_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-file", required=True, help="Output JSONL path (e.g. data_v2a/eval_gold_blocklist.jsonl)")
    args = p.parse_args()

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    rows: list[dict[str, str]] = []
    counts: dict[str, int] = {}

    def add_doc(source: str, text: str) -> None:
        nt = norm_text(text)
        if len(nt) < 20 or nt in seen:
            return
        seen.add(nt)
        rows.append({"source": source, "text": text.strip(), "norm_text": nt})
        counts[source] = counts.get(source, 0) + 1

    print("[blocklist] Loading mteb/scidocs corpus & queries...", flush=True)
    for cfg, split in [("corpus", "corpus"), ("queries", "queries")]:
        ds = load_dataset("mteb/scidocs", cfg, split=split)
        for r in ds:
            title = str(r.get("title") or "").strip()
            body = str(r.get("text") or "").strip()
            full = (title + " " + body).strip()
            if full:
                add_doc(f"mteb/scidocs:{cfg}", full)
            if title:
                add_doc(f"mteb/scidocs:{cfg}_title", title)

    for hf_name in NANOBEIR_CORPORA:
        try:
            ds = load_dataset(hf_name, "corpus", split="train")
            for r in ds:
                title = str(r.get("title") or "").strip()
                body = str(r.get("text") or "").strip()
                full = (title + " " + body).strip()
                if full:
                    add_doc(hf_name, full)
        except Exception as exc:
            print(f"[blocklist] Warning: failed {hf_name}: {exc}", flush=True)

    with open(out_path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[blocklist] Saved {len(rows):,} unique eval docs to {out_path}", flush=True)
    for src, cnt in sorted(counts.items()):
        print(f"  {src:36s}: {cnt:6d}", flush=True)


if __name__ == "__main__":
    main()
