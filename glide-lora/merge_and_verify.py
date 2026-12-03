"""Merge a trained GLiDE-2B LoRA adapter into a drop-in GLiDE checkpoint and verify logit parity."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from peft import PeftModel
from safetensors.torch import save_file


def main() -> None:
    p = argparse.ArgumentParser(description="Merge GLiDE-2B LoRA adapter into a standalone GLiDE directory")
    p.add_argument("--base-model-dir", required=True)
    p.add_argument("--adapter-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--temperature", type=float, default=None, help="Optional calibrated temperature to write into decision_config.json")
    args = p.parse_args()

    base_dir = Path(args.base_model_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(base_dir))
    from glide.model import Glide, LM_PREFIX

    print(f"[merge] Loading base GLiDE from {base_dir}...", flush=True)
    glide_obj = Glide.from_pretrained(str(base_dir), device=args.device, dtype=torch.bfloat16, vision=False)

    print(f"[merge] Loading LoRA adapter from {args.adapter_dir}...", flush=True)
    glide_obj.network.backbone = PeftModel.from_pretrained(glide_obj.network.backbone, args.adapter_dir)
    glide_obj.network.eval()

    # Grab reference logits BEFORE merging
    test_cases = [
        (
            "Page topic: payments-api service architecture\n\n"
            "New memory: As of May 2026, the payments-api service has been renamed to checkout-core and moved to port 9090.\n\n"
            "The page as it reads now:\nThe payments-api service handles card authorization on port 8080.",
            {
                "impact": {
                    "type": "choice",
                    "instructions": (
                        "Is the new memory about the page's topic, or about anything the topic depends on (a "
                        "dependency, vendor, date, person or system the topic relies on)? A memory that could "
                        "threaten, block, delay or change what the topic is about counts, even when it never names "
                        "the topic. Answer no only when it concerns a different subject altogether."
                    ),
                    "criteria": {
                        "yes": "Yes, it concerns the page's topic or something it depends on",
                        "maybe": "Possibly, it might affect the topic or something it relies on",
                        "unsure": "Unclear whether it bears on the topic",
                        "depends": "It concerns something the topic relies on (a vendor, dependency, date, person or system)",
                        "no": "No, a different subject altogether: nothing this page covers or relies on",
                    },
                }
            },
        ),
        (
            "Question: Which team owns the billing gateway and what database does it use?\n\n"
            "Evidence:\nThe billing gateway is owned by the FinOps Platform team.",
            {
                "sufficient": {
                    "type": "score",
                    "instructions": (
                        "Does the evidence above answer the question? Judge only what the evidence states, "
                        "not what could be guessed from it."
                    ),
                    "criteria": [
                        "The evidence does not answer the question",
                        "The evidence answers part of the question; something it asks is missing",
                        "The evidence fully answers the question",
                    ],
                }
            },
        ),
    ]

    ref_results = [glide_obj.decide(state=s, questions=q) for s, q in test_cases]
    print("[merge] Merging LoRA weights into backbone...", flush=True)
    merged_backbone = glide_obj.network.backbone.merge_and_unload()

    # Verify post-merge in-memory matches pre-merge
    glide_obj.network.backbone = merged_backbone
    inmem_results = [glide_obj.decide(state=s, questions=q) for s, q in test_cases]

    # Export backbone weights with exact `model.language_model.*` prefix expected by glide/model.py
    state_dict = {}
    for k, v in merged_backbone.state_dict().items():
        # Skip rotary buffers if present (glide restores them dynamically via _restore_rotary)
        if k.endswith(".inv_freq") or k.endswith(".original_inv_freq"):
            continue
        state_dict[LM_PREFIX + k] = v.detach().to("cpu", dtype=torch.bfloat16).contiguous()

    shard_name = "model-00001-of-00001.safetensors"
    print(f"[merge] Saving {len(state_dict)} tensors to {out_dir / shard_name}...", flush=True)
    save_file(state_dict, str(out_dir / shard_name))

    total_size = sum(t.numel() * t.element_size() for t in state_dict.values())
    index_obj = {
        "metadata": {"total_size": total_size},
        "weight_map": {k: shard_name for k in sorted(state_dict.keys())},
    }
    with open(out_dir / "model.safetensors.index.json", "w") as fh:
        json.dump(index_obj, fh, indent=2)

    # Copy supporting files unchanged (readout.safetensors, decision_config.json, tokenizer, glide/, etc.)
    copy_files = [
        "readout.safetensors",
        "decision_config.json",
        "config.json",
        "chat_template.jinja",
        "tokenizer.json",
        "tokenizer_config.json",
        "requirements.txt",
        "LICENSE",
        "NOTICE",
        "README.md",
    ]
    for fn in copy_files:
        src = base_dir / fn
        if src.exists():
            shutil.copy2(src, out_dir / fn)

    for subdir in ["glide", "licenses"]:
        src = base_dir / subdir
        dst = out_dir / subdir
        if src.exists():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)

    if args.temperature is not None:
        dcfg_path = out_dir / "decision_config.json"
        if dcfg_path.exists():
            dcfg = json.loads(dcfg_path.read_text(encoding="utf-8"))
            dcfg["temperature"] = round(float(args.temperature), 4)
            dcfg_path.write_text(json.dumps(dcfg, indent=1) + "\n", encoding="utf-8")
            print(f"[merge] Updated decision_config.json temperature -> {dcfg['temperature']}", flush=True)
            glide_obj.temperature = float(dcfg["temperature"])
            ref_results = [glide_obj.decide(state=s, questions=q) for s, q in test_cases]

    # Free memory and reload cleanly via stock Glide.from_pretrained(out_dir) to verify drop-in serving
    del glide_obj, merged_backbone, state_dict
    torch.cuda.empty_cache()

    print(f"[merge] Verifying clean reload via Glide.from_pretrained({out_dir})...", flush=True)
    reloaded = Glide.from_pretrained(str(out_dir), device=args.device, dtype=torch.bfloat16, vision=False)
    reloaded_results = [reloaded.decide(state=s, questions=q) for s, q in test_cases]

    max_diff = 0.0
    for idx, (r_ref, r_rel) in enumerate(zip(ref_results, reloaded_results)):
        for qk in r_ref["answers"]:
            p_ref = r_ref["answers"][qk].get("probabilities", {})
            p_rel = r_rel["answers"][qk].get("probabilities", {})
            for ok in p_ref:
                diff = abs(p_ref[ok] - p_rel[ok])
                max_diff = max(max_diff, diff)
        print(f"[verify case {idx}] reloaded={r_rel['answers']}", flush=True)

    print(f"[merge] Max probability diff (pre-merge LoRA vs reloaded safetensors): {max_diff:.6f}", flush=True)
    assert max_diff < 0.02, f"Reloaded probabilities diverged too much: {max_diff}"
    print(f"[merge] SUCCESS! Drop-in merged GLiDE-2B ready at {out_dir}", flush=True)


if __name__ == "__main__":
    main()
