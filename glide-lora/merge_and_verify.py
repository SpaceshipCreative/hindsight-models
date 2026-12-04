"""Merge one or more trained GLiDE-2B LoRA/DoRA adapters into a drop-in GLiDE checkpoint.

Supports:
- Single adapter merge (backwards compatible via `--adapter-dir`)
- Multi-adapter Checkpoint Souping (SWA / GLiDE arXiv:2611.26509) via `--adapter-dirs ... --merge-method soup`
- Multi-adapter TIES-Merging (arXiv:2306.17081) via `--adapter-dirs ... --merge-method ties --ties-density 0.5`
- WiSE-FT base interpolation (arXiv:2109.01903) via `--wise-alpha 0.7` (`W = W_base + alpha * delta`)
- Optional calibrated temperature override + full drop-in reload logit parity verification.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from peft import PeftModel
from safetensors.torch import save_file


def _ties_merge_deltas(
    deltas: list[torch.Tensor],
    weights: list[float],
    density: float,
) -> torch.Tensor:
    """TIES-Merging (Trim -> Elect Sign -> Disjoint Weighted Mean) for one tensor."""
    trimmed = []
    for d in deltas:
        if 0.0 < density < 1.0 and d.numel() > 1:
            k = max(1, int(round(d.numel() * density)))
            flat = d.abs().view(-1)
            if k < flat.numel():
                thresh = torch.kthvalue(flat, flat.numel() - k + 1).values
                d_trim = torch.where(d.abs() >= thresh, d, torch.zeros_like(d))
            else:
                d_trim = d
        else:
            d_trim = d
        trimmed.append(d_trim)

    weighted_sum = torch.zeros_like(trimmed[0])
    for d_t, w in zip(trimmed, weights):
        weighted_sum = weighted_sum + w * d_t
    elected_sign = torch.sign(weighted_sum)

    num = torch.zeros_like(trimmed[0])
    den = torch.zeros_like(trimmed[0])
    for d_t, w in zip(trimmed, weights):
        agree = (torch.sign(d_t) == elected_sign) & (d_t != 0)
        num = num + torch.where(agree, w * d_t, torch.zeros_like(d_t))
        den = den + torch.where(agree, torch.full_like(d_t, w), torch.zeros_like(d_t))

    return torch.where(den > 0, num / den.clamp(min=1e-8), torch.zeros_like(num))


def _merge_delta_dicts(
    base_sd: dict[str, torch.Tensor],
    delta_list: list[dict[str, torch.Tensor]],
    weights: list[float],
    method: str,
    ties_density: float,
    wise_alpha: float,
) -> dict[str, torch.Tensor]:
    """Combine adapter delta dicts via soup or TIES and apply WiSE-FT interpolation."""
    w_sum = sum(weights)
    norm_w = [w / w_sum for w in weights]
    merged: dict[str, torch.Tensor] = {}

    for k, base_t in base_sd.items():
        if not base_t.is_floating_point():
            merged[k] = base_t.clone()
            continue
        k_deltas = [d[k] for d in delta_list if k in d]
        if not k_deltas:
            merged[k] = base_t.clone()
            continue

        if len(k_deltas) == 1:
            comb_delta = k_deltas[0]
        elif method == "ties":
            comb_delta = _ties_merge_deltas(k_deltas, norm_w, density=ties_density)
        else:
            comb_delta = torch.zeros_like(k_deltas[0])
            for d_t, w in zip(k_deltas, norm_w):
                comb_delta = comb_delta + w * d_t

        merged[k] = (base_t.float() + wise_alpha * comb_delta).to(dtype=torch.bfloat16).contiguous()

    return merged


def _build_test_cases() -> list[tuple[str, dict]]:
    return [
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


def main() -> None:
    p = argparse.ArgumentParser(description="Merge GLiDE-2B LoRA/DoRA adapter(s) into a standalone GLiDE directory")
    p.add_argument("--base-model-dir", required=True)
    p.add_argument("--adapter-dir", default=None, help="Single adapter directory (backwards compatible)")
    p.add_argument("--adapter-dirs", nargs="+", default=None, help="Multiple adapter dirs for checkpoint souping or TIES-Merging")
    p.add_argument("--adapter-weights", nargs="+", type=float, default=None, help="Optional per-adapter weights matching --adapter-dirs")
    p.add_argument("--merge-method", choices=["soup", "ties"], default="soup", help="Multi-adapter merge algorithm")
    p.add_argument("--ties-density", type=float, default=0.5, help="Fraction of top-|delta| entries kept per tensor in TIES-Merging")
    p.add_argument("--wise-alpha", type=float, default=1.0, help="WiSE-FT base interpolation weight (1.0 = full adapter, 0.5 = 50/50 base+adapter)")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--temperature", type=float, default=None, help="Optional calibrated temperature to write into decision_config.json")
    args = p.parse_args()

    adapters: list[str] = []
    if args.adapter_dirs:
        adapters.extend(args.adapter_dirs)
    elif args.adapter_dir:
        adapters.append(args.adapter_dir)
    else:
        p.error("Provide either --adapter-dir or --adapter-dirs")

    if args.adapter_weights is not None:
        if len(args.adapter_weights) != len(adapters):
            p.error("--adapter-weights length must match number of adapters")
        weights = list(args.adapter_weights)
    else:
        weights = [1.0] * len(adapters)

    base_dir = Path(args.base_model_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(base_dir))
    from glide.model import Glide, LM_PREFIX

    test_cases = _build_test_cases()

    if len(adapters) == 1 and abs(args.wise_alpha - 1.0) < 1e-9:
        # Fast exact single-adapter path (matches legacy behavior)
        print(f"[merge] Loading base GLiDE from {base_dir}...", flush=True)
        glide_obj = Glide.from_pretrained(str(base_dir), device=args.device, dtype=torch.bfloat16, vision=False)
        print(f"[merge] Loading LoRA adapter from {adapters[0]}...", flush=True)
        glide_obj.network.backbone = PeftModel.from_pretrained(glide_obj.network.backbone, adapters[0])
        glide_obj.network.eval()
        ref_results = [glide_obj.decide(state=s, questions=q) for s, q in test_cases]
        print("[merge] Merging adapter weights into backbone...", flush=True)
        merged_backbone = glide_obj.network.backbone.merge_and_unload()
        glide_obj.network.backbone = merged_backbone
        state_dict = {
            LM_PREFIX + k: v.detach().to("cpu", dtype=torch.bfloat16).contiguous()
            for k, v in merged_backbone.state_dict().items()
            if not (k.endswith(".inv_freq") or k.endswith(".original_inv_freq"))
        }
    else:
        # Multi-adapter soup / TIES / WiSE-FT path via exact float32 CPU deltas (works across LoRA/rsLoRA/DoRA/mixed ranks)
        print(
            f"[merge] Running {args.merge_method.upper()} merge over {len(adapters)} adapter(s) "
            f"(weights={weights}, wise_alpha={args.wise_alpha}, ties_density={args.ties_density})",
            flush=True,
        )
        glide_obj = Glide.from_pretrained(str(base_dir), device=args.device, dtype=torch.bfloat16, vision=False)
        base_sd = {
            k: v.detach().to("cpu", dtype=torch.bfloat16).contiguous()
            for k, v in glide_obj.network.backbone.state_dict().items()
            if not (k.endswith(".inv_freq") or k.endswith(".original_inv_freq"))
        }
        del glide_obj
        torch.cuda.empty_cache()

        delta_list: list[dict[str, torch.Tensor]] = []
        for idx, adir in enumerate(adapters):
            print(f"[merge] ({idx + 1}/{len(adapters)}) Extracting merged delta from {adir}...", flush=True)
            g_tmp = Glide.from_pretrained(str(base_dir), device=args.device, dtype=torch.bfloat16, vision=False)
            g_tmp.network.backbone = PeftModel.from_pretrained(g_tmp.network.backbone, adir)
            merged_bb = g_tmp.network.backbone.merge_and_unload()
            d_cur: dict[str, torch.Tensor] = {}
            for k, v in merged_bb.state_dict().items():
                if k in base_sd and base_sd[k].is_floating_point():
                    diff = v.detach().to("cpu", dtype=torch.float32) - base_sd[k].float()
                    if diff.abs().max().item() > 0.0:
                        d_cur[k] = diff
            delta_list.append(d_cur)
            del g_tmp, merged_bb
            torch.cuda.empty_cache()

        final_bb_sd = _merge_delta_dicts(
            base_sd=base_sd,
            delta_list=delta_list,
            weights=weights,
            method=args.merge_method,
            ties_density=args.ties_density,
            wise_alpha=args.wise_alpha,
        )
        state_dict = {LM_PREFIX + k: v for k, v in final_bb_sd.items()}

        # Load into fresh Glide object in-memory to record reference outputs before disk round-trip
        glide_obj = Glide.from_pretrained(str(base_dir), device=args.device, dtype=torch.bfloat16, vision=False)
        glide_obj.network.backbone.load_state_dict(final_bb_sd, strict=False)
        glide_obj.network.eval()
        ref_results = [glide_obj.decide(state=s, questions=q) for s, q in test_cases]
        del final_bb_sd, delta_list, base_sd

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
    del glide_obj, state_dict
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

    print(f"[merge] Max probability diff (in-memory vs reloaded safetensors): {max_diff:.6f}", flush=True)
    assert max_diff < 0.02, f"Reloaded probabilities diverged too much: {max_diff}"
    print(f"[merge] SUCCESS! Drop-in merged GLiDE-2B ready at {out_dir}", flush=True)


if __name__ == "__main__":
    main()
