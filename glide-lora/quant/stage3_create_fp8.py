"""Stage 3: Create real FP8 W8A8 checkpoint (AMMiE-2B-FP8) with custom glide/fp8.py loader
and verify real Blackwell sm_120 torch._scaled_mm loading & inference.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

E4M3_MAX = 448.0
AMAX_EPS = 1e-12
LM_PREFIX = "model.language_model."


def patch_glide_model_for_fp8(model_py_path: Path) -> None:
    """Extend copied glide/model.py cleanly to load ModelOpt-style FP8 W8A8 checkpoints."""
    src = model_py_path.read_text(encoding="utf-8")
    if 'layout == "fp8"' in src:
        return

    # 1. Extend _quant_layout to recognize quant_algo == "FP8"
    old_ql = '''        if method != "modelopt" or algo != "NVFP4":
            raise ValueError(f"unsupported quantization: quant_method={qc.get('quant_method')!r} quant_algo={qc.get('quant_algo')!r}")
        if int(qc.get("group_size", 16)) != 16:
            raise ValueError(f"unsupported NVFP4 group size {qc.get('group_size')}")
        return "modelopt", qc'''
    new_ql = '''        if method == "modelopt" and algo == "FP8":
            return "fp8", qc
        if method != "modelopt" or algo != "NVFP4":
            raise ValueError(f"unsupported quantization: quant_method={qc.get('quant_method')!r} quant_algo={qc.get('quant_algo')!r}")
        if int(qc.get("group_size", 16)) != 16:
            raise ValueError(f"unsupported NVFP4 group size {qc.get('group_size')}")
        return "modelopt", qc'''
    assert old_ql in src, "Expected _quant_layout snippet not found in glide/model.py"
    src = src.replace(old_ql, new_ql, 1)

    # 2. Extend device requirement check in from_pretrained
    old_req = '''        if layout:
            if dtype not in (None, torch.bfloat16):
                raise ValueError("NVFP4 checkpoints run with bf16 activations; dtype must be torch.bfloat16")
            from .nvfp4 import require_blackwell
            require_blackwell(device)'''
    new_req = '''        if layout == "fp8":
            if dtype not in (None, torch.bfloat16):
                raise ValueError("FP8 checkpoints run with bf16 activations; dtype must be torch.bfloat16")
            from .fp8 import require_fp8_gpu
            require_fp8_gpu(device)
        elif layout:
            if dtype not in (None, torch.bfloat16):
                raise ValueError("NVFP4 checkpoints run with bf16 activations; dtype must be torch.bfloat16")
            from .nvfp4 import require_blackwell
            require_blackwell(device)'''
    assert old_req in src, "Expected require_blackwell snippet not found in glide/model.py"
    src = src.replace(old_req, new_req, 1)

    # 3. Extend module swapping on meta device
    old_swap = '''            if layout == "modelopt":
                # quantized projections = the language-model linears that carry ModelOpt NVFP4 tensors (<name>.weight_scale etc.)
                names = [n for n, m in net.backbone.named_modules() if isinstance(m, torch.nn.Linear) and reader.has(f"{LM_PREFIX}{n}.weight_scale")]
                _check_modelopt(reader, qcfg, names)
                from .nvfp4 import swap_linears
                swap_linears(net.backbone, names)'''
    new_swap = '''            if layout == "fp8":
                names = [n for n, m in net.backbone.named_modules() if isinstance(m, torch.nn.Linear) and reader.has(f"{LM_PREFIX}{n}.weight_scale")]
                from .fp8 import swap_linears_fp8
                swap_linears_fp8(net.backbone, names)
            elif layout == "modelopt":
                # quantized projections = the language-model linears that carry ModelOpt NVFP4 tensors (<name>.weight_scale etc.)
                names = [n for n, m in net.backbone.named_modules() if isinstance(m, torch.nn.Linear) and reader.has(f"{LM_PREFIX}{n}.weight_scale")]
                _check_modelopt(reader, qcfg, names)
                from .nvfp4 import swap_linears
                swap_linears(net.backbone, names)'''
    assert old_swap in src, "Expected swap_linears snippet not found in glide/model.py"
    src = src.replace(old_swap, new_swap, 1)

    # 4. Extend tensor loading & extra-tensor validation
    old_load = '''            if layout:
                from .nvfp4 import PackedLinear
                for n, mod in net.backbone.named_modules():
                    if isinstance(mod, PackedLinear):
                        if layout == "modelopt":
                            mod.load_modelopt(reader, lm_prefix + n, device)
                            used.update(f"{lm_prefix}{n}.{s}" for s in ("weight", "weight_scale", "weight_scale_2", "input_scale"))
                        else:
                            mod.load(reader, lm_prefix + n, device)'''
    new_load = '''            if layout == "fp8":
                from .fp8 import FP8Linear
                for n, mod in net.backbone.named_modules():
                    if isinstance(mod, FP8Linear):
                        mod.load_fp8(reader, lm_prefix + n, device)
                        used.update(f"{lm_prefix}{n}.{s}" for s in ("weight", "weight_scale"))
            elif layout:
                from .nvfp4 import PackedLinear
                for n, mod in net.backbone.named_modules():
                    if isinstance(mod, PackedLinear):
                        if layout == "modelopt":
                            mod.load_modelopt(reader, lm_prefix + n, device)
                            used.update(f"{lm_prefix}{n}.{s}" for s in ("weight", "weight_scale", "weight_scale_2", "input_scale"))
                        else:
                            mod.load(reader, lm_prefix + n, device)'''
    assert old_load in src, "Expected PackedLinear load snippet not found in glide/model.py"
    src = src.replace(old_load, new_load, 1)

    old_extra = '''        if layout == "modelopt":
            extra = sorted(k for k in reader.where if k.startswith(LM_PREFIX) and k not in used)'''
    new_extra = '''        if layout in ("modelopt", "fp8"):
            extra = sorted(k for k in reader.where if k.startswith(LM_PREFIX) and k not in used)'''
    assert old_extra in src, "Expected extra-tensor check snippet not found in glide/model.py"
    src = src.replace(old_extra, new_extra, 1)

    old_qattr = '''        model.quantization = "nvfp4" if layout else None'''
    new_qattr = '''        model.quantization = "fp8" if layout == "fp8" else ("nvfp4" if layout else None)'''
    assert old_qattr in src, "Expected model.quantization line not found in glide/model.py"
    src = src.replace(old_qattr, new_qattr, 1)

    model_py_path.write_text(src, encoding="utf-8")


def quantize_fp8_per_channel(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-channel E4M3 quantization with amax floor clamping."""
    wf = w.float()
    amax = wf.abs().amax(dim=1, keepdim=True).clamp(min=AMAX_EPS)
    scale = (amax / E4M3_MAX).to(torch.float32)  # [out, 1]
    wq = (wf / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
    return wq, scale.squeeze(1).contiguous()


def main():
    p = argparse.ArgumentParser(description="Create real FP8 W8A8 AMMiE-2B checkpoint")
    p.add_argument("--model-dir", default="/model")
    p.add_argument("--output-dir", default="/work/models/AMMiE-2B-FP8")
    p.add_argument("--fp8-module", default="/work/scripts/fp8_module.py")
    p.add_argument("--exclude-layers", nargs="*", type=int, default=[23], help="Decoder layer indices to keep in BF16 (default: [23])")
    args = p.parse_args()

    t0 = time.time()
    src_dir = Path(args.model_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy all non-weight files verbatim
    shutil.copytree(
        src_dir,
        out_dir,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("model*.safetensors", "model.safetensors.index.json", ".cache", "__pycache__", "*.pyc"),
    )

    # 2. Install glide/fp8.py and patch glide/model.py
    shutil.copy2(args.fp8_module, out_dir / "glide" / "fp8.py")
    patch_glide_model_for_fp8(out_dir / "glide" / "model.py")

    # 3. Identify exact quantizable linear weights from safetensors
    exclude_layer_set = set(args.exclude_layers)
    idx_data = json.loads((src_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    orig_wmap = idx_data["weight_map"]
    shards = sorted(set(orig_wmap.values()))

    QUANT_SUFFIXES = (
        ".in_proj_qkv.weight",
        ".in_proj_z.weight",
        ".out_proj.weight",
        ".q_proj.weight",
        ".k_proj.weight",
        ".v_proj.weight",
        ".o_proj.weight",
        ".gate_proj.weight",
        ".up_proj.weight",
        ".down_proj.weight",
    )

    def should_quantize(key: str) -> bool:
        if not key.startswith(LM_PREFIX):
            return False
        if not key.endswith(QUANT_SUFFIXES):
            return False
        # Check layer index
        parts = key[len(LM_PREFIX):].split(".")
        if len(parts) >= 2 and parts[0] == "layers" and parts[1].isdigit():
            if int(parts[1]) in exclude_layer_set:
                return False
        return True

    new_wmap: dict[str, str] = {}
    quant_count = 0
    bf16_bytes = 0
    fp8_bytes = 0
    quant_modules: list[str] = []

    for shard in shards:
        out_tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(src_dir / shard), framework="pt", device="cpu") as f:
            meta = f.metadata() or {"format": "pt"}
            if "format" not in meta:
                meta["format"] = "pt"
            for k in f.keys():
                t = f.get_tensor(k)
                if should_quantize(k):
                    bf16_bytes += t.numel() * t.element_size()
                    wq, ws = quantize_fp8_per_channel(t)
                    out_tensors[k] = wq
                    sk = k[:-len(".weight")] + ".weight_scale"
                    out_tensors[sk] = ws
                    new_wmap[k] = shard
                    new_wmap[sk] = shard
                    fp8_bytes += wq.numel() * wq.element_size() + ws.numel() * ws.element_size()
                    quant_count += 1
                    quant_modules.append(k[:-len(".weight")])
                else:
                    out_tensors[k] = t
                    new_wmap[k] = shard
        save_file(out_tensors, str(out_dir / shard), metadata=meta)

    total_size = sum((out_dir / s).stat().st_size for s in shards)
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": new_wmap}, indent=2) + "\n",
        encoding="utf-8",
    )

    # 4. Update config.json with quantization_config
    cfg_path = out_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    exclude_patterns = [
        f"{LM_PREFIX}embed_tokens",
        f"{LM_PREFIX}*norm*",
        f"{LM_PREFIX}*conv1d*",
        f"{LM_PREFIX}*in_proj_a",
        f"{LM_PREFIX}*in_proj_b",
        "readout",
    ] + [f"{LM_PREFIX}layers.{li}.*" for li in sorted(exclude_layer_set)]
    cfg["quantization_config"] = {
        "quant_method": "modelopt",
        "quant_algo": "FP8",
        "dynamic_activations": True,
        "exclude_modules": exclude_patterns,
    }
    cfg_path.write_text(json.dumps(cfg, indent=4) + "\n", encoding="utf-8")

    # 5. Save quant_manifest.json
    manifest = {
        "source_model": str(src_dir),
        "quant_algo": "FP8",
        "weight_scheme": "per_channel_symmetric_e4m3",
        "activation_scheme": "per_token_dynamic_e4m3",
        "excluded_layers": sorted(exclude_layer_set),
        "num_quantized_linears": quant_count,
        "quantized_bf16_gib": round(bf16_bytes / (1024**3), 4),
        "quantized_fp8_gib": round(fp8_bytes / (1024**3), 4),
        "weight_savings_gib": round((bf16_bytes - fp8_bytes) / (1024**3), 4),
        "checkpoint_total_gib": round(total_size / (1024**3), 4),
        "elapsed_s": round(time.time() - t0, 2),
    }
    (out_dir / "quant_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("[stage3] FP8 export manifest:", json.dumps(manifest, indent=2), flush=True)

    # 6. Verify real reload + forward pass via Glide.from_pretrained
    for mod_k in list(sys.modules):
        if mod_k == "glide" or mod_k.startswith("glide."):
            del sys.modules[mod_k]
    sys.path.insert(0, str(out_dir))
    from glide.model import Glide

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    g = Glide.from_pretrained(str(out_dir), device="cuda:0", dtype=torch.bfloat16, vision=False)
    assert g.quantization == "fp8", f"Expected fp8 quantization, got {g.quantization}"
    assert len(g.quantized_modules) == quant_count
    res = g.decide(
        state="Page topic: billing-core\nNew memory: Quartz returned HTTP 503 on nightly invoices.\nPage: billing-core (codename Quartz) runs nightly invoices.",
        questions={
            "impact": {
                "type": "choice",
                "instructions": "Does the new memory affect this page?",
                "criteria": {"yes": "Yes", "no": "No"},
            }
        },
    )
    alloc_gib = round(torch.cuda.memory_allocated() / (1024**3), 3)
    print(f"[stage3] Verified reload OK! quantization={g.quantization}, modules={len(g.quantized_modules)}, alloc_gib={alloc_gib}, smoke={res['answers']}", flush=True)


if __name__ == "__main__":
    main()
