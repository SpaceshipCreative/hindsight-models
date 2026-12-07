"""Stage 4: Create real ModelOpt NVFP4 checkpoint (AMMiE-2B-NVFP4) natively compatible with
stock `glide/nvfp4.py` (`Glide.from_pretrained`), using:
  1. Non-causal calibration on stratified `calib_1024.jsonl`
  2. Mathematically invariant upstream SmoothQuant/AWQ scale folding
     (into Qwen3_5RMSNorm (1 + weight) and SwiGLU up_proj -> down_proj, ZERO extra runtime ops!)
  3. Exact post-fold per-tensor activation `input_scale` calibration
  4. Exact ModelOpt NVFP4 packing (`weight` uint8 [out, in/2], `weight_scale` float8_e4m3fn [out, in/16],
     `weight_scale_2` float32 [], `input_scale` float32 []) + real Blackwell reload verification.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

E2M1_MAX = 6.0
E4M3_MAX = 448.0
BLOCK = 16
AMAX_EPS = 1e-12
LM_PREFIX = "model.language_model."


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def pack_nvfp4_weight(w: torch.Tensor, g_w_override: float | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack [out, in] weight into exact ModelOpt NVFP4 tensors matching glide/nvfp4.py:
      - weight: uint8 [out, in/2] (low nibble = even index, high nibble = odd index)
      - weight_scale: float8_e4m3fn [out, in/16] (row-major)
      - weight_scale_2: float32 [] (= amax(W) / (6 * 448), clamped >= 1e-12)
    """
    wf = w.float()
    out_f, in_f = wf.shape
    assert in_f % 64 == 0, f"in_features must be divisible by 64, got {in_f}"
    if g_w_override is not None:
        g_w = torch.tensor(max(AMAX_EPS, float(g_w_override)), dtype=torch.float32, device=wf.device)
    else:
        g_w = wf.abs().amax().clamp(min=AMAX_EPS) / (E2M1_MAX * E4M3_MAX)
    wb = wf.view(out_f, in_f // BLOCK, BLOCK)
    b_amax = wb.abs().amax(dim=-1, keepdim=True)
    s8 = (b_amax / E2M1_MAX / g_w).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
    eff = s8.float() * g_w
    v = torch.where(eff > 0, wb / eff, torch.zeros_like(wb))
    a = v.abs()
    # Exact round-to-nearest-even matching glide/nvfp4.py lines 67-69
    code = (
        (a > 0.25).to(torch.int32)
        + (a >= 0.75).to(torch.int32)
        + (a > 1.25).to(torch.int32)
        + (a >= 1.75).to(torch.int32)
        + (a > 2.5).to(torch.int32)
        + (a >= 3.5).to(torch.int32)
        + (a > 5.0).to(torch.int32)
    )
    code = code | torch.where(v < 0, 8, 0)
    code = code.view(out_f, in_f // 2, 2)
    packed = (code[..., 0] | (code[..., 1] << 4)).to(torch.uint8).contiguous()
    ws = s8.squeeze(-1).contiguous()
    ws2 = g_w.to(torch.float32).reshape(())
    return packed, ws, ws2


@torch.no_grad()
def collect_activation_stats(
    network: nn.Module,
    rendered_calib: list[dict[str, Any]],
    left_pad: Any,
    pad_id: int,
    device: torch.device,
    target_names: set[str],
    token_budget: int = 8192,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Run non-causal forward passes on calib set and collect per-channel max and global amax."""
    ch_max: dict[str, torch.Tensor] = {}
    tensor_amax: dict[str, float] = {}
    handles = []

    def make_hook(name: str):
        def hook(_mod, inp, _out):
            x = inp[0]
            x2 = x.reshape(-1, x.shape[-1]).abs().float()
            cm = x2.amax(dim=0)
            tm = float(cm.max().item())
            if name not in ch_max:
                ch_max[name] = cm.clone()
                tensor_amax[name] = tm
            else:
                torch.maximum(ch_max[name], cm, out=ch_max[name])
                if tm > tensor_amax[name]:
                    tensor_amax[name] = tm
        return hook

    for n, m in network.backbone.named_modules():
        if isinstance(m, nn.Linear) and n in target_names:
            handles.append(m.register_forward_hook(make_hook(n)))

    order = sorted(range(len(rendered_calib)), key=lambda i: len(rendered_calib[i]["input_ids"]))
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and (j - i + 1) * len(rendered_calib[order[j]]["input_ids"]) <= token_budget:
            j += 1
        batch = [rendered_calib[k] for k in order[i:j]]
        x, mask = left_pad([b["input_ids"] for b in batch], pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = network(x, mask)
        i = j

    for h in handles:
        h.remove()
    return ch_max, tensor_amax


@torch.no_grad()
def apply_smoothquant_folding(
    backbone: nn.Module,
    ch_max: dict[str, torch.Tensor],
    exclude_layers: set[int],
    alpha_norm: float = 0.35,
    alpha_down: float = 0.50,
    s_min: float = 0.25,
    s_max: float = 4.0,
) -> dict[str, int]:
    """Fold mathematically invariant SmoothQuant/AWQ scales into upstream weights:
      1. Qwen3_5RMSNorm (`1 + weight`) -> downstream qkvzba / qkv / gate_up
      2. SwiGLU `up_proj` rows -> `down_proj` columns
    Zero extra runtime operations!
    """
    folded = {"norm_attn": 0, "norm_mlp": 0, "up_down": 0}
    for li, layer in enumerate(backbone.layers):
        if li in exclude_layers:
            continue

        # 1. input_layernorm -> attn projections
        if hasattr(layer, "linear_attn"):
            q_key = f"layers.{li}.linear_attn.in_proj_qkv"
            if q_key in ch_max:
                act_s = ch_max[q_key].clamp(min=1e-6)
                w_mods = [
                    layer.linear_attn.in_proj_qkv,
                    layer.linear_attn.in_proj_z,
                    layer.linear_attn.in_proj_a,
                    layer.linear_attn.in_proj_b,
                ]
                w_max = torch.stack([m.weight.float().abs().amax(dim=0) for m in w_mods]).amax(dim=0).clamp(min=1e-6)
                scale = (act_s.pow(alpha_norm) / w_max.pow(1.0 - alpha_norm)).clamp(s_min, s_max)
                # Fold into Qwen3_5RMSNorm: effective scale is (1 + weight)
                nw = layer.input_layernorm.weight
                w_eff = 1.0 + nw.float()
                nw.copy_((w_eff / scale - 1.0).to(nw.dtype))
                for m in w_mods:
                    m.weight.copy_((m.weight.float() * scale.unsqueeze(0)).to(m.weight.dtype))
                folded["norm_attn"] += 1
        elif hasattr(layer, "self_attn"):
            q_key = f"layers.{li}.self_attn.q_proj"
            if q_key in ch_max:
                act_s = ch_max[q_key].clamp(min=1e-6)
                w_mods = [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj]
                w_max = torch.stack([m.weight.float().abs().amax(dim=0) for m in w_mods]).amax(dim=0).clamp(min=1e-6)
                scale = (act_s.pow(alpha_norm) / w_max.pow(1.0 - alpha_norm)).clamp(s_min, s_max)
                nw = layer.input_layernorm.weight
                w_eff = 1.0 + nw.float()
                nw.copy_((w_eff / scale - 1.0).to(nw.dtype))
                for m in w_mods:
                    m.weight.copy_((m.weight.float() * scale.unsqueeze(0)).to(m.weight.dtype))
                folded["norm_attn"] += 1

        # 2. post_attention_layernorm -> gate_proj, up_proj
        g_key = f"layers.{li}.mlp.gate_proj"
        if g_key in ch_max:
            act_s = ch_max[g_key].clamp(min=1e-6)
            w_mods = [layer.mlp.gate_proj, layer.mlp.up_proj]
            w_max = torch.stack([m.weight.float().abs().amax(dim=0) for m in w_mods]).amax(dim=0).clamp(min=1e-6)
            scale = (act_s.pow(alpha_norm) / w_max.pow(1.0 - alpha_norm)).clamp(s_min, s_max)
            nw = layer.post_attention_layernorm.weight
            w_eff = 1.0 + nw.float()
            nw.copy_((w_eff / scale - 1.0).to(nw.dtype))
            for m in w_mods:
                m.weight.copy_((m.weight.float() * scale.unsqueeze(0)).to(m.weight.dtype))
            folded["norm_mlp"] += 1

        # 3. SwiGLU up_proj rows -> down_proj columns (exact invariance: silu(g) * (u/s) @ (W_d*s)^T)
        d_key = f"layers.{li}.mlp.down_proj"
        if d_key in ch_max:
            act_s = ch_max[d_key].clamp(min=1e-6)
            w_max = layer.mlp.down_proj.weight.float().abs().amax(dim=0).clamp(min=1e-6)
            scale = (act_s.pow(alpha_down) / w_max.pow(1.0 - alpha_down)).clamp(s_min, s_max)
            layer.mlp.up_proj.weight.copy_(
                (layer.mlp.up_proj.weight.float() / scale.unsqueeze(1)).to(layer.mlp.up_proj.weight.dtype)
            )
            layer.mlp.down_proj.weight.copy_(
                (layer.mlp.down_proj.weight.float() * scale.unsqueeze(0)).to(layer.mlp.down_proj.weight.dtype)
            )
            folded["up_down"] += 1

    return folded


def export_modelopt_nvfp4(
    src_dir: Path,
    out_dir: Path,
    backbone_sd: dict[str, torch.Tensor],
    quant_names: list[str],
    input_scales: dict[str, float],
    exclude_layers: set[int],
    extra_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Write a stock-compatible ModelOpt NVFP4 GLiDE checkpoint."""
    t0 = time.time()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy all non-weight files verbatim, then install upgraded native-CUDA glide/nvfp4.py if present
    shutil.copytree(
        src_dir,
        out_dir,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("model*.safetensors", "model.safetensors.index.json", ".cache", "__pycache__", "*.pyc"),
    )
    nvfp4_mod = Path(__file__).resolve().parent / "nvfp4_module.py"
    if nvfp4_mod.exists() and (out_dir / "glide").is_dir():
        shutil.copy2(nvfp4_mod, out_dir / "glide" / "nvfp4.py")

    quant_set = set(quant_names)
    # Compute shared global weight_scale_2 across fused groups (qkvz, qkv, gate_up) so FastGlide can fuse without requantization
    shared_gw: dict[str, float] = {}
    for mod_name in quant_names:
        w_t = backbone_sd[f"{mod_name}.weight"].float()
        shared_gw[mod_name] = float(w_t.abs().amax().clamp(min=AMAX_EPS).item()) / (E2M1_MAX * E4M3_MAX)
    for li in range(24):
        if li in exclude_layers:
            continue
        for grp in (
            (f"layers.{li}.linear_attn.in_proj_qkv", f"layers.{li}.linear_attn.in_proj_z"),
            (f"layers.{li}.self_attn.q_proj", f"layers.{li}.self_attn.k_proj", f"layers.{li}.self_attn.v_proj"),
            (f"layers.{li}.mlp.gate_proj", f"layers.{li}.mlp.up_proj"),
        ):
            present = [g for g in grp if g in shared_gw]
            if len(present) > 1:
                g_max = max(shared_gw[g] for g in present)
                for g in present:
                    shared_gw[g] = g_max

    idx_data = json.loads((src_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = sorted(set(idx_data["weight_map"].values()))

    new_wmap: dict[str, str] = {}
    bf16_bytes = 0
    nvfp4_bytes = 0
    packed_count = 0

    for shard in shards:
        out_tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(src_dir / shard), framework="pt", device="cpu") as f:
            meta = f.metadata() or {"format": "pt"}
            if "format" not in meta:
                meta["format"] = "pt"
            for k in f.keys():
                if k.startswith(LM_PREFIX):
                    rel = k[len(LM_PREFIX):]
                    if rel.endswith(".weight") and rel[:-len(".weight")] in quant_set:
                        mod_name = rel[:-len(".weight")]
                        w_t = backbone_sd[rel]
                        bf16_bytes += w_t.numel() * 2
                        qw, ws, ws2 = pack_nvfp4_weight(w_t, g_w_override=shared_gw[mod_name])
                        inp_s = torch.tensor(max(AMAX_EPS, float(input_scales[mod_name])), dtype=torch.float32)

                        k_w = f"{LM_PREFIX}{mod_name}.weight"
                        k_ws = f"{LM_PREFIX}{mod_name}.weight_scale"
                        k_ws2 = f"{LM_PREFIX}{mod_name}.weight_scale_2"
                        k_is = f"{LM_PREFIX}{mod_name}.input_scale"

                        out_tensors[k_w] = qw.cpu()
                        out_tensors[k_ws] = ws.cpu()
                        out_tensors[k_ws2] = ws2.cpu()
                        out_tensors[k_is] = inp_s.cpu()
                        for kk in (k_w, k_ws, k_ws2, k_is):
                            new_wmap[kk] = shard
                            nvfp4_bytes += out_tensors[kk].numel() * out_tensors[kk].element_size()
                        packed_count += 1
                    elif rel in backbone_sd:
                        # Possibly SmoothQuant-folded norm / in_proj_a / in_proj_b / excluded layer weight
                        t_new = backbone_sd[rel].cpu().contiguous()
                        out_tensors[k] = t_new
                        new_wmap[k] = shard
                    else:
                        out_tensors[k] = f.get_tensor(k)
                        new_wmap[k] = shard
                else:
                    out_tensors[k] = f.get_tensor(k)
                    new_wmap[k] = shard
        save_file(out_tensors, str(out_dir / shard), metadata=meta)

    assert packed_count == len(quant_set), f"Expected {len(quant_set)} packed modules, got {packed_count}"

    total_size = sum((out_dir / s).stat().st_size for s in shards)
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": new_wmap}, indent=2) + "\n",
        encoding="utf-8",
    )

    cfg_path = out_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    exclude_patterns = [
        f"{LM_PREFIX}embed_tokens",
        f"{LM_PREFIX}*norm*",
        f"{LM_PREFIX}*conv1d*",
        f"{LM_PREFIX}*in_proj_a",
        f"{LM_PREFIX}*in_proj_b",
        "readout",
    ] + [f"{LM_PREFIX}layers.{li}.*" for li in sorted(exclude_layers)]
    cfg["quantization_config"] = {
        "quant_method": "modelopt",
        "quant_algo": "NVFP4",
        "group_size": 16,
        "exclude_modules": exclude_patterns,
    }
    cfg_path.write_text(json.dumps(cfg, indent=4) + "\n", encoding="utf-8")

    manifest = {
        "source_model": str(src_dir),
        "quant_algo": "NVFP4",
        "format": "modelopt_nvfp4_group16",
        "excluded_layers": sorted(exclude_layers),
        "num_quantized_linears": packed_count,
        "quantized_bf16_gib": round(bf16_bytes / (1024**3), 4),
        "quantized_nvfp4_gib": round(nvfp4_bytes / (1024**3), 4),
        "weight_savings_gib": round((bf16_bytes - nvfp4_bytes) / (1024**3), 4),
        "checkpoint_total_gib": round(total_size / (1024**3), 4),
        "export_elapsed_s": round(time.time() - t0, 2),
        **extra_manifest,
    }
    (out_dir / "quant_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    p = argparse.ArgumentParser(description="Create calibrated SmoothQuant-folded ModelOpt NVFP4 AMMiE-2B checkpoint")
    p.add_argument("--model-dir", default="/model")
    p.add_argument("--calib-file", default="/work/data_v5_1/calib_1024.jsonl")
    p.add_argument("--output-dir", default="/work/models/AMMiE-2B-NVFP4")
    p.add_argument("--save-folded-bf16", default="/work/models/AMMiE-2B-folded-bf16-state.pt", help="Save folded BF16 state+scales for QAD init")
    p.add_argument("--exclude-layers", nargs="*", type=int, default=[23])
    p.add_argument("--no-smoothquant", action="store_true")
    p.add_argument("--alpha-norm", type=float, default=0.35)
    p.add_argument("--alpha-down", type=float, default=0.50)
    p.add_argument("--max-len", type=int, default=8192)
    args = p.parse_args()

    t0 = time.time()
    src_dir = Path(args.model_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    exclude_set = set(args.exclude_layers)

    sys.path.insert(0, str(src_dir))
    from glide.model import Glide, left_pad
    from glide.prompt import options_for

    device = torch.device("cuda:0")
    glide = Glide.from_pretrained(str(src_dir), device=str(device), dtype=torch.bfloat16, vision=False)
    net = glide.network.eval()

    # Render calibration prompts
    calib_rows = load_jsonl(args.calib_file)
    rendered = []
    for ex in calib_rows:
        q = ex["question"]
        opts = options_for(q)
        txt = glide.prompter.text(ex["state"], q, opts)
        ids = glide.tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) > args.max_len:
            half = args.max_len // 2
            ids = ids[:half] + ids[-(args.max_len - half):]
        rendered.append({"input_ids": ids, "n_opts": len(opts)})
    print(f"[stage4] Loaded {len(rendered)} calibration prompts", flush=True)

    # Identify quantizable linear projections
    quant_names = []
    for n, m in net.backbone.named_modules():
        if not isinstance(m, nn.Linear):
            continue
        if n.endswith(("in_proj_a", "in_proj_b")):
            continue
        parts = n.split(".")
        if len(parts) >= 2 and parts[0] == "layers" and parts[1].isdigit() and int(parts[1]) in exclude_set:
            continue
        quant_names.append(n)
    print(f"[stage4] Target quantizable linears: {len(quant_names)} (excluded layers: {sorted(exclude_set)})", flush=True)

    # Sanity check logits on 8 calib prompts BEFORE SmoothQuant folding
    x_chk, m_chk = left_pad([r["input_ids"] for r in rendered[:8]], glide.pad_id, device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits_before = net(x_chk, m_chk).float().clone()

    # Pass 1: Collect activation channel stats for SmoothQuant folding
    print("[stage4] Pass 1: Collecting non-causal activation stats on calib_1024...", flush=True)
    ch_max, tensor_amax = collect_activation_stats(
        net, rendered, left_pad, glide.pad_id, device, set(quant_names), token_budget=8192
    )

    fold_info = {"enabled": False}
    if not args.no_smoothquant:
        fold_counts = apply_smoothquant_folding(
            net.backbone, ch_max, exclude_set, alpha_norm=args.alpha_norm, alpha_down=args.alpha_down
        )
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits_after = net(x_chk, m_chk).float()
        max_fold_diff = float((logits_before - logits_after).abs().max().item())
        print(f"[stage4] SmoothQuant folded: {fold_counts}, BF16 invariance max|Δlogit|={max_fold_diff:.5f}", flush=True)
        assert max_fold_diff < 0.25, f"SmoothQuant folding invariance violated! max_diff={max_fold_diff}"
        fold_info = {
            "enabled": True,
            "alpha_norm": args.alpha_norm,
            "alpha_down": args.alpha_down,
            "folded_blocks": fold_counts,
            "bf16_invariance_max_logit_diff": round(max_fold_diff, 5),
        }

        # Pass 2: Recalibrate exact post-fold activation amax -> input_scale
        print("[stage4] Pass 2: Collecting post-fold activation amax for NVFP4 input_scale...", flush=True)
        _, tensor_amax = collect_activation_stats(
            net, rendered, left_pad, glide.pad_id, device, set(quant_names), token_budget=8192
        )

    # Unify input_scale across fused groups (qkv, gate_up, qkvz) so fused FastGlide NVFP4 shares 1 input_scale!
    # Also compute input_scale = amax / (6 * 448)
    raw_input_scales = {n: max(AMAX_EPS, tensor_amax[n] / (E2M1_MAX * E4M3_MAX)) for n in quant_names}
    for li in range(len(net.backbone.layers)):
        if li in exclude_set:
            continue
        for grp in (
            (f"layers.{li}.linear_attn.in_proj_qkv", f"layers.{li}.linear_attn.in_proj_z"),
            (f"layers.{li}.self_attn.q_proj", f"layers.{li}.self_attn.k_proj", f"layers.{li}.self_attn.v_proj"),
            (f"layers.{li}.mlp.gate_proj", f"layers.{li}.mlp.up_proj"),
        ):
            present = [g for g in grp if g in raw_input_scales]
            if len(present) > 1:
                shared = max(raw_input_scales[g] for g in present)
                for g in present:
                    raw_input_scales[g] = shared

    # Save folded BF16 state dict + calibrated input_scales for Stage 5 QAD warm-start
    backbone_sd = {k: v.detach().cpu() for k, v in net.backbone.state_dict().items()}
    if args.save_folded_bf16:
        Path(args.save_folded_bf16).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "backbone_sd": backbone_sd,
                "quant_names": quant_names,
                "input_scales": raw_input_scales,
                "exclude_layers": sorted(exclude_set),
            },
            args.save_folded_bf16,
        )
        print(f"[stage4] Saved folded BF16 state for QAD init to {args.save_folded_bf16}", flush=True)

    # Export real ModelOpt NVFP4 checkpoint
    manifest = export_modelopt_nvfp4(
        src_dir=src_dir,
        out_dir=out_dir,
        backbone_sd=backbone_sd,
        quant_names=quant_names,
        input_scales=raw_input_scales,
        exclude_layers=exclude_set,
        extra_manifest={
            "calib_file": args.calib_file,
            "calib_n": len(rendered),
            "smoothquant": fold_info,
            "total_elapsed_s": round(time.time() - t0, 2),
        },
    )
    print("[stage4] NVFP4 export manifest:", json.dumps(manifest, indent=2), flush=True)

    # Free calibration model and verify REAL reload via stock Glide.from_pretrained
    del glide, net, backbone_sd
    torch.cuda.empty_cache()

    for mod_k in list(sys.modules):
        if mod_k == "glide" or mod_k.startswith("glide."):
            del sys.modules[mod_k]
    sys.path.insert(0, str(out_dir))
    from glide.model import Glide as ReloadGlide

    g = ReloadGlide.from_pretrained(str(out_dir), device="cuda:0", dtype=torch.bfloat16, vision=False)
    assert g.quantization == "nvfp4", f"Expected nvfp4, got {g.quantization}"
    assert len(g.quantized_modules) == len(quant_names)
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
    print(f"[stage4] Verified stock Glide NVFP4 reload OK! modules={len(g.quantized_modules)}, alloc_gib={alloc_gib}, smoke={res['answers']}", flush=True)


if __name__ == "__main__":
    main()
