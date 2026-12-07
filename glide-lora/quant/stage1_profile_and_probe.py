"""Stage 1: Verify Blackwell sm_120 FP8 & NVFP4 kernels and profile AMMiE-2B GEMM fraction f."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_DIR = os.environ.get("AMMIE_MODEL_DIR", "/model")
OUT_JSON = os.environ.get("STAGE1_OUT", "/work/results/stage1_profile_and_probe.json")


def bench_cuda(fn, warmup=10, iters=40):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def probe_fp8_kernels(device):
    """Test torch._scaled_mm rowwise FP8 + vllm scaled_fp8_quant on sm_120."""
    from vllm import _custom_ops as vops

    results = {}
    torch.manual_seed(0)
    # Test shapes matching AMMiE-2B (gate_up, down_proj, in_proj_qkvz)
    shapes = [
        ("M256_gate_up", 256, 2048, 12288),
        ("M1024_gate_up", 1024, 2048, 12288),
        ("M4096_gate_up", 4096, 2048, 12288),
        ("M16384_gate_up", 16384, 2048, 12288),
        ("M1024_down", 1024, 6144, 2048),
        ("M4096_down", 4096, 6144, 2048),
        ("M16384_down", 16384, 6144, 2048),
    ]
    e4m3_max = 448.0
    eps = 1e-12

    for name, M, K, N in shapes:
        x = torch.randn(M, K, device=device, dtype=torch.bfloat16) * 0.5
        # Inject an all-zero row to test NaN safety!
        x[0].zero_()
        w = torch.randn(N, K, device=device, dtype=torch.bfloat16) * 0.02

        # Per-channel weight quantization (E4M3)
        w_amax = w.float().abs().amax(dim=1, keepdim=True).clamp(min=eps)
        w_scale = (w_amax / e4m3_max).to(torch.float32)  # [N, 1]
        w_fp8 = (w.float() / w_scale).clamp(-e4m3_max, e4m3_max).to(torch.float8_e4m3fn)
        w_fp8_t = w_fp8.t()  # [K, N] column-major contiguous for _scaled_mm
        w_scale_row = w_scale.t().contiguous()  # [1, N]

        ref = F.linear(x, w)

        # Method A: PyTorch native dynamic per-token + torch._scaled_mm
        def run_pt_fp8():
            x_amax = x.abs().amax(dim=1, keepdim=True).float().clamp(min=eps)
            x_scale = x_amax / e4m3_max  # [M, 1]
            x_fp8 = (x.float() / x_scale).clamp(-e4m3_max, e4m3_max).to(torch.float8_e4m3fn)
            return torch._scaled_mm(x_fp8, w_fp8_t, scale_a=x_scale, scale_b=w_scale_row, out_dtype=torch.bfloat16)

        # Method B: vllm scaled_fp8_quant (dynamic per-token CUDA kernel) + torch._scaled_mm
        def run_vllm_fp8():
            x_fp8, x_scale = vops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
            # vllm returns scale [M, 1]; clamp zero-row scale safely if needed
            return torch._scaled_mm(x_fp8, w_fp8_t, scale_a=x_scale, scale_b=w_scale_row, out_dtype=torch.bfloat16)

        # Check outputs & NaN safety
        y_pt = run_pt_fp8()
        y_vl = run_vllm_fp8()
        nan_pt = bool(torch.isnan(y_pt).any() or torch.isinf(y_pt).any())
        nan_vl = bool(torch.isnan(y_vl).any() or torch.isinf(y_vl).any())
        rel_l2_vl = float((y_vl.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-8))
        zero_row_max_vl = float(y_vl[0].abs().max())

        t_bf16 = bench_cuda(lambda: F.linear(x, w))
        t_vllm = bench_cuda(run_vllm_fp8)
        # Also time GEMM only (pre-quantized x) to see pure Tensor Core speedup vs quant overhead
        x_q0, x_s0 = vops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
        t_gemm_only = bench_cuda(
            lambda: torch._scaled_mm(x_q0, w_fp8_t, scale_a=x_s0, scale_b=w_scale_row, out_dtype=torch.bfloat16)
        )

        results[name] = {
            "bf16_ms": round(t_bf16, 4),
            "fp8_vllm_e2e_ms": round(t_vllm, 4),
            "fp8_gemm_only_ms": round(t_gemm_only, 4),
            "e2e_speedup": round(t_bf16 / t_vllm, 3),
            "gemm_only_speedup": round(t_bf16 / t_gemm_only, 3),
            "quant_overhead_ms": round(t_vllm - t_gemm_only, 4),
            "rel_l2_err": round(rel_l2_vl, 5),
            "nan_pt": nan_pt,
            "nan_vllm": nan_vl,
            "zero_row_max": zero_row_max_vl,
        }
    return results


def probe_nvfp4_kernels(device):
    """Test glide/nvfp4.py Triton quant + torch._scaled_mm FP4 on sm_120."""
    sys.path.insert(0, MODEL_DIR)
    from glide.nvfp4 import quantize_activation, to_blocked, E2M1_MAX, E4M3_MAX, BLOCK

    results = {}
    torch.manual_seed(0)
    shapes = [
        ("M256_gate_up", 256, 2048, 12288),
        ("M1024_gate_up", 1024, 2048, 12288),
        ("M4096_gate_up", 4096, 2048, 12288),
        ("M16384_gate_up", 16384, 2048, 12288),
        ("M1024_down", 1024, 6144, 2048),
        ("M4096_down", 4096, 6144, 2048),
        ("M16384_down", 16384, 6144, 2048),
    ]

    for name, M, K, N in shapes:
        x = torch.randn(M, K, device=device, dtype=torch.bfloat16) * 0.5
        x[0].zero_()
        w = torch.randn(N, K, device=device, dtype=torch.bfloat16) * 0.02

        g_w = (w.float().abs().amax().clamp(min=1e-12) / (E2M1_MAX * E4M3_MAX)).to(device=device, dtype=torch.float32)
        g_a = (x.float().abs().amax().clamp(min=1e-12) / (E2M1_MAX * E4M3_MAX)).to(device=device, dtype=torch.float32)
        qw, sw = quantize_activation(w, g_w)
        wq_t = qw.view(torch.float4_e2m1fn_x2).t()
        ws = sw.view(torch.float8_e4m3fn)
        g_out_f = float(g_a * g_w)

        ref = F.linear(x, w)

        def run_nvfp4():
            qa, sa = quantize_activation(x, g_a)
            y = torch._scaled_mm(qa.view(torch.float4_e2m1fn_x2), wq_t, sa.view(torch.float8_e4m3fn), ws, out_dtype=torch.bfloat16)
            y.mul_(g_out_f)
            return y

        y_fp4 = run_nvfp4()
        nan_fp4 = bool(torch.isnan(y_fp4).any() or torch.isinf(y_fp4).any())
        rel_l2 = float((y_fp4.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-8))
        zero_row_max = float(y_fp4[0].abs().max())

        t_bf16 = bench_cuda(lambda: F.linear(x, w))
        t_e2e = bench_cuda(run_nvfp4)
        qa0, sa0 = quantize_activation(x, g_a)
        def run_gemm_only():
            y = torch._scaled_mm(qa0.view(torch.float4_e2m1fn_x2), wq_t, sa0.view(torch.float8_e4m3fn), ws, out_dtype=torch.bfloat16)
            y.mul_(g_out_f)
            return y
        t_gemm_only = bench_cuda(run_gemm_only)

        results[name] = {
            "bf16_ms": round(t_bf16, 4),
            "nvfp4_e2e_ms": round(t_e2e, 4),
            "nvfp4_gemm_only_ms": round(t_gemm_only, 4),
            "e2e_speedup": round(t_bf16 / t_e2e, 3),
            "gemm_only_speedup": round(t_bf16 / t_gemm_only, 3),
            "quant_overhead_ms": round(t_e2e - t_gemm_only, 4),
            "rel_l2_err": round(rel_l2, 5),
            "nan": nan_fp4,
            "zero_row_max": zero_row_max,
        }
    return results


def profile_ammie_gemm_fraction(device):
    """Measure quantizable linear GEMM fraction f on AMMiE-2B across real shapes (eager & FastGlide)."""
    sys.path.insert(0, MODEL_DIR)
    sys.path.insert(0, "/opt")
    from glide.model import Glide

    glide = Glide.from_pretrained(MODEL_DIR, device=str(device), dtype=torch.bfloat16, vision=False)
    net = glide.network.eval()

    # Count exact parameters by category
    embed_params = sum(p.numel() for n, p in net.backbone.named_parameters() if "embed_tokens" in n)
    readout_params = sum(p.numel() for p in net.readout.parameters())
    quant_linear_names = []
    quant_linear_params = 0
    protected_linear_params = 0
    layer23_linear_params = 0
    for n, m in net.backbone.named_modules():
        if isinstance(m, nn.Linear):
            p_cnt = sum(p.numel() for p in m.parameters())
            if n.endswith(("in_proj_a", "in_proj_b")):
                protected_linear_params += p_cnt
            elif n.startswith("layers.23."):
                layer23_linear_params += p_cnt
            else:
                quant_linear_names.append(n)
                quant_linear_params += p_cnt
    total_params = sum(p.numel() for p in net.parameters())

    param_summary = {
        "total_params": total_params,
        "embed_params": embed_params,
        "readout_params": readout_params,
        "quant_linear_params_excl_l23": quant_linear_params,
        "layer23_linear_params": layer23_linear_params,
        "protected_ab_params": protected_linear_params,
        "num_quant_linears_excl_l23": len(quant_linear_names),
        "fp8_weight_savings_gib": round(quant_linear_params * 1.0 / (1024**3), 3),
        "nvfp4_weight_savings_gib": round(quant_linear_params * (2.0 - 0.5625) / (1024**3), 3),
    }

    # Profile with torch.profiler on Eager & FastGlide to get true CUDA kernel fraction f
    shapes = [(1, 256), (1, 1024), (1, 4096), (8, 1024), (16, 1024)]

    def profile_mode(label, run_net):
        out = {}
        for B, T in shapes:
            x = torch.randint(100, 10000, (B, T), device=device, dtype=torch.long)
            m = torch.ones((B, T), device=device, dtype=torch.long)
            with torch.no_grad():
                for _ in range(5):
                    run_net(x, m)
                torch.cuda.synchronize()
                t_wall = bench_cuda(lambda: run_net(x, m), warmup=3, iters=15)

                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA],
                    record_shapes=False,
                ) as prof:
                    for _ in range(5):
                        run_net(x, m)
                    torch.cuda.synchronize()

            tot_us = 0.0
            gemm_us = 0.0
            swiglu_gemm_us = 0.0
            for evt in prof.key_averages():
                cu = float(evt.device_time_total)
                if cu <= 0:
                    continue
                tot_us += cu
                k = evt.key.lower()
                if any(tok in k for tok in ("gemm", "cutlass", "cublas", "nvjet", "ampere_bf16", "sm120", "swiglu_gemm")):
                    gemm_us += cu
                    if "swiglu_gemm" in k:
                        swiglu_gemm_us += cu
            f = gemm_us / max(1e-6, tot_us)
            ceil_fp8 = 1.0 / ((1.0 - f) + f / 2.0)
            ceil_fp4 = 1.0 / ((1.0 - f) + f / 4.0)
            out[f"B{B}_T{T}"] = {
                "wall_ms": round(t_wall, 3),
                "cuda_kernel_ms": round(tot_us / 5000.0, 3),
                "gemm_ms": round(gemm_us / 5000.0, 3),
                "gemm_fraction_f": round(f, 4),
                "amdahl_fp8_k2_max": round(ceil_fp8, 3),
                "amdahl_nvfp4_k4_max": round(ceil_fp4, 3),
            }
        return out

    eager_prof = profile_mode("eager", net)
    # Apply FastGlide (without CUDA graphs so torch.profiler sees individual kernels!)
    from fast_glide import apply_fast_glide, for_arch
    cfg = for_arch("blackwell")
    cfg.enable_cuda_graphs = False
    cfg.enable_varlen_cuda_graphs = False
    apply_fast_glide(glide, cfg)
    fast_prof = profile_mode("fast_glide_no_cg", net)

    # Also measure BF16 allocated VRAM
    torch.cuda.synchronize()
    vram_alloc_gib = round(torch.cuda.memory_allocated(device) / (1024**3), 3)
    vram_reserved_gib = round(torch.cuda.max_memory_reserved(device) / (1024**3), 3)

    del glide, net
    torch.cuda.empty_cache()

    return {
        "param_summary": param_summary,
        "bf16_vram_alloc_gib": vram_alloc_gib,
        "bf16_vram_peak_reserved_gib": vram_reserved_gib,
        "eager_profile": eager_prof,
        "fast_glide_profile": fast_prof,
    }


def main():
    device = torch.device("cuda:0")
    print(f"[stage1] Device: {torch.cuda.get_device_name(0)}, cap={torch.cuda.get_device_capability(0)}", flush=True)
    out = {
        "gpu": torch.cuda.get_device_name(0),
        "compute_cap": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "fp8_microbench": probe_fp8_kernels(device),
        "nvfp4_microbench": probe_nvfp4_kernels(device),
        "ammie_profile": profile_ammie_gemm_fraction(device),
    }
    Path(OUT_JSON).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_JSON).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
