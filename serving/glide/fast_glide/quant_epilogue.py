"""Fused FP8 & NVFP4 activation-quantization epilogues + native CUDA NVFP4 kernel upgrade.

Eliminates standalone dynamic activation quantization launches and intermediate BF16 DRAM
round-trips across all 4 activation sites preceding quantized linears in AMMiE-2B / GLiDE-2B:
  1. `RMSNorm` & `Residual + RMSNorm` -> FP8 (E4M3 + per-token FP32 scale) or NVFP4 (packed E2M1 +
     cuBLAS 128x4 swizzled E4M3 block scales), with optional dual BF16 output for GDN `in_proj_ba`.
  2. `SwiGLU(gate_up)` -> FP8 or NVFP4 directly for `mlp.down_proj` (cuts 6144-wide BF16 write+read).
  3. `RMSNormGated` -> FP8 or NVFP4 directly for GDN `linear_attn.out_proj`.
  4. `StridedSigmoidGate` -> FP8 or NVFP4 directly for Full-Attn `self_attn.o_proj`.

Also upgrades stock `glide/nvfp4.py` `PackedLinear` modules at runtime to use native CUDA
`vllm._custom_ops.scaled_fp4_quant` (2.1x-2.7x faster standalone quant) and
`vllm._custom_ops.cutlass_scaled_fp4_mm` (fuses `alpha = g_a * g_w` inside the FP4 GEMM epilogue,
removing a full `[M, N]` BF16 `mul_` read+write pass per GEMM).
"""
from __future__ import annotations

import types
import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

try:
    from vllm import _custom_ops as _vllm_ops
    _HAS_VLLM_FP4_QUANT = hasattr(_vllm_ops, "scaled_fp4_quant")
    _HAS_VLLM_FP4_MM = hasattr(_vllm_ops, "cutlass_scaled_fp4_mm")
except Exception:  # pragma: no cover
    _vllm_ops = None
    _HAS_VLLM_FP4_QUANT = False
    _HAS_VLLM_FP4_MM = False

E4M3_MAX = 448.0
AMAX_EPS = 1e-12
NVFP4_BLOCK = 16


def is_fp8_linear(m: nn.Module) -> bool:
    return hasattr(m, "weight_scale") and hasattr(m, "_wq_t") and not isinstance(m, nn.Linear)


def is_nvfp4_linear(m: nn.Module) -> bool:
    return hasattr(m, "qweight") and hasattr(m, "wscale") and hasattr(m, "g_a") and not isinstance(m, nn.Linear)


def quant_kind(m: nn.Module | None) -> str | None:
    if m is None:
        return None
    if is_fp8_linear(m):
        return "fp8"
    if is_nvfp4_linear(m):
        return "nvfp4"
    return None


def upgrade_quant_linear(m: nn.Module) -> str | None:
    """Attach `forward_quantized` and (for NVFP4) native CUDA `scaled_fp4_quant` + `cutlass_scaled_fp4_mm`."""
    if is_fp8_linear(m):
        if not hasattr(m, "forward_quantized"):
            def _fp8_fwd_q(self, xa: torch.Tensor, sa: torch.Tensor, lead_shape: tuple[int, ...]) -> torch.Tensor:
                y = torch._scaled_mm(xa, self._wq_t, scale_a=sa, scale_b=self._ws_row, out_dtype=torch.bfloat16)
                return y if len(lead_shape) == 1 else y.reshape(*lead_shape, self.out_features)
            m.forward_quantized = types.MethodType(_fp8_fwd_q, m)
        return "fp8"

    if is_nvfp4_linear(m):
        # Populate precomputed views/scalars for vllm CUDA ops (safe on both stock & upgraded glide/nvfp4.py)
        m._ws_2d = m.wscale.view(torch.float8_e4m3fn).reshape(-1, m.in_features // NVFP4_BLOCK)
        m._inv_g_a = (1.0 / m.g_a.detach().float()).reshape(1).contiguous()
        m._g_out_1d = m.g_out.detach().float().reshape(1).contiguous()

        def _nvfp4_fwd_q(self, qa: torch.Tensor, sa: torch.Tensor, lead_shape: tuple[int, ...]) -> torch.Tensor:
            if _HAS_VLLM_FP4_MM:
                y = _vllm_ops.cutlass_scaled_fp4_mm(
                    qa, self.qweight, sa, self._ws_2d, self._g_out_1d, torch.bfloat16
                )
            else:
                y = torch._scaled_mm(
                    qa.view(torch.float4_e2m1fn_x2),
                    self._wq,
                    sa.view(torch.float8_e4m3fn).reshape(-1),
                    self._ws,
                    out_dtype=torch.bfloat16,
                )
                y.mul_(self.g_out_f)
            return y if len(lead_shape) == 1 else y.reshape(*lead_shape, self.out_features)

        def _nvfp4_fwd_fast(self, x: torch.Tensor) -> torch.Tensor:
            sh = x.shape
            x2 = x if x.dim() == 2 else x.reshape(-1, sh[-1])
            if _HAS_VLLM_FP4_QUANT and x2.is_cuda and x2.dtype in (torch.bfloat16, torch.float16):
                xc = x2 if x2.is_contiguous() else x2.contiguous()
                qa, sa = _vllm_ops.scaled_fp4_quant(xc, self._inv_g_a)
            else:
                nv_mod = __import__(type(self).__module__, fromlist=["quantize_activation"])
                qa, sa = nv_mod.quantize_activation(x2, self.g_a)
            return self.forward_quantized(qa, sa, sh[:-1])

        m.forward_quantized = types.MethodType(_nvfp4_fwd_q, m)
        m.forward = types.MethodType(_nvfp4_fwd_fast, m)
        return "nvfp4"

    return None


# ---------------------------------------------------------------------------
# Shared Triton NVFP4 block-quantization helper (matches ModelOpt / vLLM 100%)
# ---------------------------------------------------------------------------

@triton.jit
def _nvfp4_quant_blocks(y_blk, g, NB: tl.constexpr):
    """Quantize FP32 tensor `y_blk` of shape (NB, 16) into packed uint8 (NB, 8) and e4m3 scales (NB,)."""
    amax = tl.max(tl.abs(y_blk), axis=1)
    s8 = tl.minimum(amax / 6.0 / g, 448.0).to(tl.float8e4nv)
    eff = s8.to(tl.float32) * g
    v = tl.where(eff[:, None] > 0.0, y_blk / eff[:, None], 0.0)
    a = tl.abs(v)
    code = (
        (a > 0.25).to(tl.int32)
        + (a >= 0.75).to(tl.int32)
        + (a > 1.25).to(tl.int32)
        + (a >= 1.75).to(tl.int32)
        + (a > 2.5).to(tl.int32)
        + (a >= 3.5).to(tl.int32)
        + (a > 5.0).to(tl.int32)
    )
    code = code | tl.where(v < 0.0, 8, 0)
    code = tl.reshape(code, (NB, 8, 2))
    lo, hi = tl.split(code)
    packed = (lo | (hi << 4)).to(tl.uint8)
    return packed, s8.to(tl.uint8, bitcast=True)


# ---------------------------------------------------------------------------
# 1. Fused Qwen3.5 RMSNorm (+optional residual) -> FP8 or NVFP4 (+optional BF16)
# ---------------------------------------------------------------------------

@triton.jit
def _qwen35_rmsnorm_quant_fp8_kernel(
    X_ptr,
    W_ptr,
    Q_ptr,
    S_ptr,
    Y_bf16_ptr,
    stride_x_row,
    N: tl.constexpr,
    eps,
    BLOCK_SIZE: tl.constexpr,
    WRITE_BF16: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x = tl.load(X_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0)

    var = tl.sum(x * x, axis=0) / N
    rstd = libdevice.rsqrt(var + eps)
    y_bf16 = (x * rstd * w).to(tl.bfloat16, fp_downcast_rounding="rtne")
    if WRITE_BF16:
        tl.store(Y_bf16_ptr + row * N + cols, y_bf16, mask=mask)

    y = tl.where(mask, y_bf16.to(tl.float32), 0.0)
    amax = tl.max(tl.abs(y), axis=0)
    scale = tl.maximum(amax, 1e-12) / 448.0
    inv_scale = 1.0 / scale
    q = tl.minimum(tl.maximum(y * inv_scale, -448.0), 448.0).to(tl.float8e4nv)

    tl.store(Q_ptr + row * N + cols, q, mask=mask)
    tl.store(S_ptr + row, scale)


@triton.jit
def _qwen35_residual_rmsnorm_quant_fp8_kernel(
    X_ptr,
    R_ptr,
    W_ptr,
    Q_ptr,
    S_ptr,
    R_out_ptr,
    Y_bf16_ptr,
    N: tl.constexpr,
    eps,
    BLOCK_SIZE: tl.constexpr,
    WRITE_RESIDUAL: tl.constexpr,
    WRITE_BF16: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    off = row * N + cols

    x = tl.load(X_ptr + off, mask=mask, other=0.0)
    r = tl.load(R_ptr + off, mask=mask, other=0.0)
    added = (r.to(tl.float32) + x.to(tl.float32)).to(tl.bfloat16, fp_downcast_rounding="rtne")
    if WRITE_RESIDUAL:
        tl.store(R_out_ptr + off, added, mask=mask)

    h = added.to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0)
    var = tl.sum(h * h, axis=0) / N
    rstd = libdevice.rsqrt(var + eps)
    y_bf16 = (h * rstd * w).to(tl.bfloat16, fp_downcast_rounding="rtne")
    if WRITE_BF16:
        tl.store(Y_bf16_ptr + off, y_bf16, mask=mask)

    y = tl.where(mask, y_bf16.to(tl.float32), 0.0)
    amax = tl.max(tl.abs(y), axis=0)
    scale = tl.maximum(amax, 1e-12) / 448.0
    inv_scale = 1.0 / scale
    q = tl.minimum(tl.maximum(y * inv_scale, -448.0), 448.0).to(tl.float8e4nv)

    tl.store(Q_ptr + off, q, mask=mask)
    tl.store(S_ptr + row, scale)


@triton.jit
def _qwen35_rmsnorm_quant_nvfp4_kernel(
    X_ptr,
    W_ptr,
    G_ptr,
    Q_ptr,
    SC_ptr,
    Y_bf16_ptr,
    M,
    stride_x_row,
    N: tl.constexpr,
    KB: tl.constexpr,
    NC: tl.constexpr,
    eps,
    WRITE_BF16: tl.constexpr,
):
    row = tl.program_id(0)
    c = tl.arange(0, KB)
    rt = row % 128
    sc_off = ((row // 128) * NC + (c // 4)) * 512 + (rt % 32) * 16 + (rt // 32) * 4 + (c % 4)
    if row >= M:
        tl.store(SC_ptr + sc_off, tl.zeros((KB,), dtype=tl.uint8))
        return

    cols = tl.arange(0, N)
    x = tl.load(X_ptr + row * stride_x_row + cols).to(tl.float32)
    w = tl.load(W_ptr + cols)

    var = tl.sum(x * x, axis=0) / N
    rstd = libdevice.rsqrt(var + eps)
    y_bf16 = (x * rstd * w).to(tl.bfloat16, fp_downcast_rounding="rtne")
    if WRITE_BF16:
        tl.store(Y_bf16_ptr + row * N + cols, y_bf16)

    g = tl.load(G_ptr)
    y_blk = tl.reshape(y_bf16.to(tl.float32), (KB, 16))
    packed, s8_u8 = _nvfp4_quant_blocks(y_blk, g, KB)
    tl.store(Q_ptr + row * (N // 2) + tl.arange(0, N // 2), tl.reshape(packed, (N // 2,)))
    tl.store(SC_ptr + sc_off, s8_u8)


@triton.jit
def _qwen35_residual_rmsnorm_quant_nvfp4_kernel(
    X_ptr,
    R_ptr,
    W_ptr,
    G_ptr,
    Q_ptr,
    SC_ptr,
    R_out_ptr,
    Y_bf16_ptr,
    M,
    N: tl.constexpr,
    KB: tl.constexpr,
    NC: tl.constexpr,
    eps,
    WRITE_RESIDUAL: tl.constexpr,
    WRITE_BF16: tl.constexpr,
):
    row = tl.program_id(0)
    c = tl.arange(0, KB)
    rt = row % 128
    sc_off = ((row // 128) * NC + (c // 4)) * 512 + (rt % 32) * 16 + (rt // 32) * 4 + (c % 4)
    if row >= M:
        tl.store(SC_ptr + sc_off, tl.zeros((KB,), dtype=tl.uint8))
        return

    cols = tl.arange(0, N)
    off = row * N + cols
    x = tl.load(X_ptr + off)
    r = tl.load(R_ptr + off)
    added = (r.to(tl.float32) + x.to(tl.float32)).to(tl.bfloat16, fp_downcast_rounding="rtne")
    if WRITE_RESIDUAL:
        tl.store(R_out_ptr + off, added)

    h = added.to(tl.float32)
    w = tl.load(W_ptr + cols)
    var = tl.sum(h * h, axis=0) / N
    rstd = libdevice.rsqrt(var + eps)
    y_bf16 = (h * rstd * w).to(tl.bfloat16, fp_downcast_rounding="rtne")
    if WRITE_BF16:
        tl.store(Y_bf16_ptr + off, y_bf16)

    g = tl.load(G_ptr)
    y_blk = tl.reshape(y_bf16.to(tl.float32), (KB, 16))
    packed, s8_u8 = _nvfp4_quant_blocks(y_blk, g, KB)
    tl.store(Q_ptr + row * (N // 2) + tl.arange(0, N // 2), tl.reshape(packed, (N // 2,)))
    tl.store(SC_ptr + sc_off, s8_u8)


def fused_qwen35_rmsnorm_quant_fp8(
    x: torch.Tensor,
    w_fp32: torch.Tensor,
    eps: float,
    num_warps: int = 4,
    write_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    *lead, N = x.shape
    xc = x if x.is_contiguous() else x.contiguous()
    x2d = xc.view(-1, N)
    M = x2d.shape[0]
    BLOCK_SIZE = triton.next_power_of_2(N)
    q = torch.empty((M, N), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((M, 1), device=x.device, dtype=torch.float32)
    y_bf16 = torch.empty(x.shape, device=x.device, dtype=x.dtype) if write_bf16 else q
    _qwen35_rmsnorm_quant_fp8_kernel[(M,)](
        x2d, w_fp32, q, s, y_bf16.view(M, N) if write_bf16 else q,
        x2d.stride(0), N=N, eps=eps, BLOCK_SIZE=BLOCK_SIZE, WRITE_BF16=write_bf16,
        num_warps=num_warps,
    )
    return q, s, (y_bf16 if write_bf16 else None)


def fused_qwen35_residual_rmsnorm_quant_fp8(
    x: torch.Tensor,
    residual: torch.Tensor,
    w_fp32: torch.Tensor,
    eps: float,
    num_warps: int = 4,
    write_residual: bool = True,
    write_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    *lead, N = x.shape
    xc = x if x.is_contiguous() else x.contiguous()
    rc = residual if residual.is_contiguous() else residual.contiguous()
    M = xc.numel() // N
    BLOCK_SIZE = triton.next_power_of_2(N)
    q = torch.empty((M, N), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((M, 1), device=x.device, dtype=torch.float32)
    r_out = torch.empty_like(rc) if write_residual else rc
    y_bf16 = torch.empty_like(xc) if write_bf16 else xc
    _qwen35_residual_rmsnorm_quant_fp8_kernel[(M,)](
        xc, rc, w_fp32, q, s, r_out, y_bf16,
        N=N, eps=eps, BLOCK_SIZE=BLOCK_SIZE,
        WRITE_RESIDUAL=write_residual, WRITE_BF16=write_bf16,
        num_warps=num_warps,
    )
    return q, s, (r_out if write_residual else None), (y_bf16 if write_bf16 else None)


def fused_qwen35_rmsnorm_quant_nvfp4(
    x: torch.Tensor,
    w_fp32: torch.Tensor,
    g_a: torch.Tensor,
    eps: float,
    num_warps: int = 4,
    write_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    *lead, N = x.shape
    xc = x if x.is_contiguous() else x.contiguous()
    x2d = xc.view(-1, N)
    M = x2d.shape[0]
    KB = N // NVFP4_BLOCK
    NC = KB // 4
    m_pad = ((M + 127) // 128) * 128
    q = torch.empty((M, N // 2), device=x.device, dtype=torch.uint8)
    sc = torch.empty((m_pad, KB), device=x.device, dtype=torch.float8_e4m3fn)
    y_bf16 = torch.empty(x.shape, device=x.device, dtype=x.dtype) if write_bf16 else x2d
    _qwen35_rmsnorm_quant_nvfp4_kernel[(m_pad,)](
        x2d, w_fp32, g_a, q, sc.view(torch.uint8), y_bf16.view(M, N) if write_bf16 else x2d,
        M, x2d.stride(0), N=N, KB=KB, NC=NC, eps=eps, WRITE_BF16=write_bf16,
        num_warps=num_warps,
    )
    return q, sc, (y_bf16 if write_bf16 else None)


def fused_qwen35_residual_rmsnorm_quant_nvfp4(
    x: torch.Tensor,
    residual: torch.Tensor,
    w_fp32: torch.Tensor,
    g_a: torch.Tensor,
    eps: float,
    num_warps: int = 4,
    write_residual: bool = True,
    write_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    *lead, N = x.shape
    xc = x if x.is_contiguous() else x.contiguous()
    rc = residual if residual.is_contiguous() else residual.contiguous()
    M = xc.numel() // N
    KB = N // NVFP4_BLOCK
    NC = KB // 4
    m_pad = ((M + 127) // 128) * 128
    q = torch.empty((M, N // 2), device=x.device, dtype=torch.uint8)
    sc = torch.empty((m_pad, KB), device=x.device, dtype=torch.float8_e4m3fn)
    r_out = torch.empty_like(rc) if write_residual else rc
    y_bf16 = torch.empty_like(xc) if write_bf16 else xc
    _qwen35_residual_rmsnorm_quant_nvfp4_kernel[(m_pad,)](
        xc, rc, w_fp32, g_a, q, sc.view(torch.uint8), r_out, y_bf16,
        M, N=N, KB=KB, NC=NC, eps=eps,
        WRITE_RESIDUAL=write_residual, WRITE_BF16=write_bf16,
        num_warps=num_warps,
    )
    return q, sc, (r_out if write_residual else None), (y_bf16 if write_bf16 else None)


# ---------------------------------------------------------------------------
# 2. Fused SwiGLU(gate_up) -> FP8 or NVFP4 (mlp.down_proj input, INTER=6144)
# ---------------------------------------------------------------------------

@triton.jit
def _swiglu_quant_fp8_kernel(
    GU_ptr,
    Q_ptr,
    S_ptr,
    stride_gu_row,
    INTER: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Two-pass L1-cached fused SwiGLU + per-token FP8 quantization (1 program per row).
    Avoids writing or reading the [M, 6144] BF16 intermediate to DRAM."""
    row = tl.program_id(0)
    base = row * stride_gu_row

    # Pass 1: find row-wise amax of exact BF16-rounded SwiGLU(g, u)
    row_amax = 0.0
    for start in tl.static_range(0, INTER, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < INTER
        g = tl.load(GU_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(GU_ptr + base + INTER + offs, mask=mask, other=0.0).to(tl.float32)
        silu_g = tl.div_rn(g, 1.0 + libdevice.exp(-g)).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        y = (silu_g * u).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        y = tl.where(mask, y, 0.0)
        row_amax = tl.maximum(row_amax, tl.max(tl.abs(y), axis=0))

    scale = tl.maximum(row_amax, 1e-12) / 448.0
    inv_scale = 1.0 / scale
    tl.store(S_ptr + row, scale)

    # Pass 2: quantize from L1-hot gate_up and stream FP8 bytes directly to DRAM
    q_base = row * INTER
    for start in tl.static_range(0, INTER, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < INTER
        g = tl.load(GU_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(GU_ptr + base + INTER + offs, mask=mask, other=0.0).to(tl.float32)
        silu_g = tl.div_rn(g, 1.0 + libdevice.exp(-g)).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        y = (silu_g * u).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        q = tl.minimum(tl.maximum(y * inv_scale, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(Q_ptr + q_base + offs, q, mask=mask)


@triton.jit
def _swiglu_quant_nvfp4_kernel(
    GU_ptr,
    G_ptr,
    Q_ptr,
    SC_ptr,
    M,
    stride_gu_row,
    INTER: tl.constexpr,
    KB: tl.constexpr,
    NC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NB: tl.constexpr,
):
    """Single-pass tile-independent fused SwiGLU + NVFP4 block quantization."""
    row = tl.program_id(0)
    pid_col = tl.program_id(1)
    c = pid_col * NB + tl.arange(0, NB)
    rt = row % 128
    sc_off = ((row // 128) * NC + (c // 4)) * 512 + (rt % 32) * 16 + (rt // 32) * 4 + (c % 4)
    if row >= M:
        tl.store(SC_ptr + sc_off, tl.zeros((NB,), dtype=tl.uint8))
        return

    offs = pid_col * BLOCK_N + tl.arange(0, BLOCK_N)
    base = row * stride_gu_row
    g = tl.load(GU_ptr + base + offs).to(tl.float32)
    u = tl.load(GU_ptr + base + INTER + offs).to(tl.float32)

    silu_g = tl.div_rn(g, 1.0 + libdevice.exp(-g)).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    y = (silu_g * u).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)

    g_scale = tl.load(G_ptr)
    y_blk = tl.reshape(y, (NB, 16))
    packed, s8_u8 = _nvfp4_quant_blocks(y_blk, g_scale, NB)
    q_offs = pid_col * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
    tl.store(Q_ptr + row * (INTER // 2) + q_offs, tl.reshape(packed, (BLOCK_N // 2,)))
    tl.store(SC_ptr + sc_off, s8_u8)


def fused_swiglu_quant_fp8(
    gate_up: torch.Tensor,
    block_n: int = 2048,
    num_warps: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    *lead, two_inter = gate_up.shape
    inter = two_inter // 2
    gu2d = gate_up.view(-1, two_inter)
    M = gu2d.shape[0]
    q = torch.empty((M, inter), device=gate_up.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((M, 1), device=gate_up.device, dtype=torch.float32)
    _swiglu_quant_fp8_kernel[(M,)](
        gu2d, q, s,
        gu2d.stride(0),
        INTER=inter, BLOCK_N=block_n,
        num_warps=num_warps,
    )
    return q, s, tuple(lead)


def fused_swiglu_quant_nvfp4(
    gate_up: torch.Tensor,
    g_a: torch.Tensor,
    block_n: int = 1024,
    num_warps: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    *lead, two_inter = gate_up.shape
    inter = two_inter // 2
    gu2d = gate_up.view(-1, two_inter)
    M = gu2d.shape[0]
    KB = inter // NVFP4_BLOCK
    NC = KB // 4
    NB = block_n // NVFP4_BLOCK
    m_pad = ((M + 127) // 128) * 128
    q = torch.empty((M, inter // 2), device=gate_up.device, dtype=torch.uint8)
    sc = torch.empty((m_pad, KB), device=gate_up.device, dtype=torch.float8_e4m3fn)
    grid = (m_pad, inter // block_n)
    _swiglu_quant_nvfp4_kernel[grid](
        gu2d, g_a, q, sc.view(torch.uint8),
        M, gu2d.stride(0),
        INTER=inter, KB=KB, NC=NC, BLOCK_N=block_n, NB=NB,
        num_warps=num_warps,
    )
    return q, sc, tuple(lead)


# ---------------------------------------------------------------------------
# 3. Fused Qwen3.5 RMSNormGated -> FP8 or NVFP4 (GDN out_proj input, H=16, D=128)
# ---------------------------------------------------------------------------

@triton.jit
def _qwen35_rmsnorm_gated_quant_fp8_kernel(
    X_ptr,
    G_ptr,
    W_ptr,
    Q_ptr,
    S_ptr,
    stride_g_tok,
    H: tl.constexpr,
    D: tl.constexpr,
    eps,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Single-pass per-token RMSNormGated + FP8 quantization over [H, D] = [16, 128] = 2048 elements."""
    tok = tl.program_id(0)
    h = tl.arange(0, BLOCK_H)
    d = tl.arange(0, BLOCK_D)
    hmask = h < H
    dmask = d < D
    mask = hmask[:, None] & dmask[None, :]

    x_offs = (tok * H + h)[:, None] * D + d[None, :]
    g_offs = (tok * stride_g_tok + h * D)[:, None] + d[None, :]

    x = tl.load(X_ptr + x_offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G_ptr + g_offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + d, mask=dmask, other=0.0)

    var = tl.sum(x * x, axis=1) / D
    rstd = libdevice.rsqrt(var + eps)[:, None]

    normed = (x * rstd).to(tl.bfloat16, fp_downcast_rounding="rtne")
    scaled = (normed.to(tl.float32) * w[None, :].to(tl.float32)).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    silu_g = tl.div_rn(g, 1.0 + libdevice.exp(-g))
    y = (scaled * silu_g).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    y = tl.where(mask, y, 0.0)

    amax = tl.max(tl.abs(y))
    scale = tl.maximum(amax, 1e-12) / 448.0
    inv_scale = 1.0 / scale
    q = tl.minimum(tl.maximum(y * inv_scale, -448.0), 448.0).to(tl.float8e4nv)

    tl.store(Q_ptr + x_offs, q, mask=mask)
    tl.store(S_ptr + tok, scale)


@triton.jit
def _qwen35_rmsnorm_gated_quant_nvfp4_kernel(
    X_ptr,
    G_ptr,
    W_ptr,
    GA_ptr,
    Q_ptr,
    SC_ptr,
    M,
    stride_g_tok,
    H: tl.constexpr,
    D: tl.constexpr,
    KB: tl.constexpr,
    NC: tl.constexpr,
    eps,
):
    """Single-pass per-token RMSNormGated + NVFP4 block quantization over [H, D] = [16, 128] = 2048."""
    tok = tl.program_id(0)
    c = tl.arange(0, KB)
    rt = tok % 128
    sc_off = ((tok // 128) * NC + (c // 4)) * 512 + (rt % 32) * 16 + (rt // 32) * 4 + (c % 4)
    if tok >= M:
        tl.store(SC_ptr + sc_off, tl.zeros((KB,), dtype=tl.uint8))
        return

    h = tl.arange(0, H)
    d = tl.arange(0, D)
    x_offs = (tok * H + h)[:, None] * D + d[None, :]
    g_offs = (tok * stride_g_tok + h * D)[:, None] + d[None, :]

    x = tl.load(X_ptr + x_offs).to(tl.float32)
    g = tl.load(G_ptr + g_offs).to(tl.float32)
    w = tl.load(W_ptr + d)

    var = tl.sum(x * x, axis=1) / D
    rstd = libdevice.rsqrt(var + eps)[:, None]

    normed = (x * rstd).to(tl.bfloat16, fp_downcast_rounding="rtne")
    scaled = (normed.to(tl.float32) * w[None, :].to(tl.float32)).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    silu_g = tl.div_rn(g, 1.0 + libdevice.exp(-g))
    y = (scaled * silu_g).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)

    g_scale = tl.load(GA_ptr)
    y_blk = tl.reshape(y, (KB, 16))
    packed, s8_u8 = _nvfp4_quant_blocks(y_blk, g_scale, KB)
    tl.store(Q_ptr + tok * (H * D // 2) + tl.arange(0, H * D // 2), tl.reshape(packed, (H * D // 2,)))
    tl.store(SC_ptr + sc_off, s8_u8)


def fused_qwen35_rmsnorm_gated_quant_fp8(
    x: torch.Tensor,
    gate: torch.Tensor,
    w_bf16: torch.Tensor,
    eps: float,
    num_heads: int = 16,
    gate_tok_stride: int | None = None,
    num_warps: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """x: [M * H, D] bf16 -> (q [M, H*D] fp8, s [M, 1] fp32)."""
    D = x.shape[-1]
    xc = x if x.is_contiguous() else x.contiguous()
    M = (xc.numel() // D) // num_heads
    if gate_tok_stride is not None and gate.stride(-1) == 1:
        gc = gate
        stride_g_tok = gate_tok_stride
    else:
        gc = gate if gate.is_contiguous() else gate.contiguous()
        stride_g_tok = num_heads * D
    q = torch.empty((M, num_heads * D), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((M, 1), device=x.device, dtype=torch.float32)
    _qwen35_rmsnorm_gated_quant_fp8_kernel[(M,)](
        xc, gc, w_bf16, q, s,
        stride_g_tok,
        H=num_heads, D=D, eps=eps,
        BLOCK_H=triton.next_power_of_2(num_heads),
        BLOCK_D=triton.next_power_of_2(D),
        num_warps=num_warps,
    )
    return q, s


def fused_qwen35_rmsnorm_gated_quant_nvfp4(
    x: torch.Tensor,
    gate: torch.Tensor,
    w_bf16: torch.Tensor,
    g_a: torch.Tensor,
    eps: float,
    num_heads: int = 16,
    gate_tok_stride: int | None = None,
    block_m: int = 4,
    num_warps: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """x: [M * H, D] bf16 -> (q [M, H*D/2] uint8, sc [M_pad, H*D/16] fp8_e4m3fn)."""
    D = x.shape[-1]
    xc = x if x.is_contiguous() else x.contiguous()
    M = (xc.numel() // D) // num_heads
    K = num_heads * D
    KB = K // NVFP4_BLOCK
    NC = KB // 4
    m_pad = ((M + 127) // 128) * 128
    if gate_tok_stride is not None and gate.stride(-1) == 1:
        gc = gate
        stride_g_tok = gate_tok_stride
    else:
        gc = gate if gate.is_contiguous() else gate.contiguous()
        stride_g_tok = K
    q = torch.empty((M, K // 2), device=x.device, dtype=torch.uint8)
    sc = torch.empty((m_pad, KB), device=x.device, dtype=torch.float8_e4m3fn)
    _qwen35_rmsnorm_gated_quant_nvfp4_kernel[(m_pad,)](
        xc, gc, w_bf16, g_a, q, sc.view(torch.uint8),
        M, stride_g_tok,
        H=num_heads, D=D, KB=KB, NC=NC, eps=eps,
        num_warps=num_warps,
    )
    return q, sc


# ---------------------------------------------------------------------------
# 4. Fused StridedSigmoidGate -> FP8 or NVFP4 (Full-Attn o_proj input, H=8, D=256)
# ---------------------------------------------------------------------------

@triton.jit
def _strided_sigmoid_gate_quant_fp8_kernel(
    A_ptr,
    G_ptr,
    Q_ptr,
    S_ptr,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    stride_ab,
    stride_at,
    stride_ah,
    stride_gb,
    stride_gt,
    stride_gh,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Single-pass per-token strided sigmoid gate + FP8 quantization over [H, D] = [8, 256] = 2048."""
    bt = tl.program_id(0)
    t = bt % T
    b = bt // T

    h = tl.arange(0, BLOCK_H)
    d = tl.arange(0, BLOCK_D)
    hmask = h < H
    dmask = d < D
    mask = hmask[:, None] & dmask[None, :]

    a_offs = b * stride_ab + t * stride_at + h[:, None] * stride_ah + d[None, :]
    g_offs = b * stride_gb + t * stride_gt + h[:, None] * stride_gh + d[None, :]

    a = tl.load(A_ptr + a_offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G_ptr + g_offs, mask=mask, other=0.0).to(tl.float32)
    sig_g = tl.div_rn(1.0, 1.0 + libdevice.exp(-g)).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    y = (a * sig_g).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    y = tl.where(mask, y, 0.0)

    amax = tl.max(tl.abs(y))
    scale = tl.maximum(amax, 1e-12) / 448.0
    inv_scale = 1.0 / scale
    q = tl.minimum(tl.maximum(y * inv_scale, -448.0), 448.0).to(tl.float8e4nv)

    q_offs = (bt * H + h)[:, None] * D + d[None, :]
    tl.store(Q_ptr + q_offs, q, mask=mask)
    tl.store(S_ptr + bt, scale)


@triton.jit
def _strided_sigmoid_gate_quant_nvfp4_kernel(
    A_ptr,
    G_ptr,
    GA_ptr,
    Q_ptr,
    SC_ptr,
    M,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    KB: tl.constexpr,
    NC: tl.constexpr,
    stride_ab,
    stride_at,
    stride_ah,
    stride_gb,
    stride_gt,
    stride_gh,
):
    """Single-pass per-token strided sigmoid gate + NVFP4 block quantization over [H, D] = [8, 256] = 2048."""
    bt = tl.program_id(0)
    c = tl.arange(0, KB)
    rt = bt % 128
    sc_off = ((bt // 128) * NC + (c // 4)) * 512 + (rt % 32) * 16 + (rt // 32) * 4 + (c % 4)
    if bt >= M:
        tl.store(SC_ptr + sc_off, tl.zeros((KB,), dtype=tl.uint8))
        return

    t = bt % T
    b = bt // T
    h = tl.arange(0, H)
    d = tl.arange(0, D)

    a = tl.load(A_ptr + b * stride_ab + t * stride_at + h[:, None] * stride_ah + d[None, :]).to(tl.float32)
    g = tl.load(G_ptr + b * stride_gb + t * stride_gt + h[:, None] * stride_gh + d[None, :]).to(tl.float32)
    sig_g = tl.div_rn(1.0, 1.0 + libdevice.exp(-g)).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    y = (a * sig_g).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)

    g_scale = tl.load(GA_ptr)
    y_blk = tl.reshape(y, (KB, 16))
    packed, s8_u8 = _nvfp4_quant_blocks(y_blk, g_scale, KB)
    tl.store(Q_ptr + bt * (H * D // 2) + tl.arange(0, H * D // 2), tl.reshape(packed, (H * D // 2,)))
    tl.store(SC_ptr + sc_off, s8_u8)


def fused_strided_sigmoid_gate_quant_fp8(
    attn_bthd: torch.Tensor,
    gate_bthd: torch.Tensor,
    num_warps: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """[B, T, H, D] -> (q [B*T, H*D] fp8, s [B*T, 1] fp32)."""
    B, T, H, D = attn_bthd.shape
    M = B * T
    q = torch.empty((M, H * D), device=attn_bthd.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((M, 1), device=attn_bthd.device, dtype=torch.float32)
    _strided_sigmoid_gate_quant_fp8_kernel[(M,)](
        attn_bthd, gate_bthd, q, s,
        T, H=H, D=D,
        stride_ab=attn_bthd.stride(0), stride_at=attn_bthd.stride(1), stride_ah=attn_bthd.stride(2),
        stride_gb=gate_bthd.stride(0), stride_gt=gate_bthd.stride(1), stride_gh=gate_bthd.stride(2),
        BLOCK_H=triton.next_power_of_2(H),
        BLOCK_D=triton.next_power_of_2(D),
        num_warps=num_warps,
    )
    return q, s


def fused_strided_sigmoid_gate_quant_nvfp4(
    attn_bthd: torch.Tensor,
    gate_bthd: torch.Tensor,
    g_a: torch.Tensor,
    num_warps: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """[B, T, H, D] -> (q [B*T, H*D/2] uint8, sc [M_pad, H*D/16] fp8_e4m3fn)."""
    B, T, H, D = attn_bthd.shape
    M = B * T
    K = H * D
    KB = K // NVFP4_BLOCK
    NC = KB // 4
    m_pad = ((M + 127) // 128) * 128
    q = torch.empty((M, K // 2), device=attn_bthd.device, dtype=torch.uint8)
    sc = torch.empty((m_pad, KB), device=attn_bthd.device, dtype=torch.float8_e4m3fn)
    _strided_sigmoid_gate_quant_nvfp4_kernel[(m_pad,)](
        attn_bthd, gate_bthd, g_a, q, sc.view(torch.uint8),
        M, T, H=H, D=D, KB=KB, NC=NC,
        stride_ab=attn_bthd.stride(0), stride_at=attn_bthd.stride(1), stride_ah=attn_bthd.stride(2),
        stride_gb=gate_bthd.stride(0), stride_gt=gate_bthd.stride(1), stride_gh=gate_bthd.stride(2),
        num_warps=num_warps,
    )
    return q, sc


# ---------------------------------------------------------------------------
# Patcher: upgrades quantized linears (#1) & binds epilogue fusion hooks (#2)
# ---------------------------------------------------------------------------

def patch_quant_epilogues(backbone: nn.Module) -> dict[str, int]:
    """Upgrade all FP8/NVFP4 linears (#1) and annotate upstream norms/activations for fused quant (#2)."""
    counts = {
        "fp8_linears_upgraded": 0,
        "nvfp4_linears_upgraded": 0,
        "norm_quant_fused": 0,
        "swiglu_quant_fused": 0,
        "gated_norm_quant_fused": 0,
        "sigmoid_gate_quant_fused": 0,
    }

    # Step 1: upgrade every FP8Linear / PackedLinear across the backbone
    for m in backbone.modules():
        kind = upgrade_quant_linear(m)
        if kind == "fp8":
            counts["fp8_linears_upgraded"] += 1
        elif kind == "nvfp4":
            counts["nvfp4_linears_upgraded"] += 1

    if counts["fp8_linears_upgraded"] == 0 and counts["nvfp4_linears_upgraded"] == 0:
        return counts

    # Step 2: annotate upstream norm / activation fusion targets on each layer
    layers = getattr(backbone, "layers", [])
    n_layers = len(layers)
    for i, layer in enumerate(layers):
        # 2a. input_layernorm -> GDN in_proj_qkvz (dual BF16+quant) or Full-Attn qkv_proj (quant-only)
        in_norm = getattr(layer, "input_layernorm", None)
        if in_norm is not None and hasattr(in_norm, "w_folded_fp32"):
            if getattr(layer, "block_type", None) == "linear_attention":
                gdn = getattr(layer, "linear_attn", None)
                qkvz = getattr(gdn, "in_proj_qkvz", None) if gdn is not None else None
                qk = quant_kind(qkvz)
                if qk is not None and getattr(gdn, "_split_ba", False):
                    in_norm._quant_mode = qk
                    in_norm._quant_g_a = qkvz.g_a if qk == "nvfp4" else None
                    in_norm._quant_write_bf16 = True
                    counts["norm_quant_fused"] += 1
            elif getattr(layer, "block_type", None) == "full_attention" and i < n_layers - 1:
                attn = getattr(layer, "self_attn", None)
                qkv = getattr(attn, "qkv_proj", None) if attn is not None else None
                qk = quant_kind(qkv)
                if qk is not None:
                    in_norm._quant_mode = qk
                    in_norm._quant_g_a = qkv.g_a if qk == "nvfp4" else None
                    in_norm._quant_write_bf16 = False
                    counts["norm_quant_fused"] += 1

        # 2b. post_attention_layernorm -> MLP gate_up_proj (quant-only)
        post_norm = getattr(layer, "post_attention_layernorm", None)
        mlp = getattr(layer, "mlp", None)
        if post_norm is not None and hasattr(post_norm, "w_folded_fp32") and mlp is not None:
            gu = getattr(mlp, "gate_up_proj", None)
            qk = quant_kind(gu)
            if qk is not None:
                post_norm._quant_mode = qk
                post_norm._quant_g_a = gu.g_a if qk == "nvfp4" else None
                post_norm._quant_write_bf16 = False
                counts["norm_quant_fused"] += 1

        # 2c. SwiGLU -> MLP down_proj
        if mlp is not None:
            dp_qk = quant_kind(getattr(mlp, "down_proj", None))
            mlp._down_quant_mode = dp_qk
            if dp_qk is not None:
                counts["swiglu_quant_fused"] += 1

        # 2d. RMSNormGated -> GDN out_proj
        if getattr(layer, "block_type", None) == "linear_attention":
            gdn = getattr(layer, "linear_attn", None)
            if gdn is not None:
                op_qk = quant_kind(getattr(gdn, "out_proj", None))
                gdn._out_quant_mode = op_qk
                if op_qk is not None:
                    counts["gated_norm_quant_fused"] += 1

        # 2e. StridedSigmoidGate -> Full-Attn o_proj
        if getattr(layer, "block_type", None) == "full_attention":
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                op_qk = quant_kind(getattr(attn, "o_proj", None))
                attn._o_quant_mode = op_qk
                if op_qk is not None:
                    counts["sigmoid_gate_quant_fused"] += 1

    return counts
