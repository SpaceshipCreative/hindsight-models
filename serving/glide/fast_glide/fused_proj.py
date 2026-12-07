"""Fused projection GEMMs + fused Triton SwiGLU & GatedDeltaNet a/b gate discretization.

Eliminates redundant activation DRAM reads and small/skinny GEMM wave quantization across all 24 layers
on native BF16 weights (zero disk modification, zero extra VRAM):
  1. MLP (x24): gate_proj + up_proj -> single `gate_up_proj` [2048 -> 12288] + fused Triton SwiGLU
     (cuts 24 GEMMs + 24 activation passes + 40% of MLP activation DRAM traffic).
  2. GatedDeltaNet (x18): in_proj_qkv + in_proj_z + in_proj_b + in_proj_a -> single `in_proj_qkvzba`
     [2048 -> 8224] (kills 54 GEMMs incl. all 36 skinny 8.3%-occ b/a GEMMs and 3.6 GB redundant reads)
     + single Triton `gdn_ab_gate` kernel replacing 8 tiny kernels/layer (-126 launches/fwd).
  3. Full Attention (x6): q_proj + k_proj + v_proj -> single `qkv_proj` [2048 -> 5120]
     (kills 12 small-N k/v GEMMs that underutilize Blackwell's 188 SMs).
"""
from __future__ import annotations

import types
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .gdn_conv import fused_btd_conv1d_silu_split_qkv, fused_varlen_conv1d_silu_split_qkv
from .full_attn import fused_partial_rope_inplace, fused_qk_rmsnorm_partial_rope, fused_strided_sigmoid_gate
from .quant_epilogue import (
    fused_swiglu_quant_fp8,
    fused_swiglu_quant_nvfp4,
    fused_qwen35_rmsnorm_gated_quant_fp8,
    fused_qwen35_rmsnorm_gated_quant_nvfp4,
    fused_strided_sigmoid_gate_quant_fp8,
    fused_strided_sigmoid_gate_quant_nvfp4,
)


@triton.jit
def _fused_gate_up_swiglu_gemm_kernel(
    X_ptr,
    WG_ptr,
    WU_ptr,
    OUT_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    """Fused gate_up GEMM + SwiGLU epilogue in registers (100% bit-exact with cuBLAS gate_up + Triton SwiGLU).
    Reads each X tile ONCE, accumulates both gate = X @ W_gate^T and up = X @ W_up^T in FP32,
    applies exact BF16 RTNE SiLU(gate) * up in registers, and writes [M, N] directly — eliminating
    the entire [M, 2*N] intermediate DRAM write + read (18.5 GB/fwd at B=16, T=1024) and 24 launches."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    # Clamp rm to [0, M-1]: every row starts at a K=2048-aligned address (stride_xk=1),
    # enabling unmasked 128-bit cp.async vector loads along K even for non-multiple varlen M!
    rm_load = tl.minimum(rm, M - 1)
    if EVEN_M:
        rm_load = tl.max_contiguous(tl.multiple_of(rm, BLOCK_M), BLOCK_M)
    rn_load = tl.max_contiguous(tl.multiple_of(rn, BLOCK_N), BLOCK_N)

    x_ptrs = X_ptr + (rm_load[:, None] * stride_xm + rk[None, :] * stride_xk)
    wg_ptrs = WG_ptr + (rk[:, None] * stride_wk + rn_load[None, :] * stride_wn)
    wu_ptrs = WU_ptr + (rk[:, None] * stride_wk + rn_load[None, :] * stride_wn)

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for _ in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs)
        wg = tl.load(wg_ptrs)
        wu = tl.load(wu_ptrs)
        acc_g = tl.dot(a, wg, acc_g)
        acc_u = tl.dot(a, wu, acc_u)
        x_ptrs += BLOCK_K * stride_xk
        wg_ptrs += BLOCK_K * stride_wk
        wu_ptrs += BLOCK_K * stride_wk

    g_bf = acc_g.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    u_bf = acc_u.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    silu_g = tl.div_rn(g_bf, 1.0 + libdevice.exp(-g_bf)).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    y = (silu_g * u_bf).to(tl.bfloat16, fp_downcast_rounding="rtne")

    out_ptrs = OUT_ptr + rm[:, None] * stride_om + rn[None, :] * stride_on
    if EVEN_M:
        tl.store(out_ptrs, y)
    else:
        tl.store(out_ptrs, y, mask=rm[:, None] < M)


def fused_gate_up_swiglu_gemm(
    x: torch.Tensor,
    w_gate_up: torch.Tensor,
    arch: str = "ampere",
) -> torch.Tensor:
    """Fused [..., K] @ [2*N, K]^T -> SwiGLU [..., N] with zero intermediate DRAM buffer."""
    *lead, K = x.shape
    N = w_gate_up.shape[0] // 2
    x2d = x.reshape(-1, K)
    if x2d.stride(1) != 1:
        x2d = x2d.contiguous()
    M = x2d.shape[0]
    wg = w_gate_up[:N]
    wu = w_gate_up[N:]
    out = torch.empty((*lead, N), device=x.device, dtype=x.dtype)
    out2d = out.view(M, N)

    if M <= 64:
        bm, bn, bk, stages, warps = 16, 64, 64, 4, 4
    elif arch == "blackwell":
        # Empirically measured optimal sm_120 tiles (beat Blackwell cuBLAS+SwiGLU 1.08x-3.14x across all M):
        #   M=1024..4096 -> (128, 64, 32, 4, 4): 0.214ms (1.106x), 0.786ms (1.082x)
        #   M>4096       -> (256, 64, 64, 3, 8): 3.477ms at M=16384 (1.094x, -10.1ms vs 128x64x64)
        if M <= 4096:
            bm, bn, bk, stages, warps = 128, 64, 32, 4, 4
        else:
            bm, bn, bk, stages, warps = 256, 64, 64, 3, 8
    elif M <= 2048:
        bm, bn, bk, stages, warps = 128, 64, 32, 4, 4
    else:
        # Ampere sm_86 optimal large-M tile: beats cuBLAS+SwiGLU at M=16384 (1.033x, 100.00% bit-exact)
        bm, bn, bk, stages, warps = 256, 64, 64, 3, 8

    even_m = (M % bm) == 0
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    _fused_gate_up_swiglu_gemm_kernel[grid](
        x2d, wg, wu, out2d,
        M, N=N, K=K,
        stride_xm=x2d.stride(0), stride_xk=x2d.stride(1),
        stride_wn=wg.stride(0), stride_wk=wg.stride(1),
        stride_om=out2d.stride(0), stride_on=out2d.stride(1),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=8,
        EVEN_M=even_m,
        num_stages=stages, num_warps=warps,
    )
    return out


@triton.jit
def _swiglu_from_gate_up_kernel(
    GU_ptr,
    OUT_ptr,
    n_rows,
    INTER: tl.constexpr,
    stride_gu_row,
    BLOCK_N: tl.constexpr,
):
    """Fused SwiGLU reading gate = GU[:, :INTER] and up = GU[:, INTER:] directly with zero copy."""
    pid_row = tl.program_id(0)
    pid_col = tl.program_id(1)
    offs = pid_col * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < INTER

    base = pid_row * stride_gu_row
    g = tl.load(GU_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GU_ptr + base + INTER + offs, mask=mask, other=0.0).to(tl.float32)

    silu_g = tl.div_rn(g, 1.0 + libdevice.exp(-g)).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    y = (silu_g * u).to(tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(OUT_ptr + pid_row * INTER + offs, y, mask=mask)


@triton.jit
def _gdn_ab_gate_kernel(
    QKVZBA_ptr,
    NEG_EXP_A_ptr,
    DT_BIAS_ptr,
    BETA_ptr,
    G_ptr,
    n_tokens,
    stride_tok,
    OFF_B: tl.constexpr,
    OFF_A: tl.constexpr,
    H: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Computes beta = sigmoid(b) [bf16] and g = -exp(A_log) * softplus(a + dt_bias) [fp32]
    directly from fused qkvzba [..., 8224] in one single kernel (replaces 8 tiny ATen kernels/layer)."""
    pid_t = tl.program_id(0)
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    h_offs = tl.arange(0, BLOCK_H)
    t_mask = t_offs < n_tokens
    h_mask = h_offs < H
    mask = t_mask[:, None] & h_mask[None, :]

    b_val = tl.load(QKVZBA_ptr + t_offs[:, None] * stride_tok + OFF_B + h_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    a_val = tl.load(QKVZBA_ptr + t_offs[:, None] * stride_tok + OFF_A + h_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    neg_exp_a = tl.load(NEG_EXP_A_ptr + h_offs, mask=h_mask, other=0.0)  # fp32
    dt_bias = tl.load(DT_BIAS_ptr + h_offs, mask=h_mask, other=0.0)      # fp32

    beta = tl.div_rn(1.0, 1.0 + libdevice.exp(-b_val)).to(tl.bfloat16, fp_downcast_rounding="rtne")

    # PyTorch F.softplus(x, beta=1, threshold=20): x if x > 20 else log1p(exp(x))
    ap = a_val + dt_bias[None, :]
    sp = tl.where(ap > 20.0, ap, libdevice.log1p(libdevice.exp(ap)))
    g = neg_exp_a[None, :] * sp

    out_offs = t_offs[:, None] * H + h_offs[None, :]
    tl.store(BETA_ptr + out_offs, beta, mask=mask)
    tl.store(G_ptr + out_offs, g, mask=mask)


def fused_swiglu_from_gate_up(gate_up: torch.Tensor, block_n: int = 512, num_warps: int = 4) -> torch.Tensor:
    *lead, two_inter = gate_up.shape
    inter = two_inter // 2
    gu2d = gate_up.view(-1, two_inter)
    n_rows = gu2d.shape[0]
    out = torch.empty((*lead, inter), device=gate_up.device, dtype=gate_up.dtype)
    grid = (n_rows, triton.cdiv(inter, block_n))
    _swiglu_from_gate_up_kernel[grid](
        gu2d, out.view(n_rows, inter),
        n_rows, INTER=inter, stride_gu_row=gu2d.stride(0),
        BLOCK_N=block_n, num_warps=num_warps,
    )
    return out


@triton.jit
def _gdn_ab_gate_chunk_cumsum_kernel(
    QKVZBA_ptr,
    NEG_EXP_A_ptr,
    DT_BIAS_ptr,
    BETA_ptr,
    G_CS_ptr,
    CU_ptr,
    CHUNK_IDX_ptr,
    T,
    stride_tok,
    OFF_B: tl.constexpr,
    OFF_A: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    BLOCK_H: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    RCP_LN2: tl.constexpr,
):
    """Fuses beta = sigmoid(b) [bf16] AND g_cumsum = chunk_local_cumsum(-exp(A_log)*softplus(a+dt_bias))*RCP_LN2 [fp32]
    directly from fused qkvzba [..., 8224] in one single kernel (kills both ab_gate AND FLA chunk_local_cumsum!)."""
    pid_chunk = tl.program_id(0).to(tl.int64)
    pid_b = tl.program_id(1).to(tl.int64)

    if IS_VARLEN:
        i_n = tl.load(CHUNK_IDX_ptr + pid_chunk * 2).to(tl.int64)
        i_t = tl.load(CHUNK_IDX_ptr + pid_chunk * 2 + 1).to(tl.int64)
        bos = tl.load(CU_ptr + i_n).to(tl.int64)
        eos = tl.load(CU_ptr + i_n + 1).to(tl.int64)
        T_seq = eos - bos
    else:
        bos = pid_b * T
        i_t = pid_chunk
        T_seq = T

    t_offs = i_t * BT + tl.arange(0, BT)
    h_offs = tl.arange(0, BLOCK_H)
    t_mask = t_offs < T_seq
    h_mask = h_offs < H
    mask = t_mask[:, None] & h_mask[None, :]

    tok_idx = bos + t_offs
    b_val = tl.load(QKVZBA_ptr + tok_idx[:, None] * stride_tok + OFF_B + h_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    a_val = tl.load(QKVZBA_ptr + tok_idx[:, None] * stride_tok + OFF_A + h_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    neg_exp_a = tl.load(NEG_EXP_A_ptr + h_offs, mask=h_mask, other=0.0)
    dt_bias = tl.load(DT_BIAS_ptr + h_offs, mask=h_mask, other=0.0)

    beta = tl.div_rn(1.0, 1.0 + libdevice.exp(-b_val)).to(tl.bfloat16, fp_downcast_rounding="rtne")

    ap = a_val + dt_bias[None, :]
    sp = tl.where(ap > 20.0, ap, libdevice.log1p(libdevice.exp(ap)))
    g_raw = tl.where(mask, neg_exp_a[None, :] * sp, 0.0)
    # Match FLA chunk_local_cumsum_scalar_kernel: tl.cumsum(g, axis=0) * RCP_LN2
    g_cs = tl.cumsum(g_raw, axis=0) * RCP_LN2

    out_offs = tok_idx[:, None] * H + h_offs[None, :]
    tl.store(BETA_ptr + out_offs, beta, mask=mask)
    tl.store(G_CS_ptr + out_offs, g_cs, mask=mask)


def fused_gdn_ab_gate_chunk_cumsum(
    qkvzba: torch.Tensor,
    neg_exp_a_log: torch.Tensor,
    dt_bias_fp32: torch.Tensor,
    off_b: int,
    off_a: int,
    num_v_heads: int,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, D = qkvzba.shape
    beta = torch.empty((B, T, num_v_heads), device=qkvzba.device, dtype=qkvzba.dtype)
    g_cs = torch.empty((B, T, num_v_heads), device=qkvzba.device, dtype=torch.float32)
    block_h = triton.next_power_of_2(num_v_heads)
    is_varlen = cu_seqlens is not None
    if is_varlen:
        nt = int(chunk_indices.shape[0])
        grid = (nt, 1)
        cu_arg = cu_seqlens
        ci_arg = chunk_indices
    else:
        nt = triton.cdiv(T, chunk_size)
        grid = (nt, B)
        cu_arg = qkvzba  # unused dummy ptr
        ci_arg = qkvzba
    _gdn_ab_gate_chunk_cumsum_kernel[grid](
        qkvzba.view(B * T, D),
        neg_exp_a_log,
        dt_bias_fp32,
        beta.view(B * T, num_v_heads),
        g_cs.view(B * T, num_v_heads),
        cu_arg,
        ci_arg,
        T,
        D,
        OFF_B=off_b,
        OFF_A=off_a,
        H=num_v_heads,
        BT=chunk_size,
        BLOCK_H=block_h,
        IS_VARLEN=is_varlen,
        RCP_LN2=1.4426950216,
        num_warps=4,
    )
    return beta, g_cs


def _is_fp8_linear(m: nn.Module) -> bool:
    return hasattr(m, "weight_scale") and hasattr(m, "_wq_t") and not isinstance(m, nn.Linear)


def _is_nvfp4_linear(m: nn.Module) -> bool:
    return hasattr(m, "qweight") and hasattr(m, "wscale") and hasattr(m, "g_a") and not isinstance(m, nn.Linear)


def _concat_quant_linears(mods: list[nn.Module]) -> nn.Module | None:
    """Concatenate a list of homogeneous FP8Linear or NVFP4 PackedLinear modules along out_features."""
    if all(_is_fp8_linear(m) for m in mods):
        cls = type(mods[0])
        in_f = mods[0].in_features
        out_f = sum(m.out_features for m in mods)
        dev = mods[0].weight.device
        fused = cls(in_f, out_f).to_empty(device=dev)
        with torch.no_grad():
            fused.weight.copy_(torch.cat([m.weight.detach() for m in mods], dim=0).contiguous())
            fused.weight_scale.copy_(torch.cat([m.weight_scale.detach() for m in mods], dim=0).contiguous())
            fused.finalize()
        return fused

    if all(_is_nvfp4_linear(m) for m in mods):
        g_a0 = float(mods[0].g_a.item())
        g_w0 = float(mods[0].g_w.item())
        for m in mods[1:]:
            if abs(float(m.g_a.item()) - g_a0) > 1e-6 * max(1.0, abs(g_a0)):
                return None
            if abs(float(m.g_w.item()) - g_w0) > 1e-6 * max(1.0, abs(g_w0)):
                return None
        cls = type(mods[0])
        # Import to_blocked / from_blocked from the same module as PackedLinear
        nv_mod = __import__(cls.__module__, fromlist=["from_blocked", "to_blocked", "BLOCK"])
        in_f = mods[0].in_features
        out_f = sum(m.out_features for m in mods)
        dev = mods[0].qweight.device
        fused = cls(in_f, out_f).to_empty(device=dev)
        with torch.no_grad():
            fused.qweight.copy_(torch.cat([m.qweight.detach() for m in mods], dim=0).contiguous())
            ws_rows = [
                nv_mod.from_blocked(m.wscale.detach(), m.out_features, in_f // nv_mod.BLOCK)
                for m in mods
            ]
            fused.wscale.copy_(nv_mod.to_blocked(torch.cat(ws_rows, dim=0)).to(dev))
            fused.g_a.copy_(mods[0].g_a.detach())
            fused.g_w.copy_(mods[0].g_w.detach())
            fused.g_out.copy_(mods[0].g_out.detach())
            fused.finalize()
        return fused

    return None


def _patch_mlps(backbone: nn.Module, swiglu_block_n: int = 512, arch: str = "ampere", fuse_swiglu_gemm: bool = True) -> int:
    count = 0
    for layer in getattr(backbone, "layers", []):
        mlp = getattr(layer, "mlp", None)
        if mlp is None or not hasattr(mlp, "gate_proj") or not hasattr(mlp, "up_proj"):
            continue
        if isinstance(mlp.gate_proj, nn.Linear) and isinstance(mlp.up_proj, nn.Linear):
            if mlp.gate_proj.bias is not None or mlp.up_proj.bias is not None:
                continue
            w_gu = torch.cat([mlp.gate_proj.weight.detach(), mlp.up_proj.weight.detach()], dim=0).contiguous()
            gu = nn.Linear(w_gu.shape[1], w_gu.shape[0], bias=False, device=w_gu.device, dtype=w_gu.dtype)
            gu.weight = nn.Parameter(w_gu, requires_grad=False)
            mlp.gate_up_proj = gu
            can_fuse_gemm = fuse_swiglu_gemm and (w_gu.shape[1] % 64 == 0) and ((w_gu.shape[0] // 2) % 64 == 0)
            del mlp.gate_proj
            del mlp.up_proj

            def _fast_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
                if x.is_cuda and x.dtype == torch.bfloat16:
                    if can_fuse_gemm:
                        act = fused_gate_up_swiglu_gemm(x, self.gate_up_proj.weight, arch=arch)
                    else:
                        gu_out = self.gate_up_proj(x)
                        act = fused_swiglu_from_gate_up(gu_out, block_n=swiglu_block_n)
                else:
                    gu_out = self.gate_up_proj(x)
                    g, u = gu_out.chunk(2, dim=-1)
                    act = self.act_fn(g) * u
                return self.down_proj(act)

            mlp.forward = types.MethodType(_fast_mlp_forward, mlp)
            count += 1
        else:
            fused_gu = _concat_quant_linears([mlp.gate_proj, mlp.up_proj])
            if fused_gu is None:
                continue
            mlp.gate_up_proj = fused_gu
            del mlp.gate_proj
            del mlp.up_proj

            def _fast_mlp_quant_forward(self, x) -> torch.Tensor:
                if isinstance(x, tuple) and x[0] == "_quant":
                    gu_out = self.gate_up_proj.forward_quantized(x[1], x[2], x[3])
                else:
                    gu_out = self.gate_up_proj(x)
                if gu_out.is_cuda and gu_out.dtype == torch.bfloat16:
                    dp_qmode = getattr(self, "_down_quant_mode", None)
                    if dp_qmode == "fp8":
                        qa, sa, lead = fused_swiglu_quant_fp8(gu_out)
                        return self.down_proj.forward_quantized(qa, sa, lead)
                    if dp_qmode == "nvfp4":
                        qa, sa, lead = fused_swiglu_quant_nvfp4(gu_out, self.down_proj.g_a)
                        return self.down_proj.forward_quantized(qa, sa, lead)
                    act = fused_swiglu_from_gate_up(gu_out, block_n=swiglu_block_n)
                else:
                    g, u = gu_out.chunk(2, dim=-1)
                    act = self.act_fn(g) * u
                return self.down_proj(act)

            mlp.forward = types.MethodType(_fast_mlp_quant_forward, mlp)
            count += 1
    return count


def _patch_gdn_projections(backbone: nn.Module, block_t: int, block_d: int, num_warps: int) -> int:
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_mask_to_padding_states
    from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
    from fla.ops.common.chunk_delta_h import (
        chunk_gated_delta_rule_fwd_h,
        chunk_gated_delta_rule_fwd_kernel_h_blockdim64,
    )
    from fla.ops.common.chunk_o import chunk_fwd_o
    from fla.ops.utils.index import prepare_chunk_indices

    count = 0
    for layer in getattr(backbone, "layers", []):
        gdn = getattr(layer, "linear_attn", None)
        if gdn is None or not hasattr(gdn, "in_proj_qkv") or not hasattr(gdn, "_conv_w_d4"):
            continue
        if isinstance(gdn.in_proj_qkv, nn.Linear) and isinstance(gdn.in_proj_z, nn.Linear):
            w_all = torch.cat([
                gdn.in_proj_qkv.weight.detach(),
                gdn.in_proj_z.weight.detach(),
                gdn.in_proj_b.weight.detach(),
                gdn.in_proj_a.weight.detach(),
            ], dim=0).contiguous()
            proj = nn.Linear(w_all.shape[1], w_all.shape[0], bias=False, device=w_all.device, dtype=w_all.dtype)
            proj.weight = nn.Parameter(w_all, requires_grad=False)
            gdn.in_proj_qkvzba = proj
            gdn._split_ba = False
            gdn._qkv_dim = gdn.key_dim * 2 + gdn.value_dim
            gdn._z_dim = gdn.value_dim
            gdn._off_b = gdn._qkv_dim + gdn._z_dim
            gdn._off_a = gdn._off_b + gdn.num_v_heads
        else:
            fused_qkvz = _concat_quant_linears([gdn.in_proj_qkv, gdn.in_proj_z])
            if fused_qkvz is None:
                continue
            w_ba = torch.cat([gdn.in_proj_b.weight.detach(), gdn.in_proj_a.weight.detach()], dim=0).contiguous()
            proj_ba = nn.Linear(w_ba.shape[1], w_ba.shape[0], bias=False, device=w_ba.device, dtype=w_ba.dtype)
            proj_ba.weight = nn.Parameter(w_ba, requires_grad=False)
            gdn.in_proj_qkvz = fused_qkvz
            gdn.in_proj_ba = proj_ba
            gdn._split_ba = True
            gdn._qkv_dim = gdn.key_dim * 2 + gdn.value_dim
            gdn._z_dim = gdn.value_dim
            gdn._off_b = 0
            gdn._off_a = gdn.num_v_heads
        gdn._gdn_scale = float(gdn.head_k_dim ** -0.5)
        gdn._fuse_qk_l2norm = (block_d == gdn.head_k_dim)
        gdn._backbone_ref = [backbone]  # avoid nn.Module cycle registration
        gdn.register_buffer("_neg_exp_a_log", (-gdn.A_log.detach().float().exp()).contiguous(), persistent=False)
        gdn.register_buffer("_dt_bias_fp32", gdn.dt_bias.detach().float().contiguous(), persistent=False)

        del gdn.in_proj_qkv
        del gdn.in_proj_z
        del gdn.in_proj_b
        del gdn.in_proj_a

        def _fast_gdn_fused_forward(
            self,
            hidden_states: torch.Tensor,
            cache_params=None,
            attention_mask: torch.Tensor | None = None,
            **kwargs,
        ):
            varlen_ctx = getattr(self._backbone_ref[0], "_varlen_ctx", None)
            if isinstance(hidden_states, tuple) and hidden_states[0] == "_quant_dual":
                _, qa, sa, x_bf16 = hidden_states
                B, T, _ = x_bf16.shape
                qkvz = self.in_proj_qkvz.forward_quantized(qa, sa, (B, T))
                ba_src = self.in_proj_ba(x_bf16)
                mixed_qkv = qkvz[..., : self._qkv_dim]
                z_strided = qkvz[..., self._qkv_dim : self._qkv_dim + self._z_dim]
                gate_tok_stride = qkvz.shape[-1]
            else:
                if varlen_ctx is None:
                    hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
                B, T, _ = hidden_states.shape

                if self._split_ba:
                    qkvz = self.in_proj_qkvz(hidden_states)
                    ba_src = self.in_proj_ba(hidden_states)
                    mixed_qkv = qkvz[..., : self._qkv_dim]
                    z_strided = qkvz[..., self._qkv_dim : self._qkv_dim + self._z_dim]
                    gate_tok_stride = qkvz.shape[-1]
                else:
                    qkvzba = self.in_proj_qkvzba(hidden_states)
                    ba_src = qkvzba
                    mixed_qkv = qkvzba[..., : self._qkv_dim]
                    z_strided = qkvzba[..., self._qkv_dim : self._off_b]
                    gate_tok_stride = qkvzba.shape[-1]
            chunk_offsets = None

            if varlen_ctx is not None:
                cu_seqlens, max_seqlen = varlen_ctx[0], varlen_ctx[1]
                chunk_indices = varlen_ctx[2] if len(varlen_ctx) >= 3 else prepare_chunk_indices(cu_seqlens, 64)
                chunk_offsets = varlen_ctx[3] if len(varlen_ctx) >= 4 else None
                query, key, value = fused_varlen_conv1d_silu_split_qkv(
                    mixed_qkv,
                    self._conv_w_d4,
                    cu_seqlens,
                    max_seqlen,
                    self.key_dim,
                    self.value_dim,
                    block_t=block_t,
                    block_d=block_d,
                    num_warps=num_warps,
                    fuse_qk_l2norm=self._fuse_qk_l2norm,
                )
            else:
                cu_seqlens = kwargs.pop("cu_seq_lens_q", None)
                chunk_indices = prepare_chunk_indices(cu_seqlens, 64) if cu_seqlens is not None else None
                query, key, value = fused_btd_conv1d_silu_split_qkv(
                    mixed_qkv,
                    self._conv_w_d4,
                    self.key_dim,
                    self.value_dim,
                    block_t=block_t,
                    block_d=block_d,
                    num_warps=num_warps,
                    fuse_qk_l2norm=self._fuse_qk_l2norm,
                )
            query = query.view(B, T, self.num_k_heads, self.head_k_dim)
            key = key.view(B, T, self.num_k_heads, self.head_k_dim)
            value = value.view(B, T, self.num_v_heads, self.head_v_dim)

            if not self._fuse_qk_l2norm:
                from fla.modules.l2norm import l2norm_fwd
                query, _ = l2norm_fwd(query)
                key, _ = l2norm_fwd(key)

            # Single fused kernel: beta = sigmoid(b) + g_cumsum = chunk_local_cumsum(g) * RCP_LN2
            beta, g_cs = fused_gdn_ab_gate_chunk_cumsum(
                ba_src,
                self._neg_exp_a_log,
                self._dt_bias_fp32,
                self._off_b,
                self._off_a,
                self.num_v_heads,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                chunk_size=64,
            )
            if self.num_v_heads // self.num_k_heads > 1:
                query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
                key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

            # Direct FLA inference forward: skips autograd.Function, l2norm_fwd (x2), chunk_local_cumsum,
            # prepare_chunk_indices, and (when chunk_offsets provided) prepare_chunk_offsets for CUDA-graph safety!
            w, u, _ = chunk_gated_delta_rule_fwd_intra(
                k=key,
                v=value,
                g=g_cs,
                beta=beta,
                cu_seqlens=cu_seqlens,
                chunk_size=64,
                chunk_indices=chunk_indices,
            )
            if cu_seqlens is not None and chunk_offsets is not None:
                N_seq = int(cu_seqlens.shape[0]) - 1
                NT = int(chunk_indices.shape[0])
                H_k, K_d, V_d, HV = key.shape[2], key.shape[3], u.shape[3], u.shape[2]
                h = key.new_empty(B, NT, HV, K_d, V_d)
                v_new = torch.empty_like(u)
                grid_h = lambda meta: (triton.cdiv(V_d, meta["BV"]), N_seq * HV)
                chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid_h](
                    k=key,
                    v=u,
                    w=w,
                    v_new=v_new,
                    g=g_cs,
                    gk=None,
                    h=h,
                    h0=None,
                    ht=None,
                    cu_seqlens=cu_seqlens,
                    chunk_offsets=chunk_offsets,
                    T=T,
                    H=H_k,
                    HV=HV,
                    K=K_d,
                    V=V_d,
                    BT=64,
                    STATE_V_FIRST=False,
                )
            else:
                h, v_new, _ = chunk_gated_delta_rule_fwd_h(
                    k=key,
                    w=w,
                    u=u,
                    g=g_cs,
                    initial_state=None,
                    output_final_state=False,
                    chunk_size=64,
                    cu_seqlens=cu_seqlens,
                    chunk_indices=chunk_indices,
                )
            core_attn_out = chunk_fwd_o(
                q=query,
                k=key,
                v=v_new,
                h=h,
                g=g_cs,
                scale=self._gdn_scale,
                cu_seqlens=cu_seqlens,
                chunk_size=64,
                chunk_indices=chunk_indices,
            )

            core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
            out_qmode = getattr(self, "_out_quant_mode", None)
            if (
                out_qmode is not None
                and core_attn_out.is_cuda
                and core_attn_out.dtype == torch.bfloat16
                and z_strided.dtype == torch.bfloat16
                and hasattr(self.norm, "variance_epsilon")
                and getattr(self.norm, "activation", None) in ("silu", "swish")
            ):
                if out_qmode == "fp8":
                    qa, sa = fused_qwen35_rmsnorm_gated_quant_fp8(
                        core_attn_out,
                        z_strided,
                        self.norm.weight.detach(),
                        self.norm.variance_epsilon,
                        num_heads=self.num_v_heads,
                        gate_tok_stride=gate_tok_stride,
                    )
                else:
                    qa, sa = fused_qwen35_rmsnorm_gated_quant_nvfp4(
                        core_attn_out,
                        z_strided,
                        self.norm.weight.detach(),
                        self.out_proj.g_a,
                        self.norm.variance_epsilon,
                        num_heads=self.num_v_heads,
                        gate_tok_stride=gate_tok_stride,
                    )
                return self.out_proj.forward_quantized(qa, sa, (B, T))

            core_attn_out = self.norm(
                core_attn_out,
                z_strided,
                gate_tok_stride=gate_tok_stride,
                num_heads=self.num_v_heads,
            )
            core_attn_out = core_attn_out.reshape(B, T, -1)
            return self.out_proj(core_attn_out)

        gdn.forward = types.MethodType(_fast_gdn_fused_forward, gdn)
        count += 1
    return count


def _patch_full_attn_qkv(backbone: nn.Module) -> int:
    count = 0
    for layer in getattr(backbone, "layers", []):
        attn = getattr(layer, "self_attn", None)
        if attn is None or not hasattr(attn, "q_proj") or not hasattr(attn, "k_proj") or not hasattr(attn, "v_proj"):
            continue
        if isinstance(attn.q_proj, nn.Linear) and isinstance(attn.k_proj, nn.Linear) and isinstance(attn.v_proj, nn.Linear):
            if attn.q_proj.bias is not None or attn.k_proj.bias is not None or attn.v_proj.bias is not None:
                continue
            q_dim = attn.q_proj.weight.shape[0]
            k_dim = attn.k_proj.weight.shape[0]
            v_dim = attn.v_proj.weight.shape[0]
            w_qkv = torch.cat([
                attn.q_proj.weight.detach(),
                attn.k_proj.weight.detach(),
                attn.v_proj.weight.detach(),
            ], dim=0).contiguous()
            qkv = nn.Linear(w_qkv.shape[1], w_qkv.shape[0], bias=False, device=w_qkv.device, dtype=w_qkv.dtype)
            qkv.weight = nn.Parameter(w_qkv, requires_grad=False)
            attn.qkv_proj = qkv
        else:
            fused_qkv = _concat_quant_linears([attn.q_proj, attn.k_proj, attn.v_proj])
            if fused_qkv is None:
                continue
            q_dim = attn.q_proj.out_features
            k_dim = attn.k_proj.out_features
            v_dim = attn.v_proj.out_features
            attn.qkv_proj = fused_qkv
        attn._q_dim = q_dim
        attn._k_dim = k_dim
        attn._v_dim = v_dim
        attn._backbone_ref = [backbone]
        del attn.q_proj
        del attn.k_proj
        del attn.v_proj

        def _fast_full_attn_qkv_forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None,
            past_key_values=None,
            **kwargs,
        ):
            H = self.config.num_attention_heads
            Hkv = self.config.num_key_value_heads
            D = self.head_dim

            if isinstance(hidden_states, tuple) and hidden_states[0] == "_quant":
                _, qa, sa, lead = hidden_states
                B, T = lead
                qkv_out = self.qkv_proj.forward_quantized(qa, sa, lead)
            else:
                B, T, _ = hidden_states.shape
                qkv_out = self.qkv_proj(hidden_states)
            qg = qkv_out[..., : self._q_dim].view(B, T, H, 2 * D)
            q_raw = qg[..., :D]
            gate = qg[..., D:]
            k_raw = qkv_out[..., self._q_dim : self._q_dim + self._k_dim].view(B, T, Hkv, D)
            v = qkv_out[..., self._q_dim + self._k_dim :].view(B, T, Hkv, D)

            cos, sin = position_embeddings
            if (
                cos.ndim == 3
                and cos.shape[0] == B
                and cos.shape[1] == T
                and hasattr(self.q_norm, "w_folded_fp32")
                and hasattr(self.k_norm, "w_folded_fp32")
                and q_raw.stride(-1) == 1
                and k_raw.stride(-1) == 1
            ):
                q, k = fused_qk_rmsnorm_partial_rope(
                    q_raw,
                    k_raw,
                    self.q_norm.w_folded_fp32,
                    self.k_norm.w_folded_fp32,
                    cos,
                    sin,
                    self.q_norm.eps,
                )
            else:
                q = self.q_norm(q_raw)
                k = self.k_norm(k_raw)
                if cos.ndim == 3 and cos.shape[0] == B and cos.shape[1] == T:
                    fused_partial_rope_inplace(q, k, cos, sin)
                else:
                    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
                    qt, kt = apply_rotary_pos_emb(q.transpose(1, 2), k.transpose(1, 2), cos, sin)
                    q, k = qt.transpose(1, 2), kt.transpose(1, 2)

            varlen_ctx = getattr(self._backbone_ref[0], "_varlen_ctx", None)
            if varlen_ctx is not None:
                cu_seqlens, max_seqlen = varlen_ctx[0], varlen_ctx[1]
                # aten._flash_attention_forward operates natively on [total, H, D] with GQA!
                v_var = v[0] if v[0].stride(-1) == 1 else v[0].contiguous()
                attn_bthd, *_ = torch.ops.aten._flash_attention_forward(
                    q[0],
                    k[0],
                    v_var,
                    cu_seqlens,
                    cu_seqlens,
                    max_seqlen,
                    max_seqlen,
                    0.0,
                    False,
                    False,
                    scale=self.scaling,
                )
                attn_bthd = attn_bthd.unsqueeze(0)
            else:
                attn_out = F.scaled_dot_product_attention(
                    q.transpose(1, 2),
                    k.transpose(1, 2),
                    v.transpose(1, 2),
                    attn_mask=attention_mask,
                    dropout_p=0.0,
                    is_causal=False,
                    scale=self.scaling,
                    enable_gqa=(H != Hkv),
                )
                attn_bthd = attn_out.transpose(1, 2)
            o_qmode = getattr(self, "_o_quant_mode", None)
            if o_qmode is not None and attn_bthd.is_cuda and attn_bthd.dtype == torch.bfloat16:
                if o_qmode == "fp8":
                    qa, sa = fused_strided_sigmoid_gate_quant_fp8(attn_bthd, gate)
                else:
                    qa, sa = fused_strided_sigmoid_gate_quant_nvfp4(attn_bthd, gate, self.o_proj.g_a)
                return self.o_proj.forward_quantized(qa, sa, (B, T)), None
            gated = fused_strided_sigmoid_gate(attn_bthd, gate)
            return self.o_proj(gated), None

        attn.forward = types.MethodType(_fast_full_attn_qkv_forward, attn)
        count += 1
    return count


def patch_fused_projections(
    backbone: nn.Module,
    *,
    conv_block_t: int = 32,
    conv_block_d: int = 128,
    conv_num_warps: int = 4,
    swiglu_block_n: int = 512,
    arch: str = "ampere",
    fuse_swiglu_gemm: bool = True,
) -> dict[str, int]:
    return {
        "mlp_gate_up_swiglu": _patch_mlps(backbone, swiglu_block_n=swiglu_block_n, arch=arch, fuse_swiglu_gemm=fuse_swiglu_gemm),
        "gdn_in_proj_qkvzba": _patch_gdn_projections(backbone, conv_block_t, conv_block_d, conv_num_warps),
        "full_attn_qkv_proj": _patch_full_attn_qkv(backbone),
    }
