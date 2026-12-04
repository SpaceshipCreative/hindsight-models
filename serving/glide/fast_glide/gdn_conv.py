"""Native [B, T, D] fused depthwise causal_conv1d (k=4) + SiLU + contiguous Q/K/V split.

Eliminates four separate bottlenecks per GatedDeltaNet layer (x18):
  1. Pre-conv strided transpose [B, T, D] -> [B, D, T] (1.81 ms/layer)
  2. PyTorch depthwise conv1d fallback on Ampere (3.16 ms/layer)
  3. Standalone SiLU elementwise pass (0.60 ms/layer)
  4. Three post-conv non-contiguous Q/K/V direct_copy passes inside FLA (1.54 ms/layer)

Because key_dim (2048) and value_dim (2048) are exact multiples of BLOCK_D (64/128),
each threadblock writes coalesced 128-byte vectors directly into contiguous Q, K, or V
with zero warp divergence and zero transpose copies on both Ampere (sm_86) and Blackwell (sm_120).
"""
from __future__ import annotations

import types
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _btd_causal_conv1d_k4_silu_split_qkv_kernel(
    X_ptr,
    W_ptr,
    Q_ptr,
    K_ptr,
    V_ptr,
    B,
    T,
    D: tl.constexpr,
    KEY_DIM: tl.constexpr,
    VAL_DIM: tl.constexpr,
    stride_xb,
    stride_xt,
    stride_qb,
    stride_qt,
    stride_kb,
    stride_kt,
    stride_vb,
    stride_vt,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    FUSE_QK_L2NORM: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_d = tl.program_id(1)
    pid_b = tl.program_id(2)

    d_start = pid_d * BLOCK_D
    offs_d = d_start + tl.arange(0, BLOCK_D)
    d_mask = offs_d < D

    # Load depthwise conv weights [D, 4] once per program in FP32
    w0 = tl.load(W_ptr + offs_d * 4 + 0, mask=d_mask, other=0.0).to(tl.float32)
    w1 = tl.load(W_ptr + offs_d * 4 + 1, mask=d_mask, other=0.0).to(tl.float32)
    w2 = tl.load(W_ptr + offs_d * 4 + 2, mask=d_mask, other=0.0).to(tl.float32)
    w3 = tl.load(W_ptr + offs_d * 4 + 3, mask=d_mask, other=0.0).to(tl.float32)

    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    base_x = X_ptr + pid_b * stride_xb

    # Load 4 shifted time windows (causal left zero-padding for t < 0)
    t0 = offs_t - 3
    m0 = (t0 >= 0) & (t0 < T)
    x0 = tl.load(base_x + t0[:, None] * stride_xt + offs_d[None, :], mask=m0[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

    t1 = offs_t - 2
    m1 = (t1 >= 0) & (t1 < T)
    x1 = tl.load(base_x + t1[:, None] * stride_xt + offs_d[None, :], mask=m1[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

    t2 = offs_t - 1
    m2 = (t2 >= 0) & (t2 < T)
    x2 = tl.load(base_x + t2[:, None] * stride_xt + offs_d[None, :], mask=m2[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

    m3 = offs_t < T
    x3 = tl.load(base_x + offs_t[:, None] * stride_xt + offs_d[None, :], mask=m3[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

    # Depthwise causal conv + exact FP32 SiLU (matching PyTorch F.silu(conv_bf16) with IEEE RTNE)
    acc = (x0 * w0[None, :] + x1 * w1[None, :] + x2 * w2[None, :] + x3 * w3[None, :]).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    out = tl.div_rn(acc, 1.0 + libdevice.exp(-acc)).to(tl.bfloat16, fp_downcast_rounding="rtne")

    # Zero-divergence direct store into contiguous Q, K, or V (+ optional exact FLA L2Norm on Q/K in registers!)
    if d_start < KEY_DIM:
        if FUSE_QK_L2NORM:
            bx = out.to(tl.float32)
            rstd = 1.0 / tl.sqrt(tl.sum(bx * bx, axis=1) + 1e-6)
            out = (bx * rstd[:, None]).to(tl.bfloat16, fp_downcast_rounding="rtne")
        local_d = offs_d
        tl.store(Q_ptr + pid_b * stride_qb + offs_t[:, None] * stride_qt + local_d[None, :], out, mask=m3[:, None] & (local_d[None, :] < KEY_DIM))
    elif d_start < 2 * KEY_DIM:
        if FUSE_QK_L2NORM:
            bx = out.to(tl.float32)
            rstd = 1.0 / tl.sqrt(tl.sum(bx * bx, axis=1) + 1e-6)
            out = (bx * rstd[:, None]).to(tl.bfloat16, fp_downcast_rounding="rtne")
        local_d = offs_d - KEY_DIM
        tl.store(K_ptr + pid_b * stride_kb + offs_t[:, None] * stride_kt + local_d[None, :], out, mask=m3[:, None] & (local_d[None, :] < KEY_DIM))
    else:
        local_d = offs_d - 2 * KEY_DIM
        tl.store(V_ptr + pid_b * stride_vb + offs_t[:, None] * stride_vt + local_d[None, :], out, mask=m3[:, None] & (local_d[None, :] < VAL_DIM))


@triton.jit
def _varlen_causal_conv1d_k4_silu_split_qkv_kernel(
    X_ptr,
    W_ptr,
    CU_ptr,
    Q_ptr,
    K_ptr,
    V_ptr,
    D: tl.constexpr,
    KEY_DIM: tl.constexpr,
    VAL_DIM: tl.constexpr,
    stride_xt,
    stride_qt,
    stride_kt,
    stride_vt,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    FUSE_QK_L2NORM: tl.constexpr,
):
    """Varlen 1D packed [total_tokens, D] causal conv1d (k=4) + SiLU + optional Q/K L2Norm + contiguous Q/K/V split.
    Resets the causal window cleanly to 0 at every sequence boundary cu_seqlens[pid_b]."""
    pid_t = tl.program_id(0)
    pid_d = tl.program_id(1)
    pid_b = tl.program_id(2)

    seq_start = tl.load(CU_ptr + pid_b)
    seq_end = tl.load(CU_ptr + pid_b + 1)
    T_s = seq_end - seq_start
    if pid_t * BLOCK_T >= T_s:
        return

    d_start = pid_d * BLOCK_D
    offs_d = d_start + tl.arange(0, BLOCK_D)
    d_mask = offs_d < D

    w0 = tl.load(W_ptr + offs_d * 4 + 0, mask=d_mask, other=0.0).to(tl.float32)
    w1 = tl.load(W_ptr + offs_d * 4 + 1, mask=d_mask, other=0.0).to(tl.float32)
    w2 = tl.load(W_ptr + offs_d * 4 + 2, mask=d_mask, other=0.0).to(tl.float32)
    w3 = tl.load(W_ptr + offs_d * 4 + 3, mask=d_mask, other=0.0).to(tl.float32)

    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)

    t0 = offs_t - 3
    m0 = (t0 >= 0) & (t0 < T_s)
    x0 = tl.load(X_ptr + (seq_start + t0)[:, None] * stride_xt + offs_d[None, :], mask=m0[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

    t1 = offs_t - 2
    m1 = (t1 >= 0) & (t1 < T_s)
    x1 = tl.load(X_ptr + (seq_start + t1)[:, None] * stride_xt + offs_d[None, :], mask=m1[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

    t2 = offs_t - 1
    m2 = (t2 >= 0) & (t2 < T_s)
    x2 = tl.load(X_ptr + (seq_start + t2)[:, None] * stride_xt + offs_d[None, :], mask=m2[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

    m3 = offs_t < T_s
    x3 = tl.load(X_ptr + (seq_start + offs_t)[:, None] * stride_xt + offs_d[None, :], mask=m3[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

    acc = (x0 * w0[None, :] + x1 * w1[None, :] + x2 * w2[None, :] + x3 * w3[None, :]).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    out = tl.div_rn(acc, 1.0 + libdevice.exp(-acc)).to(tl.bfloat16, fp_downcast_rounding="rtne")

    g_t = seq_start + offs_t
    if d_start < KEY_DIM:
        if FUSE_QK_L2NORM:
            bx = out.to(tl.float32)
            rstd = 1.0 / tl.sqrt(tl.sum(bx * bx, axis=1) + 1e-6)
            out = (bx * rstd[:, None]).to(tl.bfloat16, fp_downcast_rounding="rtne")
        local_d = offs_d
        tl.store(Q_ptr + g_t[:, None] * stride_qt + local_d[None, :], out, mask=m3[:, None] & (local_d[None, :] < KEY_DIM))
    elif d_start < 2 * KEY_DIM:
        if FUSE_QK_L2NORM:
            bx = out.to(tl.float32)
            rstd = 1.0 / tl.sqrt(tl.sum(bx * bx, axis=1) + 1e-6)
            out = (bx * rstd[:, None]).to(tl.bfloat16, fp_downcast_rounding="rtne")
        local_d = offs_d - KEY_DIM
        tl.store(K_ptr + g_t[:, None] * stride_kt + local_d[None, :], out, mask=m3[:, None] & (local_d[None, :] < KEY_DIM))
    else:
        local_d = offs_d - 2 * KEY_DIM
        tl.store(V_ptr + g_t[:, None] * stride_vt + local_d[None, :], out, mask=m3[:, None] & (local_d[None, :] < VAL_DIM))


def fused_varlen_conv1d_silu_split_qkv(
    mixed_qkv: torch.Tensor,
    weight_d4: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    key_dim: int,
    value_dim: int,
    block_t: int = 32,
    block_d: int = 128,
    num_warps: int = 4,
    fuse_qk_l2norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Varlen causal depthwise conv1d (k=4) + SiLU (+ optional Q/K L2Norm) on [1, total_tokens, D]."""
    _, total, D = mixed_qkv.shape
    x = mixed_qkv[0] if mixed_qkv.stride(-1) == 1 else mixed_qkv[0].contiguous()
    q = torch.empty((1, total, key_dim), device=x.device, dtype=x.dtype)
    k = torch.empty((1, total, key_dim), device=x.device, dtype=x.dtype)
    v = torch.empty((1, total, value_dim), device=x.device, dtype=x.dtype)
    num_seqs = int(cu_seqlens.numel()) - 1

    grid = (triton.cdiv(max_seqlen, block_t), triton.cdiv(D, block_d), num_seqs)
    _varlen_causal_conv1d_k4_silu_split_qkv_kernel[grid](
        x, weight_d4, cu_seqlens, q[0], k[0], v[0],
        D=D, KEY_DIM=key_dim, VAL_DIM=value_dim,
        stride_xt=x.stride(0),
        stride_qt=q.stride(1), stride_kt=k.stride(1), stride_vt=v.stride(1),
        BLOCK_T=block_t, BLOCK_D=block_d,
        FUSE_QK_L2NORM=fuse_qk_l2norm,
        num_warps=num_warps,
    )
    return q, k, v


def fused_btd_conv1d_silu_split_qkv(
    mixed_qkv: torch.Tensor,
    weight_d4: torch.Tensor,
    key_dim: int,
    value_dim: int,
    block_t: int = 32,
    block_d: int = 128,
    num_warps: int = 4,
    fuse_qk_l2norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run causal depthwise conv1d (k=4) + SiLU (+ optional Q/K L2Norm) directly on [B, T, D]."""
    B, T, D = mixed_qkv.shape
    x = mixed_qkv if mixed_qkv.stride(-1) == 1 else mixed_qkv.contiguous()
    q = torch.empty((B, T, key_dim), device=x.device, dtype=x.dtype)
    k = torch.empty((B, T, key_dim), device=x.device, dtype=x.dtype)
    v = torch.empty((B, T, value_dim), device=x.device, dtype=x.dtype)

    grid = (triton.cdiv(T, block_t), triton.cdiv(D, block_d), B)
    _btd_causal_conv1d_k4_silu_split_qkv_kernel[grid](
        x, weight_d4, q, k, v,
        B, T,
        D=D, KEY_DIM=key_dim, VAL_DIM=value_dim,
        stride_xb=x.stride(0), stride_xt=x.stride(1),
        stride_qb=q.stride(0), stride_qt=q.stride(1),
        stride_kb=k.stride(0), stride_kt=k.stride(1),
        stride_vb=v.stride(0), stride_vt=v.stride(1),
        BLOCK_T=block_t, BLOCK_D=block_d,
        FUSE_QK_L2NORM=fuse_qk_l2norm,
        num_warps=num_warps,
    )
    return q, k, v


def _make_fast_gdn_forward(block_t: int, block_d: int, num_warps: int):
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        apply_mask_to_padding_states,
        torch_chunk_gated_delta_rule,
    )

    def _fast_gdn_forward(
        self,
        hidden_states: torch.Tensor,
        cache_params=None,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ):
        # Fall back to original forward if KV cache is used (GLiDE always runs use_cache=False)
        if cache_params is not None or not hidden_states.is_cuda or hidden_states.dtype != torch.bfloat16:
            return self._orig_forward(hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)

        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        batch_size, seq_len, _ = hidden_states.shape

        mixed_qkv = self.in_proj_qkv(hidden_states)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        query, key, value = fused_btd_conv1d_silu_split_qkv(
            mixed_qkv,
            self._conv_w_d4,
            self.key_dim,
            self.value_dim,
            block_t=block_t,
            block_d=block_d,
            num_warps=num_warps,
        )

        query = query.view(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        key = key.view(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        value = value.view(batch_size, seq_len, self.num_v_heads, self.head_v_dim)

        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

        core_attn_out, _ = torch_chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=kwargs.pop("cu_seq_lens_q", None),
            **kwargs,
        )

        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
        return self.out_proj(core_attn_out)

    return _fast_gdn_forward


def patch_gdn_conv(
    backbone: torch.nn.Module,
    *,
    block_t: int = 32,
    block_d: int = 128,
    num_warps: int = 4,
) -> dict[str, int]:
    """Patch all Qwen3_5GatedDeltaNet layers with native [B, T, D] fused conv1d + SiLU + contiguous QKV split."""
    count = 0
    fast_fwd = _make_fast_gdn_forward(block_t, block_d, num_warps)
    for layer in getattr(backbone, "layers", []):
        gdn = getattr(layer, "linear_attn", None)
        if gdn is None:
            continue
        if gdn.conv_kernel_size != 4 or gdn.conv1d.bias is not None:
            continue
        if gdn.key_dim % block_d != 0 or gdn.value_dim % block_d != 0:
            continue
        gdn._orig_forward = gdn.forward
        gdn.register_buffer("_conv_w_d4", gdn.conv1d.weight.detach().squeeze(1).contiguous(), persistent=False)
        gdn.forward = types.MethodType(fast_fwd, gdn)
        count += 1
    return {"gdn_btd_conv1d_split": count}
