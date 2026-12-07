"""Exact-math fused Triton kernels for Qwen3.5 RMSNorm (+residual) and RMSNormGated.

Preserves Qwen3.5's exact FP32 accumulation semantics on native BF16 weights:
  - Qwen3_5RMSNorm: (x.float() * rsqrt(mean(x.float()^2) + eps) * (1.0 + weight.float())).to(x.dtype)
    Weight is pre-folded once in FP32 (`1.0 + weight.float()`), avoiding repeated per-forward casts.
  - Qwen3_5RMSNormGated: ((x.float() * rsqrt(mean(x.float()^2) + eps)).to(bf16) * w_bf16).float() * silu(gate.float()) -> bf16
    Matches transformers' exact intermediate BF16 multiply before FP32 SiLU gating (`norm_before_gate=True`).
"""
from __future__ import annotations

import types
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


from .quant_epilogue import (
    fused_qwen35_rmsnorm_quant_fp8,
    fused_qwen35_rmsnorm_quant_nvfp4,
    fused_qwen35_residual_rmsnorm_quant_fp8,
    fused_qwen35_residual_rmsnorm_quant_nvfp4,
)


@triton.jit
def _qwen35_rmsnorm_fwd_kernel(
    X_ptr,
    W_ptr,
    Y_ptr,
    stride_x_row,
    stride_y_row,
    N: tl.constexpr,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x = tl.load(X_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0)  # pre-folded FP32 (1.0 + weight.float())

    var = tl.sum(x * x, axis=0) / N
    rstd = libdevice.rsqrt(var + eps)
    y = (x * rstd * w).to(tl.bfloat16, fp_downcast_rounding="rtne")

    tl.store(Y_ptr + row * stride_y_row + cols, y, mask=mask)


@triton.jit
def _qwen35_rmsnorm_strided4d_fwd_kernel(
    X_ptr,
    W_ptr,
    Y_ptr,
    stride_x_b,
    stride_x_t,
    stride_x_h,
    T,
    H,
    N: tl.constexpr,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    """Handles non-contiguous 4D tensors like Q after torch.chunk(q_proj, 2, dim=-1) with zero copy."""
    row = tl.program_id(0)
    h = row % H
    bt = row // H
    t = bt % T
    b = bt // T

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x_off = b * stride_x_b + t * stride_x_t + h * stride_x_h
    x = tl.load(X_ptr + x_off + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0)

    var = tl.sum(x * x, axis=0) / N
    rstd = libdevice.rsqrt(var + eps)
    y = (x * rstd * w).to(tl.bfloat16, fp_downcast_rounding="rtne")

    tl.store(Y_ptr + row * N + cols, y, mask=mask)


@triton.jit
def _qwen35_residual_rmsnorm_fwd_kernel(
    X_ptr,
    R_ptr,
    W_ptr,
    Y_ptr,
    R_out_ptr,
    stride_row,
    N: tl.constexpr,
    eps,
    BLOCK_SIZE: tl.constexpr,
    WRITE_RESIDUAL: tl.constexpr,
):
    """Fuses `residual = residual + hidden_states; hidden_states = rmsnorm(residual)` in one pass."""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    off = row * stride_row + cols
    x = tl.load(X_ptr + off, mask=mask, other=0.0)
    r = tl.load(R_ptr + off, mask=mask, other=0.0)
    # Match PyTorch BF16 residual add exactly (IEEE RTNE) before FP32 norm
    added = (r.to(tl.float32) + x.to(tl.float32)).to(tl.bfloat16, fp_downcast_rounding="rtne")
    if WRITE_RESIDUAL:
        tl.store(R_out_ptr + off, added, mask=mask)

    h = added.to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0)
    var = tl.sum(h * h, axis=0) / N
    rstd = libdevice.rsqrt(var + eps)
    y = (h * rstd * w).to(tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(Y_ptr + off, y, mask=mask)


@triton.jit
def _qwen35_rmsnorm_gated_fwd_kernel(
    X_ptr,
    G_ptr,
    W_ptr,
    Y_ptr,
    n_rows,
    stride_g_tok,
    H: tl.constexpr,
    N: tl.constexpr,
    eps,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused Qwen3_5RMSNormGated processing BLOCK_M rows of head_v_dim=128 per program.
    Supports strided gate tensor G (e.g. slice of fused qkvzba with stride_g_tok=8224) with zero copy.
    """
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    rmask = rows < n_rows
    cmask = cols < N
    mask = rmask[:, None] & cmask[None, :]

    x_offs = rows[:, None] * N + cols[None, :]
    tok = rows // H
    head = rows % H
    g_offs = (tok * stride_g_tok + head * N)[:, None] + cols[None, :]

    x = tl.load(X_ptr + x_offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G_ptr + g_offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=cmask, other=0.0)  # bf16

    var = tl.sum(x * x, axis=1) / N
    rstd = libdevice.rsqrt(var + eps)[:, None]

    normed = (x * rstd).to(tl.bfloat16, fp_downcast_rounding="rtne")
    scaled = (normed.to(tl.float32) * w[None, :].to(tl.float32)).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    silu_g = tl.div_rn(g, 1.0 + libdevice.exp(-g))
    y = (scaled * silu_g).to(tl.bfloat16, fp_downcast_rounding="rtne")

    tl.store(Y_ptr + x_offs, y, mask=mask)


def fused_qwen35_rmsnorm(
    x: torch.Tensor,
    w_fp32: torch.Tensor,
    eps: float,
    num_warps: int = 8,
) -> torch.Tensor:
    N = x.shape[-1]
    BLOCK_SIZE = triton.next_power_of_2(N)
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    warps = 4 if BLOCK_SIZE <= 256 else num_warps

    if x.is_contiguous():
        x2d = x.view(-1, N)
        y2d = out.view(-1, N)
        n_rows = x2d.shape[0]
        _qwen35_rmsnorm_fwd_kernel[(n_rows,)](
            x2d, w_fp32, y2d,
            x2d.stride(0), y2d.stride(0),
            N=N, eps=eps, BLOCK_SIZE=BLOCK_SIZE,
            num_warps=warps,
        )
        return out

    if x.ndim == 4 and x.stride(-1) == 1:
        B, T, H, _ = x.shape
        n_rows = B * T * H
        _qwen35_rmsnorm_strided4d_fwd_kernel[(n_rows,)](
            x, w_fp32, out,
            x.stride(0), x.stride(1), x.stride(2),
            T, H,
            N=N, eps=eps, BLOCK_SIZE=BLOCK_SIZE,
            num_warps=warps,
        )
        return out

    xc = x.contiguous().view(-1, N)
    y2d = out.view(-1, N)
    _qwen35_rmsnorm_fwd_kernel[(xc.shape[0],)](
        xc, w_fp32, y2d,
        xc.stride(0), y2d.stride(0),
        N=N, eps=eps, BLOCK_SIZE=BLOCK_SIZE,
        num_warps=warps,
    )
    return out


def fused_qwen35_residual_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    w_fp32: torch.Tensor,
    eps: float,
    num_warps: int = 8,
    write_residual: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Returns (normed, residual_out) where residual_out = residual + x (or None if write_residual=False)."""
    N = x.shape[-1]
    BLOCK_SIZE = triton.next_power_of_2(N)
    xc = x if x.is_contiguous() else x.contiguous()
    rc = residual if residual.is_contiguous() else residual.contiguous()
    y = torch.empty_like(xc)
    r_out = torch.empty_like(rc) if write_residual else y
    n_rows = xc.numel() // N
    warps = 4 if BLOCK_SIZE <= 256 else num_warps
    _qwen35_residual_rmsnorm_fwd_kernel[(n_rows,)](
        xc, rc, w_fp32, y, r_out,
        N, N=N, eps=eps, BLOCK_SIZE=BLOCK_SIZE,
        WRITE_RESIDUAL=write_residual,
        num_warps=warps,
    )
    return y, (r_out if write_residual else None)


def fused_qwen35_rmsnorm_gated(
    x: torch.Tensor,
    gate: torch.Tensor,
    w_bf16: torch.Tensor,
    eps: float,
    block_m: int = 8,
    num_warps: int = 4,
    gate_tok_stride: int | None = None,
    num_heads: int = 16,
) -> torch.Tensor:
    N = x.shape[-1]
    BLOCK_N = triton.next_power_of_2(N)
    xc = x if x.is_contiguous() else x.contiguous()
    if gate_tok_stride is not None and gate.stride(-1) == 1:
        gc = gate
        stride_g_tok = gate_tok_stride
        H = num_heads
    else:
        gc = gate if gate.is_contiguous() else gate.contiguous()
        stride_g_tok = N
        H = 1
    y = torch.empty_like(xc)
    n_rows = xc.numel() // N
    grid = (triton.cdiv(n_rows, block_m),)
    _qwen35_rmsnorm_gated_fwd_kernel[grid](
        xc, gc, w_bf16, y,
        n_rows, stride_g_tok, H=H, N=N, eps=eps,
        BLOCK_M=block_m, BLOCK_N=BLOCK_N,
        num_warps=num_warps,
    )
    return y


class FusedQwen35RMSNorm(torch.nn.Module):
    """Drop-in replacement for Qwen3_5RMSNorm with pre-folded FP32 (1.0 + weight)."""

    def __init__(self, orig_norm: torch.nn.Module, num_warps: int = 8):
        super().__init__()
        self.eps = float(orig_norm.eps)
        self.num_warps = int(num_warps)
        self._quant_mode: str | None = None
        self._quant_g_a: torch.Tensor | None = None
        self._quant_write_bf16: bool = False
        # Keep original weight reference (native weights untouched) + pre-folded FP32 buffer
        self.weight = orig_norm.weight
        w_fp32 = (1.0 + orig_norm.weight.detach().float()).contiguous()
        self.register_buffer("w_folded_fp32", w_fp32, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype == torch.bfloat16:
            return fused_qwen35_rmsnorm(x, self.w_folded_fp32, self.eps, num_warps=self.num_warps)
        out = x.float()
        out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * self.w_folded_fp32).type_as(x)

    def forward_residual(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        *,
        write_residual: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if x.is_cuda and x.dtype == torch.bfloat16 and residual.dtype == torch.bfloat16:
            return fused_qwen35_residual_rmsnorm(
                x, residual, self.w_folded_fp32, self.eps,
                num_warps=self.num_warps,
                write_residual=write_residual,
            )
        r_out = residual + x
        return self.forward(r_out), (r_out if write_residual else None)

    def forward_quant(self, x: torch.Tensor):
        qmode = self._quant_mode
        if qmode is not None and x.is_cuda and x.dtype == torch.bfloat16:
            if qmode == "fp8":
                q, s, y_bf16 = fused_qwen35_rmsnorm_quant_fp8(
                    x, self.w_folded_fp32, self.eps,
                    num_warps=self.num_warps, write_bf16=self._quant_write_bf16,
                )
            else:
                q, s, y_bf16 = fused_qwen35_rmsnorm_quant_nvfp4(
                    x, self.w_folded_fp32, self._quant_g_a, self.eps,
                    num_warps=self.num_warps, write_bf16=self._quant_write_bf16,
                )
            if self._quant_write_bf16:
                return ("_quant_dual", q, s, y_bf16)
            return ("_quant", q, s, x.shape[:-1])
        return self.forward(x)

    def forward_residual_quant(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        *,
        write_residual: bool = True,
    ):
        qmode = self._quant_mode
        if qmode is not None and x.is_cuda and x.dtype == torch.bfloat16 and residual.dtype == torch.bfloat16:
            if qmode == "fp8":
                q, s, r_out, y_bf16 = fused_qwen35_residual_rmsnorm_quant_fp8(
                    x, residual, self.w_folded_fp32, self.eps,
                    num_warps=self.num_warps, write_residual=write_residual,
                    write_bf16=self._quant_write_bf16,
                )
            else:
                q, s, r_out, y_bf16 = fused_qwen35_residual_rmsnorm_quant_nvfp4(
                    x, residual, self.w_folded_fp32, self._quant_g_a, self.eps,
                    num_warps=self.num_warps, write_residual=write_residual,
                    write_bf16=self._quant_write_bf16,
                )
            if self._quant_write_bf16:
                return ("_quant_dual", q, s, y_bf16), r_out
            return ("_quant", q, s, x.shape[:-1]), r_out
        return self.forward_residual(x, residual, write_residual=write_residual)


class FusedQwen35RMSNormGated(torch.nn.Module):
    """Drop-in replacement for Qwen3_5RMSNormGated (norm_before_gate=True, SiLU)."""

    def __init__(self, orig_norm: torch.nn.Module, block_m: int = 8, num_warps: int = 4):
        super().__init__()
        self.variance_epsilon = float(orig_norm.variance_epsilon)
        self.activation = orig_norm.activation
        self.block_m = int(block_m)
        self.num_warps = int(num_warps)
        self.weight = orig_norm.weight

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor, gate_tok_stride: int | None = None, num_heads: int = 16) -> torch.Tensor:
        if (
            hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and gate.dtype == torch.bfloat16
            and self.activation in ("silu", "swish")
        ):
            return fused_qwen35_rmsnorm_gated(
                hidden_states,
                gate,
                self.weight.detach(),
                self.variance_epsilon,
                block_m=self.block_m,
                num_warps=self.num_warps,
                gate_tok_stride=gate_tok_stride,
                num_heads=num_heads,
            )
        input_dtype = hidden_states.dtype
        h = hidden_states.to(torch.float32)
        var = h.pow(2).mean(-1, keepdim=True)
        h = h * torch.rsqrt(var + self.variance_epsilon)
        h = self.weight * h.to(input_dtype)
        h = h * torch.nn.functional.silu(gate.to(torch.float32))
        return h.to(input_dtype)


def _fused_decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    past_key_values=None,
    **kwargs,
):
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)

    if self.block_type == "linear_attention":
        hidden_states = self.linear_attn(
            hidden_states=hidden_states,
            cache_params=past_key_values,
            attention_mask=attention_mask,
            **kwargs,
        )
    elif self.block_type == "full_attention":
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            position_embeddings=position_embeddings,
            **kwargs,
        )

    # Fused residual add + post_attention_layernorm (eliminates 24 standalone BF16 add kernels/fwd)
    hidden_states, residual = self.post_attention_layernorm.forward_residual(hidden_states, residual)
    hidden_states = self.mlp(hidden_states)
    hidden_states = residual + hidden_states
    return hidden_states


def _make_fused_backbone_forward():
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ModelOutputWithPast

    def _fused_backbone_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values=None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ):
        if (
            input_ids is None
            or inputs_embeds is not None
            or past_key_values is not None
            or use_cache
            or not isinstance(attention_mask, dict)
            or not input_ids.is_cuda
        ):
            return self._orig_forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        hidden_states = self.embed_tokens(input_ids)
        B, T = input_ids.shape
        if position_ids is None:
            text_pos = torch.arange(T, device=input_ids.device, dtype=torch.long)[None, :].expand(B, T)
            rot_pos = text_pos[None, ...].expand(3, B, T)
        elif position_ids.ndim == 2:
            text_pos = position_ids
            rot_pos = position_ids[None, ...].expand(3, B, T)
        elif position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_pos = position_ids[0]
            rot_pos = position_ids[1:]
        else:
            text_pos = None
            rot_pos = position_ids

        position_embeddings = self.rotary_emb(hidden_states, rot_pos)
        mask_full = attention_mask.get("full_attention")
        mask_lin = attention_mask.get("linear_attention")

        layers = self.layers
        n_layers = len(layers)
        residual = hidden_states
        has_varlen = getattr(self, "_varlen_ctx", None) is not None
        l0 = layers[0]
        if l0.input_layernorm._quant_mode is not None and (
            l0.block_type != "linear_attention" or mask_lin is None or has_varlen
        ):
            normed = l0.input_layernorm.forward_quant(hidden_states)
        else:
            normed = l0.input_layernorm(hidden_states)

        for i in range(n_layers):
            layer = layers[i]
            if layer.block_type == "linear_attention":
                attn_out = layer.linear_attn(
                    hidden_states=normed,
                    cache_params=None,
                    attention_mask=mask_lin,
                    **kwargs,
                )
            else:
                attn_out, _ = layer.self_attn(
                    hidden_states=normed,
                    attention_mask=mask_full,
                    position_ids=text_pos,
                    past_key_values=None,
                    position_embeddings=position_embeddings,
                    **kwargs,
                )

            if layer.post_attention_layernorm._quant_mode is not None:
                mlp_in, residual = layer.post_attention_layernorm.forward_residual_quant(attn_out, residual)
            else:
                mlp_in, residual = layer.post_attention_layernorm.forward_residual(attn_out, residual)
            mlp_out = layer.mlp(mlp_in)

            if i + 1 < n_layers:
                nxt = layers[i + 1]
                if nxt.input_layernorm._quant_mode is not None and (
                    nxt.block_type != "linear_attention" or mask_lin is None or has_varlen
                ):
                    normed, residual = nxt.input_layernorm.forward_residual_quant(mlp_out, residual)
                else:
                    normed, residual = nxt.input_layernorm.forward_residual(mlp_out, residual)
            else:
                hidden_states, _ = self.norm.forward_residual(mlp_out, residual, write_residual=False)

        return Qwen3_5ModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=None,
        )

    return _fused_backbone_forward


def _run_last_full_attn_pruned(
    layer: torch.nn.Module,
    backbone: torch.nn.Module,
    normed: torch.Tensor,
    residual: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    mask_full: torch.Tensor | None,
    last_idx: torch.Tensor | None,
) -> torch.Tensor:
    """Mathematically exact last-token-only execution of final full_attention layer + MLP + final_norm.
    Because GLiDE readout only consumes each sequence's final token, Layer 23's Q/gate projection,
    attention queries (T_q=1), o_proj, post_attention_layernorm, entire 6144-dim MLP, and final_norm
    only need to execute on the B final tokens (1024x fewer FLOPs on Layer 23 post-KV!)."""
    import torch.nn.functional as F
    from .full_attn import fused_single_rmsnorm_partial_rope, fused_strided_sigmoid_gate

    attn = layer.self_attn
    B, T, _ = normed.shape
    H = attn.config.num_attention_heads
    Hkv = attn.config.num_key_value_heads
    D = attn.head_dim
    cos, sin = position_embeddings
    varlen_ctx = getattr(backbone, "_varlen_ctx", None)

    if varlen_ctx is not None:
        cu_seqlens, max_seqlen = varlen_ctx[0], varlen_ctx[1]
        if last_idx is None:
            last_idx = cu_seqlens[1:].to(torch.long) - 1
        n_seqs = int(last_idx.shape[0])
        normed_last = normed.index_select(1, last_idx)       # [1, n_seqs, 2048]
        residual_last = residual.index_select(1, last_idx)   # [1, n_seqs, 2048]
        cos_last = cos.index_select(1, last_idx)
        sin_last = sin.index_select(1, last_idx)
        q_b, q_t = 1, n_seqs
    else:
        normed_last = normed[:, -1:, :].contiguous()         # [B, 1, 2048]
        residual_last = residual[:, -1:, :].contiguous()     # [B, 1, 2048]
        cos_last = cos[:, -1:, :]
        sin_last = sin[:, -1:, :]
        q_b, q_t = B, 1

    # Zero-copy views of fused qkv_proj weight: w_q [4096, 2048] on B tokens, w_kv [1024, 2048] on B*T tokens!
    if hasattr(attn, "qkv_proj"):
        w = attn.qkv_proj.weight
        w_q = w[: attn._q_dim]
        w_kv = w[attn._q_dim :]
        qg = F.linear(normed_last, w_q).view(q_b, q_t, H, 2 * D)
        kv = F.linear(normed, w_kv)
        k_raw = kv[..., : attn._k_dim].view(B, T, Hkv, D)
        v = kv[..., attn._k_dim :].view(B, T, Hkv, D)
    else:
        qg = attn.q_proj(normed_last).view(q_b, q_t, H, 2 * D)
        k_raw = attn.k_proj(normed).view(B, T, Hkv, D)
        v = attn.v_proj(normed).view(B, T, Hkv, D)

    q_raw = qg[..., :D]
    gate = qg[..., D:]

    q = fused_single_rmsnorm_partial_rope(q_raw, attn.q_norm.w_folded_fp32, cos_last, sin_last, attn.q_norm.eps)
    k = fused_single_rmsnorm_partial_rope(k_raw, attn.k_norm.w_folded_fp32, cos, sin, attn.k_norm.eps)

    if varlen_ctx is not None:
        cu_q = torch.arange(n_seqs + 1, dtype=torch.int32, device=normed.device)
        v_var = v[0] if v[0].stride(-1) == 1 else v[0].contiguous()
        attn_bthd, *_ = torch.ops.aten._flash_attention_forward(
            q[0], k[0], v_var,
            cu_q, cu_seqlens,
            1, max_seqlen,
            0.0, False, False,
            scale=attn.scaling,
        )
        attn_bthd = attn_bthd.unsqueeze(0)  # [1, n_seqs, H, D]
    else:
        attn_out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=mask_full,
            dropout_p=0.0,
            is_causal=False,
            scale=attn.scaling,
            enable_gqa=(H != Hkv),
        )
        attn_bthd = attn_out.transpose(1, 2)  # [B, 1, H, D]

    gated = fused_strided_sigmoid_gate(attn_bthd, gate)
    attn_proj = attn.o_proj(gated)
    mlp_in, residual_last = layer.post_attention_layernorm.forward_residual(attn_proj, residual_last)
    mlp_out = layer.mlp(mlp_in)
    final_h, _ = backbone.norm.forward_residual(mlp_out, residual_last, write_residual=False)
    return final_h.squeeze(0) if varlen_ctx is not None else final_h.squeeze(1)


def _make_fused_backbone_forward_last_tokens():
    def _fused_backbone_forward_last_tokens(
        self,
        input_ids: torch.LongTensor,
        attention_mask: dict[str, torch.Tensor | None],
        position_ids: torch.LongTensor | None = None,
        last_idx: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if not input_ids.is_cuda or not isinstance(attention_mask, dict):
            h = self.forward(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False).last_hidden_state
            return h[0, last_idx] if last_idx is not None else h[:, -1]

        layers = self.layers
        n_layers = len(layers)
        last_layer = layers[n_layers - 1]
        can_prune_last = (
            getattr(last_layer, "block_type", None) == "full_attention"
            and hasattr(last_layer, "self_attn")
            and hasattr(last_layer.self_attn, "q_norm")
            and hasattr(last_layer.self_attn.q_norm, "w_folded_fp32")
            and hasattr(last_layer.self_attn.k_norm, "w_folded_fp32")
        )
        if not can_prune_last:
            h = self.forward(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False).last_hidden_state
            return h[0, last_idx] if last_idx is not None else h[:, -1]

        hidden_states = self.embed_tokens(input_ids)
        B, T = input_ids.shape
        if position_ids is None:
            text_pos = torch.arange(T, device=input_ids.device, dtype=torch.long)[None, :].expand(B, T)
            rot_pos = text_pos[None, ...].expand(3, B, T)
        elif position_ids.ndim == 2:
            text_pos = position_ids
            rot_pos = position_ids[None, ...].expand(3, B, T)
        elif position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_pos = position_ids[0]
            rot_pos = position_ids[1:]
        else:
            text_pos = None
            rot_pos = position_ids

        position_embeddings = self.rotary_emb(hidden_states, rot_pos)
        cos, _ = position_embeddings
        if not (cos.ndim == 3 and cos.shape[0] == B and cos.shape[1] == T):
            h = self.forward(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False).last_hidden_state
            return h[0, last_idx] if last_idx is not None else h[:, -1]

        mask_full = attention_mask.get("full_attention")
        mask_lin = attention_mask.get("linear_attention")

        residual = hidden_states
        has_varlen = getattr(self, "_varlen_ctx", None) is not None
        l0 = layers[0]
        if l0.input_layernorm._quant_mode is not None and (
            l0.block_type != "linear_attention" or mask_lin is None or has_varlen
        ):
            normed = l0.input_layernorm.forward_quant(hidden_states)
        else:
            normed = l0.input_layernorm(hidden_states)

        for i in range(n_layers - 1):
            layer = layers[i]
            if layer.block_type == "linear_attention":
                attn_out = layer.linear_attn(
                    hidden_states=normed,
                    cache_params=None,
                    attention_mask=mask_lin,
                    **kwargs,
                )
            else:
                attn_out, _ = layer.self_attn(
                    hidden_states=normed,
                    attention_mask=mask_full,
                    position_ids=text_pos,
                    past_key_values=None,
                    position_embeddings=position_embeddings,
                    **kwargs,
                )

            if layer.post_attention_layernorm._quant_mode is not None:
                mlp_in, residual = layer.post_attention_layernorm.forward_residual_quant(attn_out, residual)
            else:
                mlp_in, residual = layer.post_attention_layernorm.forward_residual(attn_out, residual)
            mlp_out = layer.mlp(mlp_in)

            nxt = layers[i + 1]
            if nxt.input_layernorm._quant_mode is not None and (
                nxt.block_type != "linear_attention" or mask_lin is None or has_varlen
            ):
                normed, residual = nxt.input_layernorm.forward_residual_quant(mlp_out, residual)
            else:
                normed, residual = nxt.input_layernorm.forward_residual(mlp_out, residual)

        return _run_last_full_attn_pruned(
            last_layer, self, normed, residual, position_embeddings, mask_full, last_idx
        )

    return _fused_backbone_forward_last_tokens


def patch_norms(
    backbone: torch.nn.Module,
    *,
    rmsnorm_num_warps: int = 8,
    gated_block_m: int = 8,
    gated_num_warps: int = 4,
    fuse_residual_add: bool = True,
) -> dict[str, int]:
    """Replace all Qwen3_5RMSNorm and Qwen3_5RMSNormGated modules in-place."""
    counts = {"rmsnorm": 0, "rmsnorm_gated": 0, "decoder_residual_fused": 0, "backbone_residual_chain_fused": 0}

    def _replace(module: torch.nn.Module):
        for name, child in list(module.named_children()):
            cname = type(child).__name__
            if cname == "Qwen3_5RMSNorm":
                setattr(module, name, FusedQwen35RMSNorm(child, num_warps=rmsnorm_num_warps))
                counts["rmsnorm"] += 1
            elif cname == "Qwen3_5RMSNormGated":
                setattr(
                    module,
                    name,
                    FusedQwen35RMSNormGated(child, block_m=gated_block_m, num_warps=gated_num_warps),
                )
                counts["rmsnorm_gated"] += 1
            else:
                _replace(child)

    _replace(backbone)

    if fuse_residual_add and hasattr(backbone, "layers"):
        for layer in backbone.layers:
            if isinstance(getattr(layer, "post_attention_layernorm", None), FusedQwen35RMSNorm):
                layer.forward = types.MethodType(_fused_decoder_layer_forward, layer)
                counts["decoder_residual_fused"] += 1
        if (
            len(backbone.layers) > 0
            and isinstance(getattr(backbone, "norm", None), FusedQwen35RMSNorm)
            and all(isinstance(getattr(l, "input_layernorm", None), FusedQwen35RMSNorm) for l in backbone.layers)
        ):
            backbone._orig_forward = backbone.forward
            backbone.forward = types.MethodType(_make_fused_backbone_forward(), backbone)
            backbone.forward_last_tokens = types.MethodType(_make_fused_backbone_forward_last_tokens(), backbone)
            counts["backbone_residual_chain_fused"] = 1
            counts["last_token_layer23_pruned"] = 1

    return counts
