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
from .full_attn import fused_partial_rope_inplace, fused_strided_sigmoid_gate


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


def fused_gdn_ab_gate(
    qkvzba: torch.Tensor,
    neg_exp_a_log: torch.Tensor,
    dt_bias_fp32: torch.Tensor,
    off_b: int,
    off_a: int,
    num_v_heads: int,
    block_t: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, D = qkvzba.shape
    n_tokens = B * T
    beta = torch.empty((B, T, num_v_heads), device=qkvzba.device, dtype=qkvzba.dtype)
    g = torch.empty((B, T, num_v_heads), device=qkvzba.device, dtype=torch.float32)
    block_h = triton.next_power_of_2(num_v_heads)
    grid = (triton.cdiv(n_tokens, block_t),)
    _gdn_ab_gate_kernel[grid](
        qkvzba.view(n_tokens, D), neg_exp_a_log, dt_bias_fp32,
        beta.view(n_tokens, num_v_heads), g.view(n_tokens, num_v_heads),
        n_tokens, D,
        OFF_B=off_b, OFF_A=off_a, H=num_v_heads,
        BLOCK_T=block_t, BLOCK_H=block_h,
        num_warps=4,
    )
    return beta, g


def _patch_mlps(backbone: nn.Module, swiglu_block_n: int = 512) -> int:
    count = 0
    for layer in getattr(backbone, "layers", []):
        mlp = getattr(layer, "mlp", None)
        if mlp is None or not hasattr(mlp, "gate_proj") or not hasattr(mlp, "up_proj"):
            continue
        if mlp.gate_proj.bias is not None or mlp.up_proj.bias is not None:
            continue
        w_gu = torch.cat([mlp.gate_proj.weight.detach(), mlp.up_proj.weight.detach()], dim=0).contiguous()
        gu = nn.Linear(w_gu.shape[1], w_gu.shape[0], bias=False, device=w_gu.device, dtype=w_gu.dtype)
        gu.weight = nn.Parameter(w_gu, requires_grad=False)
        mlp.gate_up_proj = gu
        del mlp.gate_proj
        del mlp.up_proj

        def _fast_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
            gu_out = self.gate_up_proj(x)
            if x.is_cuda and x.dtype == torch.bfloat16:
                act = fused_swiglu_from_gate_up(gu_out, block_n=swiglu_block_n)
            else:
                g, u = gu_out.chunk(2, dim=-1)
                act = self.act_fn(g) * u
            return self.down_proj(act)

        mlp.forward = types.MethodType(_fast_mlp_forward, mlp)
        count += 1
    return count


def _patch_gdn_projections(backbone: nn.Module, block_t: int, block_d: int, num_warps: int) -> int:
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        apply_mask_to_padding_states,
        torch_chunk_gated_delta_rule,
    )
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_chunk_gdr

    count = 0
    for layer in getattr(backbone, "layers", []):
        gdn = getattr(layer, "linear_attn", None)
        if gdn is None or not hasattr(gdn, "in_proj_qkv") or not hasattr(gdn, "_conv_w_d4"):
            continue
        w_all = torch.cat([
            gdn.in_proj_qkv.weight.detach(),
            gdn.in_proj_z.weight.detach(),
            gdn.in_proj_b.weight.detach(),
            gdn.in_proj_a.weight.detach(),
        ], dim=0).contiguous()
        proj = nn.Linear(w_all.shape[1], w_all.shape[0], bias=False, device=w_all.device, dtype=w_all.dtype)
        proj.weight = nn.Parameter(w_all, requires_grad=False)
        gdn.in_proj_qkvzba = proj
        gdn._qkv_dim = gdn.key_dim * 2 + gdn.value_dim
        gdn._z_dim = gdn.value_dim
        gdn._off_b = gdn._qkv_dim + gdn._z_dim
        gdn._off_a = gdn._off_b + gdn.num_v_heads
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
            if varlen_ctx is None:
                hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
            B, T, _ = hidden_states.shape

            qkvzba = self.in_proj_qkvzba(hidden_states)
            mixed_qkv = qkvzba[..., : self._qkv_dim]
            z_strided = qkvzba[..., self._qkv_dim : self._off_b]

            if varlen_ctx is not None:
                cu_seqlens, max_seqlen = varlen_ctx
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
                )
            else:
                query, key, value = fused_btd_conv1d_silu_split_qkv(
                    mixed_qkv,
                    self._conv_w_d4,
                    self.key_dim,
                    self.value_dim,
                    block_t=block_t,
                    block_d=block_d,
                    num_warps=num_warps,
                )
            query = query.view(B, T, self.num_k_heads, self.head_k_dim)
            key = key.view(B, T, self.num_k_heads, self.head_k_dim)
            value = value.view(B, T, self.num_v_heads, self.head_v_dim)

            beta, g = fused_gdn_ab_gate(
                qkvzba,
                self._neg_exp_a_log,
                self._dt_bias_fp32,
                self._off_b,
                self._off_a,
                self.num_v_heads,
            )
            if self.num_v_heads // self.num_k_heads > 1:
                query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
                key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

            if varlen_ctx is not None:
                cu_seqlens, _ = varlen_ctx
                core_attn_out, _ = fla_chunk_gdr(
                    query,
                    key,
                    value,
                    g=g,
                    beta=beta,
                    initial_state=None,
                    output_final_state=False,
                    use_qk_l2norm_in_kernel=True,
                    cu_seqlens=cu_seqlens,
                )
            else:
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
            core_attn_out = self.norm(
                core_attn_out,
                z_strided,
                gate_tok_stride=qkvzba.shape[-1],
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
            B, T, _ = hidden_states.shape
            H = self.config.num_attention_heads
            Hkv = self.config.num_key_value_heads
            D = self.head_dim

            qkv_out = self.qkv_proj(hidden_states)
            qg = qkv_out[..., : self._q_dim].view(B, T, H, 2 * D)
            q_raw = qg[..., :D]
            gate = qg[..., D:]
            k_raw = qkv_out[..., self._q_dim : self._q_dim + self._k_dim].view(B, T, Hkv, D)
            v = qkv_out[..., self._q_dim + self._k_dim :].view(B, T, Hkv, D)

            # q_norm & k_norm handle strided 4D directly with zero copy!
            q = self.q_norm(q_raw)
            k = self.k_norm(k_raw)

            cos, sin = position_embeddings
            if cos.ndim == 3 and cos.shape[0] == B and cos.shape[1] == T:
                fused_partial_rope_inplace(q, k, cos, sin)
            else:
                from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
                qt, kt = apply_rotary_pos_emb(q.transpose(1, 2), k.transpose(1, 2), cos, sin)
                q, k = qt.transpose(1, 2), kt.transpose(1, 2)

            varlen_ctx = getattr(self._backbone_ref[0], "_varlen_ctx", None)
            if varlen_ctx is not None:
                cu_seqlens, max_seqlen = varlen_ctx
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
) -> dict[str, int]:
    return {
        "mlp_gate_up_swiglu": _patch_mlps(backbone, swiglu_block_n=swiglu_block_n),
        "gdn_in_proj_qkvzba": _patch_gdn_projections(backbone, conv_block_t, conv_block_d, conv_num_warps),
        "full_attn_qkv_proj": _patch_full_attn_qkv(backbone),
    }
