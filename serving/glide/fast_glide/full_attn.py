"""Fast Full Attention (x6 layers): FlashAttention SDPA + fused in-place partial-RoPE + fused strided gate.

Eliminates three bottlenecks per Qwen3_5Attention layer (x6):
  1. Legacy `fmha_cutlassF_bf16_32x128_sm80` (8.3% occ, 4.57 ms/layer) caused by passing a 4D bool
     mask even when unpadded -> unlocks PyTorch native `FLASH_ATTENTION` (1.40 ms/layer, 3.27x faster).
  2. Partial-RoPE (`rotary_dim=64` of `head_dim=256`) spawning 4x `CatArrayBatchedCopy` (480 us/layer)
     + 8 small elementwise ops -> single in-place Triton kernel touching only dims [0:64].
  3. Non-contiguous `gate` copy after `torch.chunk(q_proj)` (268 us) + separate `sigmoid` (162 us)
     + `mul` (238 us) -> single strided Triton `attn_out * sigmoid(gate)` kernel.
"""
from __future__ import annotations

import types
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _partial_rope_inplace_kernel(
    Q_ptr,
    K_ptr,
    COS_ptr,
    SIN_ptr,
    T,
    Hq: tl.constexpr,
    Hkv: tl.constexpr,
    stride_qb,
    stride_qt,
    stride_qh,
    stride_kb,
    stride_kt,
    stride_kh,
    stride_cb,
    stride_ct,
    HALF_ROT: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    """Applies rotate_half partial RoPE in-place to Q [B, T, Hq, D] and K [B, T, Hkv, D] on dims [0:2*HALF_ROT]."""
    pid_bt = tl.program_id(0)
    pid_h = tl.program_id(1)

    b = pid_bt // T
    t = pid_bt % T

    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < HALF_ROT

    c_base = b * stride_cb + t * stride_ct
    c1 = tl.load(COS_ptr + c_base + offs, mask=mask, other=0.0).to(tl.float32)
    c2 = tl.load(COS_ptr + c_base + HALF_ROT + offs, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(SIN_ptr + c_base + offs, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(SIN_ptr + c_base + HALF_ROT + offs, mask=mask, other=0.0).to(tl.float32)

    if pid_h < Hq:
        q_base = Q_ptr + b * stride_qb + t * stride_qt + pid_h * stride_qh
        q1 = tl.load(q_base + offs, mask=mask, other=0.0).to(tl.float32)
        q2 = tl.load(q_base + HALF_ROT + offs, mask=mask, other=0.0).to(tl.float32)
        # Match PyTorch bf16 (q_rot * cos) + (rotate_half(q_rot) * sin) with IEEE RTNE rounding
        p1a = (q1 * c1).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        p1b = ((-q2) * s1).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        out1 = (p1a + p1b).to(tl.bfloat16, fp_downcast_rounding="rtne")
        p2a = (q2 * c2).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        p2b = (q1 * s2).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        out2 = (p2a + p2b).to(tl.bfloat16, fp_downcast_rounding="rtne")
        tl.store(q_base + offs, out1, mask=mask)
        tl.store(q_base + HALF_ROT + offs, out2, mask=mask)
    else:
        kh = pid_h - Hq
        k_base = K_ptr + b * stride_kb + t * stride_kt + kh * stride_kh
        k1 = tl.load(k_base + offs, mask=mask, other=0.0).to(tl.float32)
        k2 = tl.load(k_base + HALF_ROT + offs, mask=mask, other=0.0).to(tl.float32)
        p1a = (k1 * c1).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        p1b = ((-k2) * s1).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        out1 = (p1a + p1b).to(tl.bfloat16, fp_downcast_rounding="rtne")
        p2a = (k2 * c2).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        p2b = (k1 * s2).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        out2 = (p2a + p2b).to(tl.bfloat16, fp_downcast_rounding="rtne")
        tl.store(k_base + offs, out1, mask=mask)
        tl.store(k_base + HALF_ROT + offs, out2, mask=mask)


@triton.jit
def _strided_sigmoid_gate_kernel(
    A_ptr,
    G_ptr,
    Y_ptr,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    stride_ab,
    stride_at,
    stride_ah,
    stride_gb,
    stride_gt,
    stride_gh,
    BLOCK_D: tl.constexpr,
):
    """Computes Y[b, t, h, :] = A[b, t, h, :] * sigmoid(G[b, t, h, :]) supporting non-contiguous A and G."""
    row = tl.program_id(0)
    h = row % H
    bt = row // H
    t = bt % T
    b = bt // T

    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    a = tl.load(A_ptr + b * stride_ab + t * stride_at + h * stride_ah + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G_ptr + b * stride_gb + t * stride_gt + h * stride_gh + offs, mask=mask, other=0.0).to(tl.float32)
    sig_g = tl.div_rn(1.0, 1.0 + libdevice.exp(-g)).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    y = (a * sig_g).to(tl.bfloat16, fp_downcast_rounding="rtne")

    tl.store(Y_ptr + row * D + offs, y, mask=mask)


def fused_partial_rope_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> None:
    """In-place partial RoPE on q [B, T, Hq, D] and k [B, T, Hkv, D], cos/sin [B, T, rot_dim]."""
    B, T, Hq, _ = q.shape
    Hkv = k.shape[2]
    rot_dim = cos.shape[-1]
    half = rot_dim // 2
    block_half = triton.next_power_of_2(half)
    grid = (B * T, Hq + Hkv)
    _partial_rope_inplace_kernel[grid](
        q, k, cos, sin,
        T, Hq=Hq, Hkv=Hkv,
        stride_qb=q.stride(0), stride_qt=q.stride(1), stride_qh=q.stride(2),
        stride_kb=k.stride(0), stride_kt=k.stride(1), stride_kh=k.stride(2),
        stride_cb=cos.stride(0), stride_ct=cos.stride(1),
        HALF_ROT=half, BLOCK_HALF=block_half,
        num_warps=2,
    )


def fused_strided_sigmoid_gate(attn_bthd: torch.Tensor, gate_bthd: torch.Tensor) -> torch.Tensor:
    """Fuses attn_output.reshape(..., H*D).contiguous() * sigmoid(gate) with zero copies."""
    B, T, H, D = attn_bthd.shape
    out = torch.empty((B, T, H * D), device=attn_bthd.device, dtype=attn_bthd.dtype)
    block_d = triton.next_power_of_2(D)
    grid = (B * T * H,)
    _strided_sigmoid_gate_kernel[grid](
        attn_bthd, gate_bthd, out,
        T, H=H, D=D,
        stride_ab=attn_bthd.stride(0), stride_at=attn_bthd.stride(1), stride_ah=attn_bthd.stride(2),
        stride_gb=gate_bthd.stride(0), stride_gt=gate_bthd.stride(1), stride_gh=gate_bthd.stride(2),
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


def _make_fast_full_attn_forward():
    def _fast_full_attn_forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values=None,
        **kwargs,
    ):
        if past_key_values is not None or not hidden_states.is_cuda or hidden_states.dtype != torch.bfloat16:
            return self._orig_forward(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                **kwargs,
            )

        B, T, _ = hidden_states.shape
        H = self.config.num_attention_heads
        Hkv = self.config.num_key_value_heads
        D = self.head_dim

        # q_proj outputs [B, T, H, 2*D] -> non-contiguous views q [B, T, H, D] and gate [B, T, H, D]
        qg = self.q_proj(hidden_states).view(B, T, H, 2 * D)
        q_raw = qg[..., :D]
        gate = qg[..., D:]

        # q_norm & k_norm accept strided 4D directly -> contiguous [B, T, H/Hkv, D]
        q = self.q_norm(q_raw)
        k = self.k_norm(self.k_proj(hidden_states).view(B, T, Hkv, D))
        v = self.v_proj(hidden_states).view(B, T, Hkv, D)

        cos, sin = position_embeddings
        # Handle mrope [3, B, T, rot] or standard [B, T, rot]
        if cos.ndim == 3 and cos.shape[0] == B and cos.shape[1] == T:
            fused_partial_rope_inplace(q, k, cos, sin)
        else:
            from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
            qt, kt = apply_rotary_pos_emb(q.transpose(1, 2), k.transpose(1, 2), cos, sin)
            q, k = qt.transpose(1, 2), kt.transpose(1, 2)

        # Transpose views [B, H, T, D] (zero-copy; FLASH_ATTENTION accepts non-contiguous B,H,T,D!)
        q_sdpa = q.transpose(1, 2)
        k_sdpa = k.transpose(1, 2)
        v_sdpa = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q_sdpa,
            k_sdpa,
            v_sdpa,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            scale=self.scaling,
            enable_gqa=(H != Hkv),
        )
        # attn_out is [B, H, T, D]; transpose(1, 2) -> [B, T, H, D] view
        attn_bthd = attn_out.transpose(1, 2)
        gated = fused_strided_sigmoid_gate(attn_bthd, gate)
        return self.o_proj(gated), None

    return _fast_full_attn_forward


def _patch_network_attention_masks(net: torch.nn.Module) -> bool:
    """Patch _Network.forward so unpadded batches pass full_attention=None (unlocking FLASH_ATTENTION!)."""
    if not hasattr(net, "backbone") or not hasattr(net, "readout"):
        return False
    orig_fwd = net.forward

    def _fast_net_forward(self, input_ids, padding, pixel_values=None, image_grid_thw=None):
        if pixel_values is not None:
            return orig_fwd(input_ids, padding, pixel_values=pixel_values, image_grid_thw=image_grid_thw)
        all_valid = bool(padding.all())
        if all_valid:
            mask = {"full_attention": None, "linear_attention": None}
            pos = torch.arange(input_ids.shape[1], device=input_ids.device, dtype=torch.long)[None, :].expand_as(input_ids)
        else:
            mask = {"full_attention": padding[:, None, None, :].bool(), "linear_attention": padding}
            pos = (padding.long().cumsum(-1) - 1).clamp_(min=0)
        h = self.backbone(input_ids=input_ids, attention_mask=mask, position_ids=pos, use_cache=False).last_hidden_state
        return self.readout(h[:, -1])

    net._orig_forward = orig_fwd
    net.forward = types.MethodType(_fast_net_forward, net)
    return True


def patch_full_attn(net: torch.nn.Module, *, enable_cudnn_sdp: bool = False) -> dict[str, int | bool]:
    """Patch all Qwen3_5Attention layers and _Network unpadded mask handling."""
    backbone = getattr(net, "backbone", net)
    if enable_cudnn_sdp:
        torch.backends.cuda.enable_cudnn_sdp(True)
    torch.backends.cuda.enable_flash_sdp(True)

    fast_fwd = _make_fast_full_attn_forward()
    count = 0
    for layer in getattr(backbone, "layers", []):
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        attn._orig_forward = attn.forward
        attn.forward = types.MethodType(fast_fwd, attn)
        count += 1

    net_patched = _patch_network_attention_masks(net)
    return {"full_attn_patched": count, "net_unpadded_mask_patched": net_patched}
