"""Fast kernel patches for GLiDE-2B (Qwen3.5 hybrid backbone) on native BF16 weights."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import torch

from .norms import patch_norms
from .gdn_conv import patch_gdn_conv
from .full_attn import patch_full_attn
from .fused_proj import patch_fused_projections
from .quant_epilogue import patch_quant_epilogues
from .varlen import patch_varlen
from .cudagraphs import patch_cuda_graphs


@dataclass
class FastGlideConfig:
    arch: str = "ampere"  # "ampere" (sm_86) or "blackwell" (sm_120)
    fuse_norms: bool = True
    fuse_residual_add: bool = True
    fuse_gdn_conv: bool = True
    fuse_full_attn: bool = True
    fuse_projections: bool = True
    fuse_swiglu_gemm: bool = True
    fuse_quant_epilogues: bool = True
    enable_varlen: bool = True
    enable_cuda_graphs: bool = True
    enable_varlen_cuda_graphs: bool = True
    enable_cudnn_sdp: bool = False  # False on sm_86 (head_dim=256 unsupported); True on sm_120
    # Architecture-tuned Triton & CUDA Graph parameters
    rmsnorm_num_warps: int = 8
    gated_block_m: int = 8
    gated_num_warps: int = 4
    conv_block_t: int = 32
    conv_block_d: int = 128
    conv_num_warps: int = 4
    swiglu_block_n: int = 512
    cg_max_tokens: int = 4096
    cg_max_graphs: int = 24
    varlen_cg_max_tokens: int = 4096
    varlen_cg_max_graphs: int = 16


def for_arch(arch: str) -> FastGlideConfig:
    """Return empirically tuned FastGlideConfig for 'ampere' (sm_86) or 'blackwell' (sm_120)."""
    if arch == "blackwell":
        return FastGlideConfig(
            arch="blackwell",
            enable_cudnn_sdp=False,  # Verified live on sm_120: PyTorch cuDNN SDPA rejects head_dim=256 (>128); FLASH_ATTENTION runs at 0.62ms
            rmsnorm_num_warps=4,     # Verified live on sm_120 (0.183 ms at M=16384, GDDR7 roof)
            gated_block_m=4,         # Verified live on sm_120 (0.111 ms at M=262144, GDDR7 roof)
            gated_num_warps=2,
            conv_block_t=64,         # Verified live on sm_120 (0.278 ms, keeps BLOCK_D=128 == head_k_dim for fused L2Norm)
            conv_block_d=128,
            conv_num_warps=4,
            swiglu_block_n=256,
            cg_max_tokens=8192,      # Verified live on sm_120: drops B1_T4096 wall to ~51 ms
            cg_max_graphs=32,
            varlen_cg_max_tokens=8192,
            varlen_cg_max_graphs=24,
        )
    return FastGlideConfig(
        arch="ampere",
        enable_cudnn_sdp=False,
        rmsnorm_num_warps=8,
        gated_block_m=8,
        gated_num_warps=4,
        conv_block_t=32,
        conv_block_d=128,
        conv_num_warps=4,
        swiglu_block_n=512,
        cg_max_tokens=4096,
        cg_max_graphs=24,
        varlen_cg_max_tokens=4096,
        varlen_cg_max_graphs=16,
    )


def auto_config(device: torch.device | str | None = None) -> FastGlideConfig:
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 10:
            return for_arch("blackwell")
    return for_arch("ampere")


def apply_fast_glide(target: Any, config: FastGlideConfig | None = None) -> dict[str, Any]:
    """Patch a loaded `Glide` instance or `_Network` in-place without modifying native weights."""
    cfg = config or auto_config()
    net = getattr(target, "network", target)
    backbone = getattr(net, "backbone", net)
    report: dict[str, Any] = {"arch": cfg.arch}
    if cfg.fuse_norms:
        report["norms"] = patch_norms(
            backbone,
            rmsnorm_num_warps=cfg.rmsnorm_num_warps,
            gated_block_m=cfg.gated_block_m,
            gated_num_warps=cfg.gated_num_warps,
            fuse_residual_add=cfg.fuse_residual_add,
        )
    if cfg.fuse_gdn_conv:
        report["gdn_conv"] = patch_gdn_conv(
            backbone,
            block_t=cfg.conv_block_t,
            block_d=cfg.conv_block_d,
            num_warps=cfg.conv_num_warps,
        )
    if cfg.fuse_full_attn:
        report["full_attn"] = patch_full_attn(
            net,
            enable_cudnn_sdp=cfg.enable_cudnn_sdp,
        )
    if cfg.fuse_projections:
        report["fused_proj"] = patch_fused_projections(
            backbone,
            conv_block_t=cfg.conv_block_t,
            conv_block_d=cfg.conv_block_d,
            conv_num_warps=cfg.conv_num_warps,
            swiglu_block_n=cfg.swiglu_block_n,
            arch=cfg.arch,
            fuse_swiglu_gemm=cfg.fuse_swiglu_gemm,
        )
    if cfg.fuse_quant_epilogues:
        report["quant_epilogues"] = patch_quant_epilogues(backbone)
    if cfg.enable_varlen:
        report["varlen"] = patch_varlen(target)
    if cfg.enable_cuda_graphs:
        report["cuda_graphs"] = patch_cuda_graphs(
            target,
            max_tokens=cfg.cg_max_tokens,
            max_graphs=cfg.cg_max_graphs,
            enable_varlen_graphs=cfg.enable_varlen_cuda_graphs,
            varlen_max_tokens=cfg.varlen_cg_max_tokens,
            varlen_max_graphs=cfg.varlen_cg_max_graphs,
        )
    return report


__all__ = ["FastGlideConfig", "for_arch", "auto_config", "apply_fast_glide"]
