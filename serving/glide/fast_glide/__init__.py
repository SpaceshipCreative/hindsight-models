"""Fast kernel patches for GLiDE-2B (Qwen3.5 hybrid backbone) on native BF16 weights."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import torch

from .norms import patch_norms


@dataclass
class FastGlideConfig:
    arch: str = "ampere"  # "ampere" (sm_86) or "blackwell" (sm_120)
    fuse_norms: bool = True
    fuse_residual_add: bool = True
    # Architecture-tuned Triton launch parameters
    rmsnorm_num_warps: int = 8
    gated_block_m: int = 8
    gated_num_warps: int = 4


def auto_config(device: torch.device | str | None = None) -> FastGlideConfig:
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 12:
            return FastGlideConfig(
                arch="blackwell",
                rmsnorm_num_warps=8,
                gated_block_m=4,  # 188 SMs benefit from finer grid granularity
                gated_num_warps=4,
            )
    return FastGlideConfig(
        arch="ampere",
        rmsnorm_num_warps=8,
        gated_block_m=8,
        gated_num_warps=4,
    )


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
    return report


__all__ = ["FastGlideConfig", "auto_config", "apply_fast_glide"]
