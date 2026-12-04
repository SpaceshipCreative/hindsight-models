"""Opt-in runtime hook to apply fast_glide automatically on Glide.from_pretrained when GLIDE_FAST_KERNELS=1."""
from __future__ import annotations

import logging
import os

log = logging.getLogger("fast_glide")
_INSTALLED = False


def install_glide_hook() -> bool:
    """Wrap `glide.model.Glide.from_pretrained` when `GLIDE_FAST_KERNELS=1`."""
    global _INSTALLED
    if _INSTALLED:
        return True
    if os.environ.get("GLIDE_FAST_KERNELS", "0") not in ("1", "true", "TRUE", "yes"):
        return False
    try:
        from glide.model import Glide
        from fast_glide import FastGlideConfig, apply_fast_glide, auto_config
    except Exception as exc:  # noqa: BLE001
        log.warning("fast_glide hook skipped: %s", exc)
        return False

    orig_from_pretrained = Glide.from_pretrained.__func__

    @classmethod
    def _fast_from_pretrained(cls, *args, **kwargs):
        model = orig_from_pretrained(cls, *args, **kwargs)
        arch = os.environ.get("GLIDE_FAST_ARCH", "auto")
        if arch == "auto":
            cfg = auto_config()
        elif arch == "blackwell":
            cfg = FastGlideConfig(
                arch="blackwell",
                enable_cudnn_sdp=True,
                rmsnorm_num_warps=8,
                gated_block_m=4,
                gated_num_warps=4,
                conv_block_t=16,
                conv_block_d=128,
                conv_num_warps=4,
                swiglu_block_n=256,
                cg_max_tokens=8192,
                cg_max_graphs=32,
                varlen_cg_max_tokens=8192,
                varlen_cg_max_graphs=24,
            )
        else:
            cfg = FastGlideConfig(arch=arch)
        rep = apply_fast_glide(model, cfg)
        log.info("fast_glide applied: %s", rep)
        return model

    Glide.from_pretrained = _fast_from_pretrained
    _INSTALLED = True
    return True
