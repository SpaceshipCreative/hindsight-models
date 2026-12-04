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
        from fast_glide import apply_fast_glide, auto_config, for_arch
    except Exception as exc:  # noqa: BLE001
        log.warning("fast_glide hook skipped: %s", exc)
        return False

    orig_from_pretrained = Glide.from_pretrained.__func__

    @classmethod
    def _fast_from_pretrained(cls, *args, **kwargs):
        model = orig_from_pretrained(cls, *args, **kwargs)
        arch = os.environ.get("GLIDE_FAST_ARCH", "auto")
        cfg = auto_config() if arch == "auto" else for_arch(arch)
        rep = apply_fast_glide(model, cfg)
        log.info("fast_glide applied: %s", rep)
        return model

    Glide.from_pretrained = _fast_from_pretrained
    _INSTALLED = True
    return True
