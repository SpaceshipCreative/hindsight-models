"""FP8 (W8A8) linear layer for Ada (sm_89), Hopper (sm_90), and Blackwell (sm_100/120/121) GPUs.

Checkpoint format (ModelOpt-style FP8, per quantized projection `<name>`):
  <name>.weight        float8_e4m3fn [out, in]  symmetric per-channel E4M3 weights
  <name>.weight_scale  float32       [out]      per-channel weight scale (= amax_row(W) / 448.0, clamped >= 1e-12)

Activations use dynamic per-token E4M3 quantization (with amax floor clamping to prevent zero-row NaNs)
followed by `torch._scaled_mm(..., out_dtype=torch.bfloat16)` with FP32 accumulation.
"""
from __future__ import annotations

import torch

E4M3_MAX = 448.0
AMAX_EPS = 1e-12

try:
    from vllm import _custom_ops as _vllm_ops
    _HAS_VLLM_FP8_QUANT = hasattr(_vllm_ops, "scaled_fp8_quant")
except Exception:
    _vllm_ops = None
    _HAS_VLLM_FP8_QUANT = False


def require_fp8_gpu(device) -> None:
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) < (8, 9) or not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError(
            f"FP8 W8A8 checkpoints require Ada/Hopper/Blackwell (sm_89+) and float8_e4m3fn; "
            f"this device is sm_{major}{minor}, torch {torch.__version__}"
        )


def quantize_activation_fp8_dynamic(x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-token symmetric E4M3 quantization with amax floor safety.
    x2: [M, K] bf16/fp16 -> (x_fp8 [M, K] float8_e4m3fn, scale [M, 1] float32).
    """
    if _HAS_VLLM_FP8_QUANT:
        x_q, x_s = _vllm_ops.scaled_fp8_quant(x2.contiguous(), use_per_token_if_dynamic=True)
        return x_q, x_s
    amax = x2.abs().amax(dim=1, keepdim=True).float().clamp(min=AMAX_EPS)
    scale = amax / E4M3_MAX
    x_q = (x2.float() / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return x_q, scale


class FP8Linear(torch.nn.Module):
    """Drop-in for a bias-free nn.Linear with per-channel FP8 weights and dynamic per-token FP8 activations."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        dev = "meta"
        self.register_buffer("weight", torch.empty((out_features, in_features), dtype=torch.float8_e4m3fn, device=dev))
        self.register_buffer("weight_scale", torch.empty((out_features,), dtype=torch.float32, device=dev))

    def load_fp8(self, reader, prefix: str, device) -> None:
        w = reader.get(f"{prefix}.weight")
        ws = reader.get(f"{prefix}.weight_scale")
        if w.dtype != torch.float8_e4m3fn or tuple(w.shape) != (self.out_features, self.in_features):
            raise ValueError(
                f"{prefix}.weight: expected float8_e4m3fn {[self.out_features, self.in_features]}, "
                f"got {w.dtype} {list(w.shape)}"
            )
        if tuple(ws.shape) != (self.out_features,):
            ws = ws.reshape(self.out_features)
        self.weight.copy_(w.to(device))
        self.weight_scale.copy_(ws.float().clamp(min=AMAX_EPS).to(device))
        self.finalize()

    def finalize(self) -> None:
        self._wq_t = self.weight.t()  # [in_features, out_features], column-major contiguous
        self._ws_row = self.weight_scale.view(1, -1).contiguous()

    def forward_quantized(self, xa: torch.Tensor, sa: torch.Tensor, lead_shape: tuple[int, ...]) -> torch.Tensor:
        """Execute FP8 GEMM directly on pre-quantized (xa [M, K] float8_e4m3fn, sa [M, 1] float32)."""
        y = torch._scaled_mm(xa, self._wq_t, scale_a=sa, scale_b=self._ws_row, out_dtype=torch.bfloat16)
        return y if len(lead_shape) == 1 else y.reshape(*lead_shape, self.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sh = x.shape
        x2 = x if x.dim() == 2 else x.reshape(-1, sh[-1])
        xa, sa = quantize_activation_fp8_dynamic(x2)
        return self.forward_quantized(xa, sa, sh[:-1])


def swap_linears_fp8(root: torch.nn.Module, names: list[str]) -> None:
    """Replace the nn.Linear modules named `names` below `root` with FP8Linear placeholders."""
    for n in names:
        parent = root
        parts = n.split(".")
        for p in parts[:-1]:
            parent = getattr(parent, p)
        old = getattr(parent, parts[-1])
        setattr(parent, parts[-1], FP8Linear(old.in_features, old.out_features))
