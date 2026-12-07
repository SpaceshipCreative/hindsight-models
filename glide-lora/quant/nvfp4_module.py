"""NVFP4 (W4A4) linear layer for Blackwell GPUs.

Checkpoint format (ModelOpt NVFP4, the names vLLM's ModelOpt loader reads), per quantized projection `<name>`:
  <name>.weight          uint8  [out, in/2]   two e2m1 codes per byte, low nibble = even input index
  <name>.weight_scale    float8_e4m3fn [out, in/16]  one scale per 16 input values, plain row-major layout
  <name>.weight_scale_2  float32 []           per-tensor weight scale (= amax(W) / (6 * 448)); W = e2m1 * weight_scale * weight_scale_2
  <name>.input_scale     float32 []           static per-tensor activation scale (= amax(x) / (6 * 448)); activations are quantized with the
                                              global scale 1 / input_scale and per-16-value e4m3 block scales computed at run time
The GEMM output is multiplied by alpha = input_scale * weight_scale_2 (float32). At load the block scales are rearranged into the cuBLAS
128x4 swizzled layout that torch._scaled_mm / CUTLASS expects.

Kernel dispatch (Blackwell sm_100/120/121):
  - Activation quantization: prefers native CUDA `vllm._custom_ops.scaled_fp4_quant` (2.1x-2.7x faster than Triton, zero memset),
    with automatic fallback to the bundled Triton `_quant_kernel`.
  - NVFP4 GEMM: prefers `vllm._custom_ops.cutlass_scaled_fp4_mm` (fuses `alpha = input_scale * weight_scale_2` inside the GEMM
    epilogue, avoiding a separate BF16 `mul_` read+write pass and double rounding), with fallback to `torch._scaled_mm + mul_`.
  - Pre-quantized fast path: `forward_quantized(qa, sa, lead_shape)` lets fused upstream epilogues (`RMSNorm`, `SwiGLU`,
    `RMSNormGated`, `SigmoidGate`) pass quantized FP4 activations straight into the GEMM with zero intermediate BF16 traffic.
"""
import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = tl = None

try:
    from vllm import _custom_ops as _vllm_ops
    _HAS_VLLM_FP4_QUANT = hasattr(_vllm_ops, "scaled_fp4_quant")
    _HAS_VLLM_FP4_MM = hasattr(_vllm_ops, "cutlass_scaled_fp4_mm")
except Exception:  # pragma: no cover
    _vllm_ops = None
    _HAS_VLLM_FP4_QUANT = False
    _HAS_VLLM_FP4_MM = False

E2M1_MAX = 6.0
E4M3_MAX = 448.0
BLOCK = 16


def require_blackwell(device):
    if triton is None and not _HAS_VLLM_FP4_QUANT:
        raise RuntimeError("NVFP4 checkpoints need triton or vllm CUDA FP4 ops (installed with torch on Linux)")
    major, minor = torch.cuda.get_device_capability(device)
    if major < 10 or not hasattr(torch, "float4_e2m1fn_x2"):
        raise RuntimeError(
            f"NVFP4 checkpoints need a Blackwell GPU (compute capability 10.x or 12.x) and torch>=2.8; "
            f"this device is sm_{major}{minor}, torch {torch.__version__}"
        )


if triton is not None:
    @triton.jit
    def _quant_kernel(x_ptr, g_ptr, out_ptr, sc_ptr, n_blocks, KB, NC, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid * BLOCK + tl.arange(0, BLOCK)               # ids of the 16-value blocks, row-major over [M, K/16]
        rmask = rows < n_blocks
        cols = tl.arange(0, 16)
        x = tl.load(x_ptr + rows[:, None] * 16 + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        g = tl.load(g_ptr)
        amax = tl.max(tl.abs(x), axis=1)
        s8 = tl.minimum(amax / 6.0 / g, 448.0).to(tl.float8e4nv)
        eff = s8.to(tl.float32) * g
        v = tl.where(eff[:, None] > 0, x / eff[:, None], 0.0)
        a = tl.abs(v)
        # round to nearest even onto {0, .5, 1, 1.5, 2, 3, 4, 6}
        code = ((a > 0.25).to(tl.int32) + (a >= 0.75).to(tl.int32) + (a > 1.25).to(tl.int32) + (a >= 1.75).to(tl.int32)
                + (a > 2.5).to(tl.int32) + (a >= 3.5).to(tl.int32) + (a > 5.0).to(tl.int32))
        code = code | tl.where(v < 0, 8, 0)
        code = tl.reshape(code, (BLOCK, 8, 2))
        lo, hi = tl.split(code)
        byte = (lo | (hi << 4)).to(tl.uint8)
        tl.store(out_ptr + rows[:, None] * 8 + tl.arange(0, 8)[None, :], byte, mask=rmask[:, None])
        r = rows // KB
        c = rows % KB
        rt = r % 128
        off = ((r // 128) * NC + (c // 4)) * 512 + (rt % 32) * 16 + (rt // 32) * 4 + (c % 4)       # cuBLAS 128x4 swizzled scale layout
        tl.store(sc_ptr + off, s8.to(tl.uint8, bitcast=True), mask=rmask)


def quantize_activation_triton(x, g):
    """Triton fallback: x [M, K] bf16 (K % 64 == 0), g fp32 scalar -> (packed uint8 [M, K/2], swizzled e4m3 scales [M_pad, K/16])."""
    M, K = x.shape
    x = x.contiguous()
    nb = M * K // BLOCK
    KB = K // BLOCK
    assert KB % 4 == 0, "in_features must be a multiple of 64"
    NC = KB // 4
    m_pad = -(-M // 128) * 128
    out = torch.empty((M, K // 2), dtype=torch.uint8, device=x.device)
    sc = torch.zeros((m_pad * KB,), dtype=torch.uint8, device=x.device)
    _quant_kernel[(triton.cdiv(nb, 128),)](x, g, out, sc, nb, KB, NC, BLOCK=128, num_warps=4)
    return out, sc.view(torch.float8_e4m3fn).view(m_pad, KB)


def quantize_activation(x, g, inv_g=None):
    """x: [M, K] bf16 (K % 64 == 0), g: fp32 device scalar -> (packed uint8 [M, K/2], swizzled float8_e4m3fn [M_pad, K/16])."""
    if _HAS_VLLM_FP4_QUANT and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
        xc = x if x.is_contiguous() else x.contiguous()
        ig = inv_g if inv_g is not None else (1.0 / g.float()).reshape(1)
        return _vllm_ops.scaled_fp4_quant(xc, ig)
    return quantize_activation_triton(x, g)


def swizzled_numel(rows, cols):
    """size of the swizzled scale buffer for a [rows, cols] block-scale matrix (rows padded to 128, cols to 4)."""
    return -(-rows // 128) * 128 * (-(-cols // 4)) * 4


def to_blocked(sc):
    """[rows, cols] block scales (any 1-byte dtype) -> flat uint8 in the cuBLAS 128x4 swizzled layout (pad = 0)."""
    sc = sc.view(torch.uint8)
    rows, cols = sc.shape
    nr, nc = -(-rows // 128), -(-cols // 4)
    if (nr * 128, nc * 4) != (rows, cols):
        p = torch.zeros((nr * 128, nc * 4), dtype=torch.uint8, device=sc.device)
        p[:rows, :cols] = sc
        sc = p
    blocks = sc.view(nr, 128, nc, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten().contiguous()


def from_blocked(flat, rows, cols):
    """inverse of to_blocked: flat swizzled uint8 -> [rows, cols] uint8 (row-major)."""
    nr, nc = -(-rows // 128), -(-cols // 4)
    x = flat.view(torch.uint8).reshape(nr * nc, 32, 4, 4).transpose(1, 2).reshape(nr, nc, 128, 4).permute(0, 2, 1, 3).reshape(nr * 128, nc * 4)
    return x[:rows, :cols].contiguous()


class PackedLinear(torch.nn.Module):
    """Drop-in for a bias-free nn.Linear whose weights are stored as NVFP4. Buffers are filled from the checkpoint by load_modelopt() (or by
    load() for the earlier layout)."""

    def __init__(self, in_features, out_features, wscale_numel=None):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        if wscale_numel is None:
            wscale_numel = swizzled_numel(out_features, in_features // BLOCK)
        dev = "meta"
        self.register_buffer("qweight", torch.empty((out_features, in_features // 2), dtype=torch.uint8, device=dev))
        self.register_buffer("wscale", torch.empty((wscale_numel,), dtype=torch.uint8, device=dev))
        for n in ("g_a", "g_w", "g_out"):
            self.register_buffer(n, torch.empty((), dtype=torch.float32, device=dev))

    def load_modelopt(self, reader, prefix, device):
        """ModelOpt NVFP4 tensors <prefix>.{weight, weight_scale, weight_scale_2, input_scale}."""
        w = reader.get(f"{prefix}.weight")
        ws = reader.get(f"{prefix}.weight_scale")
        if w.dtype != torch.uint8 or tuple(w.shape) != (self.out_features, self.in_features // 2):
            raise ValueError(f"{prefix}.weight: expected uint8 {[self.out_features, self.in_features // 2]}, got {w.dtype} {list(w.shape)}")
        if tuple(ws.shape) != (self.out_features, self.in_features // BLOCK) or ws.element_size() != 1:
            raise ValueError(f"{prefix}.weight_scale: expected float8_e4m3fn {[self.out_features, self.in_features // BLOCK]}, got {ws.dtype} {list(ws.shape)}")
        g_w = reader.get(f"{prefix}.weight_scale_2").float().reshape(())
        g_a = reader.get(f"{prefix}.input_scale").float().reshape(())
        self.qweight.copy_(w.to(device))
        self.wscale.copy_(to_blocked(ws.to(device)))
        self.g_w.copy_(g_w.to(device))
        self.g_a.copy_(g_a.to(device))
        self.g_out.copy_(self.g_a * self.g_w)             # alpha = input_scale * weight_scale_2 (float32)
        self.finalize()

    def load(self, reader, prefix, device):
        """earlier layout: <prefix>.{qweight, wscale (swizzled), g_a, g_w, g_out}."""
        for n in ("qweight", "wscale", "g_a", "g_w", "g_out"):
            t = reader.get(f"{prefix}.{n}")
            if n == "wscale":
                t = t.view(torch.uint8)
            getattr(self, n).copy_(t.to(device))
        self.finalize()

    def finalize(self):
        self.g_out_f = float(self.g_out)
        self._wq = self.qweight.view(torch.float4_e2m1fn_x2).t()
        self._ws = self.wscale.view(torch.float8_e4m3fn)
        self._ws_2d = self._ws.reshape(-1, self.in_features // BLOCK)
        self._inv_g_a = (1.0 / self.g_a.detach().float()).reshape(1).contiguous()
        self._g_out_1d = self.g_out.detach().float().reshape(1).contiguous()

    def forward_quantized(self, qa, sa, lead_shape):
        """Execute NVFP4 GEMM directly on pre-quantized (qa [M, K/2] uint8, sa [M_pad, K/16] float8_e4m3fn)."""
        if _HAS_VLLM_FP4_MM:
            y = _vllm_ops.cutlass_scaled_fp4_mm(qa, self.qweight, sa, self._ws_2d, self._g_out_1d, torch.bfloat16)
        else:
            y = torch._scaled_mm(
                qa.view(torch.float4_e2m1fn_x2),
                self._wq,
                sa.view(torch.float8_e4m3fn).reshape(-1),
                self._ws,
                out_dtype=torch.bfloat16,
            )
            y.mul_(self.g_out_f)
        return y if len(lead_shape) == 1 else y.reshape(*lead_shape, self.out_features)

    def forward(self, x):
        sh = x.shape
        x2 = x if x.dim() == 2 else x.reshape(-1, sh[-1])
        qa, sa = quantize_activation(x2, self.g_a, inv_g=self._inv_g_a)
        return self.forward_quantized(qa, sa, sh[:-1])


def swap_linears(root, names, wscale_numel=None):
    """Replace the nn.Linear modules called `names` (dotted paths below `root`) by PackedLinear placeholders."""
    for n in names:
        parent = root
        parts = n.split(".")
        for p in parts[:-1]:
            parent = getattr(parent, p)
        old = getattr(parent, parts[-1])
        setattr(parent, parts[-1], PackedLinear(old.in_features, old.out_features, (wscale_numel or {}).get(n)))
