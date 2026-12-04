# GLiDE-2B-hindsight-v4 + FastGlide Serving Engine Recipe

Production serving engine recipe for **`GLiDE-2B-hindsight-v4`** (and any native BF16 `fastino/GLiDE-2B` Qwen3.5 hybrid checkpoint) delivering **up to 7.23× speedup on Blackwell (`sm_120`)** and **up to 5.16× (`nsys`) / 3.42× (wall) on Ampere (`sm_86`)** with **zero weight quantization** and **0.0-pt accuracy delta** across all 4 Hindsight evaluation batteries.

---

## Architecture Overview

GLiDE-2B is a **bidirectional Qwen3.5 hybrid encoder** (18 GatedDeltaNet linear-attention layers + 6 bidirectional GQA full-attention layers + 255-way classification readout on each sequence's final token) rather than an autoregressive text generator.

This recipe runs GLiDE's native FastAPI/Uvicorn dynamic micro-batching server (`uvicorn glide.server:app`, `/v1/systemone`) patched in-place at model load via [`fast_glide/hook.py`](fast_glide/hook.py) (`GLIDE_FAST_KERNELS=1`), autoloaded through a `.pth` hook so Ubuntu's system `sitecustomize.py` never shadows it:

- **HTTP & Batching Layer:** `uvicorn glide.server:app` on `:8001` (`GLIDE_MAX_BATCH=16`, `GLIDE_TOKEN_BUDGET=16384`, `5 ms` batch-wait window).
- **Custom Triton Kernels (`fast_glide/`):** Single-source Triton kernels JIT-compiled for `sm_86` (Ampere) and `sm_120` (Blackwell) with empirical per-architecture launch & tiling presets in [`fast_glide/__init__.py`](fast_glide/__init__.py) (`auto_config()` / `for_arch()`).
- **GatedDeltaNet (18 layers):** Direct inference dispatch to `flash-linear-attention==0.5.2` (`chunk_gated_delta_rule_fwd_intra` → `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` → `chunk_fwd_o`) with precomputed GPU `chunk_indices` and `chunk_offsets` (skipping `autograd.Function`, `l2norm_fwd`, `chunk_local_cumsum`, and 18× per-layer host syncs).
- **Full Attention (6 layers):** PyTorch native `FLASH_ATTENTION` SDPA (dense) and 1-call `aten._flash_attention_forward` (varlen bidirectional GQA, `head_dim=256`).
- **CUDA Graphs (`fast_glide/cudagraphs.py`):** Unified shared-pool `CUDAGraphRunner` (unpadded `(B, T)`) + `VarlenCUDAGraphRunner` (bucketed mixed-length `cu_seqlens` batches with dynamic sequence-length replay).

---

## Module Map (All 13 Wins)

| Module | Wins Included | What It Eliminates |
| :--- | :--- | :--- |
| [`fast_glide/norms.py`](fast_glide/norms.py) | **Wins 1, 7, 10** | Fused exact-FP32/RTNE `RMSNorm`, strided 4D `q_norm`/`k_norm`, `RMSNormGated`, cross-layer `residual + next input_layernorm` chain (`−24` standalone adds & `−1.6 GB` DRAM/fwd), and mathematically exact **Layer-23 last-token pruning** (`forward_last_tokens`: runs Layer 23 `q_proj`, `T_q=1` attention, `o_proj`, entire 6144-dim MLP, and `final_norm` on final token(s) only) |
| [`fast_glide/gdn_conv.py`](fast_glide/gdn_conv.py) | **Wins 2, 8** | Zero-transpose native `[B, T, D]` & varlen `cu_seqlens` `causal_conv1d (k=4) + SiLU + Q/K L2Norm + contiguous Q/K/V split` (`−36` `l2norm_fwd` launches & all pre/post-conv transpose copies) |
| [`fast_glide/full_attn.py`](fast_glide/full_attn.py) | **Wins 3, 9** | Unpadded `FLASH_ATTENTION` SDPA dispatch, fused strided `q_norm`/`k_norm` + `partial_rope [0:64]` (`18 → 6` launches), and fused strided `attn_out * sigmoid(gate)` |
| [`fast_glide/fused_proj.py`](fast_glide/fused_proj.py) | **Wins 4, 8, 11, 13** | Zero-extra-VRAM concatenated native BF16 weights (`in_proj_qkvzba`, `qkv_proj`, `gate_up_proj`), custom Triton **fused `gate_up + SwiGLU` GEMM epilogue** (`100.00%` bit-exact vs `cuBLAS + SwiGLU`, `−18.5 GB` DRAM/fwd, `sm_120`-tuned tiles), fused `ab_gate_chunk_cumsum`, and direct FLA kernel dispatch |
| [`fast_glide/varlen.py`](fast_glide/varlen.py) | **Wins 5, 8, 12** | Zero-pad 1D packed varlen `cu_seqlens` across conv1d, FLA GDN, FlashAttention, and `Glide._logits()` real-token budgeting with once-per-batch `chunk_indices` / `chunk_offsets` |
| [`fast_glide/cudagraphs.py`](fast_glide/cudagraphs.py) | **Wins 6, 12** | Shared-pool dense `(B, T)` and bucketed varlen `cu_seqlens` CUDA Graphs (pinned up to `max_graphs` without shared-pool eviction; up to `4096` tok on Ampere, `8192` tok on Blackwell) |
| [`fast_glide/hook.py`](fast_glide/hook.py) | **Runtime Hook** | Opt-in `GLIDE_FAST_KERNELS=1` patcher wrapping `Glide.from_pretrained` automatically with zero changes to model checkpoints |

---

## Quickstart

### Option 1: Docker Compose (Recommended — Full Hindsight Stack)

From `serving/`:

```bash
cp .env.example .env
# Ensure GLIDE_MODEL_DIR points to your GLiDE-2B-hindsight-v4 weights under MODELS_DIR
docker compose up -d --build glide-decision
```

### Option 2: Standalone Docker Build & Run

From `serving/glide/`:

```bash
# Blackwell (sm_120) — default CUDA_ARCH_LIST="12.0;12.0+ptx"
docker build -t hindsight-custom/glide-2b:cu130-fast .

# Ampere (sm_86)
docker build --build-arg CUDA_ARCH_LIST="8.6;8.6+ptx" -t hindsight-custom/glide-2b:cu130-fast .

# Run on :8001 mounting GLiDE-2B-hindsight-v4 read-only
docker run -d --name custom-glide-decision --restart unless-stopped --gpus all \
  -p 127.0.0.1:8001:8001 \
  -v /opt/models/fastino/GLiDE-2B-hindsight-v4:/model:ro \
  -e GLIDE_MODEL=/model \
  -e GLIDE_MODEL_NAME=glide-2b \
  -e GLIDE_FAST_KERNELS=1 \
  -e GLIDE_FAST_ARCH=auto \
  -e GLIDE_MAX_BATCH=16 \
  -e GLIDE_TOKEN_BUDGET=16384 \
  -e CUDA_MEMORY_FRACTION=0.10 \
  hindsight-custom/glide-2b:cu130-fast
```

### Option 3: Bare-Metal Python Usage

```python
import sys
sys.path.insert(0, "/path/to/GLiDE-2B-hindsight-v4")
sys.path.insert(0, "/path/to/hindsight-models/serving/glide")

from glide.model import Glide
from fast_glide import apply_fast_glide, auto_config

glide = Glide.from_pretrained("/path/to/GLiDE-2B-hindsight-v4", device="cuda", vision=False)
report = apply_fast_glide(glide, auto_config())  # auto-selects sm_86 or sm_120 tuning
print(report)
```

---

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GLIDE_MODEL` | `/model` | Path to merged `GLiDE-2B-hindsight-v4` directory |
| `GLIDE_MODEL_NAME` | `glide-2b` | Model name returned in `/v1/systemone` responses |
| `GLIDE_FAST_KERNELS` | `1` | Enable (`1`) or disable (`0`) FastGlide Wins 1–13 runtime hook |
| `GLIDE_FAST_ARCH` | `auto` | `auto` (detects `sm_86` vs `sm_120`), `ampere`, or `blackwell` |
| `GLIDE_MAX_BATCH` | `16` | Max concurrent requests per server micro-batch |
| `GLIDE_TOKEN_BUDGET` | `16384` | Max active tokens per packed varlen forward pass |
| `CUDA_MEMORY_FRACTION` | `0.10` | Optional per-process VRAM cap (`0.10` ≈ 9.6 GiB on a 96 GiB Blackwell GPU) |

---

## Verification & Benchmarking

Run the strict bit-parity & latency verification suite against native eager BF16 weights on the exact same GPU:

```bash
PYTHONPATH=serving/glide python benchmarks/verify_glide_fast.py \
  --model-dir /path/to/GLiDE-2B-hindsight-v4 \
  --arch auto \
  --iters 5
```

### Verified Uplift Summary

| Workload | Ampere (`sm_86`) Eager → FastGlide | **Ampere Uplift** | Blackwell (`sm_120`) Eager → FastGlide | **Blackwell Uplift** |
| :--- | :---: | :---: | :---: | :---: |
| **`B=1, T=256`** | `53.62 ms → 10.40 ms` | **5.16×** *(+416%)* | `42.82 ms → 5.92 ms` | **7.23×** *(+623%)* |
| **`B=1, T=1024`** | `58.78 ms → 36.64 ms` | **1.60×** *(+60%)* | `42.97 ms → 15.76 ms` | **2.73×** *(+173%)* |
| **`B=1, T=4096`** | `230.42 ms → 137.78 ms` | **1.67×** *(+67%)* | `84.58 ms → 60.07 ms` | **1.41×** *(+41%)* |
| **`B=16, T=1024` (unpadded)** | `801.25 ms → 502.13 ms` | **1.60×** *(+60%)* | `330.15 ms → 236.62 ms` | **1.40×** *(+40%)* |
| **`B=16, T∈[128..1024]` (mixed)** | `796.04 ms → 290.25 ms` | **2.74×** *(+174%)* | `328.58 ms → 134.00 ms` | **2.45×** *(+145%)* |
| **`decide_batch(16)` (E2E)** | `341.67 ms → 114.74 ms` (`139.4 req/s`) | **2.98×** *(+198%)* | `117.99 ms → 54.32 ms` (`294.6 req/s`) | **2.17×** *(+117%)* |
| **Live HTTP `/v1/systemone` (`B=1`)** | — | — | `49.0 ms → 10.9 ms` | **4.50×** *(+350%)* |
