# AMMiE-2B Inference Engine (`FastGlide`)

Custom Triton and CUDA inference engine and serving container (`ammie-2b-inference-engine`) for **[`SpaceshipCreative/AMMiE-2B`](https://huggingface.co/SpaceshipCreative/AMMiE-2B)** — specifically engineered for low-latency **agentic memory decision performance** in **[Hindsight](https://hindsight.ai)** ([`hindsightai/hindsight`](https://github.com/hindsightai/hindsight)) and **[Honcho](https://honcho.dev)** ([`plastic-labs/honcho`](https://github.com/plastic-labs/honcho)). Built on [`fastino/GLiDE-2B`](https://huggingface.co/fastino/GLiDE-2B)'s bidirectional Qwen3.5 hybrid backbone, it supports **[`BF16`](https://huggingface.co/SpaceshipCreative/AMMiE-2B)**, **[`FP8 (W8A8)`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-FP8)**, and **[`NVFP4 QAD (W4A4)`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-NVFP4-QAD)** checkpoints out of the box, delivering up to **`147.1K tok/s`** batched prefill and **`3.62 ms`** single-request latency on Blackwell (`sm_120`).

---

## Published Hugging Face Models & Quantization Tiers

The `ammie-2b-inference-engine` serving container ships with built-in routing for all three published **`AMMiE-2B`** Hugging Face checkpoints via `AMMIE_QUANT` (`bf16`, `fp8`, or `nvfp4-qad`):

| `AMMIE_QUANT` | Hugging Face Checkpoint | Default Container Path | Disk Size | Supported GPUs | Peak Throughput (`sm_120`) | `B=1, T=256` Latency | Val Accuracy / McNemar `p` vs BF16 |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| **`bf16`** *(default)* | **[`SpaceshipCreative/AMMiE-2B`](https://huggingface.co/SpaceshipCreative/AMMiE-2B)** | `/models/AMMiE-2B` | `3.51 GiB` | Ampere `sm_86+`, Ada, Hopper, Blackwell | `73.3K tok/s` | `5.51 ms` | `95.47%` (reference) |
| **`fp8`** | **[`SpaceshipCreative/AMMiE-2B-FP8`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-FP8)** | `/models/AMMiE-2B-FP8` | `2.28 GiB` `(-35.0%)` | Ada `sm_89+`, Hopper `sm_90`, Blackwell `sm_100/120/121` | **`111.5K tok/s`** (`1.54x`) | **`4.22 ms`** | **`95.38%`** (`p=0.511`, lossless) |
| **`nvfp4-qad`** | **[`SpaceshipCreative/AMMiE-2B-NVFP4-QAD`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-NVFP4-QAD)** | `/models/AMMiE-2B-NVFP4-QAD` | `1.89 GiB` `(-46.1%)` | Blackwell `sm_100/120/121` | **`147.1K tok/s`** (`2.06x`) | **`3.62 ms`** | **`95.16%`** (`p=0.107`, `ECE 3.21%`) |

* **FP8 (`AMMIE_QUANT=fp8`, [`SpaceshipCreative/AMMiE-2B-FP8`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-FP8))** is recommended for Ada/Hopper/Blackwell deployments that want lossless BF16 parity with `1.5x` speedup and `1.23 GiB` lower weight VRAM.
* **NVFP4 QAD (`AMMIE_QUANT=nvfp4-qad`, [`SpaceshipCreative/AMMiE-2B-NVFP4-QAD`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-NVFP4-QAD))** is recommended for Blackwell deployments targeting maximum throughput (`2.0x+` over BF16) and minimum footprint (`1.89 GiB` on disk).
* Earlier archived Hindsight checkpoints compatible with this engine (BF16): [`SpaceshipCreative/GLiDE-2B-hindsight-v2`](https://huggingface.co/SpaceshipCreative/GLiDE-2B-hindsight-v2) and [`SpaceshipCreative/GLiDE-2B-hindsight-v1`](https://huggingface.co/SpaceshipCreative/GLiDE-2B-hindsight-v1).

---

## Performance Uplift

### 1. Native BF16 vs. FP8 vs. NVFP4 QAD on Blackwell RTX PRO 6000 (`sm_120`, `FastGlide` + CUDA Graphs)

Measured on an idle RTX PRO 6000 Blackwell with fused quantized projections, native CUDA `scaled_fp4_quant` + `cutlass_scaled_fp4_mm` fused-alpha GEMMs, and fused FP8/NVFP4 activation-quantization epilogues (archived in [`benchmarks/results/stage7_tuned_kernels.json`](benchmarks/results/stage7_tuned_kernels.json)):

| Workload | **`BF16` (`FastGlide`)** | **`FP8` (`FastGlide` + Fused Epilogues)** | **`NVFP4 QAD` (`FastGlide` + CUDA FP4 + Fused Epilogues)** | **NVFP4 QAD vs BF16** |
| :--- | :---: | :---: | :---: | :---: |
| **`B=1, T=256`** | `5.51 ms` (`46.4K`) | `4.22 ms` (`60.7K`) | **`3.62 ms`** (`70.7K`) | **`1.52x`** |
| **`B=1, T=1024`** | `16.76 ms` (`61.1K`) | `10.68 ms` (`95.9K`) | **`8.61 ms`** (`119.0K`) | **`1.95x`** |
| **`B=1, T=4096`** | `58.18 ms` (`70.4K`) | `39.17 ms` (`104.6K`) | **`30.58 ms`** (`133.9K`) | **`1.90x`** |
| **`B=4, T=1024`** | `55.89 ms` (`73.3K`) | `36.75 ms` (`111.5K`) | **`28.15 ms`** (`145.5K`) | **`1.99x`** |
| **`B=8, T=1024`** | `114.72 ms` (`71.4K`) | `74.44 ms` (`110.0K`) | **`55.69 ms`** (`147.1K`) | **`2.06x`** |
| **`B=16, T=1024`** | `233.51 ms` (`70.2K`) | `152.40 ms` (`107.5K`) | **`115.10 ms`** (`142.3K`) | **`2.03x`** |
| **Varlen `16x` (`6,976` tok)** | `99.87 ms` (`69.8K`) | `64.81 ms` (`107.6K`) | **`49.13 ms`** (`142.0K`) | **`2.03x`** |

### 2. Native BF16 Eager vs. `FastGlide` Uplift (Ampere `sm_86` & Blackwell `sm_120`)

| Workload | Ampere RTX 3090 (`sm_86`) Eager -> FastGlide | **Ampere Uplift** | Blackwell RTX PRO 6000 (`sm_120`) Eager -> FastGlide | **Blackwell Uplift** |
| :--- | :---: | :---: | :---: | :---: |
| **`B=1, T=256`** | `53.62 ms -> 10.40 ms` | **5.16x** *(+416%)* | `42.82 ms -> 5.92 ms` | **7.23x** *(+623%)* |
| **`B=1, T=1024`** | `58.78 ms -> 36.64 ms` | **1.60x** *(+60%)* | `42.97 ms -> 15.76 ms` | **2.73x** *(+173%)* |
| **`B=1, T=4096`** | `230.42 ms -> 137.78 ms` | **1.67x** *(+67%)* | `84.58 ms -> 60.07 ms` | **1.41x** *(+41%)* |
| **`B=16, T=1024` (unpadded)** | `801.25 ms -> 502.13 ms` *(32.6K tok/s)* | **1.60x** *(+60%)* | `330.15 ms -> 236.62 ms` *(69.2K tok/s)* | **1.40x** *(+40%)* |
| **`B=16, T in [128..1024]` (mixed varlen)** | `796.04 ms -> 290.25 ms` *(31.8K tok/s)* | **2.74x** *(+174%)* | `328.58 ms -> 134.00 ms` *(68.8K tok/s)* | **2.45x** *(+145%)* |
| **`decide_batch(16)` (E2E real requests)** | `341.67 ms -> 114.74 ms` *(139.4 req/s)* | **2.98x** *(+198%)* | `117.99 ms -> 54.32 ms` *(294.6 req/s)* | **2.17x** *(+117%)* |

### 3. Official 5-Battery Benchmark Parity (`AMMiE-2B` BF16 vs. FP8 vs. NVFP4 QAD)

| Battery / Benchmark | **`BF16`** | **`FP8`** | **`NVFP4 QAD`** |
| :--- | :---: | :---: | :---: |
| **B1: Hindsight 7-Column Mean** | **`95.8`** | **`95.4`** | **`95.0`** |
| **B2: General Decision Index 5-Area** | **`74.78`** | `73.80` | `73.59` |
| **B3: OOD `2WikiMultihopQA` Refresh** | **`94.5%`** | **`94.5%`** | `94.0%` |
| **B4: Unseen Ops Stress / LongMemEval Pointwise `R@1`** | `5/5` / `77.5%` | `5/5` / `80.0%` | `5/5` / **`82.5%`** |
| **B5: Held-Out Honcho 4-Area Mean (`Brier`)** | `96.9%` (`0.0475`) | **`97.5%`** (`0.0459`) | `96.9%` (`0.0507`) |

---

## Architecture & Engine Design

`AMMiE-2B` uses a **non-causal bidirectional Qwen3.5 hybrid backbone** (18 GatedDeltaNet linear-attention layers + 6 bidirectional GQA full-attention layers, `head_dim=256`, + 255-way classification readout on each sequence's final token). This engine wraps GLiDE's FastAPI/Uvicorn micro-batching server (`uvicorn glide.server:app`) via [`entrypoint.sh`](entrypoint.sh) and patches the loaded model in-place through a `.pth` autoload hook ([`fast_glide/hook.py`](fast_glide/hook.py)) when `GLIDE_FAST_KERNELS=1`:

| Module | Optimizations Included |
| :--- | :--- |
| [`fast_glide/norms.py`](fast_glide/norms.py) | Exact-FP32/IEEE-RTNE fused Triton `RMSNorm`, strided 4D `q_norm`/`k_norm`, `RMSNormGated`, cross-layer `residual + next input_layernorm` chain, fused pre-quantized norm fast paths, and mathematically exact **Layer-23 last-token pruning** (`forward_last_tokens`) |
| [`fast_glide/gdn_conv.py`](fast_glide/gdn_conv.py) | Zero-transpose native `[B, T, D]` and varlen `cu_seqlens` `causal_conv1d (k=4) + SiLU + Q/K L2Norm + contiguous Q/K/V split` |
| [`fast_glide/full_attn.py`](fast_glide/full_attn.py) | Unpadded `FLASH_ATTENTION` SDPA dispatch, fused strided `q_norm`/`k_norm` + `partial_rope [0:64]`, and fused strided `attn_out * sigmoid(gate)` |
| [`fast_glide/fused_proj.py`](fast_glide/fused_proj.py) | Zero-extra-VRAM concatenated BF16, FP8, and NVFP4 projections (`gate_up_proj`, GDN `in_proj_qkvz` + BF16 `in_proj_ba` split, Full-Attn `qkv_proj`), custom Triton BF16 fused `gate_up + SwiGLU` GEMM epilogue, fused `ab_gate_chunk_cumsum`, and direct `fla==0.5.2` dispatch |
| [`fast_glide/quant_epilogue.py`](fast_glide/quant_epilogue.py) | Native CUDA `vllm._custom_ops.scaled_fp4_quant` + fused-alpha `cutlass_scaled_fp4_mm` runtime upgrader, plus 8 fused Triton FP8 & NVFP4 activation-quantization epilogue kernels (`RMSNorm`, `Residual+RMSNorm` with optional dual BF16 output, `SwiGLU`, `RMSNormGated`, and `StridedSigmoidGate`) |
| [`fast_glide/varlen.py`](fast_glide/varlen.py) | Zero-pad 1D packed varlen `cu_seqlens` across conv1d, FLA GDN, `aten._flash_attention_forward`, and `Glide._logits()` real-token budgeting |
| [`fast_glide/cudagraphs.py`](fast_glide/cudagraphs.py) | Shared-pool dense `(B, T)` and bucketed varlen `cu_seqlens` CUDA Graphs (up to `4096` tokens on Ampere, `8192` tokens on Blackwell) |
| [`fast_glide/hook.py`](fast_glide/hook.py) | Opt-in `GLIDE_FAST_KERNELS=1` startup hook wrapping `Glide.from_pretrained` automatically via `fast_glide_autoload.pth` |

---

## Quickstart

### 1. Download Published Weights from Hugging Face

```bash
mkdir -p /opt/models/SpaceshipCreative

# Download the quantization tier(s) you want to serve:
hf download SpaceshipCreative/AMMiE-2B --local-dir /opt/models/SpaceshipCreative/AMMiE-2B
hf download SpaceshipCreative/AMMiE-2B-FP8 --local-dir /opt/models/SpaceshipCreative/AMMiE-2B-FP8
hf download SpaceshipCreative/AMMiE-2B-NVFP4-QAD --local-dir /opt/models/SpaceshipCreative/AMMiE-2B-NVFP4-QAD
```

### 2. Docker Compose (Recommended)

```bash
cp .env.example .env
# Set MODELS_DIR to your host folder holding AMMiE-2B, AMMiE-2B-FP8, and/or AMMiE-2B-NVFP4-QAD
# Set AMMIE_QUANT=bf16 | fp8 | nvfp4-qad
docker compose up -d --build
```

Switch quants without editing `docker-compose.yml`:

```bash
AMMIE_QUANT=bf16 docker compose up -d
AMMIE_QUANT=fp8 docker compose up -d
AMMIE_QUANT=nvfp4-qad docker compose up -d
```

Verify health and active quantization:

```bash
curl -sf http://127.0.0.1:8001/health
```

### 3. Standalone Docker Build & Run

```bash
# Blackwell (sm_120) - default CUDA_ARCH_LIST="12.0;12.0+ptx"
docker build -t ammie-2b-inference-engine:cu130 .

# Ada (sm_89)
docker build --build-arg CUDA_ARCH_LIST="8.9;8.9+ptx" -t ammie-2b-inference-engine:cu130 .

# Ampere (sm_86)
docker build --build-arg CUDA_ARCH_LIST="8.6;8.6+ptx" -t ammie-2b-inference-engine:cu130 .

# Run container named ammie-2b-inference-engine with all quant paths available under /models
docker run -d --name ammie-2b-inference-engine --restart unless-stopped --gpus all \
  -p 127.0.0.1:8001:8001 \
  -v /opt/models/SpaceshipCreative:/models:ro \
  -e AMMIE_QUANT=fp8 \
  -e AMMIE_BF16_PATH=/models/AMMiE-2B \
  -e AMMIE_FP8_PATH=/models/AMMiE-2B-FP8 \
  -e AMMIE_NVFP4_QAD_PATH=/models/AMMiE-2B-NVFP4-QAD \
  -e GLIDE_MODEL_NAME=ammie-2b \
  -e GLIDE_FAST_KERNELS=1 \
  -e GLIDE_FAST_ARCH=auto \
  -e GLIDE_MAX_BATCH=16 \
  -e GLIDE_TOKEN_BUDGET=16384 \
  -e CUDA_MEMORY_FRACTION=0.10 \
  ammie-2b-inference-engine:cu130
```

### 4. Bare-Metal Python Usage

```bash
pip install -e .
```

```python
import sys
sys.path.insert(0, "/path/to/AMMiE-2B-FP8")  # or AMMiE-2B / AMMiE-2B-NVFP4-QAD

from glide.model import Glide
from fast_glide import apply_fast_glide, auto_config

glide = Glide.from_pretrained("/path/to/AMMiE-2B-FP8", device="cuda", vision=False)
report = apply_fast_glide(glide, auto_config())  # auto-selects sm_86 or sm_100/120 config
print(report)
```

### 5. Point Hindsight at the Engine

```bash
HINDSIGHT_API_DECISION_MODEL_PROVIDER=hindsight
HINDSIGHT_API_DECISION_MODEL_BASE_URL=http://<host>:8001
HINDSIGHT_API_DECISION_MODEL_MODEL=ammie-2b
```

---

## Configuration Reference

| Variable | Default | Description |
| :--- | :--- | :--- |
| `AMMIE_QUANT` | `bf16` | Active quantization format: `bf16`, `fp8`, or `nvfp4-qad` |
| `AMMIE_BF16_PATH` | `/models/AMMiE-2B` | Container path (or HF repo ID) for the BF16 checkpoint |
| `AMMIE_FP8_PATH` | `/models/AMMiE-2B-FP8` | Container path (or HF repo ID) for the FP8 W8A8 checkpoint |
| `AMMIE_NVFP4_QAD_PATH` | `/models/AMMiE-2B-NVFP4-QAD` | Container path (or HF repo ID) for the NVFP4 QAD checkpoint |
| `GLIDE_MODEL` | *(resolved from `AMMIE_QUANT`)* | Optional direct checkpoint override when `AMMIE_QUANT` is unset |
| `GLIDE_MODEL_NAME` | `ammie-2b` | Model identifier returned in `/v1/systemone` and `/health` |
| `GLIDE_FAST_KERNELS` | `1` | Enable (`1`) or disable (`0`) `FastGlide` Triton + CUDA FP8/NVFP4 kernels |
| `GLIDE_FAST_ARCH` | `auto` | `auto` (detects `sm_86` vs `sm_100/120`), `ampere`, or `blackwell` |
| `GLIDE_MAX_BATCH` | `16` | Max concurrent requests per dynamic micro-batch |
| `GLIDE_TOKEN_BUDGET` | `16384` | Max active tokens per packed varlen forward pass |
| `CUDA_MEMORY_FRACTION` | `0.10` | Optional per-process VRAM cap (`0.10` is ~9.6 GiB on a 96 GiB Blackwell GPU) |

---

## Parity & Latency Verification

```bash
python benchmarks/verify_glide_fast.py \
  --model-dir /path/to/AMMiE-2B \
  --arch auto \
  --iters 5
```

---

## SpaceshipCreative Agent-Memory Suite & Related Repositories

`AMMiE-2B-Inference-Engine` serves the System One decision engine in the complete 3-model **SpaceshipCreative** agentic memory stack, tuned specifically for **[Hindsight](https://hindsight.ai)** ([GitHub](https://github.com/hindsightai/hindsight)) and **[Honcho](https://honcho.dev)** ([GitHub](https://github.com/plastic-labs/honcho)):

| Role | Hugging Face Model | Params / License | Serving Runtime | Code & Docs |
| :--- | :--- | :---: | :--- | :--- |
| **Decision Engine** (`:8001`, *this engine*) | **[`SpaceshipCreative/AMMiE-2B`](https://huggingface.co/SpaceshipCreative/AMMiE-2B)** · [`FP8`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-FP8) · [`NVFP4-QAD`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-NVFP4-QAD) | `1.88B` / Fastino Community | Custom `FastGlide` Triton/CUDA Engine (`3.62 ms`) | [`AMMiE-2B-Inference-Engine`](https://github.com/SpaceshipCreative/AMMiE-2B-Inference-Engine) |
| **Embedding Engine** (`:8002`) | [`SpaceshipCreative/Spaceship-Embed`](https://huggingface.co/SpaceshipCreative/Spaceship-Embed) | `596M` / MIT | Stock Hugging Face TEI (`1.9.4`, `~1.8 GiB`) or vLLM | [`Spaceship-Embed`](https://github.com/SpaceshipCreative/Spaceship-Embed) |
| **Reranker Engine** (`:8003`) | [`SpaceshipCreative/Vetti-Rerank-1.5B`](https://huggingface.co/SpaceshipCreative/Vetti-Rerank-1.5B) | `1.54B` / Apache 2.0 | Native `vllm serve` (`/v1/rerank`, `66 ms` @ N=50) | [`hindsight-models`](https://github.com/SpaceshipCreative/hindsight-models) |

## Licensing

- Training pipelines, quantization scripts, datasets, and full multi-engine Hindsight stack: [`SpaceshipCreative/hindsight-models`](https://github.com/SpaceshipCreative/hindsight-models)
- Engine code, Triton kernels, Dockerfile, and benchmark harness in this repository are **MIT licensed** (see [`LICENSE`](LICENSE)).
- [`SpaceshipCreative/AMMiE-2B`](https://huggingface.co/SpaceshipCreative/AMMiE-2B), [`AMMiE-2B-FP8`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-FP8), and [`AMMiE-2B-NVFP4-QAD`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-NVFP4-QAD) model weights are **Built with Fastino GLiDE** and subject to the Fastino Community License (underlying `Qwen3.5-2B` components remain under Apache 2.0).
