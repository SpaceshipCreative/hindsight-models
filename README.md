# Hindsight Models — SpaceshipCreative Agent-Memory Suite, Training Pipelines & Blackwell Serving Stack

Production serving recipes, Dockerfiles, reproducible LoRA/QAD training pipelines, and unified [`benchmarks.hindsight.ai/models`](https://benchmarks.hindsight.ai/models)-aligned evaluation suites for the **SpaceshipCreative 3-engine agentic memory stack** — specifically tuned for high-accuracy, low-latency agentic memory performance in **[Hindsight](https://hindsight.ai)** ([`hindsightai/hindsight`](https://github.com/hindsightai/hindsight)), **[Honcho](https://honcho.dev)** ([`plastic-labs/honcho`](https://github.com/plastic-labs/honcho)), and living-page memory architectures on a single GPU alongside your main reasoning LLM.

## Published Hugging Face Models

All three production engines are published under [`SpaceshipCreative`](https://huggingface.co/SpaceshipCreative) as **drop-in merged weights** (zero runtime LoRA overhead) and are cross-linked across every model card:

| Role | Hugging Face Model | Base Model | Serving Runtime | VRAM / Disk | License | Dedicated Repo |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| **Decision Engine** (`:8001`) | **[`SpaceshipCreative/AMMiE-2B`](https://huggingface.co/SpaceshipCreative/AMMiE-2B)** (`BF16`)<br>[`SpaceshipCreative/AMMiE-2B-FP8`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-FP8) (`W8A8`)<br>[`SpaceshipCreative/AMMiE-2B-NVFP4-QAD`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-NVFP4-QAD) (`W4A4`) | `fastino/GLiDE-2B` (`1.88B`) | Custom `FastGlide` Triton/CUDA Engine (`/v1/systemone`, `3.62–5.51 ms`) | `3.51 / 2.28 / 1.89 GiB` | Fastino Community License | [`AMMiE-2B-Inference-Engine`](https://github.com/SpaceshipCreative/AMMiE-2B-Inference-Engine) |
| **Embedding Engine** (`:8002`) | **[`SpaceshipCreative/Spaceship-Embed`](https://huggingface.co/SpaceshipCreative/Spaceship-Embed)** (`v2e`) | `microsoft/harrier-oss-v1-0.6b` (`596M`) | Stock Hugging Face TEI (`1.9.4`, prompt-free `/embed`) or vLLM | `~1.8 GiB` VRAM (`1.19 GB` disk) | MIT | [`Spaceship-Embed`](https://github.com/SpaceshipCreative/Spaceship-Embed) |
| **Reranker Engine** (`:8003`) | **[`SpaceshipCreative/Vetti-Rerank-1.5B`](https://huggingface.co/SpaceshipCreative/Vetti-Rerank-1.5B)** (`v1`) | `mixedbread-ai/mxbai-rerank-large-v2` (`1.54B`) | Native `vllm serve` (`/v1/rerank`, `66 ms` @ N=50, zero custom wrapper) | `~3.1 GB` disk (`0.12` GPU util) | Apache 2.0 | [`hindsight-models`](https://github.com/SpaceshipCreative/hindsight-models) |

*Earlier archived checkpoints on Hugging Face: [`GLiDE-2B-hindsight-v2`](https://huggingface.co/SpaceshipCreative/GLiDE-2B-hindsight-v2), [`GLiDE-2B-hindsight-v1`](https://huggingface.co/SpaceshipCreative/GLiDE-2B-hindsight-v1), and [`harrier-oss-v1-0.6b-hindsight-v1`](https://huggingface.co/SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1).*

---

## Repository Layout

```text
.
├── serving/
│   ├── docker-compose.yml            # Full 3-engine stack: AMMiE-2B (:8001) + Spaceship-Embed TEI (:8002) + Vetti-Rerank-1.5B vLLM (:8003)
│   ├── .env.example                  # Configurable bind host, AMMiE quant tier, TEI tag, and Vetti Profile A/B pooler config
│   ├── glide/
│   │   ├── README.md                 # AMMiE-2B Inference Engine (FastGlide BF16 / FP8 / NVFP4-QAD) documentation
│   │   ├── Dockerfile                # vLLM base + FLA 0.5.2 + causal-conv1d + .pth FastGlide autoload
│   │   ├── entrypoint.sh             # AMMIE_QUANT selector (bf16 | fp8 | nvfp4-qad)
│   │   └── fast_glide/               # Custom Triton/CUDA kernels, fused FP8/NVFP4 epilogues, varlen packing & CUDA Graphs
│   ├── jina-reranker/                # Optional legacy fallback (--profile jina-legacy)
│   └── glide-proxy/                  # Optional /v1/systemone logging proxy for diagnostics
├── glide-lora/                       # AMMiE-2B (v4/v5/v5.1) LoRA training, council scoring, FP8/NVFP4-QAD quantization & HF cards
│   ├── quant/                        # FP8 static/dynamic PTQ + NVFP4 Quantization-Aware Distillation (QAD) pipeline
│   ├── assets/gpu_benchmarks.svg     # RTX 3090 & RTX PRO 6000 latency/throughput chart
│   └── HF_README_AMMIE_2B*.md        # Published Hugging Face cards (BF16, FP8, NVFP4-QAD)
├── harrier-lora/                     # Spaceship-Embed (v1–v2e) GradCache LoRA, Qwen3-8B teacher mining, WiSE-FT merge & HF card
├── reranker-lora/                    # Vetti Rerank 1.5B training, synthetic/real-bank builders, Platt calibration, vLLM template & report
│   ├── mxbai_rerank_v2.jinja         # Fixed <|im_start|>assistant{{ "\n" }} vLLM scoring chat template
│   ├── RELEASE_REPORT_V1.md          # Complete 5-system Vetti Rerank 1.5B release & parity report
│   └── HF_README_VETTI_RERANK_1_5B.md
├── benchmarks/
│   ├── eval_decision_suite.py        # Battery 1: 8-column Hindsight Decision Suite (/v1/systemone)
│   ├── eval_di_5area.py              # Battery 2: 11-benchmark 5-Area Decision Index 0.3 (2,200 Qs)
│   ├── eval_ood_refresh.py           # Battery 3: Independent OOD 2WikiMultihopQA page-refresh (400 cases)
│   ├── eval_b4_ops.py                # Battery 4: Unseen ops stress & pointwise LongMemEval
│   ├── eval_embed_mteb.py            # Unprefixed NanoBEIR, SCIDOCS hubness diag, MIRACL, Belebele, MTEB Eng v2
│   ├── eval_embed_long_memory.py     # Unprefixed LongEmbed (32K), BEAM 100K/1M, scene-scoped LMEB
│   ├── eval_hindsight_native.py      # Native Hindsight RRF-50 & similarity-graph evaluation
│   ├── eval_honcho_native.py         # Native Honcho peer conclusion & message retrieval evaluation
│   ├── eval_reranker_suite.py        # Unified reranker harness (LongMemEval, ConvoMem, MemBench, KnowMeBench, LoCoMo, NanoBEIR, BRIGHT)
│   ├── TEST_ACCESS_LOG.md            # Strict quarantine & test-access audit log
│   └── results/                      # Archived JSON results across AMMiE-2B, Spaceship-Embed, and Vetti Rerank 1.5B
├── QUANTIZATION_RESULTS.md           # Full BF16 vs. FP8 vs. NVFP4-QAD accuracy & kernel throughput report
├── HARRIER_V2_TECHNICAL_REPORT.md    # Spaceship-Embed v2 development, ablations & diagnostics report
├── EVALUATION_PROTOCOL.md            # Unified contamination firewall & evaluation protocol
└── VETTI_RERANK_1.5B_V2_PROPOSAL.md  # Detailed technical proposal for Vetti Rerank 1.5B V2
```

---

## Benchmarks

### 1. Decision Engine — [`AMMiE-2B`](https://huggingface.co/SpaceshipCreative/AMMiE-2B) (`BF16`, [`FP8`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-FP8), [`NVFP4-QAD`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-NVFP4-QAD))

Evaluated strictly on held-out validation/test splits with zero training overlap across all 5 batteries (full results in [`QUANTIZATION_RESULTS.md`](QUANTIZATION_RESULTS.md) and [`benchmarks/results/`](benchmarks/results/)). At `1.88B` parameters, **AMMiE-2B ranks #1 across all three dedicated agent-memory decision suites** (`95.8` Hindsight 7-Col Mean, `94.5%` OOD `2WikiMultihopQA` Page Refresh, `96.9%` Held-Out Multi-Peer Honcho with `0.0475` Brier and `0.0%` flip rate):

| Metric / Battery | `hs-decide-1-flash` (`0.8B`) | Base `GLiDE-2B` (`1.88B`) | **`AMMiE-2B` (`BF16`)** | **`AMMiE-2B-FP8`** | **`AMMiE-2B-NVFP4-QAD`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Weight Size on Disk** | — | `3.51 GiB` | `3.51 GiB` | `2.28 GiB` `(-35%)` | **`1.89 GiB`** `(-46%)` |
| **Peak Prefill (`sm_120`, `FastGlide`)** | — | `73.3K tok/s` | `73.3K tok/s` (`5.51 ms`) | **`111.5K tok/s`** (`4.22 ms`) | **`147.1K tok/s`** (`3.62 ms`) |
| **B1: Hindsight 7-Col Mean (`Reflect`)** | `89.4` (`67.8`) | `92.2` (`67.5`) | **`95.8`** (`84.8`) | **`95.4`** (**`85.0`**) | **`95.0`** (`82.8`) |
| **B2: General Decision Index 5-Area** | `41.28` | `75.31` | **`74.78`** | `73.80` | `73.59` |
| **B3: OOD `2WikiMultihopQA` Refresh** | `79.2%` | `89.2%` | **`94.5%`** | **`94.5%`** | `94.0%` |
| **B4: Unseen Ops / LME Pointwise `R@1`** | `4/5` / `60.0%` | — | `5/5` / `77.5%` | `5/5` / `80.0%` | `5/5` / **`82.5%`** |
| **B5: Held-Out Honcho (`Brier` / `Flip`)** | — | — | `96.9%` (`0.0475` / `0%`) | **`97.5%`** (`0.0459` / `0%`) | `96.9%` (`0.0507` / `1%`) |

*Dedicated serving container & custom Triton/CUDA kernel documentation: [`SpaceshipCreative/AMMiE-2B-Inference-Engine`](https://github.com/SpaceshipCreative/AMMiE-2B-Inference-Engine) and [`serving/glide/README.md`](serving/glide/README.md).*

---

### 2. Embedding Engine — [`Spaceship-Embed`](https://huggingface.co/SpaceshipCreative/Spaceship-Embed) (`v2e α=0.75`, Unprefixed)

Evaluated strictly **unprefixed** (`--prompt-mode none`, matching production TEI `/embed`) via [`benchmarks/eval_embed_mteb.py`](benchmarks/eval_embed_mteb.py), [`benchmarks/eval_embed_long_memory.py`](benchmarks/eval_embed_long_memory.py), [`benchmarks/eval_hindsight_native.py`](benchmarks/eval_hindsight_native.py), and [`benchmarks/eval_honcho_native.py`](benchmarks/eval_honcho_native.py) (full analysis in [`HARRIER_V2_TECHNICAL_REPORT.md`](HARRIER_V2_TECHNICAL_REPORT.md)):

| Model *(single harness)* | Params / Prompt | `NanoBEIR` *(nDCG@10)* | `SCIDOCS` *(nDCG@10)* | `BEAM 100K` *(R@1 / R@10 / R@50)* | Native Hindsight *(nDCG@10 / R@10 / R@50)* | Native Honcho *(nDCG@10 / R@10 / R@50)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hindsight-ai/hs-embed-1` *(CPU)* | `112M` / none | `61.3` | `19.67` | `26.5 / 57.5 / 80.3` | — | — |
| Base `harrier-oss-v1-0.6b` | `596M` / **none** | `54.7` | `7.93` | `31.8 / 71.0 / 91.5` | — | — |
| Base `harrier-oss-v1-0.6b` | `596M` / web prompt | `66.3` | `23.19` | `38.9 / 78.9 / 95.8` | — | — |
| [`harrier-oss-v1-0.6b-hindsight-v1`](https://huggingface.co/SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1) | `596M` / **none** | `63.1` | `8.13` | `27.9 / 70.1 / 92.4` | — | — |
| **[`Spaceship-Embed`](https://huggingface.co/SpaceshipCreative/Spaceship-Embed)** (`v2e α=0.75`) | **`596M` / none** | **`66.4`** | **`25.71`** | **`36.6 / 80.6 / 94.9`** | **`72.73 / 90.43 / 98.40`** | **`70.14 / 84.32 / 99.17`** |

*Dedicated TEI Compose deployment, smoke tests, and benchmarks: [`SpaceshipCreative/Spaceship-Embed`](https://github.com/SpaceshipCreative/Spaceship-Embed).*

---

### 3. Reranker Engine — [`Vetti-Rerank-1.5B`](https://huggingface.co/SpaceshipCreative/Vetti-Rerank-1.5B) (Apache 2.0, Native `vllm serve`)

Evaluated across all 5 systems in one unified harness ([`benchmarks/eval_reranker_suite.py`](benchmarks/eval_reranker_suite.py)) with `LongMemEval` kept strictly quarantined until a single post-freeze release run (full tables, CIs & latency parity in [`reranker-lora/RELEASE_REPORT_V1.md`](reranker-lora/RELEASE_REPORT_V1.md); next-generation roadmap in [`VETTI_RERANK_1.5B_V2_PROPOSAL.md`](VETTI_RERANK_1.5B_V2_PROPOSAL.md)):

| Suite | Stage-1 | `hs-rerank-1` *(114M, MIT)* | Live `Jina 3.5` *(CC BY-NC 4.0)* | Untuned `mxbai-large-v2` *(1.54B)* | **[`Vetti-Rerank-1.5B`](https://huggingface.co/SpaceshipCreative/Vetti-Rerank-1.5B)** *(Apache 2.0)* | `Vetti − Base` | `Vetti − Jina` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LongMemEval`** *(500q, untouched)* | `75.81` | `88.97` | `85.65` | `89.54` | **`90.18`** (`R@10 95.12`) | **`+0.64` SIG** | **`+4.53` SIG** |
| **`ConvoMem`** *(300q, top-50)* | `63.56` | `69.18` | `67.90` | `73.15` | **`74.24`** | **`+1.09` SIG** | **`+6.35` SIG** |
| **`MemBench`** *(300q, top-50)* | `69.56` | `78.48` | `79.03` | `82.30` | **`82.27`** | `-0.03` (tie) | **`+3.24` SIG** |
| **`KnowMeBench`** *(300q, top-50)* | `44.95` | `50.27` | **`60.47`** | `55.41` | `56.48` | **`+1.08` SIG** | `-3.99` |
| **`LoCoMo_dev`** *(300q)* | `49.32` | `64.42` | `70.42` | `70.46` | **`70.81`** | `+0.34` | `+0.39` |
| **`Hindsight RRF-50`** *(unboosted)* | `59.57` | `71.35`\* | `84.29` | `81.72` | **`85.17`** (`R@10 97.07`) | **`+3.45` SIG** | `+0.88` |
| **`Hindsight RRF-50`** *(post-boost, Prof B)* | — | `76.66` | `84.02` | `81.98` | **`85.84`** (`R@10 97.25`) | **`+3.86`** | **`+1.82`** |
| **`Honcho RRF-50`** *(overall / `obs`)* | `63.63` | `77.77` (`72.42`) | **`84.06`** (`76.97`) | `80.61` (`67.79`) | `83.15` (`72.60`) | **`+2.54` SIG** | `-0.91` n.s. |
| **`Honcho DIALECTIC_RANK`** *(20q)* | — | `17/20` | `16/20` | `18/20` | **`19/20` (`95%`)** | `+5.0%` | **`+15.0%`** |
| **`NanoBEIR-13`** *(BM25-100, macro/micro)* | `54.89` | `67.19` | `67.78` / `67.81` *(143 OOMs)* | `69.46` / `69.47` | **`69.15` / `69.16`** *(0 OOMs)* | `-0.31` n.s. | **`+1.35` SIG** |
| **`BRIGHT-12`** *(BM25-100, macro/micro)* | `9.46` | `13.97` / `14.32` | **`16.95` / `17.17`** *(575 OOMs)* | `14.86` / `15.05` | `14.34` / `14.54` *(0 OOMs)* | `-0.50` | `-2.62` |

*\*At identical `10%` GPU memory (`9.5 GiB` on RTX PRO 6000), native `vllm serve` serving `Vetti-Rerank-1.5B` runs `N=50` in **`66.1 ms`** p50 (`N=300` in **`323.2 ms`**) with **0 OOMs** (vs. `718` OOM fallbacks on live `Jina 3.5`).*

---

## Serving Quickstart (Full 3-Engine Stack)

### 1. Download Published Weights from Hugging Face

```bash
mkdir -p /opt/models/SpaceshipCreative

# 1. Decision engine — pick BF16, FP8 (Ada/Hopper/Blackwell), or NVFP4-QAD (Blackwell)
hf download SpaceshipCreative/AMMiE-2B --local-dir /opt/models/SpaceshipCreative/AMMiE-2B
# Optional quantized variants:
# hf download SpaceshipCreative/AMMiE-2B-FP8 --local-dir /opt/models/SpaceshipCreative/AMMiE-2B-FP8
# hf download SpaceshipCreative/AMMiE-2B-NVFP4-QAD --local-dir /opt/models/SpaceshipCreative/AMMiE-2B-NVFP4-QAD

# 2. Embedding engine (MIT, stock Hugging Face TEI)
hf download SpaceshipCreative/Spaceship-Embed --local-dir /opt/models/SpaceshipCreative/Spaceship-Embed

# 3. Reranker engine (Apache 2.0, native vllm serve)
hf download SpaceshipCreative/Vetti-Rerank-1.5B --local-dir /opt/models/SpaceshipCreative/Vetti-Rerank-1.5B
```

### 2. Configure & Launch

```bash
cd serving
cp .env.example .env
# Edit .env to select AMMIE_QUANT (bf16 | fp8 | nvfp4-qad), TEI_IMAGE_TAG, and BIND_HOST
docker compose up -d --build
```

Verify all three engines:

```bash
curl -sf http://127.0.0.1:8001/health   # SpaceshipCreative/AMMiE-2B + FastGlide (/v1/systemone)
curl -sf http://127.0.0.1:8002/info     # SpaceshipCreative/Spaceship-Embed (TEI /embed)
curl -sf http://127.0.0.1:8003/health   # SpaceshipCreative/Vetti-Rerank-1.5B (vLLM /v1/rerank)
```

### 3. Point Hindsight at the Stack

```bash
# Decision engine (SpaceshipCreative/AMMiE-2B)
HINDSIGHT_API_DECISION_MODEL_PROVIDER=hindsight
HINDSIGHT_API_DECISION_MODEL_BASE_URL=http://<host>:8001
HINDSIGHT_API_DECISION_MODEL_MODEL=ammie-2b

# Embeddings (SpaceshipCreative/Spaceship-Embed via TEI)
HINDSIGHT_API_EMBEDDINGS_PROVIDER=tei
HINDSIGHT_API_EMBEDDINGS_TEI_URL=http://<host>:8002

# Reranker (SpaceshipCreative/Vetti-Rerank-1.5B via native vLLM /v1/rerank)
HINDSIGHT_API_RERANKER_PROVIDER=cohere
HINDSIGHT_API_RERANKER_COHERE_BASE_URL=http://<host>:8003
HINDSIGHT_API_RERANKER_COHERE_MODEL=vetti-rerank-1.5b
HINDSIGHT_API_RERANKER_MAX_TOKENS_PER_CANDIDATE=5000
```

---

## Reproducing the Fine-Tunes

All three training pipelines run cleanly on 2× RTX 3090 (48 GiB total VRAM, `torch>=2.14`, `transformers>=5.20`, `peft`, `datasets`):

- **AMMiE-2B (`glide-lora/`):** See [`glide-lora/GLIDE_V5_TRAINING_METHODOLOGY.md`](glide-lora/GLIDE_V5_TRAINING_METHODOLOGY.md) and [`QUANTIZATION_RESULTS.md`](QUANTIZATION_RESULTS.md) for the clean-room `v5.1` + `v4` exact-`fp32` soup merge (`merge_and_verify.py`) and `glide-lora/quant/` FP8 + NVFP4 QAD scripts.
- **Spaceship-Embed (`harrier-lora/`):** See [`HARRIER_V2_TECHNICAL_REPORT.md`](HARRIER_V2_TECHNICAL_REPORT.md) and [`SpaceshipCreative/Spaceship-Embed`](https://github.com/SpaceshipCreative/Spaceship-Embed) for the `v2e` GradCache LoRA + `Qwen3-Embedding-8B` teacher hard-negative mining + WiSE-FT (`α = 0.75`) merge pipeline.
- **Vetti Rerank 1.5B (`reranker-lora/`):** See [`reranker-lora/RELEASE_REPORT_V1.md`](reranker-lora/RELEASE_REPORT_V1.md) for the `build_dataset.py` + `build_real_bank_train.py` + `train_reranker.py` (fixed-offset BCE + anchor margin MSE) + `merge_and_verify.py` (`α = 0.50`) + `calibrate_reranker_platt.py` (Profile A & B) workflow.

---

## Licensing Notes

- Code, benchmark scripts, and serving recipes in this repository are **MIT licensed**.
- **[`SpaceshipCreative/AMMiE-2B`](https://huggingface.co/SpaceshipCreative/AMMiE-2B)**, **[`AMMiE-2B-FP8`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-FP8)**, **[`AMMiE-2B-NVFP4-QAD`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-NVFP4-QAD)** (and archived `GLiDE-2B-hindsight-v1`/`v2`) are **Built with Fastino GLiDE** and distributed under the **Fastino Community License** (with underlying `Qwen3.5-2B` components under Apache 2.0).
- **[`SpaceshipCreative/Spaceship-Embed`](https://huggingface.co/SpaceshipCreative/Spaceship-Embed)** (and archived `harrier-oss-v1-0.6b-hindsight-v1`) is **MIT licensed**.
- **[`SpaceshipCreative/Vetti-Rerank-1.5B`](https://huggingface.co/SpaceshipCreative/Vetti-Rerank-1.5B)** is **Apache 2.0 licensed** (inherited from `mixedbread-ai/mxbai-rerank-large-v2`; `8.3%` of synthetic training lists were generated with `thinkingmachines/Inkling-2-Mini` under Apache 2.0 + Model Acceptable Use Policy).
- Optional legacy fallback [`jinaai/jina-reranker-v3.5`](https://huggingface.co/jinaai/jina-reranker-v3.5) is licensed under CC BY-NC 4.0.
