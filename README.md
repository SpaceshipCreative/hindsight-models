# Hindsight Models — Custom LoRA Fine-Tunes, Benchmarks & Blackwell Serving Stack

Serving recipes, Dockerfiles, reproducible LoRA fine-tuning pipelines, and full [`benchmarks.hindsight.ai/models`](https://benchmarks.hindsight.ai/models)-aligned evaluation suites for running a high-accuracy, low-VRAM 3-engine [Hindsight](https://github.com/hindsightai/hindsight) agent-memory inference stack alongside a main reasoning LLM on a single GPU (tested on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, ~13.3 GiB combined VRAM for all three memory engines).

## Published HuggingFace Models

All fine-tuned repositories ship **drop-in merged `bfloat16` weights at the repo root** (for zero-overhead production serving) plus the **standalone PEFT LoRA adapter in `lora/`**:

| Role | Model | Base Model | Serving Engine | VRAM | License |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Decision Engine** (`:8001`, **Recommended**) | `GLiDE-2B-hindsight-v4` *(+ FastGlide Wins 1–13)* | `fastino/GLiDE-2B` | `uvicorn glide.server:app` + **FastGlide** (`T=1.0`, `λ=1.0`) | ~5.8 GiB | Fastino Community License |
| **Decision Engine** *(v2 published)* | [`SpaceshipCreative/GLiDE-2B-hindsight-v2`](https://huggingface.co/SpaceshipCreative/GLiDE-2B-hindsight-v2) | `fastino/GLiDE-2B` | `uvicorn glide.server:app` + FLA + `causal-conv1d` (`T=0.95`) | ~6.1 GiB | Fastino Community License |
| **Decision Engine** *(v1 archive)* | [`SpaceshipCreative/GLiDE-2B-hindsight-v1`](https://huggingface.co/SpaceshipCreative/GLiDE-2B-hindsight-v1) | `fastino/GLiDE-2B` | `uvicorn glide.server:app` + FLA + `causal-conv1d` | ~6.1 GiB | Fastino Community License |
| **Embedding Engine** (`:8002`) | [`SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1`](https://huggingface.co/SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1) | `microsoft/harrier-oss-v1-0.6b` | HuggingFace TEI (`1.9.4`, unprefixed) | ~1.8 GiB | MIT |
| **Reranker Engine** (`:8003`) | [`jinaai/jina-reranker-v3.5`](https://huggingface.co/jinaai/jina-reranker-v3.5) *(unmodified)* | `jinaai/jina-reranker-v3.5` | FastAPI Cohere-compatible wrapper (`[0, 1]` score clamp) | ~5.4 GiB | CC BY-NC 4.0 |

---

## Repository Layout

```text
.
├── serving/
│   ├── docker-compose.yml            # Full 3-engine Hindsight stack (defaults to GLiDE-2B-hindsight-v4 + FastGlide + Harrier v1)
│   ├── .env.example                  # Configurable bind host, model paths, FastGlide flags, VRAM caps, TEI image tag
│   ├── glide/
│   │   ├── README.md                 # Complete GLiDE-2B-hindsight-v4 + FastGlide inference engine recipe
│   │   ├── Dockerfile                # GLiDE-2B container: vLLM base + FLA 0.5.2 + causal-conv1d + .pth FastGlide autoload
│   │   └── fast_glide/               # 13-win custom Triton & inference engine (RMSNorm, conv1d+L2Norm, QK-norm+RoPE,
│   │                                 # Layer-23 pruning, fused gate_up+SwiGLU GEMM, varlen cu_seqlens, shared-pool CUDA graphs)
│   ├── jina-reranker/
│   │   ├── Dockerfile                # Jina Reranker v3.5 container with CUDA_MEMORY_FRACTION cap
│   │   └── server.py                 # Cohere /v1/rerank API with [0, 1] score clamp for Hindsight boosts
│   └── glide-proxy/
│       └── proxy.py                  # Optional /v1/systemone logging proxy for benchmark diagnostics
├── benchmarks/
│   ├── eval_decision_suite.py        # Battery 1: All 8 Hindsight Models Decision columns (System One /v1/systemone)
│   ├── eval_di_5area.py              # Battery 2: 11-benchmark 5-Area Decision Index 0.3 weighted proxy (2,200 Qs)
│   ├── eval_ood_refresh.py           # Battery 3: Independent OOD 2WikiMultihopQA page-refresh benchmark (400 cases)
│   ├── verify_glide_fast.py          # Strict bit-parity & latency verification harness for FastGlide kernels
│   ├── eval_embed_mteb.py            # Unprefixed NanoBEIR, Belebele PT/ZH-TW, MIRACL (7 langs), MTEB Eng v2
│   ├── eval_embed_long_memory.py     # Unprefixed LongEmbed (32K docs & needle/passkey), BEAM 100K/1M, LMEB (22 families)
│   └── results/                      # Archived JSON benchmark outputs (GLiDE Base/v1/v2/v3/v4, FastGlide, hs-decide-1-flash, Harrier v1)
├── glide-lora/
│   ├── prompts.py                    # Verbatim Hindsight System One prompt builders (incl. COMPARE_INSTRUCTIONS)
│   ├── build_public_datasets.py      # Train-split-only public data + base-GLiDE anchor replay
│   ├── build_v2_additions.py         # v2 zero-overlap wiki additive page-impact, expanded keep_noul/compare/long-rank
│   ├── build_v3_clean_public.py      # v3 clean-room public datasets with zero eval overlap
│   ├── build_v4_dataset.py           # v4 balanced Hindsight + general DI preservation dataset
│   ├── generate_synthetic_hindsight.py  # Synthetic rename/dependency/consolidation/timeline generator
│   ├── generate_v3_teacher_distill.py   # Multi-teacher soft-target distillation generator
│   ├── combine_datasets.py / combine_v3_datasets.py
│   ├── train_glide_lora.py           # 2-GPU DDP non-causal GLiDE-2B LoRA trainer (asymmetric gate + margin + KL anchor)
│   ├── calibrate_temperature.py      # Post-hoc temperature scaling fitter on held-out dev split
│   ├── merge_and_verify.py           # Merge LoRA -> drop-in GLiDE safetensors + WiSE-FT + temperature + logit parity check
│   └── eval_history{,_v2,_v4}.json   # Full held-out validation curves
└── harrier-lora/
    ├── build_public_retrieval.py     # Train-split-only HotpotQA/SQuAD2 + 3K-token long-needle builder
    ├── generate_synthetic_retrieval.py  # Error-code, rare-surname, cause-chain, BEAM-chunk & multilingual
    ├── combine_retrieval.py
    ├── train_harrier_lora.py         # 2-GPU DDP GradCache dual-mode (unprefixed + prefixed) LoRA trainer
    ├── merge_harrier.py              # Merge LoRA -> drop-in TEI/SentenceTransformers checkpoint + parity check
    └── eval_history.json             # Full validation curve
```

---

## Benchmarks (`benchmarks.hindsight.ai/models` Suite)

### 1. Decision Model — `GLiDE-2B-hindsight-v4` vs. `hs-decide-1-flash`

Evaluated across **all 4 verification batteries** (held-out validation/test splits only; zero training overlap; archived in [`benchmarks/results/`](benchmarks/results/)). Full FastGlide (Wins 1–13) runs at **0.0-pt aggregate delta** (`95.1` 7-col mean / `91.9` 8-col mean) with **0 errors** across ~8,500+ requests:

#### Battery 1 — 8-Column Hindsight Decision Suite ([`eval_decision_suite.py`](benchmarks/eval_decision_suite.py))

| Benchmark Column | `hs-decide-1-flash` (0.8B) | **`GLiDE-2B-hindsight-v4`** | Delta |
| :--- | :---: | :---: | :---: |
| **LoCoMo** (200 Qs, R@10 of ≤300) | `95.0` | **`96.0`** *(FastGlide: `96.5`)* | **+1.0** |
| **LongMemEval** (40 Qs, R@10 of ≤300) | **`100.0`** | `97.5` *(39/40)* | `−2.5` |
| **Wikipedia revisions** (400 held-out cases) | `96.2` | **`96.5`** | **+0.3** |
| **Refreshes skipped** (90 neg cases) | `90.0` | **`97.8`** | **+7.8** |
| **New facts caught** (220 pos cases) | **`97.3`** | `95.5` | `−1.8` |
| **Dialogue NLI** (`verified_test`, 400 pairs) | `79.2` | **`94.2`** | **+15.0** |
| **Reflect: SQuAD 2.0 & HotpotQA** (400 Qs) | `67.8` | **`88.0`** | **+20.2** |
| **Decision Index** *(5-task 1K-Q probe)* | `42.6` *(full DI 0.3)* | **`69.7`** *(probe)* | **+27.1** |
| **Hindsight 7-Column Mean** | `89.4` | **`95.1`** | **+5.7** |
| **Overall 8-Column Mean** | `83.5` | **`91.9`** | **+8.4** |

#### Batteries 2–4 — Generalization, OOD Page-Refresh & Operational Stress Tests

| Battery / Metric | `hs-decide-1-flash` (0.8B) | **`GLiDE-2B-hindsight-v4`** | Delta |
| :--- | :---: | :---: | :---: |
| **Battery 2 — 5-Area DI 0.3 Proxy** (11 tasks, 2,200 Qs) | `41.28` | **`73.59`** | **+32.31** |
| &emsp;Knowledge / Language / Retrieval / Tools / Arts | `28.1 / 30.0 / 96.1 / 31.3 / 13.1` | **`55.1 / 62.6 / 97.3 / 88.0 / 75.6`** | **5/5 areas won** |
| **Battery 3 — OOD 2Wiki Refresh** (400 cases, caught/skipped) | `79.2%` (`75.0 / 83.5`) | **`92.0%`** (`88.0 / 96.0`) | **+12.8 pts** |
| **Battery 4 — Unseen Ops Stress** (5 hard operational cases) | `4/5` *(missed `ops2_indirect_dep`)* | **`5/5`** | **+1/5** |
| **Battery 4 — Filler `noul`** (`'voila'` / `'Please continue'`) | `0.4422` / `0.1163` | **`0.0025` / `0.0053`** | **177× / 22× cleaner** |
| **Battery 4 — Pointwise LongMemEval** (40 Qs, R@1 / R@5 / R@10) | `60.0 / 92.5 / 97.5` *(9.5× sep)* | **`72.5 / 95.0 / 97.5`** *(160× sep)* | **+12.5 R@1 (17× sep)** |

---

### FastGlide — Native BF16 Kernel & Inference Engine Optimizations (`serving/glide/fast_glide/`)

All 13 wins run on **unmodified native BF16 weights** (zero quantization, zero disk changes, opt-in via `GLIDE_FAST_KERNELS=1` with automatic `sm_86` / `sm_120` architecture detection):
- **Wins 1–6:** Fused Triton `RMSNorm` (+residual) & `RMSNormGated` (`norms.py`); zero-transpose `[B, T, D]` `causal_conv1d (k=4) + SiLU + contiguous QKV split` (`gdn_conv.py`); `FLASH_ATTENTION` SDPA + in-place partial-RoPE `[0:64]` + strided sigmoid gate (`full_attn.py`); pre-concatenated `gate_up` / `in_proj_qkvzba` / `qkv_proj` + fused `a/b` gate (`fused_proj.py`); unpadded varlen `cu_seqlens` packing (`varlen.py`); shared-pool CUDA Graph capture (`cudagraphs.py`).
- **Wins 7–13:** Cross-layer `residual + input_layernorm` chain fusion + IEEE RTNE rounding; Q/K L2Norm fused inside `gdn_conv` + fused `ab_gate_chunk_cumsum` + direct FLA forward dispatch (`−54` launches/fwd); fused strided Q/K `RMSNorm` + partial-RoPE (`−12` launches/fwd); mathematically exact **Layer-23 last-token pruning** (`forward_last_tokens`); custom Triton **fused `gate_up + SwiGLU` GEMM epilogue** (`100.00%` bit-exact vs `cuBLAS + SwiGLU`, `−18.5 GB` DRAM/fwd); bucketed **varlen CUDA Graphs** with precomputed `chunk_offsets`; and live **Blackwell `sm_120`** tile & GDDR7 tuning.

| Workload | Ampere (`sm_86`) Eager → FastGlide | **Ampere Uplift** | Blackwell (`sm_120`) Eager → FastGlide | **Blackwell Uplift** |
| :--- | :---: | :---: | :---: | :---: |
| **`B=1, T=256`** | `53.62 ms → 10.40 ms` | **5.16×** *(+416%)* | `42.82 ms → 5.92 ms` | **7.23×** *(+623%)* |
| **`B=1, T=1024`** | `58.78 ms → 36.64 ms` | **1.60×** *(+60%)* | `42.97 ms → 15.76 ms` | **2.73×** *(+173%)* |
| **`B=1, T=4096`** | `230.42 ms → 137.78 ms` | **1.67×** *(+67%)* | `84.58 ms → 60.07 ms` *(57.6 ms CG)* | **1.41×** *(+41%)* |
| **`B=16, T=1024` (unpadded)** | `801.25 ms → 502.13 ms` *(32.6K tok/s)* | **1.60×** *(+60%)* | `330.15 ms → 236.62 ms` *(69.2K tok/s)* | **1.40×** *(+40%)* |
| **`B=16, T∈[128..1024]` (mixed)** | `796.04 ms → 290.25 ms` *(31.8K tok/s)* | **2.74×** *(+174%)* | `328.58 ms → 134.00 ms` *(68.8K tok/s)* | **2.45×** *(+145%)* |
| **`decide_batch(16)` (E2E)** | `341.67 ms → 114.74 ms` *(139.4 req/s)* | **2.98×** *(+198%)* | `117.99 ms → 54.32 ms` *(294.6 req/s)* | **2.17×** *(+117%)* |
| **Kernels / Forward** | `1,712 → 330` *(85.9% TC GEMMs)* | **5.2× fewer launches** | **84.4% TC GEMMs**, `16/16` parity | **0.0-pt accuracy delta** |

---

### 2. Embedding Model — [`harrier-oss-v1-0.6b-hindsight-v1`](https://huggingface.co/SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1) vs. `hs-embed-1` (Unprefixed)

Evaluated strictly **unprefixed** (matching Hindsight's default TEI `/embed` behavior and `hs-embed-1`) using [`benchmarks/eval_embed_mteb.py`](benchmarks/eval_embed_mteb.py) and [`benchmarks/eval_embed_long_memory.py`](benchmarks/eval_embed_long_memory.py):

| Benchmark Column | Metric | `hs-embed-1` (112M) | **`harrier-oss-v1-0.6b-hindsight-v1`** | Delta |
| :--- | :---: | :---: | :---: | :---: |
| **NanoBEIR** (13 tasks) | nDCG@10 | `61.3` | **`63.1`** | **+1.8** |
| **MTEB English v2 retrieval** (10 tasks) | nDCG@10 | `50.8` | **`52.0`** | **+1.2** |
| **MIRACL** (7 langs: de, en, es, fr, ja, ko, zh) | nDCG@10 | `52.0` | **`54.2`** | **+2.2** |
| **Belebele, Portuguese** | nDCG@10 | `91.6` | **`94.6`** | **+3.0** |
| **Belebele, Traditional Chinese** | nDCG@10 | `91.5` | **`95.0`** | **+3.5** |
| **LongEmbed, long documents** (4 tasks, 32K) | nDCG@10 | `58.6` | **`67.7`** | **+9.1** |
| **LongEmbed, needle & passkey** (256–32K) | nDCG@1 | `75.1` | **`79.6`** | **+4.5** |
| **Standard 7-Column Mean (MTEB / LongEmbed / MIRACL / Belebele)** | — | `68.7` | **`72.3`** | **+3.6 (7/7 wins)** |
| **BEAM 100K, Hindsight-sized chunks** (355 Qs) | R@10 | `46.5` | **`76.9`**\* | `+30.4`\* |
| **BEAM 1M, Hindsight-sized chunks** (625 Qs) | R@10 | `32.7` | **`64.3`**\* | `+31.6`\* |
| **BEAM 1M, turn-level** (625 Qs) | R@10 | `37.5` | **`63.7`**\* | `+26.2`\* |
| **LMEB** (all 22 families vs Hindsight's 17-dataset subset) | nDCG@10 | **`52.3`** | `44.9`\* | `−7.4`\* |
| **BEAM 10M** | R@10 | `31.4` | *N/A*\*\* | — |
| **Overall 11-Column Mean (measured cols)** | — | `59.1` | **`68.7`** | **+9.6** |

*\*Methodology notes: On BEAM, our harness scores hit-any-gold-turn in top 10 over per-conversation pools from `Mohammadta/BEAM` (Hindsight's harness may use stricter all-evidence recall or different chunk boundaries). On LMEB, our run covers all 22 families in `KaLM-Embedding/LMEB` strictly unprefixed (`EPBench` 91.0, `MemGovern` 82.8, `MLDR` 77.9, `SciFact` 73.5, `Dialogue/LongMemEval` 11.3).*
*\*\*`BEAM 10M` turn-level `source_chat_ids` are not published in `Mohammadta/BEAM` on HuggingFace.*

**OOD Cosine Margin Stress Test (`harrier-oss-v1-0.6b-hindsight-v1`, Unprefixed):**
- 1-char error code (`ERR-9142` vs `ERR-9147`): `+0.0026` → **`+0.2231`** (**86×**)
- Unseen rare surname (`Szymankiewicz` vs `Szymanski`): `+0.0158` → **`+0.0989`** (**6.3×**)
- Causal chain (`504 timeouts` → dropped DB index): `+0.1098` → **`+0.2509`** (**2.3×**)
- Temporal month (Feb 2026 expiry vs Aug 2025 renewal): `+0.0376` → **`+0.1583`** (**4.2×**)

---

### 3. Held-Out Multi-Task Validation Summary

- **`GLiDE-2B-hindsight-v4` (3,897 held-out examples):** Overall accuracy `80.06%` → **`93.84%`** (`+13.78 pts`), Brier `0.3240` → **`0.1231`** (`−62.0%`), page-impact catch recall **`98.80%`**, skip specificity **`98.86%`**, general DI anchor `replay_general` **`91.18%`** (`KL 0.0184`). Full curve in [`glide-lora/eval_history_v4.json`](glide-lora/eval_history_v4.json).
- **`harrier-oss-v1-0.6b-hindsight-v1` (1,083 queries × 4,776 shared docs):** Unprefixed nDCG@10 `68.10%` → **`86.00%`** (`+17.90 pts`), prefixed-vs-unprefixed gap `−3.56` → **`+0.03`** (eliminated), `error_code` R@1 `46.4%` → **`100.0%`**, 3K `long_needle` R@1 `4.5%` → **`92.9%`**. Full curve in [`harrier-lora/eval_history.json`](harrier-lora/eval_history.json).

---

## Serving Quickstart (Docker Compose + FastGlide)

See [`serving/glide/README.md`](serving/glide/README.md) for the standalone **GLiDE v4 + FastGlide Engine Recipe** (including Ampere `sm_86` vs. Blackwell `sm_120` build flags, bare-metal Python usage, and all 13 kernel optimizations).

### 1. Prepare Models

```bash
mkdir -p /opt/models/fastino /opt/models/microsoft /opt/models/jinaai

# Place merged GLiDE-2B-hindsight-v4 weights at /opt/models/fastino/GLiDE-2B-hindsight-v4
# (reproducible via the GLiDE-2B-hindsight-v4 LoRA recipe below; or download v2 from HuggingFace)

hf download SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1 \
  --local-dir /opt/models/microsoft/harrier-oss-v1-0.6b-hindsight-v1

hf download jinaai/jina-reranker-v3.5 \
  --local-dir /opt/models/jinaai/jina-reranker-v3.5
```

### 2. Configure & Launch

```bash
cd serving
cp .env.example .env
# .env defaults to GLIDE_MODEL_DIR=fastino/GLiDE-2B-hindsight-v4 + GLIDE_FAST_KERNELS=1 + GLIDE_FAST_ARCH=auto
# Edit .env if binding to a LAN IP or using a non-Blackwell GPU (e.g., TEI_IMAGE_TAG=1.9.4 for A100/H100)
docker compose up -d --build
```

Verify all three engines:

```bash
curl -sf http://127.0.0.1:8001/health   # GLiDE-2B-hindsight-v4 + FastGlide (/v1/systemone)
curl -sf http://127.0.0.1:8002/info     # harrier-oss-v1-0.6b-hindsight-v1 (TEI /embed)
curl -sf http://127.0.0.1:8003/health   # jina-reranker-v3.5 (/v1/rerank)
```

### 3. Point Hindsight at the Stack

```bash
# Decision engine (GLiDE-2B-hindsight-v4 + FastGlide)
HINDSIGHT_API_DECISION_MODEL_PROVIDER=hindsight
HINDSIGHT_API_DECISION_MODEL_BASE_URL=http://<host>:8001
HINDSIGHT_API_DECISION_MODEL_MODEL=glide-2b

# Embeddings (harrier-oss-v1-0.6b-hindsight-v1 via TEI)
HINDSIGHT_API_EMBEDDINGS_PROVIDER=tei
HINDSIGHT_API_EMBEDDINGS_TEI_URL=http://<host>:8002

# Reranker (jina-reranker-v3.5 Cohere-compatible wrapper)
HINDSIGHT_API_RERANKER_PROVIDER=cohere
HINDSIGHT_API_RERANKER_COHERE_BASE_URL=http://<host>:8003
HINDSIGHT_API_RERANKER_COHERE_MODEL=jinaai/jina-reranker-v3.5
```

---

## Reproducing the LoRA Fine-Tunes

Both training scripts run cleanly on 2× RTX 3090 (48 GiB total VRAM, `torch>=2.14`, `transformers>=5.20`, `peft`, `datasets`, `flash-linear-attention==0.5.2`):

### GLiDE-2B-hindsight-v4 LoRA

```bash
cd glide-lora

# 1. Build base v2 & clean-room v3 datasets (strictly train-split only, zero eval overlap)
python build_public_datasets.py --out-dir data --model-dir /path/to/fastino/GLiDE-2B
python generate_synthetic_hindsight.py --out-dir data --llm-url http://127.0.0.1:30000
python build_v2_additions.py --data-dir data --out-dir data_v2

python build_v3_clean_public.py --out-dir data_v3 --model-dir /path/to/fastino/GLiDE-2B
python generate_v3_teacher_distill.py --out-dir data_v3 --llm-url http://127.0.0.1:30000
python combine_v3_datasets.py --data-dir data_v3

# 2. Build targeted v4 dataset (v3 + disjoint v2 caps + direct ANLI + 2Wiki/MuSiQue hard skips + coref + expanded base KL anchor)
python build_v4_dataset.py \
  --model-dir /path/to/fastino/GLiDE-2B \
  --v3-dir data_v3 --v2-dir data_v2 --out-dir data_v4 \
  --local-llm-url http://127.0.0.1:30000 --api-key-file /path/to/api_key

# 3. Train 2-GPU DDP LoRA
torchrun --nproc_per_node=2 train_glide_lora.py \
  --model-dir /path/to/fastino/GLiDE-2B \
  --train-file data_v4/train.jsonl --val-file data_v4/val.jsonl \
  --output-dir runs/glide_hindsight_v4 --epochs 2 --lr 8e-5 \
  --max-len 8192 --max-batch-tokens 6144 --label-smoothing 0.03 \
  --impact-gate-weight 0.50 --impact-fn-weight 2.0 --impact-margin-weight 0.25

# 4. Merge to drop-in native BF16 GLiDE checkpoint (T=1.0, wise-alpha=1.0) + logit parity verification
python merge_and_verify.py \
  --base-model-dir /path/to/fastino/GLiDE-2B \
  --adapter-dir runs/glide_hindsight_v4/best_adapter \
  --output-dir /path/to/GLiDE-2B-hindsight-v4 --wise-alpha 1.0 --temperature 1.0
```

### Harrier-0.6B-hindsight-v1 LoRA

```bash
cd harrier-lora
python build_public_retrieval.py --out-dir data
python generate_synthetic_retrieval.py --out-dir data --llm-url http://127.0.0.1:30000
python combine_retrieval.py --data-dir data

torchrun --nproc_per_node=2 train_harrier_lora.py \
  --model-dir /path/to/microsoft/harrier-oss-v1-0.6b \
  --train-file data/train.jsonl --val-file data/val.jsonl \
  --output-dir runs/harrier06b_hindsight_v1 --epochs 2 --lr 1.5e-4 \
  --batch-size-per-gpu 32 --n-hard-negs 3 --max-len 3072

python merge_harrier.py \
  --base-model-dir /path/to/microsoft/harrier-oss-v1-0.6b \
  --adapter-dir runs/harrier06b_hindsight_v1/best_adapter \
  --output-dir /path/to/harrier-oss-v1-0.6b-hindsight-v1
```

---

## Licensing Notes

- Code, benchmark scripts, and serving recipes in this repository are MIT licensed.
- [`SpaceshipCreative/GLiDE-2B-hindsight-v2`](https://huggingface.co/SpaceshipCreative/GLiDE-2B-hindsight-v2) and [`SpaceshipCreative/GLiDE-2B-hindsight-v1`](https://huggingface.co/SpaceshipCreative/GLiDE-2B-hindsight-v1) are **Built with Fastino GLiDE** and inherit the Fastino Community License.
- [`SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1`](https://huggingface.co/SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1) is MIT licensed.
- [`jinaai/jina-reranker-v3.5`](https://huggingface.co/jinaai/jina-reranker-v3.5) is licensed under CC BY-NC 4.0 (non-commercial self-hosted use unless commercially licensed via Jina AI).
