# Hindsight Models — Custom LoRA Fine-Tunes & Blackwell Serving Stack

Serving recipes, Dockerfiles, and reproducible LoRA fine-tuning pipelines for running a high-accuracy, low-VRAM 3-engine [Hindsight](https://github.com/hindsightai/hindsight) agent-memory inference stack alongside a main reasoning LLM on a single GPU (tested on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, ~13.3 GiB combined VRAM for all three memory engines).

## Published HuggingFace Models

Both repositories ship **drop-in merged `bfloat16` weights at the repo root** (for zero-overhead production serving) plus the **standalone PEFT LoRA adapter in `lora/`**:

| Role | HuggingFace Model | Base Model | Serving Engine | VRAM | License |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Decision Engine** (`:8001`) | [`SpaceshipCreative/GLiDE-2B-hindsight-v1`](https://huggingface.co/SpaceshipCreative/GLiDE-2B-hindsight-v1) | `fastino/GLiDE-2B` | `uvicorn glide.server:app` + FLA + `causal-conv1d` | ~6.1 GiB | Fastino Community License |
| **Embedding Engine** (`:8002`) | [`SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1`](https://huggingface.co/SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1) | `microsoft/harrier-oss-v1-0.6b` | HuggingFace TEI (`1.9.4`) | ~1.8 GiB | MIT |
| **Reranker Engine** (`:8003`) | [`jinaai/jina-reranker-v3.5`](https://huggingface.co/jinaai/jina-reranker-v3.5) *(unmodified)* | `jinaai/jina-reranker-v3.5` | FastAPI Cohere-compatible wrapper (`[0, 1]` score clamp) | ~5.4 GiB | CC BY-NC 4.0 |

---

## Repository Layout

```text
.
├── serving/
│   ├── docker-compose.yml        # Full 3-engine Hindsight stack (+ optional diagnostic proxy)
│   ├── .env.example              # Configurable bind host, model paths, VRAM caps, TEI image tag
│   ├── glide/
│   │   └── Dockerfile            # GLiDE-2B container: vLLM base + FLA 0.5.2 + sm_120 causal-conv1d
│   ├── jina-reranker/
│   │   ├── Dockerfile            # Jina Reranker v3.5 container with CUDA_MEMORY_FRACTION cap
│   │   └── server.py             # Cohere /v1/rerank API with [0, 1] score clamp for Hindsight boosts
│   └── glide-proxy/
│       └── proxy.py              # Optional /v1/systemone logging proxy for benchmark diagnostics
├── glide-lora/
│   ├── prompts.py                # Verbatim Hindsight System One prompt builders
│   ├── build_public_datasets.py  # Train-split-only public data + base-GLiDE anchor replay
│   ├── generate_synthetic_hindsight.py  # Synthetic rename/dependency/consolidation/timeline generator
│   ├── combine_datasets.py
│   ├── train_glide_lora.py       # 2-GPU DDP non-causal GLiDE-2B LoRA trainer (unfused linear_attn)
│   ├── merge_and_verify.py       # Merge LoRA -> drop-in GLiDE safetensors + logit parity check
│   └── eval_history.json         # Full validation curve
└── harrier-lora/
    ├── build_public_retrieval.py # Train-split-only HotpotQA/SQuAD2 + 3K-token long-needle builder
    ├── generate_synthetic_retrieval.py  # Error-code, rare-surname, cause-chain, BEAM-chunk & multilingual
    ├── combine_retrieval.py
    ├── train_harrier_lora.py     # 2-GPU DDP GradCache dual-mode (unprefixed + prefixed) LoRA trainer
    ├── merge_harrier.py          # Merge LoRA -> drop-in TEI/SentenceTransformers checkpoint + parity check
    └── eval_history.json         # Full validation curve
```

---

## Benchmarks

### 1. Pre-LoRA End-to-End Hindsight System Evals (Baseline Reference)

Evaluated on Blackwell (`Inkling-2-Mini` `:30000` + base `GLiDE-2B` `:8001` + base `Harrier-0.6B` `:8002` + `Jina v3.5` `:8003`, Gemini 3.1 Flash Lite judge):

| Operation | Baseline Score | Key Bottleneck Targeted by LoRA |
| :--- | :---: | :--- |
| `retain` | 40/42 (`95.2%`) | — |
| `recall` | 19/23 (`82.6%`) | Persistent failures on `error-code`, `rare-surname`, `cause-chain`, `last-month` → **Harrier LoRA** |
| `consolidation` | 20/25 (`80.0%`) | Fact updates, contradictions & reference resolution → **GLiDE LoRA** |
| `reflect` | 15/17 (`88.2%`) | 3-way partial vs full evidence sufficiency → **GLiDE LoRA** |
| `refresh_pages` | 15/20 (`75.0%`) | Base GLiDE skipped 82/82 calls on renamed service (removing gate fixed +3/20 cases at 4.9× token cost) → **GLiDE LoRA** |
| **Mean (5 ops)** | **`84.2%`** | *(4-op mean `84.6%`, roughly ~8th vs hosted frontier models)* |

### 2. [`GLiDE-2B-hindsight-v1`](https://huggingface.co/SpaceshipCreative/GLiDE-2B-hindsight-v1) — Held-Out Validation (2,035 Examples)

| Task / Metric | Base `GLiDE-2B` | `GLiDE-2B-hindsight-v1` | Delta |
| :--- | :---: | :---: | :---: |
| **Overall Accuracy** | `81.67%` | **`93.46%`** | **+11.79 pts** |
| **Brier Score** (lower = better) | `0.3139` | **`0.1371`** | **−56.3%** |
| **`sufficient_hotpot`** (3-way Reflect) | `63.81%` | **`84.82%`** | **+21.01 pts** |
| **`sufficient_squad2`** (Unanswerable Reflect) | `68.90%` | **`90.85%`** | **+21.95 pts** |
| **`sufficient_synth`** (Temporal multi-hop) | `71.93%` | **`98.25%`** | **+26.32 pts** |
| **`depth`** (Adaptive recall cutoff) | `65.12%` | **`96.51%`** | **+31.39 pts** |
| **`consolidation_triage`** (`relation` / `touches`) | `79.82%` | **`92.60%`** | **+12.78 pts** |
| **`consolidation_nli`** (Fact-change NLI) | `91.49%` | **`98.30%`** | **+6.81 pts** |
| **`impact_rename`** (Renames & alias follow-ups) | `92.22%` (`loss 0.689`) | **`97.78%`** (`loss 0.306`) | **+5.56 pts** |
| **`impact_maybe`** / **`impact_depends`** | `60.0%` / `97.8%` | **`100.0%` / `100.0%`** | **+40.0 / +2.2 pts** |
| **`impact_skip`** (`Refreshes skipped`) | `94.44%` | **`98.89%`** | **+4.45 pts** |
| **`replay_general`** (Decision Index anchor) | `90.98%` (`KL 0.0`) | **`91.39%`** (`KL 0.0154`) | **+0.41 pts (no forgetting)** |

### 3. [`harrier-oss-v1-0.6b-hindsight-v1`](https://huggingface.co/SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1) — Full-Corpus Validation (1,083 Queries × 4,776 Shared Docs)

| Task / Metric (Unprefixed TEI Mode) | Base `harrier-0.6b` | `harrier-0.6b-hindsight-v1` | Delta |
| :--- | :---: | :---: | :---: |
| **Overall nDCG@10** | `68.10%` | **`86.00%`** | **+17.90 pts** |
| **Overall R@1 / R@10** | `54.85%` / `81.16%` | **`77.47%` / `94.28%`** | **+22.62 / +13.12 pts** |
| **Prefixed vs. Unprefixed gap** | `−3.56` pts nDCG | **`+0.03` pts** (`86.00` vs `85.97`) | **Eliminated** |
| **`error_code`** (`R@1` / `HN_R@1`) | `46.4%` / `57.9%` | **`100.0%` / `100.0%`** | **+53.6 / +42.1 pts** |
| **`long_needle`** (3K-token needle/passkey, `R@1` / `nDCG@10`) | `4.5%` / `4.5%` | **`92.9%` / `94.9%`** | **+88.4 / +90.4 pts** |
| **`temporal_memory`** (`R@1` / `nDCG@10`) | `31.6%` / `65.7%` | **`100.0%` / `100.0%`** | **+68.4 / +34.3 pts** |
| **`cause_chain`** (`R@10` / `HN_R@1`) | `73.7%` / `43.9%` | **`93.0%` / `96.5%`** | **+19.3 / +52.6 pts** |
| **`beam_chunks`** (3,000-char chunks, `R@10` / `nDCG@10`) | `94.4%` / `47.3%` | **`100.0%` / `59.8%`** | **+5.6 / +12.5 pts** |
| **`rare_surname`** (`HN_R@1` / `nDCG@10`) | `93.8%` / `33.2%` | **`100.0%` / `41.1%`** | **+6.2 / +7.9 pts** |
| **`hotpot_multihop`** (`nDCG@10`) | `84.28%` | **`90.79%`** | **+6.51 pts** |
| **`general_en_replay`** (`nDCG@10`) | `90.90%` | **`91.55%`** | **+0.65 pts (no forgetting)** |
| **`multilingual_pt` / `zh-Hant` / `de/es/fr/ja/ko`** | `92.6%` / `100%` / `63.1–100%` | **All `100.0%` R@1 & nDCG@10** | **+3.7 to +36.9 pts** |

**OOD Cosine Margin Stress Test (Unprefixed):**
- 1-char error code (`ERR-9142` vs `ERR-9147`): `+0.0026` → **`+0.2231`** (**86×**)
- Unseen rare surname (`Szymankiewicz` vs `Szymanski`): `+0.0158` → **`+0.0989`** (**6.3×**)
- Causal chain (`504 timeouts` → dropped DB index): `+0.1098` → **`+0.2509`** (**2.3×**)
- Temporal month (Feb 2026 expiry vs Aug 2025 renewal): `+0.0376` → **`+0.1583`** (**4.2×**)

---

## Serving Quickstart (Docker Compose)

### 1. Download Models

```bash
mkdir -p /opt/models/fastino /opt/models/microsoft /opt/models/jinaai

hf download SpaceshipCreative/GLiDE-2B-hindsight-v1 \
  --local-dir /opt/models/fastino/GLiDE-2B-hindsight-v1

hf download SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1 \
  --local-dir /opt/models/microsoft/harrier-oss-v1-0.6b-hindsight-v1

hf download jinaai/jina-reranker-v3.5 \
  --local-dir /opt/models/jinaai/jina-reranker-v3.5
```

### 2. Configure & Launch

```bash
cd serving
cp .env.example .env
# Edit .env if binding to a LAN/Tailscale IP or using a non-Blackwell GPU (e.g., TEI_IMAGE_TAG=1.9.4 for A100/H100)
docker compose up -d --build
```

Verify all three engines:

```bash
curl -sf http://127.0.0.1:8001/health   # GLiDE-2B-hindsight-v1 (/v1/systemone)
curl -sf http://127.0.0.1:8002/info     # harrier-oss-v1-0.6b-hindsight-v1 (TEI /embed)
curl -sf http://127.0.0.1:8003/health   # jina-reranker-v3.5 (/v1/rerank)
```

### 3. Point Hindsight at the Stack

```bash
# Decision engine (GLiDE-2B-hindsight-v1)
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

### GLiDE-2B LoRA

```bash
cd glide-lora
python build_public_datasets.py --out-dir data --model-dir /path/to/fastino/GLiDE-2B
python generate_synthetic_hindsight.py --out-dir data --llm-url http://127.0.0.1:30000
python combine_datasets.py --data-dir data

torchrun --nproc_per_node=2 train_glide_lora.py \
  --model-dir /path/to/fastino/GLiDE-2B \
  --train-file data/train.jsonl --val-file data/val.jsonl \
  --output-dir runs/glide2b_hindsight_v1 --epochs 2 --lr 1e-4

python merge_and_verify.py \
  --base-model-dir /path/to/fastino/GLiDE-2B \
  --adapter-dir runs/glide2b_hindsight_v1/best_adapter \
  --output-dir /path/to/GLiDE-2B-hindsight-v1
```

### Harrier-0.6B LoRA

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

- Code and serving recipes in this repository are MIT licensed.
- [`SpaceshipCreative/GLiDE-2B-hindsight-v1`](https://huggingface.co/SpaceshipCreative/GLiDE-2B-hindsight-v1) is **Built with Fastino GLiDE** and inherits the Fastino Community License.
- [`SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1`](https://huggingface.co/SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1) is MIT licensed.
- [`jinaai/jina-reranker-v3.5`](https://huggingface.co/jinaai/jina-reranker-v3.5) is licensed under CC BY-NC 4.0 (non-commercial self-hosted use unless commercially licensed via Jina AI).
