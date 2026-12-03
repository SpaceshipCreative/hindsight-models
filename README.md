# Hindsight Models — Custom LoRA Fine-Tunes, Benchmarks & Blackwell Serving Stack

Serving recipes, Dockerfiles, reproducible LoRA fine-tuning pipelines, and full [`benchmarks.hindsight.ai/models`](https://benchmarks.hindsight.ai/models)-aligned evaluation suites for running a high-accuracy, low-VRAM 3-engine [Hindsight](https://github.com/hindsightai/hindsight) agent-memory inference stack alongside a main reasoning LLM on a single GPU (tested on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, ~13.3 GiB combined VRAM for all three memory engines).

## Published HuggingFace Models

All fine-tuned repositories ship **drop-in merged `bfloat16` weights at the repo root** (for zero-overhead production serving) plus the **standalone PEFT LoRA adapter in `lora/`**:

| Role | HuggingFace Model | Base Model | Serving Engine | VRAM | License |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Decision Engine** (`:8001`, **Recommended**) | [`SpaceshipCreative/GLiDE-2B-hindsight-v2`](https://huggingface.co/SpaceshipCreative/GLiDE-2B-hindsight-v2) | `fastino/GLiDE-2B` | `uvicorn glide.server:app` + FLA + `causal-conv1d` (`T=0.95`) | ~6.1 GiB | Fastino Community License |
| **Decision Engine** *(v1 archive)* | [`SpaceshipCreative/GLiDE-2B-hindsight-v1`](https://huggingface.co/SpaceshipCreative/GLiDE-2B-hindsight-v1) | `fastino/GLiDE-2B` | `uvicorn glide.server:app` + FLA + `causal-conv1d` | ~6.1 GiB | Fastino Community License |
| **Embedding Engine** (`:8002`) | [`SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1`](https://huggingface.co/SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1) | `microsoft/harrier-oss-v1-0.6b` | HuggingFace TEI (`1.9.4`, unprefixed) | ~1.8 GiB | MIT |
| **Reranker Engine** (`:8003`) | [`jinaai/jina-reranker-v3.5`](https://huggingface.co/jinaai/jina-reranker-v3.5) *(unmodified)* | `jinaai/jina-reranker-v3.5` | FastAPI Cohere-compatible wrapper (`[0, 1]` score clamp) | ~5.4 GiB | CC BY-NC 4.0 |

---

## Repository Layout

```text
.
├── serving/
│   ├── docker-compose.yml            # Full 3-engine Hindsight stack (defaults to GLiDE-2B-hindsight-v2 + Harrier v1)
│   ├── .env.example                  # Configurable bind host, model paths, VRAM caps, TEI image tag
│   ├── glide/
│   │   └── Dockerfile                # GLiDE-2B container: vLLM base + FLA 0.5.2 + sm_120 causal-conv1d
│   ├── jina-reranker/
│   │   ├── Dockerfile                # Jina Reranker v3.5 container with CUDA_MEMORY_FRACTION cap
│   │   └── server.py                 # Cohere /v1/rerank API with [0, 1] score clamp for Hindsight boosts
│   └── glide-proxy/
│       └── proxy.py                  # Optional /v1/systemone logging proxy for benchmark diagnostics
├── benchmarks/
│   ├── eval_decision_suite.py        # All 8 Hindsight Models Decision columns (System One /v1/systemone)
│   ├── eval_embed_mteb.py            # Unprefixed NanoBEIR, Belebele PT/ZH-TW, MIRACL (7 langs), MTEB Eng v2
│   ├── eval_embed_long_memory.py     # Unprefixed LongEmbed (32K docs & needle/passkey), BEAM 100K/1M, LMEB (22 families)
│   └── results/                      # Archived JSON benchmark outputs for GLiDE v1/v2 and Harrier v1
├── glide-lora/
│   ├── prompts.py                    # Verbatim Hindsight System One prompt builders (incl. COMPARE_INSTRUCTIONS)
│   ├── build_public_datasets.py      # Train-split-only public data + base-GLiDE anchor replay
│   ├── build_v2_additions.py         # v2 zero-overlap wiki additive page-impact, expanded keep_noul/compare/long-rank
│   ├── generate_synthetic_hindsight.py  # Synthetic rename/dependency/consolidation/timeline generator
│   ├── combine_datasets.py
│   ├── train_glide_lora.py           # 2-GPU DDP non-causal GLiDE-2B LoRA trainer (asymmetric gate + margin loss)
│   ├── calibrate_temperature.py      # Post-hoc temperature scaling fitter on held-out dev split
│   ├── merge_and_verify.py           # Merge LoRA -> drop-in GLiDE safetensors + temperature + logit parity check
│   ├── eval_history.json             # v1 validation curve
│   ├── eval_history_v2.json          # v2 validation curve
│   └── temperature_calibration_v2.json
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

### 1. Decision Model — [`GLiDE-2B-hindsight-v2`](https://huggingface.co/SpaceshipCreative/GLiDE-2B-hindsight-v2) vs. `v1` vs. `hs-decide-1-flash`

Evaluated across all 8 columns from [`benchmarks.hindsight.ai/models/decision`](https://benchmarks.hindsight.ai/models/decision) using [`benchmarks/eval_decision_suite.py`](benchmarks/eval_decision_suite.py) (held-out validation/test splits only; zero training overlap):

| Benchmark Column | `hs-decide-1-flash` (0.8B) | `GLiDE-2B-hindsight-v1` | **`GLiDE-2B-hindsight-v2`** | `v2` vs `v1` | `v2` vs `hs-decide-1-flash` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LoCoMo** (200 Qs, R@10 of ≤300) | `95.0` | `96.0` | **`96.5`** | `+0.5` | **+1.5** |
| **LongMemEval** (40 Qs, R@10 of ≤300) | **`100.0`** | `97.5` | `97.5` *(39/40)* | `0.0` | `−2.5` |
| **Wikipedia revisions** (400 held-out cases) | `96.2` | `85.8` | **`99.5`** | **+13.7** | **+3.3** |
| **Refreshes skipped** (90 neg cases) | `90.0` | `98.9` | **`98.9`** | `0.0` | **+8.9** |
| **New facts caught** (220 pos cases) | `97.3` | `81.8` | **`99.5`** | **+17.7** | **+2.2** |
| **Dialogue NLI** (`verified_test`, 400 pairs) | `79.2` | `94.5` | **`94.8`** | `+0.3` | **+15.6** |
| **Reflect: SQuAD 2.0 & HotpotQA** (400 Qs) | `67.8` | `86.8` | **`87.0`** | `+0.2` | **+19.2** |
| **Decision Index** *(5-task 1K-Q probe)* | `42.6` *(full DI 0.3)* | `69.9` *(base: 69.3)* | **`68.3`** *(probe)* | `−1.6` | **+25.7** *(+18.0 vs base DI)* |
| **Hindsight 7-Column Mean** | `89.4` | `91.6` | **`96.2`** | **+4.6** | **+6.8** |
| **Overall 8-Column Mean** | `83.5` | `87.7` *(base DI)* / `88.9` *(probe)* | **`91.8`** *(base DI)* / **`92.8`** *(probe)* | **+4.1 / +3.9** | **+8.3 / +9.3** |

**Unseen Operational Stress Test (`GLiDE-2B-hindsight-v2`, merged drop-in, `T=0.95`):**
- Alias-only follow-up (`Quartz` 503 outage on `billing-core` page): **`yes`** (`P=0.978`, `P(no)=0.003`)
- Transitive upstream vendor deprecation (`PushGrid SDK` on `Q4 mobile launch`): **`depends`** (`P=0.978`, `P(no)=0.003`)
- Hard same-org & same-domain negatives (WordPress/Fastly, HR dental, Snowflake vs PostgreSQL): **`no`** (`P=0.980–0.985`, 3/3 skipped)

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

- **`GLiDE-2B-hindsight-v2` (2,764 held-out examples):** Overall accuracy `83.72%` → **`94.54%`** (`+10.82 pts`), Brier `0.2980` → **`0.1280`** (`−57.0%`), `impact_wiki_add` **`97.4%`**, `impact_wiki_skip` **`97.0%`**, `impact_rename` **`98.9%`**, `compare_noul` **`96.3%`**, `rank` & `rank_long` **`100.0%`**, `replay_general` **`92.6%`** (`KL 0.0202`). Full curve in [`glide-lora/eval_history_v2.json`](glide-lora/eval_history_v2.json).
- **`harrier-oss-v1-0.6b-hindsight-v1` (1,083 queries × 4,776 shared docs):** Unprefixed nDCG@10 `68.10%` → **`86.00%`** (`+17.90 pts`), prefixed-vs-unprefixed gap `−3.56` → **`+0.03`** (eliminated), `error_code` R@1 `46.4%` → **`100.0%`**, 3K `long_needle` R@1 `4.5%` → **`92.9%`**. Full curve in [`harrier-lora/eval_history.json`](harrier-lora/eval_history.json).

---

## Serving Quickstart (Docker Compose)

### 1. Download Models

```bash
mkdir -p /opt/models/fastino /opt/models/microsoft /opt/models/jinaai

hf download SpaceshipCreative/GLiDE-2B-hindsight-v2 \
  --local-dir /opt/models/fastino/GLiDE-2B-hindsight-v2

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
curl -sf http://127.0.0.1:8001/health   # GLiDE-2B-hindsight-v2 (/v1/systemone)
curl -sf http://127.0.0.1:8002/info     # harrier-oss-v1-0.6b-hindsight-v1 (TEI /embed)
curl -sf http://127.0.0.1:8003/health   # jina-reranker-v3.5 (/v1/rerank)
```

### 3. Point Hindsight at the Stack

```bash
# Decision engine (GLiDE-2B-hindsight-v2)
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

### GLiDE-2B-hindsight-v2 LoRA

```bash
cd glide-lora
python build_public_datasets.py --out-dir data --model-dir /path/to/fastino/GLiDE-2B
python generate_synthetic_hindsight.py --out-dir data --llm-url http://127.0.0.1:30000
python build_v2_additions.py --data-dir data --out-dir data_v2

torchrun --nproc_per_node=2 train_glide_lora.py \
  --model-dir /path/to/fastino/GLiDE-2B \
  --train-file data_v2/train.jsonl --val-file data_v2/val.jsonl \
  --output-dir runs/glide_hindsight_v2 --epochs 2 --lr 9e-5 \
  --max-len 8192 --max-batch-tokens 6144 --label-smoothing 0.04 \
  --impact-gate-weight 0.50 --impact-fn-weight 2.0 --impact-margin-weight 0.25

python calibrate_temperature.py \
  --base-model-dir /path/to/fastino/GLiDE-2B \
  --adapter-dir runs/glide_hindsight_v2/best_adapter \
  --val-file data_v2/val.jsonl --out-json runs/glide_hindsight_v2/temperature_calibration.json

python merge_and_verify.py \
  --base-model-dir /path/to/fastino/GLiDE-2B \
  --adapter-dir runs/glide_hindsight_v2/best_adapter \
  --output-dir /path/to/GLiDE-2B-hindsight-v2 --temperature 0.95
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
