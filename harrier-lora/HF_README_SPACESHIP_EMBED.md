---
base_model: microsoft/harrier-oss-v1-0.6b
base_model_relation: finetune
library_name: sentence-transformers
license: mit
language:
- en
pipeline_tag: feature-extraction
tags:
- embeddings
- retrieval
- agent-memory
- hindsight
- honcho
- qwen3
- lora
- tei
- sentence-transformers
---

# Spaceship-Embed — Prompt-Free Agent-Memory Embedding Model

**Spaceship-Embed** is a `596M`-parameter, **prompt-free (unprefixed)** English embedding model specifically tuned for **agentic memory retrieval performance** in **[Hindsight](https://hindsight.ai)** ([`hindsightai/hindsight`](https://github.com/hindsightai/hindsight)) and **[Honcho](https://honcho.dev)** ([`plastic-labs/honcho`](https://github.com/plastic-labs/honcho)). Fine-tuned from [`microsoft/harrier-oss-v1-0.6b`](https://huggingface.co/microsoft/harrier-oss-v1-0.6b) (`Qwen3-0.6B`, 28 layers, `1,024`-dim, `32K` context, MIT license), it runs natively on **Hugging Face Text Embeddings Inference (TEI)** in **~1.8 GiB VRAM** with raw unprefixed queries and zero custom kernels.

### SpaceshipCreative Agent-Memory Model Suite

Spaceship-Embed is the Stage-1 retrieval engine in the complete 3-model SpaceshipCreative agent-memory stack:

| Role | Hugging Face Model | Params / License | Serving Runtime | Code & Docs |
| :--- | :--- | :---: | :--- | :--- |
| **Decision Engine** (`:8001`) | [`SpaceshipCreative/AMMiE-2B`](https://huggingface.co/SpaceshipCreative/AMMiE-2B) · [`FP8`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-FP8) · [`NVFP4-QAD`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-NVFP4-QAD) | `1.88B` / Fastino Community | Custom `FastGlide` Triton/CUDA Engine (`3.62 ms`) | [`AMMiE-2B-Inference-Engine`](https://github.com/SpaceshipCreative/AMMiE-2B-Inference-Engine) |
| **Embedding Engine** (`:8002`, *this repo*) | **[`SpaceshipCreative/Spaceship-Embed`](https://huggingface.co/SpaceshipCreative/Spaceship-Embed)** | `596M` / MIT | Stock Hugging Face TEI (`1.9.4`, `~1.8 GiB`) or vLLM | [`Spaceship-Embed`](https://github.com/SpaceshipCreative/Spaceship-Embed) |
| **Reranker Engine** (`:8003`) | [`SpaceshipCreative/Vetti-Rerank-1.5B`](https://huggingface.co/SpaceshipCreative/Vetti-Rerank-1.5B) | `1.54B` / Apache 2.0 | Native `vllm serve` (`/v1/rerank`, `66 ms` @ N=50) | [`hindsight-models`](https://github.com/SpaceshipCreative/hindsight-models) |

- **Dedicated TEI deployment, training & benchmark repo:** [`github.com/SpaceshipCreative/Spaceship-Embed`](https://github.com/SpaceshipCreative/Spaceship-Embed)
- **Full 3-engine Hindsight stack & benchmarks:** [`github.com/SpaceshipCreative/hindsight-models`](https://github.com/SpaceshipCreative/hindsight-models)
- **Previous v1 archive:** [`SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1`](https://huggingface.co/SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1)

---

## Why Spaceship-Embed?

Base `harrier-oss-v1-0.6b` relies heavily on query instruction prefixes (`Instruct: ...\nQuery: `); when queried raw (unprefixed) via TEI `/embed`, its general English `NanoBEIR` drops from `66.3 → 54.7` and `SCIDOCS` collapses to `7.93`.

**Spaceship-Embed (`v2e`, WiSE-FT `α = 0.75`)** distills prompt-free retrieval directly into the `Qwen3-0.6B` weights using GradCache multi-task contrastive learning, `Qwen/Qwen3-Embedding-8B` teacher hard-negative mining with false-negative masking, and unprefixed-to-prompted anchor alignment — delivering **prompted-level English retrieval (`NanoBEIR 66.4`, `SCIDOCS 25.71`) with zero query prompts**, while achieving **`80.6%` R@10 on `BEAM 100K`**, **`90.4%` R@10 (`98.4%` R@50) on native Hindsight eval**, and **`84.3%` R@10 (`99.2%` R@50) on native Honcho eval**.

---

## Benchmarks (Strictly Unprefixed, Single Harness)

All evaluations run raw/unprefixed (`--prompt-mode none`, matching production TEI `/embed`) via [`eval_embed_mteb.py`](https://github.com/SpaceshipCreative/Spaceship-Embed/blob/main/benchmarks/eval_embed_mteb.py), [`eval_embed_long_memory.py`](https://github.com/SpaceshipCreative/Spaceship-Embed/blob/main/benchmarks/eval_embed_long_memory.py), [`eval_hindsight_native.py`](https://github.com/SpaceshipCreative/Spaceship-Embed/blob/main/benchmarks/eval_hindsight_native.py), and [`eval_honcho_native.py`](https://github.com/SpaceshipCreative/Spaceship-Embed/blob/main/benchmarks/eval_honcho_native.py):

| Model *(single harness)* | Params / Prompt | `NanoBEIR` *(nDCG@10)* | `SCIDOCS` *(nDCG@10)* | `BEAM 100K` *(R@1 / R@10 / R@50)* | Native Hindsight *(nDCG@10 / R@10 / R@50)* | Native Honcho *(nDCG@10 / R@10 / R@50)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hindsight-ai/hs-embed-1` *(CPU)* | `112M` / none | `61.3` | `19.67` | `26.5 / 57.5 / 80.3` | — | — |
| Base `harrier-oss-v1-0.6b` | `596M` / **none** | `54.7` | `7.93` | `31.8 / 71.0 / 91.5` | — | — |
| Base `harrier-oss-v1-0.6b` | `596M` / web prompt | `66.3` | `23.19` | `38.9 / 78.9 / 95.8` | — | — |
| `harrier-oss-v1-0.6b-hindsight-v1` | `596M` / **none** | `63.1` | `8.13` | `27.9 / 70.1 / 92.4` | — | — |
| **`Spaceship-Embed`** *(this repo, `v2e α=0.75`)* | **`596M` / none** | **`66.4`** | **`25.71`** | **`36.6 / 80.6 / 94.9`** | **`72.73 / 90.43 / 98.40`** | **`70.14 / 84.32 / 99.17`** |

- **Cosine Calibration (`BEAM 100K`):** `95.8%` of gold positives stay `≥ 0.30` (Hindsight semantic recall floor), eliminating `v1`'s cosine collapse (`7.32% < 0.30`).
- **Merge Parity:** Minimum SentenceTransformers cosine parity vs. PEFT adapter across short-to-long probes = **`0.999774`**.

---

## Usage

### 1. Hugging Face TEI (Recommended for Hindsight & Honcho)

```bash
docker run --gpus all -p 8002:80 \
  ghcr.io/huggingface/text-embeddings-inference:120-1.9.4 \
  --model-id SpaceshipCreative/Spaceship-Embed \
  --dtype float16 \
  --auto-truncate \
  --max-concurrent-requests 512 \
  --max-batch-tokens 16384 \
  --max-client-batch-size 64
```

*(TEI tags: `120-1.9.4` for Blackwell `sm_120`, `hopper-1.9.4` for H100/H200, `89-1.9.4` for Ada/L4, `86-1.9.4` for Ampere RTX 3090, `cpu-1.9.4` for CPU. Full Compose stack & smoke tests in [`SpaceshipCreative/Spaceship-Embed`](https://github.com/SpaceshipCreative/Spaceship-Embed).)*

Configure Hindsight:

```bash
HINDSIGHT_API_EMBEDDINGS_PROVIDER=tei
HINDSIGHT_API_EMBEDDINGS_TEI_URL=http://127.0.0.1:8002
```

### 2. Sentence Transformers (Prompt-Free)

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "SpaceshipCreative/Spaceship-Embed",
    model_kwargs={"dtype": "bfloat16"},
)

q = model.encode(["What caused error ERR-9142 in settlement-bus?"], normalize_embeddings=True)
docs = model.encode([
    "During the April 2026 rollout of settlement-bus, workers logged ERR-9142 due to expired OAuth keys.",
    "During the April 2026 rollout of settlement-bus, workers logged ERR-9147 due to expired OAuth keys.",
], normalize_embeddings=True)
print((q @ docs.T).tolist())
```

### 3. Optional vLLM Serving (`/v1/embeddings`)

```bash
vllm serve SpaceshipCreative/Spaceship-Embed \
  --runner pooling --dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.10
```

---

## License

MIT License (inherited from [`microsoft/harrier-oss-v1-0.6b`](https://huggingface.co/microsoft/harrier-oss-v1-0.6b)).
