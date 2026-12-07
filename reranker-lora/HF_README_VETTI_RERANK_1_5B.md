---
base_model: mixedbread-ai/mxbai-rerank-large-v2
base_model_relation: finetune
library_name: transformers
license: apache-2.0
language:
- en
pipeline_tag: text-ranking
tags:
- reranker
- cross-encoder
- agent-memory
- hindsight
- honcho
- qwen2
- lora
- vllm
- retrieval
---

# Vetti Rerank 1.5B — Agent-Memory Cross-Encoder Reranker

**Vetti Rerank 1.5B** is an **Apache 2.0** `1.54B`-parameter cross-encoder reranker specifically tuned for **agentic memory retrieval performance** in **[Hindsight](https://hindsight.ai)** ([`hindsightai/hindsight`](https://github.com/hindsightai/hindsight)) and **[Honcho](https://honcho.dev)** ([`plastic-labs/honcho`](https://github.com/plastic-labs/honcho)). Fine-tuned from [`mixedbread-ai/mxbai-rerank-large-v2`](https://huggingface.co/mixedbread-ai/mxbai-rerank-large-v2) (`Qwen2ForCausalLM`, 28 layers, `32K` context) as a commercially permissive, high-throughput drop-in replacement for non-commercial rerankers (`CC BY-NC 4.0`), **Vetti Rerank 1.5B** runs natively on **`vllm serve`** (`/v1/rerank`, zero custom FastAPI wrapper) with calibrated score profiles and zero OOM crashes even on heavy `300`-candidate or `18K`-char token-dense payloads.

### SpaceshipCreative Agent-Memory Model Suite

Vetti Rerank 1.5B is the Stage-2 reranking engine in the complete 3-model SpaceshipCreative agent-memory stack:

| Role | Hugging Face Model | Params / License | Serving Runtime | Code & Docs |
| :--- | :--- | :---: | :--- | :--- |
| **Decision Engine** (`:8001`) | [`SpaceshipCreative/AMMiE-2B`](https://huggingface.co/SpaceshipCreative/AMMiE-2B) · [`FP8`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-FP8) · [`NVFP4-QAD`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-NVFP4-QAD) | `1.88B` / Fastino Community | Custom `FastGlide` Triton/CUDA Engine (`3.62 ms`) | [`AMMiE-2B-Inference-Engine`](https://github.com/SpaceshipCreative/AMMiE-2B-Inference-Engine) |
| **Embedding Engine** (`:8002`) | [`SpaceshipCreative/Spaceship-Embed`](https://huggingface.co/SpaceshipCreative/Spaceship-Embed) | `596M` / MIT | Stock Hugging Face TEI (`1.9.4`, `~1.8 GiB`) or vLLM | [`Spaceship-Embed`](https://github.com/SpaceshipCreative/Spaceship-Embed) |
| **Reranker Engine** (`:8003`, *this repo*) | **[`SpaceshipCreative/Vetti-Rerank-1.5B`](https://huggingface.co/SpaceshipCreative/Vetti-Rerank-1.5B)** | `1.54B` / Apache 2.0 | Native `vllm serve` (`/v1/rerank`, `66 ms` @ N=50) | [`hindsight-models`](https://github.com/SpaceshipCreative/hindsight-models) |

- **Training scripts, calibration tools, full release report & V2 proposal:** [`github.com/SpaceshipCreative/hindsight-models`](https://github.com/SpaceshipCreative/hindsight-models)

---

## Headline Benchmarks (Single Harness, Paired/Clustered 95% Bootstrap CIs)

All five systems were evaluated in **one unified harness** ([`eval_reranker_suite.py`](https://github.com/SpaceshipCreative/hindsight-models/blob/main/benchmarks/eval_reranker_suite.py)) on identical candidate pools, with `LongMemEval` kept strictly quarantined until a single post-freeze release run:

| Suite | Stage-1 | `hs-rerank-1` *(114M, MIT)* | Live `Jina 3.5` *(CC BY-NC 4.0)* | Untuned `mxbai-large-v2` *(1.54B)* | **`Vetti Rerank 1.5B`** *(1.54B, Apache 2.0)* | `Vetti − Base` (`95% CI`) | `Vetti − Jina` (`95% CI`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LongMemEval`** *(500q, untouched quarantine)* | `75.81` | `88.97` | `85.65` | `89.54` | **`90.18`** (`R@10 95.12`) | **`+0.64` (`[+0.02, +1.28]` SIG)** | **`+4.53` (`[+3.04, +5.93]` SIG)** |
| **`ConvoMem`** *(300q, top-50)* | `63.56` | `69.18` | `67.90` | `73.15` | **`74.24`** | **`+1.09` (`[+0.48, +1.78]` SIG)** | **`+6.35` (`[+4.59, +8.15]` SIG)** |
| **`MemBench`** *(300q, top-50)* | `69.56` | `78.48` | `79.03` | `82.30` | **`82.27`** | `-0.03` (`[-0.51, +0.40]`, tie) | **`+3.24` (`[+1.79, +4.69]` SIG)** |
| **`KnowMeBench`** *(300q, top-50)* | `44.95` | `50.27` | **`60.47`** | `55.41` | `56.48` | **`+1.08` (`[+0.56, +1.53]` SIG)** | `-3.99` (`[-5.29, -2.41]`) |
| **`LoCoMo_dev`** *(300q, 5 held-out convs)* | `49.32` | `64.42` | `70.42` | `70.46` | **`70.81`** | `+0.34` (`[-1.25, +1.91]`) | `+0.39` (`[-0.90, +1.74]`) |
| **`Hindsight RRF-50`** *(unboosted)* | `59.57` | `71.35`\* | `84.29` | `81.72` | **`85.17`** (`R@10 97.07`) | **`+3.45` (`[+2.27, +4.66]` SIG)** | `+0.88` (`[-1.76, +3.76]`) |
| **`Hindsight RRF-50`** *(post-boost, sym. Prof B)* | — | `76.66` | `84.02` | `81.98` | **`85.84`** (`R@10 97.25`) | **`+3.86`** (`+9.18` vs. `hs-rerank-1`) | **`+1.82`** |
| **`Honcho RRF-50`** *(overall / `obs`)* | `63.63` | `77.77` (`72.42`) | **`84.06` (`76.97`)** | `80.61` (`67.79`) | `83.15` (`72.60`) | **`+2.54` (`[+1.30, +3.79]` SIG)** | `-0.91` (`[-3.64, +2.31]`, n.s.) |
| **`Honcho DIALECTIC_RANK`** *(20q)* | — | `17/20` | `16/20` | `18/20` | **`19/20` (`95%`)** | `+5.0%` | **`+15.0%`** |
| **`NanoBEIR-13`** *(BM25-100, macro/micro)* | `54.89` | `67.19` | `67.78` / `67.81` *(143 OOMs)* | `69.46` / `69.47` | **`69.15` / `69.16`** *(0 OOMs)* | `-0.31` (`[-0.78, +0.14]` n.s.) | **`+1.35` (`[+0.12, +2.61]` SIG)** |
| **`BRIGHT-12`** *(BM25-100, macro/micro)* | `9.46` | `13.97` / `14.32` | **`16.95` / `17.17`** *(575 OOMs)* | `14.86` / `15.05` | `14.34` / `14.54` *(0 OOMs)* | `-0.50` (`[-0.78, -0.23]`) | `-2.62` (`[-3.45, -1.81]`) |

*\*`hs-rerank-1` `71.35` used default Hindsight post-boost; symmetrically calibrated Profile B `hs-rerank-1` is `76.66`. At identical `10%` GPU memory (`9.5 GiB`), live `Jina 3.5` hit `718` OOM fallbacks on `NanoBEIR-13` + `BRIGHT-12` while `Vetti Rerank 1.5B` had `0` OOMs.*

### Untouched `LongMemEval` Per-Category Breakdown (`500` queries, Harrier v1 Dense top-50)

| Model | Overall | `single_pref` | `single_user` | `single_asst` | `temporal` | `multi_sess` | `know_upd` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Live `Jina 3.5` | `85.65` | `68.15` | `90.29` | `94.75` | `82.85` | `80.14` | `95.85` |
| `hs-rerank-1` (`114M`) | `88.97` | `64.95` | `95.07` | **`94.81`** | `85.02` | `87.59` | `97.60` |
| Untuned `mxbai-large-v2` | `89.54` | `68.91` | `93.85` | `90.08` | `87.11` | **`88.79`** | **`98.64`** |
| **`Vetti Rerank 1.5B`** | **`90.18`** | **`73.76`** | **`95.09`** | `90.99` | **`87.61`** | `88.76` | `98.30` |

---

## Native `vllm serve` Deployment (Zero Custom Wrapper)

`Vetti Rerank 1.5B` ships with the fixed `<|im_start|>assistant{{ "\n" }}` template embedded in both `chat_template.jinja` and `mxbai_rerank_v2.jinja` (preventing Jinja's `keep_trailing_newline=False` from stripping the final newline token). Scoring tokens are `"0"` (`15`) and `"1"` (`16`), with `lm_head.weight[[15, 16]]` verified bitwise identical (`0.0` diff) to base `mxbai-rerank-large-v2`.

### Profile B — Hindsight Production (`score × boost` calibrated, `85.84 nDCG@10` / `97.25% R@10`)

```bash
vllm serve SpaceshipCreative/Vetti-Rerank-1.5B \
  --served-model-name vetti-rerank-1.5b \
  --dtype bfloat16 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.12 \
  --hf-overrides '{"architectures": ["Qwen2ForSequenceClassification"], "classifier_from_token": ["0", "1"], "method": "from_2_way_softmax"}' \
  --pooler-config '{"logit_mean": 13.5541, "logit_sigma": 1.3264}'
```

*(Recommended Hindsight env var: `HINDSIGHT_API_RERANKER_MAX_TOKENS_PER_CANDIDATE=5000`.)*

### Profile A — Honcho / Generic Agent Memory (NLL-calibrated, `0.1955` NLL)

Replace `--pooler-config` above with:

```json
{"logit_mean": 8.4751, "logit_sigma": 1.3531}
```

### Blackwell (`RTX PRO 6000`) Verified Latency (`vllm/vllm-openai:v0.34.0`, `--gpu-memory-utilization 0.10`)
- Real Hindsight bank: **`66.1 ms`** p50 (`N=50`), **`323.2 ms`** p50 (`N=300`)
- Synthetic `50×800`: **`134.5 ms`** p50 (`27×` faster than live `Jina 3.5`'s `3,640 ms`)
- Concurrent (`c=4`): **`18.38 req/s`** (`50×60`), **`5.05 req/s`** (`300×60`, `5.7×` live `Jina 3.5` throughput)
- Stress & over-length (`300×800`, `50×2000`, `300×2000`, `18K`-char token-dense UUID/base64): **100% OK, zero HTTP 400/500 errors**.

---

## Training, Data Provenance & Audits

- **Architecture & Merge:** PEFT LoRA (`r=16, alpha=32, dropout=0.05`, 7 linear projections, `18.46M` trainable params = `1.18%`; `embed_tokens` and `lm_head` strictly frozen), merged at WiSE-FT `α = 0.50` (`fp32` merge max diff `2.92e-05`, bitwise `lm_head[[15, 16]]` diff `0.0`).
- **Objective:** Fixed-offset pointwise BCE (`b0 = 6.0`, `pos_weight = 2.5`) + Anchor Margin MSE (`λ = 0.15` on `5,702` pre-scored unlabeled English lists from `MuSiQue` CC BY 4.0, decontaminated `SciRepEval` CC BY 4.0, `PubMedQA` MIT, and `ChanceFocus/flare-finqa` MIT — `anchor_val_mae = 0.0993`).
- **Supervised Dataset (`14,074` lists: `13,034` train / `1,040` val; `98,199` train pairs):**
  - **5 open-weight synthetic generator families (`13,081` lists, 100% slot-symmetric paired-object JSON across 6 memory categories):** `deepseek/deepseek-v3.2` (MIT), `mistralai/mistral-small-3.2-24b-instruct` (Apache 2.0), `qwen/qwen3-235b-a22b-2507` (Apache 2.0), `Qwen/Qwen3-14B-AWQ` (Apache 2.0), and `Inkling-2-Mini` (Apache 2.0 + Model Acceptable Use Policy — disclosed explicitly).
  - **Timeline-disjoint real Hindsight & Honcho banks (`993` lists):** Zero `current_state` supersession queries, zero Jina labels, positives verified with Apache 2.0 `Qwen/Qwen3-Reranker-8B` and negatives rebalanced from same-task verified positive pools.
  - **Zero MS MARCO, zero CC BY-SA, zero proprietary frontier APIs, zero Jina (`CC BY-NC 4.0`) labels.**
- **Anti-Shortcut Audit Gates Passed:**
  - Manual constructed-negative label audit (`300` items, `50`/category): **`2 / 300 = 0.67%` error rate** (`< 5%` gate PASS across all 6 categories).
  - Post-mining document-only query-blind audit (`99,215` pairs, 5-fold group CV): **`AUROC = 0.5050 ± 0.0052`** (`≤ 0.55` PASS).

---

## License

Apache License 2.0 (inherited from [`mixedbread-ai/mxbai-rerank-large-v2`](https://huggingface.co/mixedbread-ai/mxbai-rerank-large-v2)). Note: `8.3%` (`1,163 / 14,074`) of synthetic training lists were generated with `thinkingmachines/Inkling-2-Mini` (Apache 2.0 + Model Acceptable Use Policy); all remaining synthetic generators, teachers, and anchor datasets are MIT, Apache 2.0, or CC BY 4.0.
