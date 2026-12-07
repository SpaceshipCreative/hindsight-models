---
base_model: SpaceshipCreative/AMMiE-2B
base_model_relation: quantized
library_name: transformers
license: other
license_name: fastino-community
license_link: https://huggingface.co/SpaceshipCreative/AMMiE-2B-NVFP4-QAD/blob/main/LICENSE
language:
- en
- zh
- es
- fr
- de
- pt
- ja
- ko
tags:
- decision-model
- hindsight
- honcho
- agent-memory
- memory-systems
- lora
- qwen3_5
- systemone
- classification
---

# AMMiE-2B-NVFP4-QAD — Blackwell W4A4 QAD Quantized Variant of AMMiE-2B

> *AMMiE-2B is named for my mom, Ammie, who is living with stage 4 Alzheimer's in memory care. Watching someone you love lose their memory teaches you that memory isn't just a database. It's the quiet act of discernment that keeps our lives, relationships, and truth intact: holding onto what matters, noticing when something genuinely changes, knowing who belongs to which story, and refusing to fill the gaps with guesses. Building a small, local, faithful memory engine won't cure Alzheimer's, but it moves us closer to private, dependable systems that can help carry continuity for the people who need it, and for the families and caregivers who love them.*

**AMMiE-2B** (**A**gentic **M**emory **M**anagement & **I**nference **E**ngine) represents both a specialized 2B-parameter System One (`/v1/systemone`) decision model and its dedicated, custom-built [**AMMiE-2B Inference Engine**](https://github.com/SpaceshipCreative/AMMiE-2B-Inference-Engine), specifically tuned for high-accuracy, low-latency **agentic memory performance** in **[Hindsight](https://hindsight.ai)** ([`hindsightai/hindsight`](https://github.com/hindsightai/hindsight)), **[Honcho](https://honcho.dev)** ([`plastic-labs/honcho`](https://github.com/plastic-labs/honcho)), and living-page / multi-peer memory systems.

**Built with Fastino GLiDE.** Fine-tuned from [`fastino/GLiDE-2B`](https://huggingface.co/fastino/GLiDE-2B) (`Qwen3.5-2B` hybrid Gated DeltaNet + bidirectional attention backbone), AMMiE-2B scores choices, rankings, binary relevance gates (`noul`), and ordinal sufficiency scales (`score`) in a **single forward pass** with calibrated probabilities. At **1.88B parameters** (self-hostable on a single consumer GPU), AMMiE-2B is **state-of-the-art in the 2B class for agent-memory decision modeling**, ranking **#1 across all three dedicated agent-memory suites** (**Hindsight 7-Column Mean `95.8`**, **OOD `2WikiMultihopQA` Page Refresh `94.5%`**, and **Held-Out Multi-Peer Honcho `96.9%`, Brier `0.0475`**), outperforming same-size and larger open-weight or commercial decision models as well as general-purpose commercial LLMs, including models from OpenAI, Anthropic, Perplexity, etc. (evaluated via an identical structured JSON System One adapter with `reasoning.effort=none`). On the 5-Area General Decision Index (`74.78`), AMMiE-2B stays within `0.53` pts of Base `GLiDE-2B` (`75.31`) while outperforming general-purpose commercial LLMs and same-size baselines. Paired with its purpose-built inference engine (custom fused Triton and CUDA kernels, packed varlen execution, CUDA Graphs, and fused FP8/NVFP4 quantization epilogues), AMMiE-2B is highly tuned for speed, delivering single-pass decisions in as little as **`3.62 ms`** and up to **`147.1K tok/s`** batched throughput on a single GPU (see [Benchmarks](#benchmarks) below).

- **Serving container & custom Triton/CUDA inference engine:** [github.com/SpaceshipCreative/AMMiE-2B-Inference-Engine](https://github.com/SpaceshipCreative/AMMiE-2B-Inference-Engine)
- **Training scripts, quantization pipelines & benchmarks:** [github.com/SpaceshipCreative/hindsight-models](https://github.com/SpaceshipCreative/hindsight-models)
- **Repository contents:** Quantization-Aware Distilled **NVFP4 (W4A4)** GLiDE checkpoint (`1.89 GiB`, `147.1K tok/s` / `3.62 ms` on Blackwell, `p=0.107` vs BF16) (`model-00001-of-00001.safetensors`, frozen `readout.safetensors`, `decision_config.json`, `glide/`, `LICENSE`, `NOTICE`, and `licenses/Qwen3.5-2B-LICENSE`). Works immediately with `Glide.from_pretrained(...)` and production `/v1/systemone` servers with zero adapter overhead.

### SpaceshipCreative Agent-Memory Model Suite

AMMiE-2B is the System One decision engine in the complete 3-model SpaceshipCreative agent-memory stack:

| Role | Hugging Face Model | Params / License | Serving Runtime | Code & Docs |
| :--- | :--- | :---: | :--- | :--- |
| **Decision Engine** (`:8001`, *this repo*) | **[`SpaceshipCreative/AMMiE-2B`](https://huggingface.co/SpaceshipCreative/AMMiE-2B)** · [`FP8`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-FP8) · [`NVFP4-QAD`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-NVFP4-QAD) | `1.88B` / Fastino Community | Custom `FastGlide` Triton/CUDA Engine (`3.62 ms`) | [`AMMiE-2B-Inference-Engine`](https://github.com/SpaceshipCreative/AMMiE-2B-Inference-Engine) |
| **Embedding Engine** (`:8002`) | [`SpaceshipCreative/Spaceship-Embed`](https://huggingface.co/SpaceshipCreative/Spaceship-Embed) | `596M` / MIT | Stock Hugging Face TEI (`1.9.4`, `~1.8 GiB`) or vLLM | [`Spaceship-Embed`](https://github.com/SpaceshipCreative/Spaceship-Embed) |
| **Reranker Engine** (`:8003`) | [`SpaceshipCreative/Vetti-Rerank-1.5B`](https://huggingface.co/SpaceshipCreative/Vetti-Rerank-1.5B) | `1.54B` / Apache 2.0 | Native `vllm serve` (`/v1/rerank`, `66 ms` @ N=50) | [`hindsight-models`](https://github.com/SpaceshipCreative/hindsight-models) |

### Available Model Weights & Sizes

| Variant | Precision | Weight File Size | Supported GPUs | Peak Throughput (`sm_120`) | Notes |
| :--- | :---: | :---: | :--- | :---: | :--- |
| **[`SpaceshipCreative/AMMiE-2B`](https://huggingface.co/SpaceshipCreative/AMMiE-2B)** | `BF16` | `3.51 GiB` | Ampere `sm_86+`, Ada, Hopper, Blackwell | `73.3K tok/s` (`5.51 ms` `B1_T256`) | Full-precision reference checkpoint |
| **[`SpaceshipCreative/AMMiE-2B-FP8`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-FP8)** | `FP8 (W8A8)` | `2.28 GiB` `(-35.0%)` | Ada `sm_89+`, Hopper `sm_90`, Blackwell `sm_100/120/121` | **`111.5K tok/s`** (`1.54x`, `4.22 ms`) | Statistically lossless vs. BF16 (`p=0.511`), recommended for Ada/Hopper/Blackwell |
| **[`SpaceshipCreative/AMMiE-2B-NVFP4-QAD`](https://huggingface.co/SpaceshipCreative/AMMiE-2B-NVFP4-QAD)** *(this repo)* | `NVFP4 QAD (W4A4)` | `1.89 GiB` `(-46.1%)` | Blackwell `sm_100/120/121` | **`147.1K tok/s`** (`2.06x`, `3.62 ms`) | Quantization-Aware Distilled W4A4 for maximum speed & minimum VRAM on Blackwell |

---

## Support Alzheimer's Research & Care

If AMMiE-2B is useful in your work, please consider donating in honor of Ammie and the millions of families affected by Alzheimer's and dementia to the **[Alzheimer's Association](https://www.alz.org)** at [alz.org](https://www.alz.org).

---

## Model Overview

Agent memory engines make thousands of high-stakes micro-decisions per session:
1. **Recall & Reranking (`rank`, `keep_noul`, `compare_noul`, `depth`):** Surfacing the exact relevant memory out of 300+ multi-session candidates without getting distracted by conversational filler (`"voila"`, `"Please continue"`, `"Thanks!"`).
2. **Living-Page & Peer-Card Refresh (`page_impact`):** Catching direct facts, entity renames/aliases, and transitive upstream dependencies that should update a memory page — while reliably skipping unrelated same-domain noise.
3. **Consolidation (`triage`, `fact_change_noul`):** Distinguishing contradictions and temporal supersessions from paraphrases, restatements, and unrelated chatter.
4. **Reflect Sufficiency (`sufficient`):** Judging whether retrieved evidence does not answer (`0`), partly answers (`1`), or fully answers (`2`) a multi-hop query before triggering another retrieval loop.
5. **Multi-Peer Representation (`peer_attribution`, `dream_verify`, `dialectic`):** Attributing durable facts to the right speaker, addressee, third party, or relationship, and guarding against hallucinated conclusions.

Base `GLiDE-2B` is already a remarkably strong general decision model (`75.31` 5-Area DI), but out of the box it underperforms on multi-hop partial sufficiency (`67.5%` Reflect), long-pool multi-session recall (`77–80%` on 40–80-candidate lists), and OOD page-refresh specificity (`82.0%` skipped). AMMiE-2B closes those memory-system gaps while deliberately staying in a gentle weight-perturbation regime ($\|\Delta W\|_F = 5.054$ across 186 patched tensors) so general reasoning, code tracing, math, and tool routing stay intact.

---

## Training & Data Breakdown

### 1. Base Architecture
- **Backbone:** [`fastino/GLiDE-2B`](https://huggingface.co/fastino/GLiDE-2B) (`Qwen3.5-2B` hybrid — 18 Gated DeltaNet `linear_attn` layers + 6 non-causal bidirectional `full_attention` layers), with its frozen 255-way option readout head (`readout.safetensors`).
- **LoRA Parameterization:** `r=32`, `lora_alpha=64` across all 12 unfused linear attention, full attention, and MLP projections, with DeltaNet scalar gate projections (`in_proj_a`, `in_proj_b`) rank-capped at `16` (`32.45M` / `1.69%` trainable parameters).

### 2. Data Curation, Distillation & Hygiene
AMMiE-2B combines two complementary clean-room training stages built strictly from **train-split-only public datasets**, **fictional synthetic memory worlds**, and **Apache 2.0 / MIT teacher distillation** — with a strict contamination firewall excluding all validation and test splits of LoCoMo, LongMemEval, Dialogue NLI, SQuAD 2.0, HotpotQA, 2WikiMultihopQA, Decision Index 0.3 (MMLU-Pro, CRUXEval, GSM8K test, WinoGrande, ANLI dev/test, HellaSwag, BoolQ, BANKING77, SciQ, When2Call, New Yorker Caption), and the held-out Honcho suite.

- **Core Memory Tasks (`v5.1` clean corpus: `51,515` train / `6,194` val, `58.9%` soft-KL; plus `v4` Hindsight specialist corpus: `35,027` train / `4,097` val):**
  - **Long-Pool & Dialogue Recall:** Standard `rank` (`8–13` cands), `rank_long` (`20–36` cands), and expanded **`40–80`-candidate** pools across both multi-hop Wikipedia passages (`MuSiQue` + `2WikiMultihopQA` train) and dated multi-session dialogue turns with realistic timestamps and conversational filler (`keep_noul`, `compare_noul`, `depth`). Every 40–80-candidate list is deduplicated and fits completely within the `8,192`-token training context with zero truncation.
  - **Symmetric Page Refresh (`page_impact`):** Living-page additions, entity renames/aliases, transitive dependencies, hard same-context skip negatives, and balanced 1:1 OOD additive positives and hard-skip negatives from `2WikiMultihopQA` train + `MuSiQue` train (`57%` keep / `43%` skip overall).
  - **Consolidation & Reflect Sufficiency:** Multi-hop 0/1/2 sufficiency (`MuSiQue`, `2WikiMultihopQA`, `HotpotQA` train, `SQuAD 2.0` train, synthetic timelines), plus NLI triage and fact-change detection (`MultiNLI` train, `ANLI` train, synthetic consolidation scenarios).
  - **Multi-Peer Honcho Slice:** Compact, strictly filtered multi-peer packets (`5,494` rows across `peer_attribution`, `dream_verify`, `impact_peer_card`, `dialectic_rank`, `dialectic_sufficiency`) where only unanimous / high-consensus teacher-confirmed rows were retained.
  - **5-Area Base-GLiDE Soft-KL Anchors (`~10.7K` rows):** Self-distillation anchors scored with Base `fastino/GLiDE-2B` across **all five Decision Index areas** — Python execution (`MBPP` train + fresh programmatic traces), discrete quantitative reasoning (`DROP` train, `GSM8K` train), NLI (`SNLI`, `MNLI`, `ANLI` train), reading & commonsense (`RACE`, `CommonsenseQA`, `OpenBookQA`, `ARC-Challenge`), tools/routing, and irony/pragmatics (`TweetEval` irony train).
- **3-Teacher Option-B Council Auditing (100% Apache 2.0 / MIT):**
  - Calibrated temperature-scaled probability pooling across three independent 27B–31B System One teachers — `baseten/bison-1` (Gemma 4 31B, Apache-2.0 / MIT), `baseten/mammoth-1` (Qwen 3.5 27B, Apache-2.0 / MIT), and `perplexity/pplx-decider-v1.2` (Qwen, Apache-2.0) — scored with canonical + reversed option order averaging to eliminate position bias.
  - Rows with teacher-vs-gold conflicts, split votes, or high Jensen-Shannon divergence (`JSD`) were quarantined, and noisy synthetic tasks that degraded general reasoning (`v5_code_trace`, `v5_stem_logic`, `v5_coref_minimal_pair`) were removed entirely.

### 3. Training Objective & Exact-fp32 Weight-Space Merge
- **Optimization:** 2-GPU DDP (`2× RTX 3090`, `bf16`), fused `AdamW`, cosine LR decay (`5e-5`, `weight_decay=0.02`, 2 epochs), `max_len=8192`, full gradient checkpointing.
- **Composite Loss:** Combines DistiLLM Skew-KL (`α=0.10`) for soft teacher/anchor targets, proper-scoring Brier calibration (`0.15`), JSD uncertainty sample weighting (`exp(-2.0 × JSD)`), option-order permutation consistency KL (`0.10`), ordinal score loss for sufficiency/depth, and a recall-aligned binary keep/skip gate + margin loss on `page_impact`.
- **Exact `float32` Model Soup Merge:** Final weights are a streaming `float32` weight-space blend of `0.65 ×` the `v5.1` cosine-tail 3-checkpoint soup (`step 600 + step 700 + epoch 2`) and `0.45 ×` the `v4` Hindsight Reflect specialist (`wise_alpha=1.10`), written directly into the base checkpoint shards. Only the `186` LoRA-modified backbone tensors are updated ($\|\Delta W\|_F = 5.054$); all `134` untouched tensors, dtypes, `readout.safetensors`, tokenizer files, and licenses remain byte-identical.

---

## Benchmarks

All evaluations were run strictly on **held-out validation/test splits** with zero training overlap, using identical prompts, seeds, and scoring scripts across every model:
- **Open-weight 0.8B–4.7B:** `hs-decide-1-flash` (0.8B), Base `fastino/GLiDE-2B` (1.88B), **`AMMiE-2B` (1.88B)**, `LiquidAI/d1-2B` (1.92B), `perplexity-ai/pplx-decider-flash-v1.3` (4.5B), and `org2ai/Wald-4B` v2.1 (4.7B).
- **Larger open-weight & commercial APIs:** `cloudflare/clef` (27B), `typesafe/jev-1.14` (proprietary System One API), `openai/gpt-6-luna` and `anthropic/claude-haiku-5.5` (commercial LLM APIs evaluated via identical structured JSON System One adapter with `reasoning.effort=none` and top-15 listwise ranking).

### 1. Hindsight Decision Suite (`benchmarks.hindsight.ai/models/decision`)

| Model | Params | LoCoMo | LongMemEval | WikiRev | Skip | Caught | Dial NLI | Reflect | **Hindsight 7-Col** | **8-Col** *(w/ DI)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`AMMiE-2B`** | **1.88B** | `97.5` | **`100.0`** | `98.2` | **`98.9`** | `97.3` | **`94.2`** | **`84.8`** | **`95.8`** | `92.5` |
| `pplx-decider-flash-v1.3` | 4.5B | `98.0` | **`100.0`** | `98.5` | **`98.9`** | `97.7` | `94.0` | `78.2` | `95.0` | **`93.5`** |
| `typesafe/jev-1.14` | API | **`98.5`** | **`100.0`** | **`99.8`** | **`98.9`** | **`100.0`** | `89.0` | `71.5` | `94.0` | `92.4` |
| `cloudflare/clef` | 27B | `98.0` | **`100.0`** | `98.8` | **`98.9`** | `98.2` | `93.5` | `64.8` | `93.2` | `92.0` |
| `org2ai/Wald-4B` (v2.1) | 4.7B | `98.0` | **`100.0`** | `98.8` | **`98.9`** | `98.6` | `82.8` | `71.0` | `92.6` | `91.2` |
| Base `fastino/GLiDE-2B` | 1.88B | `97.0` | `97.5` | `96.2` | **`98.9`** | `94.1` | `94.0` | `67.5` | `92.2` | `89.3` |
| `LiquidAI/d1-2B` | 1.9B | **`98.5`** | `92.5` | `97.8` | `96.7` | `97.7` | `90.0` | `72.2` | `92.2` | `89.0` |
| `openai/gpt-6-luna` | API | `96.0` | **`100.0`** | `98.5` | `97.8` | `98.2` | `74.5` | `68.8` | `90.5` | `87.9` |
| `anthropic/claude-haiku-5.5` | API | `98.0` | `95.0` | `96.5` | `97.8` | `95.9` | `87.8` | `57.0` | `89.7` | `87.2` |
| `hs-decide-1-flash` | 0.8B | `95.0` | **`100.0`** | `96.2` | `90.0` | `97.3` | `79.2` | `67.8` | `89.4` | `83.5` |

*`AMMiE-2B` ranks **#1 of all 10 models on Hindsight 7-Col Mean (`95.8`)**, beating `hs-decide-1-flash` (**+6.4**), `anthropic/claude-haiku-5.5` (**+6.1**), `openai/gpt-6-luna` (**+5.3**), same-size `LiquidAI/d1-2B` & Base `GLiDE-2B` (**+3.6**), 4.7B `Wald-4B` (**+3.2**), 27B `clef` (**+2.6**), commercial `jev-1.14` (**+1.8**), and 4.5B `pplx-decider-flash-v1.3` (**+0.8**).*

### 2. General Decision Index 0.3 — 5-Area Suite (11 Held-Out Benchmarks, 2,200 Qs)

Chance-corrected skill (`100 × (raw − chance) / (1 − chance)`) weighted by official [Decision Index 0.3](https://github.com/apolinario/decision-index) area weights:

| Model | Params | **5-Area DI** | MMLU-Pro | CRUXEval | GSM8K | Wino | ANLI r2 | Hella / BoolQ | B77 / SciQ | When2Call | NYer |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `typesafe/jev-1.14` | API | **`81.81`** | **`81.5%`** | `97.0%` | `78.0%` | **`95.0%`** | `69.5%` | `94.0` / **`91.0%`** | `96.5` / **`99.5%`** | `84.5%` | `71.0%` |
| `pplx-decider-flash-v1.3` | 4.5B | `80.60` | `60.5%` | `95.0%` | `74.5%` | `88.0%` | `70.0%` | `97.0` / `90.5%` | `98.0` / `99.0%` | `89.0%` | `72.5%` |
| `org2ai/Wald-4B` (v2.1) | 4.7B | `78.50` | `59.0%` | **`98.0%`** | `92.0%` | `83.0%` | **`78.0%`** | `93.0` / `88.5%` | `97.5` / `98.5%` | `85.0%` | `54.5%` |
| `cloudflare/clef` | 27B | `76.70` | `66.5%` | `96.5%` | `74.0%` | **`95.0%`** | `68.0%` | **`98.0`** / `89.5%` | **`98.5`** / `99.0%` | `71.0%` | `67.0%` |
| Base `fastino/GLiDE-2B` | 1.88B | `75.31` | `49.5%` | `91.0%` | `63.5%` | `76.0%` | `63.0%` | `89.0` / `84.0%` | `98.0` / `98.0%` | `91.0%` | **`80.0%`** |
| **`AMMiE-2B`** | **1.88B** | **`74.78`** | `47.5%` | `91.0%` | `68.0%` | `74.5%` | `60.0%` | `89.5` / `84.0%` | `97.5` / `98.0%` | **`92.0%`** | `76.5%` |
| `anthropic/claude-haiku-5.5` | API | `70.73` | `66.0%` | `89.0%` | **`96.0%`** | `80.5%` | `63.5%` | `85.0` / `87.0%` | `97.5` / `98.5%` | `62.0%` | `63.5%` |
| `LiquidAI/d1-2B` | 1.9B | `69.47` | `44.0%` | `94.5%` | `52.0%` | `74.0%` | `60.0%` | `83.5` / `87.5%` | `95.5` / `98.5%` | `89.0%` | `53.0%` |
| `openai/gpt-6-luna` | API | `68.65` | `59.5%` | `97.5%` | `48.5%` | `80.0%` | `64.0%` | `93.5` / `77.5%` | `96.0` / `98.5%` | `68.5%` | `71.5%` |
| `hs-decide-1-flash` | 0.8B | `41.28` | `25.0%` | `77.5%` | `38.5%` | `54.5%` | `41.5%` | `48.0` / `73.5%` | `96.5` / `97.0%` | `48.5%` | `30.5%` |

*At 1.88B parameters, `AMMiE-2B` beats `hs-decide-1-flash` (**+33.50**), `openai/gpt-6-luna` (**+6.13**), same-size `LiquidAI/d1-2B` (**+5.31**), and `anthropic/claude-haiku-5.5` (**+4.05**), while ranking **#1 of all 10 models on Tools (`When2Call: 92.0%`)** and **#1 among all fine-tuned/competitor models on Arts (`New Yorker Caption: 76.5%`)**.*

### 3. Independent OOD Page Refresh, Operational Stress Tests & Multi-Peer Honcho

| Model | Params | **OOD `2Wiki` Refresh** (`caught`/`skip`) | **Ops** | **LME Pointwise** (`R@1` / `"voila"`) | **Held-Out Honcho** (`mean4` / `Brier` / `Flip`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`AMMiE-2B`** | **1.88B** | **`94.5%`** (`96.0` / **`93.0`**) | **`5/5`** | `77.5%` / `0.0056` | **`96.9%`** / **`0.0475`** / **`0.0%`** |
| `cloudflare/clef` | 27B | `93.2%` (`99.0` / `87.5`) | **`5/5`** | `75.0%` / `0.0291` | `95.0%` / `0.1039` / `1.0%` |
| `anthropic/claude-haiku-5.5` | API | `90.0%` (`99.0` / `81.0`) | **`5/5`** | `67.5%` / `0.0500` | `95.0%` / `0.1284` / **`0.0%`** |
| `pplx-decider-flash-v1.3` | 4.5B | `91.2%` (`99.0` / `83.5`) | **`5/5`** | `90.0%` / `0.0451` | `94.4%` / `0.0984` / **`0.0%`** |
| `typesafe/jev-1.14` | API | `91.5%` (`99.0` / `84.0`) | **`5/5`** | **`92.5%`** / `0.1700` | `93.8%` / `0.0893` / **`0.0%`** |
| `openai/gpt-6-luna` | API | `91.8%` (`99.5` / `84.0`) | **`5/5`** | `52.5%` / `0.0500` | `93.8%` / `0.1111` / `2.0%` |
| `org2ai/Wald-4B` (v2.1) | 4.7B | `90.5%` (`99.5` / `81.5`) | **`5/5`** | `85.0%` / `0.1330` | `92.5%` / `0.1511` / `3.0%` |
| `LiquidAI/d1-2B` | 1.9B | `89.8%` (`99.0` / `80.5`) | **`5/5`** | `80.0%` / **`0.0053`** | `90.6%` / `0.1356` / `4.0%` |
| Base `fastino/GLiDE-2B` | 1.88B | `89.2%` (`96.5` / `82.0`) | — | — | — |
| `hs-decide-1-flash` | 0.8B | `79.2%` (`75.0` / `83.5`) | `4/5` | `60.0%` / `0.4422` | — |

*`AMMiE-2B` achieves **#1 overall** on both **OOD `2WikiMultihopQA` Page Refresh (`94.5%`)** and **Held-Out Multi-Peer Honcho (`96.9%`)** with **`1.9×`–`3.2×` lower Brier calibration error (`0.0475`)** than every competitor and **`0.0%` option-order flip rate**.*

### 4. Quantized Variants Fidelity & 5-Battery Benchmarks (`BF16` vs. `FP8` vs. `NVFP4 QAD`)

Both quantized releases preserve the sensitive readout, embeddings, norms, conv1d, and `L23` in `BF16` (plus sensitivity-selected `L00`/`L07` in `NVFP4 QAD`) and were evaluated using real hardware kernels (`torch._scaled_mm` / `cutlass_scaled_fp4_mm` with fused activation-quantization epilogues in [`AMMiE-2B-Inference-Engine`](https://github.com/SpaceshipCreative/AMMiE-2B-Inference-Engine)):

| Metric / Battery | **`AMMiE-2B` (`BF16`)** | **`AMMiE-2B-FP8`** | **`AMMiE-2B-NVFP4-QAD`** |
| :--- | :---: | :---: | :---: |
| **Weight Size on Disk** | `3.51 GiB` | `2.28 GiB` `(-1.23 GiB)` | **`1.89 GiB`** `(-1.62 GiB)` |
| **Live Weight VRAM / Peak Reserved** | `3.51` / `6.12 GiB` | `2.44` / `5.02 GiB` | **`2.30` / `4.90 GiB`** |
| **6,194-Row Val Acc (`macro`)** | `95.47%` | **`95.38%`** (`95.95%`) | **`95.16%`** (`95.58%`) |
| **Paired McNemar `p` vs. BF16 / Mean KL** | reference | **`p=0.511`** / `0.00181` | **`p=0.107`** / `0.01631` |
| **Fixed-`T=1.0` ECE / 2,200-Pair Symmetry Flip** | `3.39%` / `2.41%` | **`3.25%`** / **`2.27%`** | **`3.21%`** / `3.50%` |
| **B1: Hindsight 7-Col Mean (`Reflect`)** | **`95.8`** (`84.8`) | **`95.4`** (**`85.0`**) | **`95.0`** (`82.8`) |
| **B2: General Decision Index 5-Area** | **`74.78`** | `73.80` | `73.59` |
| **B3: OOD `2WikiMultihopQA` Refresh** | **`94.5%`** | **`94.5%`** | `94.0%` |
| **B4: Unseen Ops / LongMemEval Pointwise `R@1`** | `5/5` / `77.5%` | `5/5` / `80.0%` | `5/5` / **`82.5%`** |
| **B5: Held-Out Honcho (`Brier` / `100-Pair Flip`)** | `96.9%` (`0.0475` / `0%`) | **`97.5%`** (**`0.0459`** / **`0%`**) | `96.9%` (`0.0507` / `1%`) |

### 5. Inference Speed, Prefill Throughput & Hardware Benchmarks (RTX 3090 & RTX PRO 6000)

![AMMiE-2B Inference Engine GPU Benchmarks across BF16, FP8, and NVFP4 QAD on RTX 3090 and RTX PRO 6000](assets/gpu_benchmarks.svg)

Because `AMMiE-2B` is a **single-pass bidirectional System One decision model**, there is **no autoregressive decode loop** (`0` generated tokens). Every decision completes in a single prefill forward pass plus the frozen 255-way final-token readout, so total decision latency equals prefill time.

#### Native BF16 vs. FP8 vs. NVFP4 QAD on RTX PRO 6000 Blackwell (`sm_120`, [`AMMiE-2B-Inference-Engine`](https://github.com/SpaceshipCreative/AMMiE-2B-Inference-Engine) + CUDA Graphs)

| Workload | **`BF16` (`FastGlide`)** | **`FP8` (`FastGlide` + Fused Epilogues)** | **`NVFP4 QAD` (`FastGlide` + CUDA FP4 + Fused Epilogues)** | **NVFP4 QAD vs BF16** |
| :--- | :---: | :---: | :---: | :---: |
| **`B=1, T=256`** *(short decision)* | `5.51 ms` (`46.4K tok/s`) | `4.22 ms` (`60.7K tok/s`) | **`3.62 ms`** (`70.7K tok/s`) | **`1.52x`** |
| **`B=1, T=1024`** *(medium context)* | `16.76 ms` (`61.1K tok/s`) | `10.68 ms` (`95.9K tok/s`) | **`8.61 ms`** (`119.0K tok/s`) | **`1.95x`** |
| **`B=1, T=4096`** *(long memory pool)* | `58.18 ms` (`70.4K tok/s`) | `39.17 ms` (`104.6K tok/s`) | **`30.58 ms`** (`133.9K tok/s`) | **`1.90x`** |
| **`B=4, T=1024`** *(4K batched)* | `55.89 ms` (`73.3K tok/s`) | `36.75 ms` (**`111.5K tok/s`**) | **`28.15 ms`** (`145.5K tok/s`) | **`1.99x`** |
| **`B=8, T=1024`** *(8K batched)* | `114.72 ms` (`71.4K tok/s`) | `74.44 ms` (`110.0K tok/s`) | **`55.69 ms`** (**`147.1K tok/s`**) | **`2.06x`** |
| **`B=16, T=1024`** *(16K batched)* | `233.51 ms` (`70.2K tok/s`) | `152.40 ms` (`107.5K tok/s`) | **`115.10 ms`** (`142.3K tok/s`) | **`2.03x`** |
| **Varlen `16x` (`6,976` tok packed)** | `99.87 ms` (`69.8K tok/s`) | `64.81 ms` (`107.6K tok/s`) | **`49.13 ms`** (`142.0K tok/s`) | **`2.03x`** |

#### Native BF16 Eager vs. `FastGlide` Uplift (RTX 3090 `sm_86` & RTX PRO 6000 `sm_120`)

| Workload | **RTX 3090 (`sm_86`)** Eager -> FastGlide | **3090 Uplift & Prefill Speed** | **RTX PRO 6000 (`sm_120`)** Eager -> FastGlide | **PRO 6000 Uplift & Prefill Speed** |
| :--- | :---: | :---: | :---: | :---: |
| **`B=1, T=256`** *(short decision)* | `53.62 ms -> 10.40 ms` | **5.16x** (`24.6K tok/s`) | `42.82 ms -> 5.92 ms` | **7.23x** (`43.2K tok/s`) |
| **`B=1, T=1024`** *(medium context)* | `58.78 ms -> 36.64 ms` | **1.60x** (`27.9K tok/s`) | `42.97 ms -> 15.76 ms` | **2.73x** (`65.0K tok/s`) |
| **`B=1, T=4096`** *(long memory pool)* | `230.42 ms -> 137.78 ms` | **1.67x** (`29.7K tok/s`) | `84.58 ms -> 60.07 ms` *(57.6 ms CG)* | **1.41x** (`68.2K tok/s`) |
| **`B=16, T=1024`** *(batched, 16K tok)* | `801.25 ms -> 502.13 ms` | **1.60x** (**`32.6K tok/s`**) | `330.15 ms -> 236.62 ms` | **1.40x** (**`69.2K tok/s`**) |
| **`B=16, T in [128..1024]`** *(packed varlen)* | `796.04 ms -> 290.25 ms` | **2.74x** (**`31.8K tok/s`**) | `328.58 ms -> 134.00 ms` | **2.45x** (**`68.8K tok/s`**) |
| **`decide_batch(16)`** *(E2E w/ tokenize)* | `341.67 ms -> 114.74 ms` | **2.98x** (**`139.4 req/s`**) | `117.99 ms -> 54.32 ms` | **2.17x** (**`294.6 req/s`**) |
| **Live HTTP `/v1/systemone` (`B=1`)** | *(local Python / Uvicorn)* | n/a | `49.0 ms -> 10.9 ms` | **4.50x** (`~92 req/s` serial) |

* **Why there is no decode bottleneck:** Standard LLM JSON adapters must prefill the prompt and then decode 20-80+ JSON output tokens one step at a time. `AMMiE-2B` skips decoding entirely and emits calibrated probabilities for up to 255 options at the end of prefill (`3.62 ms` in NVFP4 QAD / `4.22 ms` in FP8 / `5.51 ms` in BF16 on an RTX PRO 6000, and `10.40 ms` in BF16 on an RTX 3090 for a 256-token prompt).
* **Fine-tuning throughput (RTX 3090):** On a single RTX 3090 (`288W`), `bf16` LoRA training runs at `4,175 tok/s` per GPU (`6.35 GiB` peak VRAM at `6,144` packed tokens with full gradient checkpointing) and up to `4,427 tok/s` per GPU (`18.54 GiB` peak VRAM with half-layer checkpointing). Full serving Dockerfiles, `FastGlide` Triton/CUDA kernels, and parity benchmarks are published in [`SpaceshipCreative/AMMiE-2B-Inference-Engine`](https://github.com/SpaceshipCreative/AMMiE-2B-Inference-Engine).

---

## Usage

### Drop-In Python (`Glide.from_pretrained`)

```python
from glide import Glide

model = Glide.from_pretrained("SpaceshipCreative/AMMiE-2B-NVFP4-QAD", vision=False)
result = model.decide(
    state=(
        "Page topic: billing-core service\n\n"
        "New memory: Quartz started returning HTTP 503 errors on nightly batch runs.\n\n"
        "The page as it reads now:\nThe billing-core service (codename Quartz) processes nightly invoices."
    ),
    questions={
        "impact": {
            "type": "choice",
            "instructions": (
                "Is the new memory about the page's topic, or about anything the topic depends on "
                "(a dependency, vendor, date, person or system the topic relies on)? Answer no only "
                "when it concerns a different subject altogether."
            ),
            "criteria": {
                "yes": "Yes, it concerns the page's topic or something it depends on",
                "maybe": "Possibly, it might affect the topic or something it relies on",
                "unsure": "Unclear whether it bears on the topic",
                "depends": "It concerns something the topic relies on (a vendor, dependency, date, person or system)",
                "no": "No, a different subject altogether: nothing this page covers or relies on",
            },
        }
    },
)
print(result["answers"]["impact"])
```

### Production Serving (`/v1/systemone`)

For maximum throughput across **BF16**, **FP8**, and **NVFP4 QAD** with custom `FastGlide` Triton/CUDA kernels and CUDA Graphs, use the dedicated **[`AMMiE-2B-Inference-Engine`](https://github.com/SpaceshipCreative/AMMiE-2B-Inference-Engine)** serving container (`ammie-2b-inference-engine`):

```bash
git clone https://github.com/SpaceshipCreative/AMMiE-2B-Inference-Engine.git
cd AMMiE-2B-Inference-Engine
cp .env.example .env
# Select quant: bf16 | fp8 | nvfp4-qad
AMMIE_QUANT=nvfp4-qad docker compose up -d --build
```

Or run the bundled Python server directly without Docker:

```bash
GLIDE_MODEL=SpaceshipCreative/AMMiE-2B-NVFP4-QAD GLIDE_VISION=0 \
    python -m glide.server --model SpaceshipCreative/AMMiE-2B-NVFP4-QAD --host 0.0.0.0 --port 8001
```

Full training scripts, quantization pipelines, and multi-engine Hindsight stack configs are available in [`SpaceshipCreative/hindsight-models`](https://github.com/SpaceshipCreative/hindsight-models).

---

## Limitations

- **Text-only System One model:** Built on the text backbone of `fastino/GLiDE-2B` (`vision=False`); multimodal/image inputs are not evaluated or fine-tuned.
- **Pointwise `keep_noul` calibration:** While ranking (`R@1=77.5%`, listwise `R@10=100%`) and filler suppression (`"voila" = 0.0056`) are strong, raw positive `keep_noul` probabilities are conservative (median `0.012`, mean `0.191`) — use relative ranking or a tuned operating threshold rather than a fixed `0.5` cutoff for pointwise filtering.
- **Domain scope:** Optimized for structured decision prompts (`choice`, `noul`, `score`, `rank`) via `/v1/systemone`; not a free-form chat or generation model.

---

## Credits & Acknowledgments

AMMiE-2B stands on the shoulders of generous open research and engineering across the community:

- **Base Model & Decision Architecture:** **Fastino Inc.** ([`fastino/GLiDE-2B`](https://huggingface.co/fastino/GLiDE-2B), [arXiv:2611.26509](https://arxiv.org/abs/2611.26509)) and **Alibaba Cloud / Qwen Team** (`Qwen3.5-2B` Apache-2.0 hybrid backbone).
- **Agent Memory Engines & Benchmark Suites:** **Hindsight** ([`hindsightai/hindsight`](https://github.com/hindsightai/hindsight), [`benchmarks.hindsight.ai`](https://benchmarks.hindsight.ai/models/decision)) for the System One memory prompt interfaces and decision benchmark suite; **Plastic Labs** ([`plastic-labs/honcho`](https://github.com/plastic-labs/honcho)) for multi-peer memory concepts; **Apolinario & contributors** ([`apolinario/decision-index`](https://github.com/apolinario/decision-index)) for Decision Index 0.3; and **KaLM-Embedding** ([`KaLM-Embedding/LMEB`](https://huggingface.co/datasets/KaLM-Embedding/LMEB)) for LoCoMo and LongMemEval evaluation splits.
- **Open-License Teacher & Synthetic Authors:** **Baseten** (`baseten/bison-1` on Gemma 4 31B and `baseten/mammoth-1` on Qwen 3.5 27B, Apache-2.0 / MIT), **Perplexity** (`perplexity/pplx-decider-v1.2`, Apache-2.0), **Thinking Machines** (`thinkingmachines/Inkling-2-Mini`), and the **Zhipu GLM** & **DeepSeek** open-weight teams.
- **System One Ecosystem & Baselines:** **TypeSafe AI** (`typesafe/jev-1.14` and the System One API specification), **Cloudflare** (`cloudflare/clef`, 27B), **Perplexity** (`perplexity-ai/pplx-decider-flash-v1.3`, 4.5B), **Org2 AI** (`org2ai/Wald-4B` v2.1, 4.7B), **Liquid AI** (`LiquidAI/d1-2B`, 1.9B), **OpenAI** (`openai/gpt-6-luna`), and **Anthropic** (`anthropic/claude-haiku-5.5`) for pushing open and commercial decision modeling forward and providing strong apples-to-apples baselines.
- **Public Research Datasets (train splits only):** MuSiQue, 2WikiMultihopQA, MultiNLI, ANLI, SQuAD 2.0, HotpotQA, GSM8K, MBPP, DROP, CommonsenseQA, RACE, SNLI, OpenBookQA, AI2 ARC, TweetEval, AG News, BoolQ, and SciQ.

---

## License & Modification Notice

**Built with Fastino GLiDE.**

This repository is a derivative work of [`fastino/GLiDE-2B`](https://huggingface.co/fastino/GLiDE-2B) and is distributed under the **[Fastino Community License](LICENSE)** (Sections 2–4 apply to commercial production use; see [LICENSE](LICENSE) for full terms). The underlying `Qwen3.5-2B` components remain subject to the **Apache License, Version 2.0** (preserved in [licenses/Qwen3.5-2B-LICENSE](licenses/Qwen3.5-2B-LICENSE) and [NOTICE](NOTICE)). Per Apache 2.0 §4(b), notice is hereby given that `186` backbone weight tensors in `model-00001-of-00001.safetensors` were modified via LoRA fine-tuning and exact-fp32 weight-space merging; all other tensors and files remain unchanged from upstream `fastino/GLiDE-2B`.

If you use AMMiE-2B, please also cite the GLiDE paper:

```bibtex
@misc{allahyar2026glide,
  title  = {GLiDE: A Fast, Calibrated Decision Model Distilled from Reasoning Teachers},
  author = {Allahyar, Sahibzada and White, Julia and Atreja, Dhruv and Hurn-Maloney, George and Zaratiana, Urchade},
  year   = {2026},
  eprint = {2611.26509},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2611.26509}
}
```
