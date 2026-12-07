# **Vetti Rerank 1.5B** (`vetti-rerank-1.5b`) — Training, Verification & Release Report

**Date:** `2026-12-07`  
**Model Name:** **Vetti Rerank 1.5B** (`vetti-rerank-1.5b`)  
**Base Model:** `mixedbread-ai/mxbai-rerank-large-v2` (`1.54B` `Qwen2ForCausalLM`, Apache 2.0)  
**Merged Checkpoint (Blackwell):** `/home/ubuntu/reranker-work/models/vetti-rerank-1.5b` (`bf16` safetensors, `3.09 GB`)  
**LoRA Adapter (Blackwell):** `/home/ubuntu/reranker-work/runs/full_v1/best_adapter` (Epoch 2, merged at WiSE-FT `α = 0.50`, `18.46M` trainable params = `1.18%`, `embed_tokens` and `lm_head` strictly frozen)  
**Build Hardware:** `RTX PRO 6000 Blackwell Max-Q` (`96 GiB`, trained inside `18.2 GiB` free VRAM at `5.78 GiB` peak)  

---

## 1. Executive Verdict

- **Decision 1 (Commercial License Replacement for live `jina-reranker-v3.5` `CC BY-NC 4.0`):** **PASSED.**
  - **Vetti Rerank 1.5B** (Apache 2.0) achieves **4 statistically significant wins (`95% CI > 0`) over live `Jina 3.5` (`:8003`)**: untouched quarantined **`LongMemEval` (`+4.53`, `[+3.04, +5.93]`)**, **`ConvoMem` (`+6.35`, `[+4.59, +8.15]`)**, **`MemBench` (`+3.24`, `[+1.79, +4.69]`)**, and **`NanoBEIR-13` (`+1.35`, `[+0.12, +2.61]`)**.
  - Edges ahead on **`Hindsight RRF-50`** (`85.17` raw vs. `84.29`; `85.84` Profile B vs. `84.02` post-boost), **`LoCoMo_dev`** (`70.81` vs. `70.42`), and **`Honcho DIALECTIC_RANK`** (`19/20` vs. `16/20`), and is a statistical tie on **`Honcho RRF-50`** (`83.15` vs. `84.06`, CI `[-3.64, +2.31]`).
  - Live `Jina 3.5` significantly outperforms `Vetti Rerank 1.5B` on two suites where cross-candidate listwise reasoning / deep scientific reasoning dominate: **`KnowMeBench`** (`60.47` vs. `56.48`, `-3.99`) and **`BRIGHT-12`** (`16.95` vs. `14.34` macro / `17.17` vs. `14.54` micro, `-2.62`) — though at the same `10%` VRAM budget (`9.5 GiB`), live `Jina 3.5` suffered **`143/649` (`22%`) OOM fallbacks on `NanoBEIR-13` and `575/1,384` (`41.5%`) OOM fallbacks on `BRIGHT-12`** (`718` total), whereas `Vetti Rerank 1.5B` on native `vllm serve` had **`0` OOMs** and ran **`3.8×–27×` faster** on heavy/long batches.
- **Decision 2 (Fine-Tune vs. Untuned Base & `hs-rerank-1`):** **PASSED** on memory benchmarks with full transparency on general retrieval:
  - Beats untuned `mxbai-rerank-large-v2` with **statistically significant 95% paired/clustered CIs (`> 0`)** on **untouched quarantined `LongMemEval` (`+0.64`, `[+0.02, +1.28]`)**, `KnowMeBench` (`+1.08`, `[+0.56, +1.53]`), `ConvoMem` (`+1.09`, `[+0.48, +1.78]`), unboosted `Hindsight RRF-50` (`+3.45`, `[+2.27, +4.66]`), and `Honcho RRF-50` (`+2.54`, `[+1.30, +3.79]`), with zero regression on `MemBench` (`-0.03`) or `LoCoMo_dev` (`+0.34`).
  - Beats `hindsight-ai/hs-rerank-1` (`114M`, MIT, CPU-capable) on every evaluated benchmark (`+1.21` on `LongMemEval`, `+3.79` to `+6.38` SIG on LMEB `dev300`, `+9.18` with symmetric Profile B on `Hindsight RRF-50`, `+5.38` SIG on `Honcho RRF-50`, `+1.97` SIG on `NanoBEIR-13`, `+0.37` macro on `BRIGHT-12`), at `13.5×` parameter count and GPU serving cost.
  - **Honest trade-off on non-memory retrieval:** `NanoBEIR-13` is flat (`-0.31`, `[-0.78, +0.14]`, inside the `≥ base - 0.50` guard), while `BRIGHT-12` shows a small statistically significant dip vs. untuned base (`-0.50` micro / `-0.52` macro, `[-0.78, -0.23]`), remaining above `hs-rerank-1`.
  - **Pending owner evaluation:** A real-trace blind recall set (100–200 owner production queries) was not yet curated; this remains the highest-value next validation check in real Hindsight/Honcho traffic.

---

## 2. Full 5-System Benchmark Comparison (Single Harness, Paired/Clustered 95% CIs)

### 2.1 Untouched Quarantined Test Suite (Run ONCE after all weights & calibration frozen — Rule 7)

#### `LongMemEval` (`KaLM-Embedding/LMEB`, `500` queries, Harrier v1 Dense top-50, ceiling `97.47%`)

| Model | Params / License | Overall `nDCG@10` | `MRR@10` | `R@10` | `know_upd` (78) | `multi_sess` (133) | `single_asst` (56) | `single_pref` (30) | `single_user` (70) | `temporal` (133) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage-1 (`Harrier v1`) | 596M / MIT | `75.81` | `75.77` | `87.14` | `83.67` | `72.18` | `93.79` | `55.98` | `75.76` | `71.76` |
| Live `Jina 3.5` (`:8003`) | ~0.6B / CC BY-NC 4.0 | `85.65` | `88.20` | `91.25` | `95.85` | `80.14` | `94.75` | `68.15` | `90.29` | `82.85` |
| `hs-rerank-1` | 114M / MIT (CPU) | `88.97` | `90.44` | `94.01` | `97.60` | `87.59` | **`94.81`** | `64.95` | `95.07` | `85.02` |
| Untuned `mxbai-large-v2` | 1.54B / Apache 2.0 | `89.54` | `90.91` | `95.01` | **`98.64`** | **`88.79`** | `90.08` | `68.91` | `93.85` | `87.11` |
| **Vetti Rerank 1.5B** | **1.54B / Apache 2.0** | **`90.18`** | **`91.50`** | **`95.12`** | `98.30` | `88.76` | `90.99` | **`73.76`** | **`95.09`** | **`87.61`** |

- **Vetti Rerank 1.5B** vs. live `Jina 3.5`: **`+4.53`** (`95% CI [+3.04, +5.93]`, **SIG `> 0`**; wins 5/6 categories).
- **Vetti Rerank 1.5B** vs. untuned `mxbai-large-v2`: **`+0.64`** (`95% CI [+0.02, +1.28]`, **SIG `> 0`**; `+4.85` on `single_session_preference`).
- **Vetti Rerank 1.5B** vs. `hs-rerank-1`: **`+1.21`** (`95% CI [-0.06, +2.53]`).
- **Vetti Rerank 1.5B** vs. Stage-1 `Harrier v1`: **`+14.37` nDCG@10** (`+7.98` R@10) — kill-switch decisively favors keeping reranking enabled.

#### General Retrieval & Reasoning Guards (`BM25 top-100`, single harness)

| Suite | Queries | Stage-1 BM25 | `hs-rerank-1` (114M) | Live `Jina 3.5` (`:8003`)* | Untuned `mxbai` (1.54B) | **Vetti Rerank 1.5B** (1.54B) | `Vetti − Base` (`95% CI`) | `Vetti − Jina` (`95% CI`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NanoBEIR-13`** *(macro / micro)* | 649 | `54.89` | `67.19` | `67.78` / `67.81` *(143 OOMs)* | `69.46` / `69.47` | **`69.15` / `69.16`** *(0 OOMs)* | `-0.31` (`[-0.78, +0.14]` n.s., **PASS**) | **`+1.35` (`[+0.12, +2.61]` SIG)** |
| — `Disjoint-6` *(dev guard)* | 300 | `55.86` | `69.60` | `70.12` | `71.40` | **`71.55`** | `+0.15` | `+1.43` |
| — `MTEB-v2-family-7` *(untouched)* | 349 | `54.05` | `65.12` | `65.78` | `67.80` | `67.10` | `-0.70` | `+1.32` |
| **`BRIGHT-12`** *(macro / micro, unshaped)* | 1,384 | `9.46` | `13.97` / `14.32` | **`16.95` / `17.17`** *(575 OOMs)* | `14.86` / `15.05` | `14.34` / `14.54` *(0 OOMs)* | `-0.50` (`[-0.78, -0.23]`) | `-2.62` (`[-3.45, -1.81]`) |

*\*Live `Jina 3.5` (`CUDA_MEMORY_FRACTION=0.10`, `9.5 GiB` cap) hit `143/649` (`22.0%`) OOM fallbacks on `NanoBEIR-13` and `575/1,384` (`41.5%`) OOM fallbacks on `BRIGHT-12` (`718` total), scored via progressive sub-batching (`25→10→5→2→1`). `Vetti Rerank 1.5B` ran with `0` OOMs at the same `10%` GPU budget.*

---

### 2.2 Dev-Selected Memory Suites & Hindsight/Honcho Pools *(labeled `Shaped` after WiSE-FT α selection)*

| Suite | N (Clusters) | Stage-1 | `hs-rerank-1` | Live `Jina 3.5` (`0` OOMs) | Untuned `mxbai` | **Vetti Rerank 1.5B** | `Vetti − Base` (`95% CI`) | `Vetti − Jina` (`95% CI`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`KnowMeBench`** (`dev300`, top-50) | 300 (15) | `44.95` | `50.27` | **`60.47`** | `55.41` | `56.48` | **`+1.08` (`[+0.56, +1.53]` SIG)** | `-3.99` (`[-5.29, -2.41]`) |
| **`ConvoMem`** (`dev300`, top-50) | 300 (300) | `63.56` | `69.18` | `67.90` | `73.15` | **`74.24`** | **`+1.09` (`[+0.48, +1.78]` SIG)** | **`+6.35` (`[+4.59, +8.15]` SIG)** |
| **`MemBench`** (`dev300`, top-50) | 300 (45) | `69.56` | `78.48` | `79.03` | `82.30` | **`82.27`** | `-0.03` (`[-0.51, +0.40]`, tie) | **`+3.24` (`[+1.79, +4.69]` SIG)** |
| **`LoCoMo_dev`** (5 held-out convs) | 300 (5) | `49.32` | `64.42` | `70.42` | `70.46` | **`70.81`** | `+0.34` (`[-1.25, +1.91]`) | `+0.39` (`[-0.90, +1.74]`) |
| **`Hindsight RRF-50`** *(unboosted)* | 182 (16) | `59.57` | `71.35`† | `84.29` (`R@10 97.30`) | `81.72` | **`85.17`** (`R@10 97.07`) | **`+3.45` (`[+2.27, +4.66]` SIG)** | `+0.88` (`[-1.76, +3.76]`) |
| **`Hindsight RRF-50`** *(post-boost, sym. Platt Prof B)* | 182 (16) | — | `76.66` (`R@10 93.13`) | `84.02` (`R@10 97.57`) | `81.98` (`R@10 96.25`) | **`85.84`** (`R@10 97.25`) | **`+3.86`** (`+9.18` vs. `hs-rerank-1`) | **`+1.82`** |
| **`Honcho RRF-50`** *(overall / `obs`)* | 161 (16) | `63.63` | `77.77` (`72.42`) | **`84.06` (`76.97`)** | `80.61` (`67.79`) | `83.15` (`72.60`) | **`+2.54` (`[+1.30, +3.79]` SIG)** | `-0.91` (`[-3.64, +2.31]`, n.s.) |
| **`Honcho DIALECTIC_RANK`** | 20 | — | `17/20` | `16/20` | `18/20` | **`19/20` (`95%`)** | `+5.0%` | **`+15.0%`** |

*†`hs-rerank-1` `71.35` used default Hindsight post-boost; symmetrically calibrated Profile B `hs-rerank-1` is `76.66`. `Vetti Rerank 1.5B` beats `hs-rerank-1` with statistically significant 95% clustered CIs on all 4 LMEB `dev300` suites (`+3.79` to `+6.38`), `Hindsight RRF-50`, `Honcho RRF-50` (`+5.38`), and `NanoBEIR-13` (`+1.97`).*

---

## 3. Data Provenance, Licensing & Anti-Shortcut Audits

- **Zero MS MARCO, zero CC BY-SA, zero proprietary frontier APIs, zero Jina (`CC BY-NC 4.0`) labels.**
- **Supervised Dataset (`14,074` lists: `13,034` train / `1,040` val; `98,199` train pairs):**
  - **5 permissive open-weight synthetic generator families (`13,081` lists, 100% slot-symmetric paired-object JSON across 6 categories):**
    - `deepseek/deepseek-v3.2` (MIT): `3,616`
    - `mistralai/mistral-small-3.2-24b-instruct` (Apache 2.0): `3,603`
    - `qwen/qwen3-235b-a22b-2507` (Apache 2.0): `3,600`
    - `Inkling-2-Mini` (Apache 2.0 + Model Acceptable Use Policy — disclosed explicitly): `1,163`
    - `Qwen/Qwen3-14B-AWQ` (Apache 2.0): `1,099`
  - **Timeline-disjoint real Hindsight (`tr01..tr128`) & Honcho (`24` timelines) banks (`993` lists: `923` train / `70` val):**
    - Strictly excluded all `current_state` (implicit supersession) queries and `RESERVED_EVAL_TOKENS`.
    - Verified positives strictly from structural provenance using Apache 2.0 `Qwen/Qwen3-Reranker-8B` (`prob ≥ 0.72`).
    - Rebalanced negatives strictly from same-task verified positive pools of other queries (`Qwen/Qwen3-Reranker-4B prob ≤ 0.25`) after `--query-blind-audit` caught raw retain-question extraction artifacts (`0.6447 → 0.5322`).
  - **Same-task hybrid Dense+BM25 hard-negative mining:** Mined-only denoising via Apache 2.0 `Qwen/Qwen3-Reranker-4B` (`drop > 0.50`; filtered `35,774` cross-scenario false negatives on train while leaving all `constructed` negatives strictly untouched).
- **Anchor Regularization Set (`6,200` unlabeled lists: `5,702` train / `498` val; `28,503` train pairs):**
  - `MuSiQue` (CC BY 4.0), `SciRepEval` (CC BY 4.0, blocklisted vs. `SCIDOCS`/NanoBEIR), `PubMedQA` (MIT), `ChanceFocus/flare-finqa` (MIT); pre-scored with untuned `mxbai-rerank-large-v2` (`anchor_val_mae = 0.0993` at Epoch 2).
- **Audit Gates Passed:**
  - Manual constructed-negative label audit (`300` items, `50`/category across all 6 OpenRouter categories): **`2 / 300 = 0.67%` error rate** (`< 5%` gate PASS across every category).
  - Post-mining `--query-blind-audit` on complete `sup_train_final.jsonl` (`99,215` pairs): **`AUROC = 0.5050 ± 0.0052`** (`≤ 0.55` PASS).

---

## 4. Merge Integrity, Serving Parity & Native `vllm serve` Deployment

### Merge & Parity Verification
- `lm_head.weight[[15, 16]]` diff vs. base: **`0.0`** (bitwise invariant; `tie_word_embeddings=true` strictly respected).
- `fp32` PEFT vs. merged max abs diff: **`2.92e-05`** (`< 1e-4` PASS).
- Live `vllm serve` (`v0.34.0`) vs. HF merged parity (after fixing Jinja's stripped trailing `\n` via `<|im_start|>assistant{{ "\n" }}` in [mxbai_rerank_v2.jinja](../reranker-lora/mxbai_rerank_v2.jinja) and embedded `chat_template.jinja`):
  - Median prob abs diff: **`0.00003`**, 14/15 probes `≤ 0.0034` (`max_abs_diff = 0.0209` on one steep-slope bf16 ULP), **100% non-tied rank agreement** (`Kendall-τ = 0.9856` including exact bf16 ties, `1.000` on non-tied pairs).

### Verified Blackwell Latency & Stress (`vllm/vllm-openai:v0.34.0`, `--max-model-len 16384`, `--gpu-memory-utilization 0.10`)
- Real Hindsight bank: **`66.1 ms`** p50 / `128.2 ms` p95 (`N=50`), **`323.2 ms`** p50 / `606.6 ms` p95 (`N=300`) — vs. Jina 3.5 `58.0 ms` (`N=50`) / `470.7 ms` (`N=300`).
- Synthetic `50×800`: **`134.5 ms`** p50 vs. Jina 3.5 `3,640.1 ms` (**`27×` faster**).
- Heavy/long batches (`300×800`, `50×2000`, `300×2000`) & token-dense `18K`/`12K`-char payloads: **100% OK, zero HTTP 400/500 errors** (vs. Jina 3.5 HTTP 500 OOM crashes).
- Concurrent (`c=4`): **`18.38 req/s`** (`50×60`), **`5.05 req/s`** (`300×60` — **`5.7×` Jina 3.5 throughput**).

### Production `vllm serve` Commands (Zero Custom FastAPI)

**Profile B — Hindsight Production (`score × boost` calibrated, `85.84 nDCG@10` / `97.25% R@10`):**
```bash
vllm serve /path/to/vetti-rerank-1.5b \
  --served-model-name vetti-rerank-1.5b \
  --dtype bfloat16 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.12 \
  --chat-template /path/to/mxbai_rerank_v2.jinja \
  --hf-overrides '{"architectures": ["Qwen2ForSequenceClassification"], "classifier_from_token": ["0", "1"], "method": "from_2_way_softmax"}' \
  --pooler-config '{"logit_mean": 13.5541, "logit_sigma": 1.3264}'
```
*(Set `HINDSIGHT_API_RERANKER_MAX_TOKENS_PER_CANDIDATE=5000` in Hindsight to guarantee safe truncation headroom.)*

**Profile A — Honcho / Generic Agent Memory (NLL-calibrated, `0.1955` NLL):**
Replace `--pooler-config` with:
```json
{"logit_mean": 8.4751, "logit_sigma": 1.3531}
```
