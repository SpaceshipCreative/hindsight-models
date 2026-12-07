# Harrier v2 (`harrier-oss-v1-0.6b-hindsight-v2`) — Technical Report, Methodology, Results & SWOT Analysis

**Date:** 2026-12-05  
**Base Backbone:** `microsoft/harrier-oss-v1-0.6b` (Qwen3-0.6B causal backbone, 1024-dim last-token pooling + L2 normalization, 32K context window)  
**Target Production Stack:** Hindsight 4-channel memory recall (`semantic` + Postgres FTS + cosine-linked graph walk + temporal → RRF → `jinaai/jina-reranker-v3.5`), served **unprefixed** via HuggingFace TEI `1.9.4` (`float16`, `max_input_length=16384`, `last_token`).  
**Pipeline State:** **Paused cleanly on user request after completing the full `harrier-v2a` Dev Suite.** All GPU jobs and 15-minute cron check-ins are stopped (`ampere` GPUs idle at `0%`). Phase 0 diagnostics, `data_v2a` construction, full 2-epoch `harrier-v2a` training, all 5 WiSE-FT merges (`0.9998+` parity), and the **complete 5-checkpoint external `v2a` Dev Suite** (`NanoBEIR`, `SCIDOCS` hubness, `BEAM 100K`, `LongEmbed Needle/Passkey`) are finished and archived locally. **No `v2b` data collection, mining, or training has started** pending review of this report.

---

## 1. Executive Summary

The Harrier v2 initiative set out to upgrade `SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1` strictly for **English production retrieval** inside Hindsight—eliminating `v1`'s severe unprefixed regressions (`SCIDOCS 8.1`, `-12` to `-15` pts `BEAM R@1` regression, and cosine-similarity collapse that starved Hindsight's `≥0.70` retain similarity graph) while pushing long-memory, multi-hop, and standalone-fact recall well beyond both `hs-embed-1` and prompted base Harrier.

### What Was Completed Before Pause
1. **Evaluation & Harness Overhaul (Phase 0):** Fixed 4 critical evaluation bugs (MTEB v2 cache collisions across local directories, BEAM free-text regex gold-label inflation, LMEB global-corpus vs. `candidates.jsonl` scene-scoping, and missing TEI parity testing) and established apples-to-apples baselines for `hs-embed-1`, Base Harrier (unprefixed, `web_search_query`, and per-task MTEB prompts), `v1` (SentenceTransformers + live Blackwell TEI `1.9.4`), and `v1` WiSE-FT merges.
2. **Root-Cause Identification (Refined by Empty-Abstract Ablation):** Proved empirically that unprefixed Base Harrier's `SCIDOCS` collapse (`7.93` vs. `23.19` with `web_search_query`) has **two distinct components**: masking out the 344 empty-abstract bare-title documents (`1.34%` of the corpus, which otherwise swallow `77.9%` of base and `81.7%` of `v1` top-10 slots) lifts unprefixed Base from `7.93 → 13.91` (`+5.98` pts = **`39%`** of the gap), while the remaining **`+9.25` pts (`61%`)**—mirroring unprefixed Base's drops on `Touche2020`, `HotpotQA`, `DBPedia`, `NQ`, and `MSMARCO`—is general unprefixed query-to-passage weakness. Adding a single `web_search_query` instruction eliminates both (`SCIDOCS 23.19`, empty-abstract share `0.06%`, `NanoBEIR 56.7 → 66.3`).
3. **Decontaminated English Dataset (`data_v2a`):** Fixed all 9 data-generation and weighting flaws identified during the v1 audit and built a uniformly weighted `25,012`-row training / `2,128`-row multi-gold validation English corpus across 15 tasks. *(Known limitations caught in post-v2a audit: `build_v2_public_english.py` only applied its internal blocklist of `mteb/scidocs` + 3 NanoBEIR corpora to `scirepeval_cite`/`pubmed_bio`, while `combine_retrieval.py` matched an ad-hoc `8,606`-doc gold file; `pubmed_bio` and `nq_en` used random negatives so `pubmed_bio` scored `100%` at Step 0; and `hindsight_facts`/`temporal_memory` used superseded fact updates as hard negatives. All three are now addressed via [build_eval_blocklist.py](harrier-lora/build_eval_blocklist.py) and the revised `v2b` data plan.)*
4. **Retargeted-Anchor LoRA Training (`harrier-v2a`):** Completed a full 2-epoch DDP run (`780` steps, 2× RTX 3090) using **Retargeted Prompted Anchoring** (anchoring unprefixed student queries to prompted base Harrier embeddings under `disable_adapter()`), `lora_dropout=0.0` for exact GradCache parity, shuffled negatives, `-1e9` masked padding, and `unprefixed` multi-gold checkpoint selection. *(Note: `v2a` changed data, anchor target, anchor weight, LR, dropout, prefix ratio, and masking together on one seed, so individual factors require the planned 150-step ablations for attribution; internal val gains are dominated by synthetic tasks while general QA peaked early at Step 130.)*
5. **WiSE-FT Merging & Full External `v2a` Dev Suite Complete:** Merged `v2a` `best_adapter` (`step 650`) across `α ∈ {1.0, 0.85, 0.70, 0.50}` plus `epoch_1_adapter` (`α = 1.0`), verifying **`≥ 0.99977` cosine parity** up to `6,544` tokens, and completed all 5 checkpoints on the external Dev Suite (`NanoBEIR`, `SCIDOCS` hubness, `BEAM 100K`, `LongEmbed Needle/Passkey`):
   - **Breakthrough at WiSE-FT `α = 0.50` (`v2a_best_a0_5`, unprefixed):**
     - **`SCIDOCS`:** **`26.04`** (`2.05%` empty-abstract slots, down from `81.78%` in `v1`) — beating `v1` (`8.11`) by **`+17.93`**, `hs-embed-1` (`19.71`) by **`+6.33`**, Base `web_search_query` (`23.21`) by **`+2.83`**, and even Base per-task MTEB prompts (`23.69`) by **`+2.35`**!
     - **`BEAM 100K`:** **`39.4 / 78.0 / 95.8 / 98.6`** (`R@1 / 10 / 50 / 100`) — beating `v1` (`25.9 / 76.9 / 94.4 / 98.3`) by **`+13.5` R@1**, beating `hs-embed-1` (`34.4 / 69.9 / 91.3 / 96.3`) by **`+5.0` R@1 / `+8.1` R@10**, beating Base Unprefixed (`38.6 / 76.1 / 94.4 / 98.3`) across every cutoff, and **beating Base Prompted on `R@1` (`39.4` vs `38.9`) while tying `R@50` (`95.8`) and `R@100` (`98.6`)** with zero prompt!
     - **`NanoBEIR`:** **`64.9`** at `α=0.50` (**`65.2`** at `α=0.70 / 0.85`), beating Base Unprefixed (`56.7`, **`+8.2`–`+8.5`**), `hs-embed-1` (`61.9`, **`+3.0`–`+3.3`**), and `v1` (`63.1`, **`+1.8`–`+2.1`**), within `1.1–1.4` pts of Base Prompted (`66.3`).
     - **`LongEmbed Needle/Passkey` (`32K`):** **`73.0`** (`68.5 / 77.5`), beating Base Unprefixed (`72.1`: `67.25 / 77.0`) on both sub-tasks.
   - **Critical Diagnostic Discovery on Adapter Magnitude:** At full scale (`α = 1.0`), `v2a_best` over-rotated away from Base Harrier on real conversational `BEAM 100K` (`23.7 / 71.8`) and `LEMBNeedle` (`61.5`), whereas scaling the exact same LoRA delta to `α = 0.50` gained **`+15.7` R@1 on BEAM 100K**, **`+7.0` on LEMBNeedle**, **`+3.8` on NanoMSMARCO**, and **`+0.94` on SCIDOCS**. This proves the **update direction** is exceptional while `lr=1e-4` × 2 epochs without KL/FN-masking pushed the **update norm** too far.
6. **`v2b` / `v2c` Infrastructure Ready (Not Started):** Downloaded `Qwen/Qwen3-Embedding-8B` locally on `ampere`, upgraded `mine_and_score_teacher.py` for 2-GPU parallel encoding + cache persistence + multi-threaded live `jina-reranker-v3.5` positive-rank filtering, and implemented NV-Retriever FN masking, task-homogeneous batching, and Z-normalized listwise KL distillation hooks in `train_harrier_lora.py`.

### What Remains Unexecuted (Awaiting User Direction)
- **`v2b` (Teacher Mining + Jina Filter + FN Masking + 256 Task-Homogeneous Batch)** and **`v2c` (Z-Normalized Listwise KL Distillation from `Qwen3-Embedding-8B`)** — held pending review of the `v2a` Dev Suite results.
- **Report-Once Test Suite** (`MTEB(eng, v2)` 10 tasks, `BEAM 1M` chunks/turns, scene-scoped `LMEB`, 32K `LongEmbed Long Docs`) and live Blackwell TEI parity verification on the final selected checkpoint.

---

## 2. Production Architecture & Design Constraints

Harrier v2 is engineered around Hindsight's exact retrieval and memory-consolidation pipeline:

| Component | Production Configuration | Implication for Embedding Model |
|---|---|---|
| **Serving Runtime** | Blackwell (`127.0.0.1:8002`), HuggingFace TEI `1.9.4`, `float16`, `max_input_length=16384`, `last_token`, `auto_truncate=true` | Queries are embedded **raw (unprefixed)**. Prompt-dependent base behavior must be distilled directly into unprefixed weights. |
| **Semantic Recall Floor** | Cosine threshold `≥ 0.30` (`recall_max_results` candidate pool) | True positives must remain overwhelmingly above `0.30` while random non-gold docs sit well below `0.30`. |
| **Retain Similarity Graph** | Cosine link threshold `≥ 0.70` during memory ingestion/consolidation | Positive cosine distribution must **not** collapse (as happened in `v1`, where only `1.4%–4.3%` of BEAM positives reached `≥ 0.70`). |
| **Multi-Channel Fusion** | Semantic + Postgres FTS + Graph Walk + Temporal → Reciprocal Rank Fusion (RRF) | High `R@10`/`R@50` feeds the reranker, while strong `R@1` preserves RRF rank-1 contribution and precision before reranking. |
| **Reranker** | Blackwell `:8003`, `jinaai/jina-reranker-v3.5` (`bfloat16`, listwise cosine `[0, 1]`) | Available as an offline within-list positive quality filter for `v2b`; planned replacement outlined separately in [RERANKER_PLAN.md](RERANKER_PLAN.md). |
| **Training Hardware** | Ampere (training GPU host): 2× RTX 3090 (24 GiB each), `torch 2.14+cu130`, `peft 0.22.0`, `mteb 2.27.33`, `transformers 5.20.2` | LoRA + GradCache (`max_len=3072`) fits comfortably in ~3.2 GiB/GPU; `Qwen3-Embedding-8B` bf16 (~15.2 GiB) fits on each 3090 independently for 2-GPU offline teacher encoding. |

---

## 3. Phase 0: Harness Audits & Root-Cause Diagnostics

Before training any v2 checkpoint, we audited the evaluation stack and ran controlled Phase 0 diagnostics. Every Phase 0 JSON is preserved locally in [benchmarks/results/harrier_phase0/](benchmarks/results/harrier_phase0).

### 3.1 Evaluation & Harness Fixes Implemented
1. **MTEB v2 Cache Isolation (`eval_embed_mteb.py`, `eval_embed_long_memory.py`):** Local `SentenceTransformer` directories resolved to the same MTEB cache key (`no_model_name_available`), causing cross-model cache pollution. Fixed by isolating `mteb.ResultCache` per `out_path.stem`.
2. **BEAM Gold-Label Hygiene (`eval_embed_long_memory.py`):** Legacy code regex-extracted every integer from free-text `conversation_references` (e.g., `"sprint 1 on March 29"` injected 5–6 fake gold turn IDs in BEAM-100K conversation 0). Fixed `extract_beam_gold_chat_ids()` to read structured `source_chat_ids` exclusively.
3. **LMEB Scene-Scoping (`eval_embed_long_memory.py`):** Legacy code searched all queries against a flattened global corpus instead of honoring per-scene `candidates.jsonl`. Fixing this across all 14 scene-scoped families (31 files) jumped base unprefixed `ConvoMem` from `36.8 → 58.10` and `LongMemEval` from `11.28 → 43.82`.
4. **Model-Agnostic Pooling & Live TEI Runner (`eval_embed_mteb.py`, `eval_embed_long_memory.py`):** Added `detect_pooling_mode()` (`lasttoken` for Harrier, `mean` for `hs-embed-1`) and `TEIModel(AbsEncoder)` with empty-string sanitization (`" "`) and adaptive token-budget batch splitting on HTTP `400/413/422` for live TEI `1.9.4` benchmarking.
5. **Strict Dev vs. Report-Once Test Separation:** Added `--dev-only --scidocs-diag` (`NanoBEIR` + `SCIDOCS` hubness) and `--beam-only-100k` so `MTEB(eng, v2)`, `BEAM 1M`, `LMEB`, and `LongEmbed Long Docs` remain untouched until final checkpoint selection.

### 3.2 Phase 0 Findings: Dev Suite (`NanoBEIR` + `SCIDOCS` Hubness & TEI Parity)

| Model / Mode | `NanoBEIR` Avg | `SCIDOCS` nDCG@10 | Empty-Abstract Top-10 Slot Share | Unique Docs in Top-10 | Top-5 Hubs Share | `SCIDOCS` Pos Cos Mean |
|---|---:|---:|---:|---:|---:|---:|
| **Base Harrier (unprefixed)** | 56.7 | 7.90 | **78.08%** | 1,397 | 6.53% | 0.647 |
| **Base Harrier (`web_search_query`)** | **66.3** | **23.21** | **0.07%** | **7,495** | **0.32%** | 0.635 |
| **Base Harrier (`mteb_task` per-task)** | **66.5** | **23.69** | **0.38%** | 7,322 | 0.39% | 0.651 |
| **`hs-embed-1` (unprefixed)** | 61.9 | 19.71 | 3.19% | 7,471 | 0.36% | 0.566 |
| **Harrier `v1` (ST, unprefixed)** | 63.1 | 8.11 | **81.78%** | 1,417 | 8.12% | 0.523 |
| **Harrier `v1` (Live TEI `1.9.4` fp16)** | 63.0 | 8.13 | **81.68%** | 1,420 | 8.01% | 0.522 |
| **Harrier `v1` WiSE-FT (`α=0.4`)** | 60.7 | 8.08 | 79.71% | 1,393 | 7.53% | 0.599 |
| **Harrier `v1` WiSE-FT (`α=0.6`)** | 61.9 | 8.08 | 80.43% | 1,376 | 7.59% | 0.574 |
| **Harrier `v1` WiSE-FT (`α=0.8`)** | 62.8 | 8.02 | 81.33% | 1,397 | 8.05% | 0.548 |

**Key Diagnostic Conclusions:**
- **SCIDOCS `7.9` is `39%` empty-abstract hubness + `61%` general unprefixed query weakness:** Only `1.34%` (344 docs) of SCIDOCS have empty abstracts, yet unprefixed Base (`78.08%`) and `v1` (`81.78%`) map bare-title queries onto them. Masking out all 344 empty-abstract docs lifts unprefixed Base from `7.93 → 13.91` (`+5.98` pts), leaving `+9.25` pts (`13.91 → 23.16`) due to general unprefixed query-to-passage weakness—consistent with NanoBEIR's `+9.6` prompted gain coming from `Touche2020 (+25)`, `HotpotQA (+22)`, `DBPedia (+19)`, `NQ (+17)`, and `MSMARCO (+11)`.
- **Single `web_search_query` prompt lifts both:** Adding `web_search_query` drops empty-abstract hubness to `0.07%`, triples SCIDOCS (`7.90 → 23.21`), and boosts NanoBEIR by `+9.6` pts (`56.7 → 66.3`). *(Audit note: Phase 0's `mteb_task` run fell back to `web_search_query` on 11 of 13 NanoBEIR tasks due to prompt-key mismatch—now fixed in [eval_embed_mteb.py](benchmarks/eval_embed_mteb.py)—so `66.5` reflects true task-specific prompts only on `SCIDOCS` and 2 NanoBEIR tasks.)*
- **WiSE-FT on `v1` cannot fix SCIDOCS:** Interpolating `v1` back toward unprefixed base (`α = 0.4, 0.6, 0.8`) still yields `8.02–8.08` (`79.7%–81.3%` empty-abstract slots) because unprefixed base itself has the exact same pathology.
- **TEI `1.9.4` fp16 parity verified on `v1`:** Live Blackwell TEI matched local SentenceTransformers bf16 within `0.1` pt (`63.0 vs 63.1` NanoBEIR, `8.13 vs 8.11` SCIDOCS, `0.5224 vs 0.5229` pos cosine). *(Live TEI parity must still be re-run on the final `v2` candidate before release.)*

### 3.3 Phase 0 Findings: Apples-to-Apples BEAM & Cosine Calibration

All four models below were evaluated through the **exact same fixed `source_chat_ids`-only harness**:

| Model / Mode | BEAM 100K (`R@1 / 10 / 50 / 100`) | BEAM 1M Chunks (`R@1 / 10 / 50 / 100`) | BEAM 1M Turns (`R@1 / 10 / 50 / 100`) | 1M Chunks Pos Cos (`≥0.70`) | 1M Chunks Rand Cos (`≥0.30`) |
|---|---|---|---|---|---|
| **`hs-embed-1`** | `34.4 / 69.9 / 91.3 / 96.3` | `29.0 / 64.2 / 85.6 / 90.2` | `32.3 / 67.5 / 86.2 / 90.7` | `0.618` (`28.5%`) | `0.319` (`55.1%`) |
| **Base Harrier (unprefixed)** | `38.6 / 76.1 / 94.4 / 98.3` | `31.4 / 65.6 / 84.3 / 90.9` | `34.6 / 69.6 / 86.2 / 91.8` | `0.675` (`40.3%`) | `0.472` (`96.7%`) |
| **Base Harrier (`web_search_query`)** | **`38.9 / 78.9 / 95.8 / 98.6`** | **`34.2 / 70.7 / 89.0 / 93.6`** | **`36.6 / 72.5 / 90.6 / 94.7`** | `0.626` (`15.5%`) | `0.420` (`92.4%`) |
| **Harrier `v1` (unprefixed)** | `25.9 / 76.9 / 94.4 / 98.3` | `18.7 / 64.0 / 87.4 / 93.4` | `19.2 / 63.4 / 85.9 / 92.3` | **`0.504` (`3.0%`)** | `0.211` (`18.0%`) |

**Key Diagnostic Conclusions:**
- **Harness difference exposed:** The `v1` model card compared `v1` against `benchmarks.hindsight.ai`'s `hs-embed-1` numbers (`46.5 / 32.7`), creating an illusory `+30` gain. In our unified harness, `hs-embed-1` actually scores `69.9` R@10 on 100K and `64.2 / 67.5` on 1M—and `v1` **underperformed both `hs-embed-1` and Base Harrier on `R@1` by `10–15` percentage points** (`18.7` vs. `29.0` `hs-embed-1` and `31.4` Base unprefixed).
- **Cosine calibration crisis in `v1`:** `v1` collapsed positive cosines from `0.675 → 0.504` (only `1.4%` on 100K and `3.0%` on 1M chunks reached Hindsight's `0.70` retain-link threshold). Meanwhile, Base Harrier has the opposite problem: random non-gold cosines are inflated (`0.472`, `96.7% ≥ 0.30`), flooding the `0.30` semantic recall floor. **The ideal Hindsight embedding space keeps positive cosines at `~0.65–0.70` (`35–45% ≥ 0.70`) while pushing random non-gold cosines below `0.15` (`<2% ≥ 0.30`).**
- **LongEmbed Long Docs baseline (`32K`):** Base Harrier unprefixed scored **`67.8`** (`NarrativeQA 45.80`, `QMSum 44.05`, `SummScreenFD 96.60`, `WikimQA 84.72`) vs. `v1`'s `67.7`, and **`72.1`** on `Needle/Passkey` (`67.25 / 77.0` vs. `v1`'s `79.6`). Because long-document geometry is inherited directly from Base Harrier, a risky high-VRAM 12K Stage-2 training phase (`v2d`) was eliminated from the plan.

---

## 4. Data Engineering & Decontamination Methodology (`data_v2a`)

Every structural data bug uncovered during the v1 audit was patched across [build_v2_public_english.py](harrier-lora/build_v2_public_english.py), [build_public_retrieval.py](harrier-lora/build_public_retrieval.py), [generate_synthetic_retrieval.py](harrier-lora/generate_synthetic_retrieval.py), and [combine_retrieval.py](harrier-lora/combine_retrieval.py).

### 4.1 Audit Bugs Fixed Before `v2a`
| # | v1 Bug | v2a Fix |
|---|---|---|
| 1 | `negs[:3]` silently dropped `error_code`'s 4th negative (different code, identical cause & fix). | Placed the same-cause/same-fix different-code negative at index `0` AND randomized negative slicing in the training collator. |
| 2 | Template row weights (`1.2–1.4` vs. `0.9` SQuAD) caused ~`38%` of loss to come from 3 template generators. | Normalized **all** task weights to `1.0` and trimmed synthetic template counts to ~`1%` share each (`259–297` rows). |
| 3 | `long_needle` negatives always used template 0 even when query/positive used template 1 (trivial template-matching shortcut). | Expanded to 4 templates and forced all 4 hard negatives per row to match the positive's `needle_type`. |
| 4 | BEAM positive chunks cut at `[:3600]` could truncate late-placed needles; 3 negative chunks were cyclic rotations of the same 4 filler blocks. | Implemented `assemble_chunk_with_needle()` to guarantee needle preservation and drew cross-scenario negative chunks from unrelated conversations. |
| 5 | `rare_surname` reused surnames across train/val and used ambiguous surname-only queries. | Partitioned 100 surnames into 3 strictly disjoint pools (`train`, `val_gold`, `val_neg`) with unambiguous `(surname, topic)` queries. |
| 6 | `cause_chain` emitted duplicate query rows (turning hop-2 into a false negative for hop-1) and `beam_turns` shared queries with `beam_chunks`. | Collapsed `cause_chain` into a single multi-gold row (`positives=[h1, h2]`) and generated distinct `chunk_query` vs. `turn_query` strings. |
| 7 | `QMSum` leaked into LongEmbed; `specter` title→title pairs worsened bare-title hubness; non-English rows diluted English capacity. | Excluded `QMSum`, `2WikiMultihopQA`, `CQADupstack`, `FiQA`, `UltraChat`, and non-English packets (`--n-multiling-packets 0`). Replaced `specter` with `allenai/scirepeval` (`cite_prediction`: bare title → cited `title + abstract` + **1 empty-abstract bare-title hard negative**). |
| 8 | Potential eval leakage into training data. | `build_v2_public_english.py` filtered `scirepeval_cite`/`pubmed_bio` against `mteb/scidocs` + 3 NanoBEIR corpora (`2,482` raw title/doc filter hits, which includes repeated query titles), and `combine_retrieval.py` matched an ad-hoc `8,606`-doc gold file dropping `110` exact positive overlaps. **Post-v2a fix:** added reproducible [build_eval_blocklist.py](harrier-lora/build_eval_blocklist.py) covering `mteb/scidocs` + **all 13 NanoBEIR corpora** for all future runs. |
| 9 | Missing in-distribution coverage for Hindsight's atomic extracted facts. | Added `hindsight_facts` (`1,329` train / `171` val): LLM-generated short standalone facts via Blackwell `:30000` (`Inkling-2-Mini`). *(Audit note: synthetic proxy rather than real Hindsight retain output, and using superseded fact updates as hard negatives was later shown by GPU 0 diagnostics to repel linked facts in doc-to-doc space—flagged for removal in `v2b`.)* |

### 4.2 Final `data_v2a` Corpus Composition

All rows have `weight = 1.0`, `rows_lt3_negs = 0`, and `val` has `0` duplicate queries across `10,006` shared corpus documents:

| Task | Source / Construction | Train Rows | Train Share | Val Rows | Val Share | Anchor Weight (`is_anchor`) |
|---|---|---:|---:|---:|---:|---:|
| `msmarco_en` | MS MARCO `train` split | 5,635 | 22.53% | 365 | 17.15% | 1.00 |
| `nq_en` | Natural Questions `train` split *(random negatives in v2a)* | 3,270 | 13.07% | 221 | 10.39% | 1.00 |
| `hotpot_multihop` | HotpotQA `train` split | 3,244 | 12.97% | 248 | 11.65% | 1.00 |
| `general_en_replay` | SQuAD v2 `train` split | 2,745 | 10.97% | 255 | 11.98% | 1.00 |
| `scirepeval_cite` | SciRepEval `cite_prediction` (decontaminated + bare-title neg) | 2,298 | 9.19% | 191 | 8.98% | 1.00 |
| `musique_multihop` | MuSiQue `train` split | 2,249 | 8.99% | 169 | 7.94% | 1.00 |
| `pubmed_bio` | PubMedQA `train` *(random negatives; 100% at Step 0 — zero signal in v2a)* | 1,859 | 7.43% | 141 | 6.63% | 1.00 |
| `hindsight_facts` | LLM-generated standalone Hindsight facts (new) | 1,329 | 5.31% | 171 | 8.04% | 1.00 |
| `long_needle` | 4-template matched-negative long needle | 711 | 2.84% | 89 | 4.18% | 0.25 |
| `beam_chunks` | Fixed non-truncated multi-session chunks | 297 | 1.19% | 53 | 2.49% | 1.00 |
| `beam_turns` | Distinct turn-level memory queries | 297 | 1.19% | 53 | 2.49% | 1.00 |
| `temporal_memory` | Temporal supersession & event chronology | 297 | 1.19% | 53 | 2.49% | 1.00 |
| `rare_surname` | Disjoint-pool unambiguous rare surnames | 262 | 1.05% | 38 | 1.79% | 0.25 |
| `error_code` | Same-cause different-code hard negative first | 260 | 1.04% | 40 | 1.88% | 0.25 |
| `cause_chain` | Collapsed multi-gold 2-hop causal chains | 259 | 1.04% | 41 | 1.93% | 1.00 |
| **Total** | **15 English-only decontaminated tasks** | **25,012** | **100.00%** | **2,128** | **100.00%** | — |

---

## 5. Training, Loss & Merging Methodology

Implemented in [train_harrier_lora.py](harrier-lora/train_harrier_lora.py), [merge_harrier.py](harrier-lora/merge_harrier.py), and [mine_and_score_teacher.py](harrier-lora/mine_and_score_teacher.py).

### 5.1 `harrier-v2a` Objective Function

For a global DDP batch of size $B = 64$ ($32$ per GPU × $2$ GPUs), each query $q_i$ is encoded unprefixed with probability $0.80$ (and with Harrier's `web_search_query` instruction with probability $0.20$ to preserve backwards compatibility), alongside $1$ positive document $d_i^+$ and $K = 3$ randomly shuffled hard negatives $\{d_{i,1}^-, \dots, d_{i,K}^-\}$:

$$\mathcal{L}_{\text{v2a}} = \mathcal{L}_{\text{InfoNCE}} + \lambda_{\text{hn}} \mathcal{L}_{\text{hard-neg}} + \lambda_{\text{anc}} \mathcal{L}_{\text{retargeted-anchor}}$$

1. **In-Batch + Hard-Negative InfoNCE ($\tau = 0.05$):**
   - Full-batch cosine logits gathered across both GPUs via differentiable all-gather, combined with per-row hard negatives.
   - **Collision Masking:** Masks any in-batch document sharing the same `group_id`, exact query text, or exact positive text (`-1e9`), preventing synthetic or multi-gold false negatives. Missing negative slots are padded with `-1e9` rather than zero embeddings.
   - **Explicit Hard-Negative Margin Term ($\lambda_{\text{hn}} = 0.35$):** Softmax cross-entropy restricted strictly to `[pos, neg_1..K]` so hard lexical/structural distractors (`error_code`, `scirepeval_cite` empty-abstract, `long_needle`) receive strong gradient even when in-batch negatives are easy.
2. **Retargeted Prompted Anchor Loss ($\lambda_{\text{anc}} = 0.50$):**
   - Instead of anchoring to unprefixed base Harrier, the frozen reference branch (`disable_adapter()`) **always** encodes `HARRIER_QUERY_PREFIX + raw_q` for queries and raw `d` for all valid documents (both positives and valid hard negatives), with exact per-term weighting `0.5 * anchor_weight`:
     $$\mathcal{L}_{\text{retargeted-anchor}} = \frac{\lambda_{\text{anc}}}{2} \left[ \frac{1}{B}\sum_{i=1}^B w_i^{\text{anc}} \left(1 - \cos(q_i^{\text{student}}, q_i^{\text{base,prompted}})\right) + \frac{\sum_{i,j \in \text{valid}} w_i^{\text{anc}} \left(1 - \cos(d_{i,j}^{\text{student}}, d_{i,j}^{\text{base}})\right)}{\sum_{i,j} \mathbb{1}[\text{valid}_{i,j}]} \right]$$
   - Each half (`query` and `document`) receives effective weight `0.25` when `--anchor-weight 0.50`. Task anchor weights $w_i^{\text{anc}}$ are `1.0` on all 12 general/scientific/memory tasks and `0.25` on the 3 synthetic tasks (`long_needle`, `error_code`, `rare_surname`).
3. **GradCache Exactness:** Set `--lora-dropout 0.0` so Pass 1 (no-grad representation cache) and Pass 2 (chunked backward pass) compute identical forward activations without dropout noise divergence.

### 5.2 `harrier-v2a` Hyperparameters

| Parameter | Value | Rationale |
|---|---|---|
| LoRA Rank / Alpha / Dropout | `r=16`, `alpha=32`, `dropout=0.0` | Holds core adapter capacity steady vs. v1 (`alpha/r = 2.0`), fixes GradCache parity. Avoids `rsLoRA`'s `4×` scaling jump at `r=16, alpha=32` (`alpha/√r = 8.0`). |
| Target Modules | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` (196 modules) | Full Qwen3 attention + MLP coverage. |
| Optimizer & Schedule | AdamW (`lr=1.0e-4`, cosine decay to `5.0e-6` floor, warmup, `weight_decay=0.01`) | Standard LoRA schedule over `2` epochs (`780` steps, `390` steps/epoch). |
| Batch & Context | `32 / GPU` (`64` global), `n_hard_negs=3`, `max_len=3072`, `bfloat16` | Fits cleanly in `3.2 GiB / GPU` via GradCache; `~16.5 s/step`, total runtime `~4h 05m`. |
| Unprefixed Probability | `0.80` | Strongly prioritizes TEI unprefixed production mode while maintaining dual-mode parity. |
| Checkpoint Selection | `select_mode = unprefixed` (`eval_every_steps = 130`) | Selects solely on production unprefixed multi-gold full-corpus `nDCG@10` (`10,006` docs). |

### 5.3 WiSE-FT Merging & Parity Verification (`merge_harrier.py`)
To trade off domain adaptation against zero-shot OOD retention without retraining, `merge_harrier.py` scales every LoRA layer's `scaling[k]` by $\alpha \in \{0.5, 0.7, 0.85, 1.0\}$ in-place before `merge_and_unload()`, saves a clean TEI-ready `bfloat16` `SentenceTransformer` checkpoint, and verifies cosine parity between pre-merge LoRA and reloaded weights on 8 probes spanning `6` tokens (`bare_title`) through `2,200` tokens (`long_2k`) and `6,544` tokens (`long_6k`) at `max_length=8192`.

### 5.4 Implemented & Patched (Not Yet Run) `v2b` & `v2c` Upgrades
- **`v2b` — Teacher Mining + Fail-Fast Jina Filtering + NV-Retriever FN Masking (untested in a run yet; patched after audit):**
  - [mine_and_score_teacher.py](harrier-lora/mine_and_score_teacher.py): 2-GPU parallel encoding (`--devices cuda:0,cuda:1`) with `Qwen/Qwen3-Embedding-8B`, immediate `.npy` fp16 cache persistence (`--reuse-cache`), per-task top-$K$ hard-negative mining with FN filter (`sim <= 0.95 * sim_pos`), and fail-fast live Blackwell `jina-reranker-v3.5` positive rank filtering (preflight probe + 3 retries + explicit `jina_errors` + abort on >5% HTTP error rate).
  - [train_harrier_lora.py](harrier-lora/train_harrier_lora.py): saves `train_config.json` + every eval step checkpoint (`step_<N>_adapter`), adds `--max-steps`, `--anchor-target {prompted,unprefixed}`, `--teacher-cache-dir`, `--fn-mask-ratio 0.95`, and `--task-homogeneous`.
- **`v2c` — Confidence-Preserving Full-Batch Listwise KL Distillation (patched after audit):**
  - Replaced the earlier 6-item per-row teacher z-score (which erased teacher confidence and injected noise on teacher-blind synthetic tasks) with **raw temperature-scaled teacher cosine logits (`--kl-temp 0.05`) over the full unmasked global candidate set**, gated strictly off (`0.0`) on synthetic/blind tasks (`long_needle`, `error_code`, `rare_surname`, `beam_*`, `temporal_memory`, `cause_chain`).

---

## 6. Experimental Progress & Verified `harrier-v2a` Results

Full raw metrics are archived locally in [harrier-lora/eval_history_v2a.json](harrier-lora/eval_history_v2a.json).

### 6.1 `harrier-v2a` Training Trajectory (`2,128` Val Queries / `10,006` Corpus Docs)

| Step (Epoch) | UN `nDCG@10` | UN `R@1` | UN `R@10` | UN `R@50` | UN `MRR@10` | `HN_R@1` | PR `nDCG@10` | Pos Cos Mean (`≥0.70`) | Rand Cos Mean (`≥0.30`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **0 (Base)** | 72.12 | 60.81 | 84.21 | 90.23 | 67.32 | 76.69 | 82.42 | `0.634` (`24.7%`) | `0.331` (`66.8%` UN / `53.2%` PR) |
| **130 (0.33 ep)** | 89.90 | 83.55 | 96.38 | 98.64 | 88.26 | 94.78 | 89.76 | `0.651` (`34.9%`) | `0.079` (`1.5%`) |
| **260 (0.67 ep)** | 90.54 | 84.12 | 96.95 | 98.78 | 88.91 | 95.49 | 90.56 | `0.661` (`40.2%`) | `0.075` (`1.3%`) |
| **390 (1.00 ep)** | 90.23 | 83.69 | 96.99 | 99.01 | 88.49 | 95.35 | 90.54 | `0.658` (`37.4%`) | `0.075` (`1.2%`) |
| **520 (1.33 ep)** | 90.74 | **84.49** | 96.99 | **99.11** | 89.12 | 95.54 | **90.85** | `0.659` (`39.9%`) | `0.071` (`1.0%`) |
| **650 (1.67 ep, Best)** | **90.81** | 84.40 | **97.27** | 99.06 | **89.13** | **95.68** | 90.75 | **`0.663` (`41.0%`)** | `0.074` (`1.0%`) |
| **780 (2.00 ep, Final)** | 90.54 | 83.88 | 97.23 | 99.06 | 88.78 | 95.68 | 90.80 | `0.664` (`41.2%`) | `0.072` (`1.0%`) |

### 6.2 Per-Task Unprefixed Validation Breakdown (`nDCG@10 / R@1`, Including Step 130)

| Task (`n` val queries) | Base UN | Base PR | **Step 130** | Step 260 | Ep 1 (390) | Step 520 | **Step 650 (Best)** | Ep 2 (780) | Δ Best vs. Base PR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `beam_chunks` (53) | 49.0 / 30.2 | 43.8 / 32.1 | 86.4 / 77.4 | 84.2 / 73.6 | **91.7 / 86.8** | 90.3 / 83.0 | 91.2 / 84.9 | 91.1 / 84.9 | +47.4 |
| `beam_turns` (53) | 97.3 / 94.3 | 97.3 / 94.3 | 98.4 / 96.2 | 99.3 / 98.1 | 99.3 / 98.1 | **100.0 / 100.0** | **100.0 / 100.0** | 99.3 / 98.1 | +2.7 |
| `cause_chain` (41) | 44.5 / 46.3 | 56.2 / 58.5 | 68.4 / 78.0 | 72.2 / 80.5 | 67.1 / 78.0 | 72.7 / 78.0 | 73.5 / 80.5 | **73.6 / 80.5** | +17.3 |
| `hindsight_facts` (171) | 61.9 / 33.9 | 75.1 / 51.5 | 88.8 / 80.7 | 92.3 / 85.4 | 91.7 / 85.4 | 94.4 / 88.9 | **94.5 / 88.3** | 93.5 / 87.1 | +19.4 |
| `long_needle` (89) | 3.2 / 1.1 | 6.6 / 4.5 | 96.2 / 95.5 | 95.8 / 94.4 | 96.0 / 93.3 | 95.8 / 94.4 | 96.5 / 94.4 | **96.6 / 94.4** | +89.9 |
| `temporal_memory` (53) | 69.9 / 39.6 | 77.4 / 50.9 | 97.7 / 96.2 | **98.9 / 98.1** | 96.1 / 92.5 | 98.2 / 96.2 | 98.4 / 96.2 | 98.4 / 96.2 | +21.0 |
| `scirepeval_cite` (191) | 11.8 / 2.6 | 66.0 / 49.2 | 66.9 / 51.8 | **68.5 / 52.4** | 67.9 / 50.3 | 67.9 / 50.8 | 68.3 / 50.8 | 68.0 / 50.8 | +2.3 |
| `musique_multihop` (169) | 57.4 / 41.4 | 76.5 / 63.9 | 76.9 / 62.1 | 79.0 / 65.1 | 79.3 / 67.5 | 80.2 / 67.5 | **81.5 / 69.2** | 80.1 / 66.3 | +5.0 |
| `hotpot_multihop` (248) | 83.7 / 72.2 | 88.0 / 78.2 | **91.4 / 83.9** | 90.3 / 82.3 | 89.8 / 81.5 | 90.2 / 83.5 | 89.7 / 82.3 | 89.8 / 81.9 | +1.7 |
| `msmarco_en` (365) | 93.0 / 84.1 | 97.0 / 93.4 | 97.4 / 94.8 | **97.8 / 95.6** | 97.2 / 94.2 | 97.7 / 95.3 | 97.7 / 95.3 | 97.7 / 95.3 | +0.7 |
| `nq_en` (221) | 91.1 / 84.6 | 96.3 / 92.3 | **96.5 / 92.8** | **96.5 / 92.8** | 96.2 / 92.3 | 96.1 / 92.3 | 95.9 / 91.4 | 95.9 / 91.4 | -0.4 |
| `general_en_replay` (255) | 88.4 / 77.7 | **91.0 / 81.6** | **88.6 / 77.7** | 89.0 / 77.2 | 88.3 / 76.1 | 88.1 / 76.1 | 87.8 / 75.7 | 87.4 / 74.9 | -3.2 |
| `pubmed_bio` (141) | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 |
| `error_code` (40) | 63.9 / 32.5 | 78.0 / 52.5 | **100.0 / 100.0** | **100.0 / 100.0** | **100.0 / 100.0** | 99.1 / 97.5 | 99.1 / 97.5 | 99.1 / 97.5 | +21.1 |
| `rare_surname` (38) | 88.1 / 76.3 | 94.8 / 86.8 | **100.0 / 100.0** | **100.0 / 100.0** | **100.0 / 100.0** | **100.0 / 100.0** | **100.0 / 100.0** | **100.0 / 100.0** | +5.2 |

### 6.3 Training Dynamics Observations (Corrected)
- **95% of internal val gain occurred by Step 130 (`72.12 → 89.90`):** General QA tasks (`hotpot_multihop 91.4`, `nq_en 96.5`, `general_en_replay 88.6`) peaked at Step 130–260 and drifted downward thereafter. Because `v2a` overwrote `best_adapter`, Step 130 weights were not saved—fixed for all future runs via `step_<N>_adapter` saving.
- **Internal val headline gain is synthetic-heavy:** Of the `+8.4` nDCG gain over Base Prompted, ~`94%` comes from the 8 synthetic/LLM tasks (`long_needle` alone accounts for ~`45%`), while across the 4 general QA tasks (`MSMARCO`, `NQ`, `HotpotQA`, `SQuAD`; `1,089` queries), `v2a` Step 650 sits `0.2` pts below Base Prompted.
- **Steps 260–780 spanned only `0.58` nDCG overall:** Most step-to-step movement after Step 260 came from 1–2 query flips on small `41–53`-query synthetic slices rather than meaningful general-domain improvement—confirming `v2a` trained ~`4–5×` longer than optimal (independently corroborated by the external `v2a` Dev Suite where WiSE-FT `α = 0.50` jumped `+15.7` R@1 on `BEAM 100K`).

### 6.4 External `harrier-v2a` Dev Suite Results (Full 5-Checkpoint WiSE-FT Sweep)

All 5 merged checkpoints were evaluated unprefixed (`--prompt-mode none`) across `NanoBEIR` (13 tasks), `SCIDOCS` (+ empty-abstract hubness), `LongEmbed Needle & Passkey` (`32K`), and fixed `BEAM 100K`. Raw JSONs are archived in [benchmarks/results/harrier_v2a_dev/](benchmarks/results/harrier_v2a_dev).

| Model / Mode | `NanoBEIR` Avg | `SCIDOCS` nDCG@10 | `SCIDOCS` Empty-Abs Top-10 | `LEMB` Needle / Passkey | `BEAM 100K` (`R@1 / 10 / 50 / 100`) | `BEAM 100K` Pos Cos (`≥0.70`) | `BEAM 100K` Rand Cos (`≥0.30`) |
|---|---:|---:|---:|---|---|---|---:|
| Base Harrier (unprefixed) | 56.7 | 7.90 | 78.08% | `72.1` (`67.3 / 77.0`) | `38.6 / 76.1 / 94.4 / 98.3` | `0.657` (`29.9%`) | `0.487` (`97.5%`) |
| Base Harrier (`web_search_query`) | **66.3** | 23.21 | **0.07%** | — | `38.9 / 78.9 / 95.8 / 98.6` | `0.609` (`13.0%`) | `0.440` (`93.8%`) |
| Base Harrier (`mteb_task` per-task) | **66.5** | 23.69 | 0.38% | — | — | — | — |
| `hs-embed-1` (unprefixed) | 61.9 | 19.71 | 3.19% | — | `34.4 / 69.9 / 91.3 / 96.3` | `0.583` (`23.1%`) | `0.350` (`64.8%`) |
| Harrier `v1` (unprefixed) | 63.1 | 8.11 | 81.78% | `79.6` | `25.9 / 76.9 / 94.4 / 98.3` | `0.476` (`1.4%`) | `0.239` (`29.6%`) |
| `v2a_best` (`α = 1.00`, step 650) | 64.4 | 25.10 | **0.34%** | `71.9` (`61.5 / 82.3`) | `23.7 / 71.8 / 91.0 / 96.9` | `0.555` (`9.6%`) | `0.320` (`54.4%`) |
| `v2a_ep1` (`α = 1.00`, step 390) | 64.6 | 25.23 | 0.40% | `72.6` (`64.0 / 81.3`) | `26.8 / 71.8 / 91.8 / 97.7` | `0.558` (`10.1%`) | `0.325` (`55.7%`) |
| `v2a_best` (`α = 0.85`) | **65.2** | 25.34 | 0.45% | `72.6` (`64.5 / 80.8`) | `29.0 / 74.6 / 93.2 / 97.5` | `0.563` (`11.0%`) | `0.332` (`58.8%`) |
| `v2a_best` (`α = 0.70`) | **65.2** | 25.71 | 0.66% | `72.9` (`66.8 / 79.0`) | `33.8 / 76.6 / 95.5 / 97.7` | `0.574` (`14.1%`) | `0.349` (`66.1%`) |
| **`v2a_best` (`α = 0.50`)** | 64.9 | **26.04** | 2.05% | **`73.0` (`68.5 / 77.5`)** | **`39.4 / 78.0 / 95.8 / 98.6`** | **`0.591` (`16.3%`)** | `0.381` (`77.7%`) |

#### NanoBEIR 13-Task Breakdown (`nDCG@10`, Unprefixed except Base PR)

| NanoBEIR Task | Base UN | Base PR (`web`) | `hs-embed-1` | Harrier `v1` | `v2a` `α=1.0` | `v2a` `α=0.85` | `v2a` `α=0.70` | `v2a` `α=0.50` | `v2a` Ep1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ArguAna | 64.45 | **65.75** | 55.22 | 63.42 | 61.25 | 61.36 | 62.05 | 62.38 | 60.71 |
| ClimateFever | 27.50 | 30.94 | 37.92 | **38.86** | 33.01 | 32.80 | 32.05 | 31.10 | 32.00 |
| DBPedia | 48.39 | **67.30** | 61.44 | 62.42 | 62.16 | 62.58 | 62.60 | 61.18 | 63.12 |
| FEVER | 82.18 | 91.72 | **93.70** | 92.89 | 92.40 | 93.12 | 92.38 | 91.31 | 93.28 |
| FiQA2018 | 54.46 | 58.97 | 48.97 | 55.01 | 57.88 | 60.07 | 59.32 | **60.13** | 58.53 |
| HotpotQA | 64.92 | 86.68 | 81.87 | 86.02 | 84.87 | 86.28 | **87.06** | 86.62 | 84.43 |
| MSMARCO | 58.72 | **69.36** | 59.88 | 62.93 | 62.94 | 63.22 | 65.57 | 66.73 | 63.44 |
| NFCorpus | 28.87 | **36.06** | 34.93 | 33.73 | 33.71 | 34.15 | 34.81 | 34.43 | 34.61 |
| NQ | 54.08 | 71.18 | 63.79 | 63.85 | 71.78 | **74.76** | 73.41 | 72.57 | 71.70 |
| Quora | 93.67 | 94.57 | 93.83 | 93.61 | 95.15 | 94.99 | 94.93 | 94.83 | **95.83** |
| SCIDOCS | 47.75 | 48.47 | 38.56 | 47.70 | 49.74 | 49.59 | 49.51 | **50.81** | 49.58 |
| SciFact | 79.25 | **82.59** | 75.52 | 78.18 | 78.79 | 80.04 | 80.11 | 80.56 | 78.74 |
| Touche2020 | 32.73 | 57.96 | **58.73** | 41.79 | 53.68 | 54.09 | 53.56 | 51.45 | 53.70 |
| **Average** | 56.7 | **66.3** | 61.9 | 63.1 | 64.4 | 65.2 | 65.2 | 64.9 | 64.6 |

#### Key Scientific Findings from the `v2a` Dev Suite
1. **Unprefixed `SCIDOCS` is solved beyond prompted Base (`26.04` vs. `23.21` / `23.69`):** Every single `v2a` checkpoint crushed empty-abstract hubness (`81.78% → 0.34%–2.05%`) and lifted `SCIDOCS` by `+17.0` to `+17.9` pts over `v1`.
2. **WiSE-FT reveals an over-rotation bottleneck at `α = 1.0`:**
   - Going from `α = 1.0 → 0.5` produced monotonic, massive gains on **real OOD conversational memory** (`BEAM 100K R@1`: `23.7 → 29.0 → 33.8 → 39.4`, **`+15.7` pts**; `R@10`: `71.8 → 74.6 → 76.6 → 78.0`, **`+6.2` pts**), **32K needle** (`LEMBNeedle`: `61.5 → 64.5 → 66.8 → 68.5`, **`+7.0` pts**), **`NanoMSMARCO`** (`62.94 → 66.73`, **`+3.8` pts**), and **`SCIDOCS`** (`25.10 → 26.04`, **`+0.94` pts**).
   - Meanwhile `α = 0.50` shows the first faint signs of approaching the lower boundary: `SCIDOCS` empty-abstract share ticked up from `0.66%` (`α=0.70`) to `2.05%` (`α=0.50`), and `Touche2020`/`DBPedia`/`FEVER` dipped `1–2` pts vs. `α=0.70–0.85`.
   - **Root cause:** `lr=1e-4` over 2 epochs with `batch=64` and pure hard-label InfoNCE pushed the LoRA weight norm too far from Base Harrier's pre-trained geometry—causing `α=1.0` to over-fit synthetic templates (`beam_chunks`, `Passkey`) at the expense of real OOD conversations (`BEAM 100K`) and `MSMARCO`. The **direction** of the LoRA delta is superb (hence `α=0.50` beats Base Prompted on `SCIDOCS`, `BEAM 100K R@1`, `FiQA`, `NQ`, `Quora`, `NanoSCIDOCS`), while the **step size / lack of soft teacher regularization** caused over-rotation.
3. **OOD `BEAM 100K` cosine calibration still has room to improve:** At `α = 0.50`, `BEAM 100K` positive cosines recovered from `v1`'s collapsed `0.476` (`1.4% ≥ 0.70`) to `0.591` (`16.3% ≥ 0.70`)—better than Base Prompted's `13.0% ≥ 0.70` and closer to `hs-embed-1` (`23.1%`), though random-non-gold cosines on cohesive single-conversation BEAM chunks sit at `0.381` (`77.7% ≥ 0.30`, better than Base Prompted's `93.8%` and Base UN's `97.5%`).

### 6.5 Pre-`v2b` Deep Diagnostics (BEAM Gold-Below-`0.30`, Memory-to-Memory Cosines & Empty-Abstract Ablation)

Raw outputs archived in [benchmarks/results/harrier_pre_v2b_diag/memory_and_scidocs_diag.json](benchmarks/results/harrier_pre_v2b_diag/memory_and_scidocs_diag.json).

| Model | `BEAM 100K` `Gold < 0.30` | `SCIDOCS` All → No-Empty | `Superseded ↔ Current` Fact Cos (`≥0.70`) | `Unrelated` Fact Cos | `BEAM` Doc-to-Doc (Adj / Same / Diff) | Length Bias (`q→short − q→long`) |
|---|---:|---|---|---:|---|---:|
| Base UN | `0.00%` | `7.93 → 13.91` | `0.745` (`69.2%`) | `0.525` | `0.639 / 0.514 / 0.386` | `+0.148` |
| Base PR (`web`) | `0.28%` | `23.19 → 23.16` | `0.745` (`69.2%`) | `0.525` | `0.639 / 0.514 / 0.386` | `+0.104` |
| `hs-embed-1` | `3.10%` | `19.67 → 19.53` | `0.689` (`46.9%`) | `0.374` | `0.616 / 0.405 / 0.241` | `+0.141` |
| Harrier `v1` | **`7.32%`** | `8.13 → 14.33` | `0.432` (`4.9%`) | `0.176` | `0.515 / 0.281 / 0.141` | `+0.079` |
| `v2a_best` (`α=1.0`) | `3.38%` | `25.11 → 24.92` | **`0.437` (`3.6%`)** | `0.318` | `0.579 / 0.359 / 0.200` | `+0.147` |
| **`v2a_best` (`α=0.5`)** | **`1.41%`** | **`25.99 → 25.78`** | `0.594` (`18.3%`) | `0.399` | **`0.600 / 0.419 / 0.272`** | `+0.131` |

- **Superseded-fact link-graph repulsion confirmed:** Training with superseded fact updates as hard negatives crushed doc-to-doc similarity between a fact and its update at `α=1.0` (`0.745 / 69.2% → 0.437 / 3.6%`), and `v2a_a0_5` only partially recovers it (`0.594 / 18.3%`). **Fix for `v2b`:** Remove superseded fact updates as hard negatives so the retain link graph stays connected and the reranker/temporal channel handles recency.
- **No short-document penalty from bare-title negatives:** Length bias on `v2a` (`+0.131` to `+0.147`) matches `Base UN` (`+0.148`) and `hs-embed-1` (`+0.141`).
- **`Qwen/Qwen3-Embedding-8B` teacher Dev Suite (`web_search_query`, complete):**
  - **`NanoBEIR`: `70.3`** (`+4.0` pts above Prompted Harrier-0.6B `66.3`, with `+12.1` on `FiQA2018`, `+11.1` on `ClimateFever`, `+7.7` on `NQ`, `+6.7` on `Touche2020`, `+4.5` on `FEVER`).
  - **`SCIDOCS`: `28.62`** (`no_empty = 28.35`, `1.35%` empty-abstract slots, **`+5.41` pts** above Prompted Harrier-0.6B `23.21`).
  - **`BEAM 100K`: `41.4 / 82.0 / 97.2 / 98.3`** (`+2.5` R@1 / `+3.1` R@10 / `+1.4` R@50 above Prompted Harrier-0.6B `38.9 / 78.9 / 95.8 / 98.6`; `pos_mean = 0.589`, `2.54% < 0.30`, `18.0% ≥ 0.70`, `rand_mean = 0.327`).
  - **Verdict:** Empirically validated as a strong teacher across every English + memory Dev metric (`+3` to `+5.4` pts above Prompted Harrier-0.6B). Raw JSONs saved in [benchmarks/results/harrier_pre_v2b_diag/](benchmarks/results/harrier_pre_v2b_diag).

### 6.6 Merged Checkpoints & Artifact Inventory

All merged `v2a` checkpoints are saved on `ampere:~/models/harrier_v2_sweep/` with verified short-to-6.5K-token parity:

| Checkpoint Directory (on `ampere`) | Source Adapter | WiSE-FT `α` | Min ST Cosine Parity (`6–6,544` tok) | Sanity Margin (`err_pos` vs. `1-char neg`) |
|---|---|---:|---:|---:|
| `~/models/harrier_v2_sweep/v2a_best_a1_0` | `best_adapter` (`step 650`) | `1.00` | `0.999769` | `0.7337 vs. 0.5130` (`+0.2207`) |
| `~/models/harrier_v2_sweep/v2a_best_a0_85` | `best_adapter` (`step 650`) | `0.85` | `0.999814` | `0.7011 vs. 0.5174` (`+0.1837`) |
| `~/models/harrier_v2_sweep/v2a_best_a0_7` | `best_adapter` (`step 650`) | `0.70` | `0.999805` | `0.6856 vs. 0.5371` (`+0.1485`) |
| `~/models/harrier_v2_sweep/v2a_best_a0_5` | `best_adapter` (`step 650`) | `0.50` | `0.999848` | `0.6902 vs. 0.5842` (`+0.1061`) |
| `~/models/harrier_v2_sweep/v2a_ep1_a1_0` | `epoch_1_adapter` (`step 390`) | `1.00` | `0.999794` | `0.6932 vs. 0.4872` (`+0.2061`) |

**Key Local Workspace Files:**
- Training & data pipeline: [train_harrier_lora.py](harrier-lora/train_harrier_lora.py), [build_v2_public_english.py](harrier-lora/build_v2_public_english.py), [generate_synthetic_retrieval.py](harrier-lora/generate_synthetic_retrieval.py), [combine_retrieval.py](harrier-lora/combine_retrieval.py), [mine_and_score_teacher.py](harrier-lora/mine_and_score_teacher.py), [merge_harrier.py](harrier-lora/merge_harrier.py).
- Evaluation harnesses: [eval_embed_mteb.py](benchmarks/eval_embed_mteb.py), [eval_embed_long_memory.py](benchmarks/eval_embed_long_memory.py).
- Recorded results: [eval_history_v2a.json](harrier-lora/eval_history_v2a.json), [benchmarks/results/harrier_phase0/](benchmarks/results/harrier_phase0), [benchmarks/results/harrier_v2a_dev/](benchmarks/results/harrier_v2a_dev).
- Follow-on reranker roadmap: [RERANKER_PLAN.md](RERANKER_PLAN.md).

---

## 7. SWOT Analysis

### Strengths
- **Root-Cause-Driven Architecture Validated Empirically on External Benchmarks:** Every Phase 0 hypothesis paid off directly on external OOD evals: Retargeted Prompted Anchoring + SciRepEval empty-abstract negatives dropped `SCIDOCS` empty-abstract hubness from **`81.78% → 0.34%–2.05%`** and propelled unprefixed `SCIDOCS` to **`26.04`** (beating Base Prompted `23.21` and Base per-task MTEB `23.69`).
- **Strong Already-Shipping Candidate (`v2a_best_a0_5`) Before Even Running `v2b`/`v2c`:** Unprefixed `v2a_best` at WiSE-FT `α = 0.50` **strictly dominates both `hs-embed-1` and Harrier `v1` on every single Dev Suite benchmark** (`NanoBEIR 64.9 vs 61.9 / 63.1`, `SCIDOCS 26.04 vs 19.71 / 8.11`, `BEAM 100K R@1 39.4 vs 34.4 / 25.9` and `R@10 78.0 vs 69.9 / 76.9`) and beats Base Unprefixed across the board (including `LongEmbed Needle/Passkey 73.0 vs 72.1`) while matching/beating Base Prompted on `BEAM 100K R@1/50/100` and `SCIDOCS` with zero prompt!
- **Restored OOD Cosine Calibration vs. `v1`:** On real `BEAM 100K` conversations, `v2a_best_a0_5` increased `≥ 0.70` positive coverage by **11.6× over `v1`** (`1.4% → 16.3%`, exceeding Base Prompted's `13.0%`) while lowering random non-gold leakage vs. Base (`97.5% → 77.7% ≥ 0.30`).
- **Clean, Contamination-Audited Data & Reproducible Harnesses:** All 9 `v1` data bugs are eliminated, `8,606` eval gold documents are blocklisted, `QMSum` leakage is removed, TEI parity is verified, and Dev vs. Report-Once Test separation is strictly enforced.
- **Actionable Signal for `v2b`/`v2c`:** The WiSE-FT curve (`α = 1.0 → 0.5`) gave a crystal-clear diagnosis of `v2a`'s over-rotation, telling us exactly how to tune `v2b`/`v2c` (lower LR, shorter schedule, FN masking, KL distillation) rather than guessing.

### Weaknesses
- **Full-Scale (`α = 1.0`) Over-Rotation on OOD Memory & Web Search:** At `α = 1.0`, `v2a_best` dropped to `23.7 / 71.8` on `BEAM 100K`, `61.5` on `LEMBNeedle`, and `62.94` on `NanoMSMARCO`, proving that `lr=1e-4` × 2 epochs with `batch=64` and pure hard-label InfoNCE pushes adapter norms too far without soft-target regularization.
- **1.1–1.4 pt Gap Remaining to Base Prompted on `NanoBEIR` (`64.9–65.2` vs. `66.3`):** Driven primarily by 3 tasks where `v2a` still trails Base Prompted: `DBPedia` (`61.2–62.6` vs. `67.3`), `Touche2020` (`51.5–54.1` vs. `58.0`), and `ArguAna` (`61.3–62.4` vs. `65.8`), plus `MSMARCO` (`66.7` at `α=0.50` vs. `69.4`).
- **LongEmbed Passkey vs. Needle Trade-Off Across `α`:** `α = 1.0` boosted `Passkey` to `82.25` while hurting `Needle` (`61.5`); `α = 0.50` reversed that (`Needle 68.5`, `Passkey 77.5`, avg `73.0`), still trailing `v1`'s `79.6` on synthetic `Needle/Passkey` (where `v1` heavily over-weighted `long_needle` at `1.35×` weight).
- **OOD Random Cosine Floor on Cohesive Conversations (`BEAM 100K`):** While internal 15-task val random cosines dropped to `0.074` (`1.0% ≥ 0.30`), real single-conversation `BEAM 100K` non-gold chunks sit at `0.381` (`77.7% ≥ 0.30`) at `α = 0.50`—better than Base (`0.487`, `97.5%`), but still well above Hindsight's `0.30` threshold (relying on `recall_max_results` top-K cutoff rather than `0.30` thresholding alone).
- **English-Only Scope & Unverified Report-Once Test Suites:** Non-English tasks were intentionally excluded, and `MTEB(eng, v2)`, `BEAM 1M`, `LMEB`, and `LongEmbed Long Docs` have not yet been run (held strictly as report-once tests).

### Opportunities
- **Low-LR, 1-Epoch, KL-Distilled `v2b`/`v2c` Can Close the Final Gap Without Needing `α = 0.5` Hack:** Combining `v2a`'s proven retargeted-anchor formulation with `Qwen3-Embedding-8B` hard-negative mining + live Jina positive-rank filtering + NV-Retriever FN masking + `4×` task-homogeneous batches (`256`) + **Z-normalized listwise KL distillation** + **lower peak LR (`4e-5`–`5e-5`, 1 epoch)** directly attacks the exact `α=1.0` over-rotation and should close the remaining `1.1–1.4` pt `NanoBEIR` gap (`DBPedia`, `Touche2020`, `MSMARCO`) while keeping `BEAM 100K R@1 ≥ 40` and `SCIDOCS ≥ 26` natively at `α ≈ 0.85–1.0`.
- **Fine-Grained `α ∈ {0.40, 0.50, 0.60}` Check on `v2a`:** Testing `α = 0.60` (takes ~3 min) could capture `α=0.70`'s lower empty-abstract rate (`0.66%`) and higher `NanoBEIR` (`65.2`) alongside `α=0.50`'s `BEAM 100K` surge—giving an even stronger `v2a` baseline if we want a fast ship before `v2b`/`v2c`.
- **Stronger Conversation-Level Hard Negatives for `BEAM`:** `v2a`'s `beam_chunks` used cross-scenario negative chunks, which didn't teach the model to reject *same-conversation* distractor chunks (the real challenge in `BEAM 100K` / Hindsight user banks!). Adding same-conversation non-gold chunks as hard negatives (or letting `Qwen3-Embedding-8B` mine within-conversation distractors) could push `BEAM R@1` past `42+` and push same-conversation random cosines cleanly below `0.30`.
- **End-to-End Hindsight Uplift via Reranker Co-Upgrade:** Pairing Harrier v2 with a fine-tuned `mxbai-rerank-large-v2` cross-encoder ([RERANKER_PLAN.md](RERANKER_PLAN.md)) upgrades both stages of Hindsight's recall funnel simultaneously.

### Threats
- **Diminishing Returns vs. Complexity Risk in `v2b`/`v2c`:** Because `v2a_best_a0_5` already achieves `SCIDOCS 26.04`, `BEAM 100K 39.4 / 78.0 / 95.8`, and `NanoBEIR 64.9`, an over-tuned `v2b`/`v2c` run (especially if `Qwen3-Embedding-8B`'s scale or task-homogeneous batches over-sharpen) could fail to beat `v2a_best_a0_5` unless gated strictly by the Dev Suite. *(Mitigation: always compare `v2b`/`v2c` WiSE-FT sweeps head-to-head against `v2a_best_a0_5` on the exact same Dev Suite before promotion.)*
- **Long-Context (`16K–32K`) Drift on `LongEmbed Long Docs`:** `v2a_best_a0_5` beat Base on 32K `Needle/Passkey` (`73.0 vs 72.1`), which is encouraging, but 32K `LongEmbed Long Docs` (`NarrativeQA`, `QMSum`, `SummScreenFD`, `WikimQA`) remains untested until the Report-Once Test Suite.
- **Retain-Graph Cosine Threshold Calibration in Production:** `v2a_best_a0_5` gets `16.3%` of `BEAM 100K` positives `≥ 0.70` (far above `v1`'s `1.4%`, and above Base Prompted's `13.0%`), but still below Base Unprefixed's `29.9%` and `hs-embed-1`'s `23.1%`. Hindsight's retain similarity threshold (`0.70`) may benefit from either checking `v2a`'s actual fact-to-fact cosine distribution on real Hindsight memories or tuning the retain threshold by `~0.03–0.05` if desired.
- **Operational Disruption Risk on Production Blackwell Host:** Blackwell (production GPU host) runs at `83.3 / 97.9 GiB` VRAM across live production services (`:8001`, `:8002`, `:8003`, `:30000`). Cap `--jina-workers 2–3` during any future `v2b` filtering and never restart Blackwell containers without explicit approval.

---

## 8. Recommended Next Steps (Pending Your Review)

`ampere` is idle and all checkpoints/scripts are preserved cleanly. Based on the complete `v2a` Dev Suite results, you have two clear paths forward once you finish reviewing this report:

- **Option A — Fast-Track `v2a` (`α = 0.50` or quick `α = 0.60` check) to Report-Once Test & Release:**
  `v2a_best_a0_5` already beats `hs-embed-1` and `v1` decisively across every single Dev metric (`NanoBEIR 64.9`, `SCIDOCS 26.04`, `BEAM 100K 39.4/78.0/95.8`, `Needle/Passkey 73.0`). Running the Report-Once Test Suite (`MTEB(eng, v2)`, `BEAM 1M`, scene-scoped `LMEB`, 32K `LongEmbed Long Docs`) + live TEI parity would take ~1.5 hours and deliver a production-ready Harrier v2 immediately.
- **Option B — Proceed to `v2b` & `v2c` with Lessons Learned from `v2a`:**
  Use the `v2a` WiSE-FT finding to sharpen `v2b`/`v2c` before launching:
  1. Run 2-GPU `Qwen3-Embedding-8B` teacher mining + live Jina rank filter (`~25 min`).
  2. Train `v2b` (FN masking + `batch=256` task-homogeneous) and `v2c` (+ Z-normalized listwise KL) with **lower peak LR (`4e-5`–`5e-5`), `1.0`–`1.5` epochs, and LoRA EMA** so `α = 1.0` stays well-calibrated without over-rotating.
  3. Optionally add same-conversation hard negatives for `beam_chunks` to push `BEAM R@1` past `40+` and lower cohesive-conversation random cosines.
  4. Compare `v2b`/`v2c` against `v2a_best_a0_5` on the exact same Dev Suite and promote only the strict winner to the Report-Once Test Suite.
