# Agent-Memory Reranker Plan (Multi-Candidate Phase 0 → Conditional Fine-Tune)

**Goal:** Deliver a permissively licensed (**MIT / Apache 2.0**), non-benchmaxed reranker for **Hindsight** (primary target), **Honcho**, and generic agent-memory stacks—**only if Phase 0 proves reranking adds real value over our tuned Harrier v2 embedder**.

**Governance:** All anti-benchmaxing rules, `Shaped` vs. `Unshaped` classifications, statistical methodology, and project-wide ordering live in [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md) and are logged in [benchmarks/TEST_ACCESS_LOG.md](benchmarks/TEST_ACCESS_LOG.md).

> **Two Separate Decisions (No Base Model Locked Before Phase 0):**
> 1. **Decision 1 — Replace `jinaai/jina-reranker-v3.5` (`CC BY-NC 4.0`) for commercial licensing:** Needs **zero training**. Both **MIT `hindsight-ai/hs-rerank-1`** (114M, CPU+GPU) and **Apache 2.0 `mixedbread-ai/mxbai-rerank-{base,large}-v2`** already satisfy permissive licensing. Decision 1 can close in a single run comparing `hs-rerank-1` vs. Jina on Hindsight recall.
> 2. **Decision 2 — Train & publish a custom reranker (model chosen empirically on Phase 0 Hindsight pools, NOT BEIR):** Conditional on Phase 0 proving (a) reranking beats tuned Stage-1 on **unshaped** memory data (otherwise turn reranking **off**), (b) the chosen base meets Blackwell latency/VRAM SLOs under real candidate length distributions up to `N = 300`, and (c) real rerankable headroom exists between base reranker `R@10` and Stage-1 `pool Recall@N`.
>    - **First-class training candidates:** **`jhu-clsp/mmBERT-small`** (MIT, ~140M total / ~42M non-emb, 8K, CPU+GPU — direct full-FT or `Qwen3-Reranker-4B` distillation target in the exact size class of `hs-rerank-1`, pairing cleanly with the future CPU `bekko-embedding-v1-a25m` embedder) **and** **`mixedbread-ai/mxbai-rerank-{base,large}-v2`** (0.5B / 1.54B, Apache 2.0, GPU LoRA).

---

## 1. Candidate Roster & Honest Tradeoffs

| Candidate | Params / Arch | License | Serving Path | Context | Tradeoffs & Open Questions |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **`hindsight-ai/hs-rerank-1`** *(Hindsight default & zero-train option)* | 114M total (~15M tfm, `mmBERT-small` family) | **MIT** | TEI CPU/GPU (`int8` ONNX + `fp16`), SentenceTransformers | 8,192 | Fastest, CPU-capable, native `[0, 1]` scores. **Decision 1 fast-track:** may replace Jina with zero training. |
| **`jhu-clsp/mmBERT-small`** *(first-class train/distill candidate)* | ~140M total (~42M non-emb, ModernBERT) | **MIT** | TEI CPU/GPU (`int8` ONNX + `fp16`), SentenceTransformers | 8,192 | **Most goal-aligned training candidate:** full-FT or distill from `Qwen3-Reranker-4B`, CPU+GPU, matches `hs-rerank-1`'s size class and pairs with the future CPU `bekko` embedder. |
| **`mixedbread-ai/mxbai-rerank-base-v2`** *(lighter GPU candidate)* | 0.5B (`Qwen2ForCausalLM`) | **Apache 2.0** | Native vLLM `/v1/rerank` + `--pooler-config` | 8K default / 32K RoPE | Lighter GPU fallback if `large-v2` fails `300`-doc latency/queueing SLOs; raw `logit("1") - logit("0")` (`estimated_max=9.0`). |
| **`mixedbread-ai/mxbai-rerank-large-v2`** *(GPU LoRA candidate)* | 1.54B (`Qwen2ForCausalLM`, 28L, GQA 12/2) | **Apache 2.0** | Native vLLM `/v1/rerank` + `--pooler-config` | 8K default / 32K RoPE | Strongest zero-shot BEIR (`62.45` Jina card / `57.49` Mixedbread blog), but pointwise `1.54B` is **slower** (`28 KiB/tok` KV cache; prefix caching only covers system+query, NOT the ~60-tok suffix after `document`), GPU-only, and competes for scope with the embedder. |
| **`Qwen/Qwen3-Reranker-4B`** *(offline teacher only)* | 4.0B (`Qwen3ForCausalLM`) | **Apache 2.0** | Offline Blackwell scoring (`"yes"`/`"no"`) | 32K | Too large for `:8003` VRAM budget; used offline for mined-negative denoising and optional `mmBERT-small` student distillation. |
| **`jinaai/jina-reranker-v3.5`** *(incumbent)* | 0.6B (listwise LBNL) | **CC BY-NC 4.0** | FastAPI wrapper (`:8003`) | 131K | Fast single-pass listwise inference + cross-candidate attention; non-commercial license and `trust_remote_code`. |

> **Scope & Provenance Honesty:**
> - **Scope guard:** Our primary project goal is beating `hs-embed-1` (and distilling a CPU embedder). A 1.54B GPU-only reranker LoRA is a secondary track—do **not** let it stall the embedder or proceed unless Phase 0 data justifies it.
> - **Data provenance:** Clean commercial provenance applies to **our fine-tuning delta** (zero MS MARCO, zero proprietary frontier APIs). Note that local generator `thinkingmachines/Inkling-2-Mini` is **Apache 2.0 + Thinking Machines Lab's Model Acceptable Use Policy (AUP)** (not pure unrestricted Apache 2.0), and relying on a single generator invites style shortcuts. Use **2+ diverse open-weight generators** (e.g., pairing `Inkling-2-Mini` with a second local Apache 2.0 model such as `Qwen2.5`/`Qwen3`) and enforce the **query-blind classifier check** in Section 4.

---

## 2. Verified Upstream Contracts (Model-Independent vs. Model-Specific)

### 2.1 Model-Independent Contracts (Hindsight & Honcho)
Verified directly from `vectorize-io/hindsight` (`reranking.py`, `recall_boost.py`, `cross_encoder.py`, `token_encoding.py`, `config.py`) and `plastic-labs/honcho` (`src/utils/search.py`, `src/dialectic/core.py`):
- **Hindsight exact candidate text (`reranking.py` L616–641):** Optional `[Date: {occurred_start:%B %d, %Y} ({occurred_start:%Y-%m-%d})] ` (`occurred_start` only—*not* `mentioned_at`—for cross-encoders) + optional `{context}: ` + `retrieval.text`. `query` is sent raw (**no** `Current date:`).
- **Hindsight real candidate cap (`config.py`):** **`DEFAULT_RERANKER_MAX_CANDIDATES = 300`** in one unsplit `/v1/rerank` request.
- **Hindsight post-rerank formula (`reranking.py` L453–458, L691–698):** `[0, 1]` scores pass through verbatim (also checked against `min_scores.reranker`), then combine as:
  $$\text{weight} = \text{CE}_{\text{norm}} \times \underbrace{\bigl(1 + \alpha_r (r - 0.5)\bigr)}_{\alpha_r=0.2} \times \underbrace{\bigl(1 + \alpha_t (t - 0.5)\bigr)}_{\alpha_t=0.2} \times \underbrace{\bigl(1 + \alpha_p (p - 0.5)\bigr)}_{\alpha_p=0.1} \;+\; \text{strategy\_boost}$$
  *(Upstream drift risk: re-verify Hindsight's boost weights, candidate cap, document format, and new `hs-rerank` releases before any production cutover.)*
- **Symmetric calibration rule (applies to EVERY candidate):** Every reranker in Phase 0/3 (`hs-rerank-1`, `jina-v3.5`, `mmBERT-small`, `mxbai-base-v2`, `mxbai-large-v2`) receives the **exact same 2-parameter affine Platt fit** $\sigma((s - M) / S)$ on raw logits/scores using a dedicated calibration split—never compare a dev-calibrated `mxbai` against an uncalibrated `hs-rerank-1`!
- **Truncation safety (residual tokenizer-drift risk):** Hindsight's `HINDSIGHT_API_RERANKER_MAX_TOKENS_PER_CANDIDATE` counts tokens via `toktok` (`cl100k_base`/`o200k_base`), *not* the reranker's tokenizer. Even at `6,000` `o200k_base` tokens, long queries (`500` tok) + token-dense text (UUIDs, base64, code, non-Latin scripts) can still expand past an `8,192`-token window. Test token-dense inputs explicitly in Phase 0A (and prefer `5,000` `o200k_base` tokens for strict 8K models, or TEI `--auto-truncate` for `mmBERT-small`/`hs-rerank-1`).
- **Honcho & generic memory:** Hybrid RRF (`k=60`, `limit=10..100`) over atomic peer conclusions/observations and session messages; requires entity-attribution precision and calibrated `[0, 1]` abstention scores (Profile A, decoupled from Hindsight's Profile B).

### 2.2 Model-Specific Serving & Scoring Mechanics
- **If `mmBERT-small` / `hs-rerank-1` is selected (MIT, CPU+GPU):**
  - Standard `CrossEncoder` sequence classifier (`1` logit → `sigmoid`); full fine-tuning (or distillation from `Qwen3-Reranker-4B`) with no LoRA rank constraint.
  - Export `fp16` safetensors + `int8` ONNX, served on **TEI CPU or GPU** (`--auto-truncate` natively prevents HTTP 400 over-length crashes!). Affine calibration applies directly to the single classifier logit (`w' = w / S`, `b' = (b - M) / S`, since `classifier` has an untied bias!).
- **If `mxbai-rerank-{base,large}-v2` is selected (Apache 2.0, GPU-only):**
  - Exact prompt template matches `MxbaiRerankV2` and vLLM's `mxbai_rerank_v2.jinja` verbatim; scoring tokens are **`"0"` (ID `15`)** and **`"1"` (ID `16`)** (`s = logit("1") - logit("0")`, asserted at load time).
  - **NOT calibrated out of the box with bare `sigmoid(s)`:** Mixedbread's official `normalize_scores()` uses `sigmoid(s - estimated_max / 2)` (`6.0` for `large-v2`, `4.5` for `base-v2`), and `tie_word_embeddings: true` forbids rescaling `lm_head` rows `15`/`16`.
  - Served via native `vllm serve` (`/v1/rerank`, zero custom FastAPI) with `--hf-overrides '{"architectures": ["Qwen2ForSequenceClassification"], "classifier_from_token": ["0", "1"], "method": "from_2_way_softmax"}'` and recommended **`--pooler-config '{"logit_mean": M, "logit_sigma": S}'`** documented in the model card. *(vLLM has no server-side truncation default on `/v1/rerank`, so Hindsight MUST set `HINDSIGHT_API_RERANKER_MAX_TOKENS_PER_CANDIDATE=5000..6000`.)*

---

## 3. Label Policy & Pointwise Capability Boundary

**Operational Label Rule:** A `(query, memory)` pair is **positive (`y = 1`)** iff **the downstream LLM needs this memory in context to answer the query accurately** (including saying "no", explaining inaction, or routing away from a former owner).

| Case | Example `(Query, Memory)` | Label | Rationale |
| :--- | :--- | :---: | :--- |
| **Negated fact answering a query** | Q: *"Did we enable feature X?"* / M: *"Decided NOT to enable feature X due to latency."* | **Positive (`1`)** | Directly answers the query. |
| **Role / ownership transfer** | Q: *"Should we route a checkout-worker bug to Mina?"* / M: *"Mina moved to Security and handed checkout-worker to Darius."* | **Positive (`1`)** | Essential negative-routing evidence. |
| **Explicit absolute timeframe mismatch** | Q: *"What vendor change happened in Feb 2026?"* / M: *"[Date: August 12, 2025 (2025-08-12)] Renewed Stripe..."* | **Negative (`0`)** | Contradictory absolute dates in both query and doc. |
| **Implicit supersession OR relative time *(no query date)*** | Q: *"What billing provider do we use?"* / M: *"We use Stripe."* **OR** Q: *"What happened last month?"* / M: *"[Date: 2026-02-10] ..."* | **Do NOT train as negative** | Unresolvable pointwise (neither the superseding memory nor `Current date:` is in input). **Threat to track:** swapping listwise Jina for any pointwise reranker gives up cross-candidate reasoning; report `LongMemEval` **per category** (`knowledge-update`, `temporal-reasoning`, etc.) so any tradeoff is visible. |
| **Zero-evidence attribution swap** | Q: *"Is Priya fluent in Japanese?"* / M: *"At the Tokyo rollout review, Priya presented the PostgreSQL 16 roadmap while Kenji answered client questions in fluent Japanese."* | **Negative (`0`)** | Mentions subject (`Priya`) and attribute (`fluent Japanese`), carries **zero evidence** about Priya's fluency. |
| **Unanswerable / abstention** | Q: *"What database does Nadia prefer for telemetry?"* / M: *"Nadia prefers two-bullet summaries."* | **Negative (`0`)** | All candidates in an abstention list are `0`. |
| **Multi-hop causal bridge** | Q: *"Why did checkout hit 504 timeouts?"* / M1: *"Dropped DB index caused lock contention."* / M2: *"Lock contention triggered 504s."* | **Both Positive (`1`)** | Multi-positive lists (`[h1, h2]`). |

---

## 4. Execution Plan (Unblocked Phase 0A Now → Phase 0B → Conditional Pilot & Scale)

### Phase 0A — Embedder-Independent Validation & Latency Gate *(RUN NOW — Zero Wait on Harrier v2)*

1. **Start building the Real-Trace Blind Eval Set immediately (Rule 6 — longest lead time):**
   - Collect **100–200 real owner recall queries** from Hindsight / Honcho usage.
   - Build union candidate pools across all compared systems and score blind with an independent judge never used for training/filtering. Serves **both** the embedder and reranker evaluations, and is the **only benchmark neutral against asymmetric shaping** (since `KnowMeBench`, `MemBench`, and `ConvoMem` are unshaped for us *but appear on `hs-rerank-1`'s model card*!).
2. **Validate [benchmarks/eval_reranker_suite.py](benchmarks/eval_reranker_suite.py) via Rule 1 Card Reproduction:**
   - Reproduce `hindsight-ai/hs-rerank-1` within `≤ 1.0 pt` on its exact card pools:
     - BM25 top-100: `NanoBEIR` (`0.713`), **`BRIGHT`** (`0.151`).
     - KaLM-Embedding top-100: **`KnowMeBench`** (`0.523`), **`MemBench`** (`0.771`), **`ConvoMem`** (`0.667`).
   - Run `jina-reranker-v3.5`, `mxbai-rerank-base-v2`, `mxbai-rerank-large-v2`, and `Qwen3-Reranker-4B` (per-category teacher check) on the exact same validated pools.
3. **Realistic Latency, VRAM, Concurrency & Truncation Stress Test (Blackwell):**
   - Test `hs-rerank-1`, `jina-reranker-v3.5`, `mxbai-rerank-base-v2`, and `mxbai-rerank-large-v2` (pinned via `--gpu-memory-utilization 0.06` ≈ `5.8 GiB` for vLLM).
   - Profile **both** worst-case grid sizes (`50×60`, `300×60`, `50×800`, **`300×800`**, **`300×2000`**), **concurrent requests** (`concurrency=4`), AND **real document-length distributions sampled from an actual Hindsight bank** (`--sample-bank-jsonl`).
   - Stress-test over-length truncation on **both** standard prose and **token-dense payloads** (UUIDs, base64, JSON/code) inside a 300-doc call at `6,000` vs. `5,000` `o200k_base` tokens (confirming zero HTTP 400s).
   - **Pre-committed latency SLOs (anchored to Hindsight recall budget & Jina reference):**
     - `50×60 tok`: `p95 ≤ max(2.0× Jina_p95, 200 ms)`
     - `300×60 tok`: `p95 ≤ 600 ms`
     - `300×800 tok` (and bank-sampled `N=300`): `p95 ≤ 2,000 ms` with zero OOM / HTTP 400.
   - *Immediate pruning:* Any candidate failing latency/VRAM SLOs is eliminated today before Phase 0B.
4. **Decision 1 Fast-Track:** Compare `hs-rerank-1` vs. `jina-reranker-v3.5` on an existing Hindsight bank (e.g. `harrier-public-eval` in [eval_hindsight_native.py](benchmarks/eval_hindsight_native.py)). If `hs-rerank-1` is non-inferior, **Decision 1 (permissive replacement for Jina) closes immediately with zero training.**

---

### Phase 0B — Embedder-Dependent Pools, Symmetric Calibration & Kill Switch *(Once Final Harrier v2 Is Ready)*

1. **Clean Calibration vs. Dev vs. Test Separation (No Overloading LoCoMo):**
   - **Calibration Split (`cal`):** Use **`harrier-public-eval`** (real ingested Hindsight bank) OR a strict **5-conversation holdout of LoCoMo** (`conv 0..4`) to fit **symmetric 2-parameter Platt `(M, S)`** for **every** reranker (`hs-rerank-1`, `jina-v3.5`, `mmBERT-small`, `mxbai-base-v2`, `mxbai-large-v2`).
   - **Dev Selection Split (`dev`):** Remaining 5 LoCoMo conversations (conversation-clustered bootstrap) + **Unshaped `LMEB` dev subset / `KnowMeBench`/`MemBench`/`ConvoMem`** + `Disjoint NanoBEIR-6` (general non-regression dev only).
   - **Untouched Report-Once Quarantine Test Suite (Rule 7 — single scripted run at release):**
     - **Frozen-bank Hindsight 2×2 on untouched `LongMemEval`** (Comparison B: byte-identical ingested bank, `{hs-embed-1, tuned Harrier} × {No-rerank, hs-rerank-1, base candidate, tuned candidate}`, deterministic answer & judge models, reported **overall AND per category**!).
     - **Real-trace blind set** (Comparison C: 100–200 owner queries, union pools, independent blind judge).
     - **Untouched `MTEB Eng v2 Retrieval`** (10 tasks — general English non-regression guard) and **matched `LMEB`** (excl. LoCoMo, short `<512 tok` vs. long `≥512 tok` slices) + **`BRIGHT`**.
2. **Unbiased Kill-Switch & Base-Selection Gates (Paired Bootstrap Intervals on Unshaped Data):**
   - **Gate 0A (Does reranking beat Stage-1 on UNSHAPED memory?):** Do **not** test this on BEAM (where Harrier v2's BEAM-shaped training biases the kill switch toward "off"). Test on **unshaped `LMEB` (excl. LoCoMo) + `KnowMeBench`/`MemBench`/`ConvoMem` + real-trace dev sample**: best calibrated permissive reranker must beat **No-Reranker Stage-1 order** with **paired 95% bootstrap CI strictly > 0**. *If not, turn reranking off in Hindsight and stop.*
   - **Gate 0B (Empirical Base Selection & Measurable Rerankable Headroom):** Compare `mmBERT-small` (and `hs-rerank-1`), `mxbai-rerank-base-v2`, and `mxbai-rerank-large-v2` on **real Hindsight Stage-1 pools** (with symmetric Platt calibration). Report **exact rerankable headroom = `pool_Recall@N_ceiling − base_reranker_R@10`** alongside latency/hardware cost. Pick the training base (favoring **`mmBERT-small` full-FT/distillation** if accuracy is close, for CPU+GPU parity with the embedder roadmap!).

---

### Phase 1 — Commercially Clean Multi-Generator Pilot (`2K`) → Full Dataset (`~12K–16K` Supervised + `~6K` Broad Anchor)

1. **Broad, Unlabeled General English Anchor Slice (~6,000 lists, anchor-only):**
   Spans all MTEB Eng v2 domains using commercially permissive sources (**MuSiQue** CC BY 4.0, **SciRepEval/S2ORC** CC BY 4.0 blocklisted against `scidocs`/`NanoSciFact`/`NanoNFCorpus`, **PubMedQA** MIT, **FinQA/TAT-QA** MIT/CC BY 4.0, plus clean-room argument & technical Q&A).
2. **Multi-Generator Agent-Memory Supervised Slice (Pilot `2,000` lists → Scale ONLY after Pilot Gate passes):**
   - Generate using **at least 2 distinct local open-weight LLMs** (e.g., `Inkling-2-Mini` + a second local Apache 2.0 Qwen/Llama model, randomly assigned across scenarios) to break single-generator style shortcuts.
   - Split strictly by **scenario ID**, guarded by `RESERVED_EVAL_TOKENS` ([generate_v5_honcho_and_di.py](glide-lora/generate_v5_honcho_and_di.py)), varying lengths (`1,000–6,000` chars) and formats (Hindsight `[Date: ...] {context}: ...`, Honcho peer statements, multi-turn transcripts):
     - Atomic facts, context & explicit absolute dates (~30%, negations & transfers = positive, zero implicit-supersession or relative-time negatives)
     - Multi-peer & zero-evidence attribution swaps (~20%)
     - Multi-hop causal chains (~15%, multi-positive `[h1, h2]`)
     - Varied-length synthetic dialogue chunks & turns (~20%, disjoint from `Mohammadta/BEAM`)
     - Explicit abstention / all-negative lists (~15%)
3. **Constructed vs. Mined Negative Separation & Dual Audit Gates:**
   - **Constructed negatives** keep `y = 0` verbatim (**never** filtered/overwritten by `Qwen3-Reranker-4B`).
   - **Mined negatives** (`Harrier v2` top-20 + BM25 top-10) are denoised with `Qwen3-Reranker-4B` (`drop if teacher_prob > 0.50`) only on categories where Phase 0A validated the teacher.
   - **Audit Gate 1 (Label quality):** Hand-audit **50 constructed negatives per category** → error rate **`< 5%`**.
   - **Audit Gate 2 (Query-blind shortcut check — Rule 8 enforcement):** Run `eval_reranker_suite.py --query-blind-audit <pilot.jsonl>` (document-only TF-IDF logistic regression, 5-fold CV, **no query visible**). **Gate: document-only `AUROC ≤ 0.55` per category.** Any category above `0.55` has generator style leakage and must be fixed before training.

---

### Phase 2 — Minimal 2-Term Training & Pilot Breakage Check (`reranker-lora/train_reranker.py`)

- **Model-adaptive training:**
  - If **`mmBERT-small`**: Full fine-tuning (or soft-logit distillation from `Qwen3-Reranker-4B` on mined pools + supervised BCE on constructed/memory lists) on 2× RTX 3090 (~20–40 min).
  - If **`mxbai-rerank-{base,large}-v2`**: Standard `peft` LoRA (`r=16`, `lora_alpha=32`, all 7 projections, `bfloat16` + grad checkpointing, ~1.5–2.5 hr on 2×3090).
- **Minimal 2-Term Default Loss:**
  1. **Pointwise BCE** `BCEWithLogits(s_i - b_0, y_i; pos_weight)` with **`b_0` fixed constant** (`0.0` for `mmBERT-small`, `6.0`/`4.5` for `mxbai` — never learned; Platt sets the final operating point).
  2. **General English Anchor Margin MSE** `λ_anchor * mean((s_ft - s_base)^2)` on the unlabeled broad anchor slice.
  *(Ablations — Listwise CE, mined-only teacher KL — added 1-at-a-time only if the 2-term baseline lags.)*
- **Step 2A — 2K Pilot (Breakage & Transfer Sanity Check, NOT Statistical Proof):**
  1. Manual label audit **`< 5%`** error per category **AND** query-blind doc-only **`AUROC ≤ 0.55`**.
  2. Non-negative / positive transfer on **unshaped dev memory** (`KnowMeBench`/`MemBench`/`ConvoMem` + LoCoMo `dev_split`) and **no regression `> 1.0 nDCG@10`** on `Disjoint NanoBEIR-6`.
  3. **Rule 4 & Rule 5:** Verify BEAM chunk gains survive `1,500`/`6,000`-char re-chunking (≥ 50% retained) and run a leave-one-family-out check without the dialogue-chunk slice.

---

### Phase 3 — Calibration, Parity Export & Deployment

1. **WiSE-FT / checkpoint selection:** In-memory `scale_lora_adapters()` sweep (`α ∈ {0.4, 0.6, 0.8, 1.0}` for LoRA, or weight soup for full-FT `mmBERT-small`) on dev.
2. **Symmetric Platt Calibration (`calibrate_reranker_platt.py`):** Fit Profile A (generic/Honcho abstention) and Profile B (Hindsight post-boost on `cal_split`) identically across the trained model, its untuned base, and `hs-rerank-1`.
3. **Export & Realistic Parity Gates:**
   - PEFT vs. merged HF in **`float32`** (`max_abs_diff < 1e-4`).
   - Merged HF vs. live serving endpoint (`vllm serve` or TEI ONNX) in serving dtype: raw-margin `max_abs_diff < 0.15` (`< 0.02` calibrated prob) + **Kendall-τ ≥ 0.99 / exact top-10 agreement** on non-tied probes.
   - Publish clean unmodified weights + recommended calibration parameters in the HuggingFace model card (and `int8` ONNX if `mmBERT-small`).
4. **Quarantine Single Release Run (Rule 7):** Execute the prepared single release command once on untouched `LongMemEval` frozen-bank 2×2 + real-trace blind set + `MTEB Eng v2` + `BRIGHT` + matched `LMEB`, and record in [benchmarks/TEST_ACCESS_LOG.md](benchmarks/TEST_ACCESS_LOG.md).

---

## 5. Realistic, Power-Aware Ship Criteria

**Decision 1 — Replace `jinaai/jina-reranker-v3.5` on `:8003`:**
- Any permissive reranker (`hs-rerank-1` or calibrated base `mxbai`) that is non-inferior to clamped Jina v3.5 on Hindsight post-boost R@10 (lower 95% CI ≥ `−MDE`, default `−1.0 pt`) and passes Phase 0A latency/VRAM/truncation SLOs.

**Decision 2 — Publish & Deploy a Trained Reranker:**
1. **Primary Endpoint (One Well-Powered Significance Test — Frozen-Bank Hindsight 2×2 on Untouched `LongMemEval`):**
   - **Post-boost R@10 against evidence** (primary; answer accuracy secondary; **reported overall AND per category** incl. `knowledge-update` and `temporal-reasoning`):
     - Beats its **untuned base** (with symmetric Platt calibration) with **paired 95% bootstrap CI strictly > 0**, **AND**
     - Beats **No-Reranker Stage-1** with **paired 95% CI strictly > 0**, **AND**
     - Beats or is non-inferior to symmetrically calibrated **`hindsight-ai/hs-rerank-1`** (point estimate > 0; lower 95% CI ≥ `0` for `mmBERT-small` equal-size or ≥ `+MDE` justification if paying a 10× GPU parameter cost!).
2. **Real-Trace Neutral Evidence (Comparison C — 100–200 Owner Queries, Blind Judge):**
   - Positive point-estimate gain over both untuned base and `hs-rerank-1` with lower 95% CI ≥ `−MDE_real_trace` (recognizing 100–200 query statistical power honestly; never requiring an underpowered 4-way simultaneous p < 0.05 gate). *(If owner logs are unavailable, report explicitly as an open gap.)*
3. **Unshaped Non-Inferiority Guards:**
   - **`MTEB Eng v2 Retrieval` (10 tasks — untouched):** Mean nDCG@10 **≥ `untuned base − 0.5 pts`**.
   - **Unshaped `BRIGHT` + matched `LMEB` (excl. LoCoMo, short & long slices separately):** No regression **> `0.5 pts`** vs. untuned base on either short or long slices. *(Note asymmetric-shaping caveat on `KnowMeBench`/`MemBench`/`ConvoMem` vs. `hs-rerank-1`.)*
4. **Shaped Diagnostics *(separate section, never headlines)*:**
   - `BEAM 1M` (`1,500`/`3,000`/`6,000` chars) and Honcho (`DIALECTIC_RANK ≥ base − 1/20`, abstention `AUROC ≥ 0.85`).
5. **Serving SLOs & Full Report:** Meets Phase 0A latency/VRAM/truncation SLOs, passes query-blind check (`AUROC ≤ 0.55`), and includes every model/row (incl. losses), params/hardware/latency, paired 95% CIs, unreproduced card rows, and [benchmarks/TEST_ACCESS_LOG.md](benchmarks/TEST_ACCESS_LOG.md).
