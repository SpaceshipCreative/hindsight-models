# Reranker Training Plans — Current State & Open Decisions

**As of:** 2026-12-06  
**Short answer:** **No — no reranker model is locked for training yet**, and **zero reranker benchmarks, latency tests, data generation, or training runs have been executed yet**.  
Both *whether* to train a reranker at all and *which* base model to train (`jhu-clsp/mmBERT-small` MIT CPU+GPU vs. `mixedbread-ai/mxbai-rerank-{base,large}-v2` Apache 2.0 GPU) will be decided empirically by Phase 0 measurements on real Hindsight pools and latency—not on a BEIR table.

---

## 1. Current Project Status (What Exists vs. Not Started)

| Component | Status | Location / Notes |
| :--- | :---: | :--- |
| **Reranker Technical Plan** | **Complete (v4 hardened)** | [RERANKER_PLAN.md](RERANKER_PLAN.md) — updated for multi-candidate Phase 0A/0B split, `mmBERT-small`, symmetric Platt calibration, and query-blind shortcut audit |
| **Shared Evaluation & Anti-Benchmaxing Standard** | **Complete** | [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md) — governs Harrier, Reranker, and future CPU student |
| **Test-Access Audit Log** | **Initialized** | [benchmarks/TEST_ACCESS_LOG.md](benchmarks/TEST_ACCESS_LOG.md) |
| **Reranker Eval, Stress & Shortcut-Audit Harness** | **Built & unit-tested *(unvalidated against cards)*** | [benchmarks/eval_reranker_suite.py](benchmarks/eval_reranker_suite.py) — needs live Rule 1 card reproduction (`hs-rerank-1`) before trusting numbers |
| **Real-Trace Blind Eval Set (100–200 owner queries)** | **Not started *(longest lead time — start now)*** | Neutral headline evidence for **both** embedder & reranker; currently an open gap |
| **Phase 0A (Card Repro + Latency/VRAM/Truncation + Decision 1)** | **Unblocked — ready to run NOW** | Does **not** depend on finishing Harrier v2 |
| **Phase 0B (Final-Embedder Pools + Unshaped Kill Switch + Base Selection)** | **Blocked on Harrier v2** | Needs final Harrier v2 Stage-1 pools for unbiased 2×2 & No-Reranker kill switch |
| **Training & Data Pipeline (`reranker-lora/`)** | **Not started** | Conditional on Phase 0B gates; no `reranker-lora/` directory exists yet |
| **Serving Migration (`serving/`:8003)** | **Not started** | Production still runs `jinaai/jina-reranker-v3.5` via [serving/jina-reranker/server.py](serving/jina-reranker/server.py) |

---

## 2. Two Separate Decisions (And Why Training Remains Conditional)

1. **Decision 1 — Replacing `jinaai/jina-reranker-v3.5` (`CC BY-NC 4.0`) for licensing:**
   - Needs **zero training** (`hindsight-ai/hs-rerank-1` is MIT; `mxbai-rerank-{base,large}-v2` are Apache 2.0).
   - **Fast-track:** One comparison run of `hs-rerank-1` vs. `jina-reranker-v3.5` on an existing Hindsight bank can close Decision 1 immediately.
2. **Decision 2 — Training a custom reranker (and selecting the base):**
   - Only proceeds if Phase 0B shows:
     1. Reranking beats **No-Reranker Stage-1 order** on **unshaped** memory (`LMEB` excl. LoCoMo + `KnowMeBench`/`MemBench`/`ConvoMem` + real traces, paired 95% CI > 0) — *not* judged on BEAM, where Harrier v2's BEAM-shaped tuning biases the kill switch toward "off". **If Stage-1 wins, turn reranking off.**
     2. The candidate base passes Blackwell latency, VRAM, concurrency, and worst-case truncation (`300×800`, `300×2000`, bank-sampled lengths, token-dense inputs) SLOs.
     3. There is genuine rerankable headroom (`Stage-1 pool Recall@N ceiling − base reranker R@10`), and the chosen base justifies its serving footprint vs. `hs-rerank-1`.

---

## 3. First-Class Candidate Roster (Selected Empirically in Phase 0, Not by BEIR)

| Model | Params / Arch | License | Serving Path | Role & Key Tradeoff |
| :--- | :--- | :--- | :--- | :--- |
| **`hindsight-ai/hs-rerank-1`** | 114M (~15M tfm, `mmBERT-small` family) | **MIT** | TEI CPU/GPU (`int8` ONNX + `fp16`) | **Zero-training Decision 1 option & primary benchmark.** Tiny, fast, CPU-capable, native `[0, 1]` scores. |
| **`jhu-clsp/mmBERT-small`** | ~140M (~42M non-emb, ModernBERT) | **MIT** | TEI CPU/GPU (`int8` ONNX + `fp16`) | **Most goal-aligned training candidate:** full-FT or distill from `Qwen3-Reranker-4B`, CPU+GPU, matches `hs-rerank-1` size class, pairs directly with our future CPU `bekko-embedding-v1-a25m` embedder, native TEI `--auto-truncate`. |
| **`mixedbread-ai/mxbai-rerank-base-v2`** | 0.5B (`Qwen2ForCausalLM`) | **Apache 2.0** | Native vLLM `/v1/rerank` + `--pooler-config` | Lighter GPU LoRA candidate if `large-v2` fails `N=300` latency/queueing SLOs. |
| **`mixedbread-ai/mxbai-rerank-large-v2`** | 1.54B (`Qwen2ForCausalLM`) | **Apache 2.0** | Native vLLM `/v1/rerank` + `--pooler-config` | Higher zero-shot BEIR, but GPU-only, slower (`28 KiB/tok` KV cache; ~60-tok suffix after `document` defeats prefix caching), and higher scope cost. |
| **`Qwen/Qwen3-Reranker-4B`** | 4.0B (`Qwen3ForCausalLM`) | **Apache 2.0** | Offline Blackwell teacher only | Offline mined-negative denoiser & optional distillation teacher for `mmBERT-small`. |
| **`jinaai/jina-reranker-v3.5`** | 0.6B (listwise LBNL) | **CC BY-NC 4.0** | FastAPI wrapper (`:8003`) | Incumbent & latency/cross-candidate reference (track `LongMemEval` per category to see what pointwise models lose on `knowledge-update`/`temporal-reasoning`). |

---

## 4. Locked-In Design Rules (Separated: Model-Independent vs. Model-Specific)

### Model-Independent Rules
- **Symmetric calibration:** Every candidate (`hs-rerank-1`, `jina-v3.5`, `mmBERT-small`, `mxbai-*`) gets the **exact same 2-parameter Platt fit `(M, S)`** on a dedicated calibration split (`harrier-public-eval` or a strict 5-conversation LoCoMo holdout `conv 0..4`), separate from dev selection (`conv 5..9` + unshaped dev) and untouched report-once `LongMemEval` 2×2 test.
- **Exact Hindsight contract:** Up to `300` candidates in one `/v1/rerank` call; candidate text `[Date: Month DD, YYYY (YYYY-MM-DD)] {context}: {text}` (`occurred_start` only), raw `query`, multiplicative boosts `recency/temporal/proof_count` (`α=0.2/0.2/0.1`).
- **Pointwise label boundary:** Positive = *"downstream LLM needs this memory to answer accurately"* (negations & role transfers = positive; **zero implicit-supersession or relative-time negatives**; zero-evidence attribution swaps + all-negative abstention lists).
- **Anti-shortcut & data hygiene:** Constructed negatives skip teacher filtering and face **both** a manual 50/category label audit (`< 5%` error) **and** a **query-blind document-only classifier check (`AUROC ≤ 0.55`)**; use **2+ distinct local open-weight generators** (noting `thinkingmachines/Inkling-2-Mini` is **Apache 2.0 + Model AUP**); zero MS MARCO or proprietary APIs.
- **Asymmetric shaping & scope risks:** `KnowMeBench`/`MemBench`/`ConvoMem` are unshaped for us *but appear on `hs-rerank-1`'s card* (potentially in-distribution for `hs-rerank-1`), making **real owner traces** the only fully neutral test. Keep scope centered on our primary embedder goal.

### Model-Family-Specific Mechanics
- **`mmBERT-small` / `hs-rerank-1`:** Full fine-tuning / distillation from `Qwen3-Reranker-4B`; `int8` ONNX + TEI CPU/GPU (`--auto-truncate` eliminates over-length HTTP 400s); affine Platt calibration folds cleanly into the untied classifier bias.
- **`mxbai-rerank-{base,large}-v2`:** PEFT LoRA; native `vllm serve` `/v1/rerank` (no custom FastAPI); `"0"`/`"1"` tokens (IDs `15`/`16`, `tie_word_embeddings=true`, official `-6.0`/`-4.5` shift); requires `--pooler-config` + conservative Hindsight `toktok` truncation (`5,000–6,000` tokens, explicitly tested on token-dense IDs/base64/code against the `8,192` Qwen window).

---

## 5. Immediate Next Steps (In Exact Priority Order)

1. **Run Phase 0A NOW (no need to wait for Harrier v2):**
   - Validate [eval_reranker_suite.py](benchmarks/eval_reranker_suite.py) by reproducing `hs-rerank-1` card numbers (`NanoBEIR`, `BRIGHT`, `KnowMeBench`, `MemBench`, `ConvoMem`).
   - Run Blackwell latency/VRAM/concurrency/truncation stress tests (`50×60`, `300×60`, `300×800`, `300×2000`, `concurrency=4`, bank-sampled lengths, token-dense over-length test) across `hs-rerank-1`, `jina-v3.5`, `mxbai-base-v2`, and `mxbai-large-v2` — prune any model that misses SLOs today.
   - Run the single `hs-rerank-1` vs. `jina-v3.5` Hindsight recall check to close **Decision 1** immediately if non-inferior.
2. **Start collecting the Real-Trace Blind Eval Set NOW (parallel with Phase 0A & Harrier v2):**
   - Gather 100–200 real owner Hindsight/Honcho recall queries, union candidate pools, and set up an independent blind judge.
3. **Run Phase 0B once Harrier v2 is final:**
   - Evaluate the unshaped **No-Reranker kill switch** (paired 95% CI) and compare symmetrically calibrated `hs-rerank-1`, `mmBERT-small`, and surviving `mxbai` candidates on real Hindsight Stage-1 pools.
4. **Decide Decision 2 empirically:** Turn reranking off, ship zero-train `hs-rerank-1`, OR run the 2K pilot (with `< 5%` manual audit + `≤ 0.55` query-blind AUROC check) on the winning base (`mmBERT-small` full-FT/distill vs. `mxbai` LoRA).
