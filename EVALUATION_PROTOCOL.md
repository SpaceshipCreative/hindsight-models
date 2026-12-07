# Evaluation & Anti-Benchmaxing Protocol (Hindsight Embedder, Reranker & CPU Student)

**Scope:** Authoritative evaluation standard, ship criteria, and execution order for all Hindsight retrieval models in this repository:
1. **GPU Embedder:** `harrier-oss-v1-0.6b-hindsight-vN` (596M, MIT base, 32K context) — **competes with `hindsight-ai/hs-embed-1`** (112M total / ~13M transformer, MIT, `hotchpotch/bekko-embedding-v1-a25m`, 384d, 8,192 tok, prompt-free, 8 languages, CPU+GPU).
2. **GPU Reranker:** `mxbai-rerank-large-v2` LoRA (1.54B, Apache 2.0 base) — **competes with `hindsight-ai/hs-rerank-1`** (114M total / ~15M transformer, MIT, `jhu-clsp/mmBERT-small`, 0–1 scores, 8,192 tok, CPU+GPU) and incumbent `jinaai/jina-reranker-v3.5` (`CC BY-NC 4.0`). See [RERANKER_PLAN.md](RERANKER_PLAN.md).
3. **Future CPU Embedder:** Distilled `hotchpotch/bekko-embedding-v1-a25m` student (same 112M / ~13M-transformer CPU size class as `hs-embed-1`, MIT, 8 languages, Matryoshka 384/256/128/64, int8 ONNX on TEI CPU).

**Core goals:** (1) Beat `hindsight-ai/hs-embed-1` genuinely on real agent memory—no benchmaxing; (2) later ship a CPU-capable equal-size student distilled from the finalized Harrier teacher; (3) keep permissive licenses (MIT / Apache 2.0) on everything published.

---

## 1. Verified Errors in the Current Comparison Table (Fix First)

The existing `README.md` / `harrier-lora/HARRIER_V2_HANDOFF.md` comparison table (`hs-embed-1` vs. `harrier-oss-v1-0.6b-hindsight-v1`) **cannot support any claim yet** and must be rebuilt from scratch:

1. **Two harnesses compared instead of two models:** The `hs-embed-1` column was copied directly from the `hindsight-ai/hs-embed-1` HuggingFace card while Harrier was run in our harness. **Run `hs-embed-1` directly in our harness on every row.**
2. **BEAM metric mismatch (verified in code!):** [benchmarks/eval_embed_long_memory.py](benchmarks/eval_embed_long_memory.py#L344-L345) computes **hit-any-gold-turn in top 10** (`any(units_tids[u] & gids for u in order[:10])`), whereas the `hs-embed-1` card measures **"evidence turns/chunks in the top 10 (%)"** (fraction of evidence items retrieved). On the card, six small models score 28–47; the apparent `+26` to `+32` Harrier lead is almost certainly protocol inflation until `hs-embed-1` is run in the exact same harness with identical chunking, corpus, question sets (`355` / `625`), and fractional evidence recall.
3. **LMEB dataset mismatch (`−7.4` uninterpretable):** Compares 22 LMEB families against Hindsight's 17-dataset subset. Run every model on the exact same matched dataset list. (LMEB is unshaped memory—it matters more than shaped rows.)
4. **Composite means must be dropped:** Do **not** publish the "7-column mean" or "11-column mean" (mixing `nDCG@10`, `nDCG@1`, and `R@10`, averaging asterisked rows, and omitting BEAM 10M). Report every row individually.
5. **Missing `BEAM 10M` row:** `hs-embed-1` leads on BEAM 10M on its card (`31.4`, 176 Qs). Either run it in our harness or state the exact reason it could not be run inside the table itself.
6. **Missing `base Harrier` column:** Untuned `microsoft/harrier-oss-v1-0.6b` must appear as a third column on every row so every row separates base capacity from fine-tuning gain.
7. **LongEmbed context asymmetry:** Harrier reads `32,768` tokens while `hs-embed-1` reads `8,192`. Explicitly label LongEmbed rows as *"each model at its own context limit (32K vs. 8K)"* so `+9.1` is never read as a like-for-like win.
8. **Small general-retrieval deltas:** `+1.8` on NanoBEIR and `+1.2` on MTEB Eng v2 (with `5×` the parameters) are **not wins** until paired 95% bootstrap CIs exclude zero.

---

## 2. Anti-Benchmaxing Rules (Rules 1–8)

### Rule 1 — One Harness, Validated Against Model Cards
Before making *any* comparative claim, run `hindsight-ai/hs-embed-1` and `hindsight-ai/hs-rerank-1` through our harness and reproduce their published card numbers.
- **Reproduction tolerances:** within **`±1.0 pt`** on `nDCG` rows and inside the binomial noise band (`±5` BEAM 100K, `±4` BEAM 1M, `±7` BEAM 10M) on BEAM rows.
- Any row that cannot be reproduced is marked **`"protocol differs"`** and is **never** compared against card numbers.

**`hindsight-ai/hs-embed-1` card targets to reproduce:**

| Row | Card Protocol | `hs-embed-1` Card |
| :--- | :--- | :---: |
| **NanoBEIR** | nDCG@10, 13 tasks | `0.613` |
| **MTEB English v2 Retrieval** | nDCG@10, 10 tasks | `0.508` |
| **MIRACL** | nDCG@10, 7 languages (`de, en, es, fr, ja, ko, zh`) | `0.520` |
| **Belebele PT / ZH-TW** | nDCG@10 | `0.916` / `0.915` |
| **LongEmbed, long documents** | nDCG@10 (`NarrativeQA`, `QMSum`, `SummScreenFD`, `2WikiMultihopQA`, model max len) | `0.586` |
| **LongEmbed, needle & passkey** | nDCG@1 (`256–32,768` tokens) | `0.751` |
| **BEAM 100K, 3,000-char chunks** | Evidence chunks in top 10 (%) | `46.5` |
| **BEAM 1M, 3,000-char chunks** | Evidence chunks in top 10 (%) | `32.7` |
| **BEAM 1M, turns** | Evidence turns in top 10 (%), 625 Qs | `37.5` |
| **BEAM 10M, turns** | Evidence turns in top 10 (%), 176 Qs | `31.4` |
| **LMEB** | nDCG@10, 17 datasets | `0.523` |

**`hindsight-ai/hs-rerank-1` card targets to reproduce:**

| Row | Card Candidate Pool | `hs-rerank-1` Card |
| :--- | :--- | :---: |
| **NanoBEIR** | BM25 top-100 | `0.713` |
| **BRIGHT** | BM25 top-100 | `0.151` |
| **KnowMeBench** | KaLM-Embedding top-100 | `0.523` |
| **MemBench** | KaLM-Embedding top-100 | `0.771` |
| **ConvoMem** | KaLM-Embedding top-100 | `0.667` |

### Rule 2 — Explicit `Shaped` vs. `Unshaped` Classification
A benchmark is **`Shaped`** if **any** of these is true (in the current version or any earlier version):
- Its format, length, chunking, or dialogue style was copied in synthetic training data;
- Its examples were used as seeds, templates, or few-shot prompts for generation;
- Its train split or same-source data was trained on;
- It was consulted for *any* decision (checkpoint, merge weight, calibration, hyperparameters, or data mix).

| Classification | Current Benchmarks |
| :--- | :--- |
| **`Shaped`** *(format-fit / dev / diagnostic — NEVER headline claims)* | `BEAM 100K`, `BEAM 1M`, `BEAM 10M` *(synthetic `beam_chunks`/`beam_turns` copy 3K chunk/dialogue format; `BEAM 100K` is dev)*; **Honcho suite** *(`DIALECTIC_RANK` informed training patterns)*; **LoCoMo** *(Hindsight dev for Profile B)*; **NanoBEIR-6 / NanoBEIR** *(dev selection)*; **all synthetic validation sets** |
| **`Unshaped`** *(independent evidence — headline claims allowed)* | **Real-trace blind set** *(Rule 6)*; **LongMemEval end-to-end** *(frozen-bank Hindsight)*; **LMEB** *(matched dataset list, excl. dev LoCoMo)*; **MTEB Eng v2 Retrieval**; **MIRACL**; **Belebele**; **LongEmbed** *(labeled 32K vs. 8K)*; **BRIGHT**; **KnowMeBench**; **MemBench**; **ConvoMem** |

### Rule 3 — Headline Claims Come Only from Unshaped Rows & Real Traces
Report `Shaped` rows in a separate, explicitly labeled section. They prove production-format fit; they do **not** prove general memory improvement.

### Rule 4 — Format-Invariance Test (Re-Chunking, Zero Retraining)
Re-chunk `BEAM 100K` and `BEAM 1M` at **`1,500`** and **`6,000`** characters alongside `3,000` characters, and run `hs-embed-1`, `base Harrier`, and `tuned Harrier` (and reranker pilot). **Decision rule:** if tuned-over-base gain at `1,500` or `6,000` chars drops below **50% of the gain at `3,000` chars**, treat the BEAM gain as format fitting.

### Rule 5 — Leave-One-Family-Out (LOFO) Ablation
Train once **without** the BEAM-shaped synthetic dialogue-chunk slice and report deltas on BEAM and on unshaped memory rows (`LMEB`, `KnowMeBench`, `MemBench`, `ConvoMem`). **Decision rule:** if BEAM loses `> 50%` of its gain while unshaped rows stay inside noise, that slice is benchmark fitting—keep it only if production needs that chunk format, and keep its rows out of headlines.

### Rule 6 — Real-Trace Blind Evaluation (Primary Evidence)
- Sample **100–200 real recall queries** from owner Hindsight or Honcho usage.
- Build each query's candidate pool as the **union of top results from every compared system** (eliminating retrieval bias).
- **Label blind:** shuffle candidates, hide system provenance, and score with a judge model **never used to generate or filter training data**.
- Never train on it; never select checkpoints/hyperparameters on it.
- *If real owner logs are unavailable, explicitly report that as an open gap—never substitute a synthetic set.*

### Rule 7 — Test-Access Log & Quarantine Suite
- Log every evaluation of any trained checkpoint on any test suite in [benchmarks/TEST_ACCESS_LOG.md](benchmarks/TEST_ACCESS_LOG.md) (date, checkpoint, suite, reason). Any test suite consulted for a decision immediately moves from `Unshaped` to `Shaped`.
- Maintain **one quarantine suite** (`LongMemEval` frozen-bank + real-trace set) prepared as a single scripted command that is **never executed during development** and run **once at release**.

### Rule 8 — Generation Hygiene
Synthetic generation prompts must never embed benchmark items or describe benchmark formats. Vary chunk lengths (e.g., `1,000–6,000` chars), metadata formats, names, and domains to cover real production usage rather than a single benchmark's template.

---

## 3. Decisive Comparisons & Statistical Rules

### Comparison A — Component Embedder
Three mandatory columns on every row, all run in our validated harness:
`hindsight-ai/hs-embed-1` | `base harrier-oss-v1-0.6b` | `tuned harrier-oss-v1-0.6b-hindsight-vN`

### Comparison B — Full Stack Inside Hindsight (Frozen-Bank 2×2)
The decisive test matching real Hindsight usage:
- **2×2 grid:** Embedder `{hs-embed-1, tuned Harrier}` × Reranker `{hs-rerank-1, mxbai LoRA}` + attribution rows **`base Harrier`** and **`base mxbai`** (plus **No-Reranker Stage-1** row to test whether reranking helps at all).
- **Frozen bank:** Ingest once so extracted memory text is **byte-identical** across every cell; rebuild only embedder-dependent indices (vectors and embedding-derived graph links).
- **Deterministic eval:** Fixed deterministic settings (`temperature=0`, fixed seed) for both answer and judge models.
- **Metrics:** **Post-boost R@10 against gold evidence** (primary) and **end-to-end answer accuracy** (secondary).

### Comparison C — Real Traces
Exact same systems as Comparison B evaluated under **Rule 6**.

### Statistical Rules
- **Known single-score binomial noise:** `BEAM 100K` (355 Qs) ≈ `±5 pts`; `BEAM 1M` (625 Qs) ≈ `±4 pts`; `BEAM 10M` (176 Qs) ≈ `±7 pts`. *(Note: on the card, 23M MiniLM ties `hs-embed-1` on BEAM 1M turns, so that row has low separation power.)*
- **Significance rule:** A row counts as a win **only** when the **paired 95% bootstrap CI** (`B ≥ 1,000`) on the difference excludes zero.
- **Clustered bootstrap:** Bootstrap **by conversation** whenever questions share a conversation (e.g., `LoCoMo` has 10 conversations).
- **MDE sizing:** Before final test runs, measure pairwise disagreement rates on dev to compute the **minimum detectable effect (MDE)** of each test suite and anchor non-inferiority margins to that MDE.

---

## 4. Future CPU Model Roadmap (After Harrier Teacher Is Final)

Do not start until the Harrier teacher is locked (any teacher change requires re-distilling):
1. **Why distillation (not shrinking Harrier):** A single Harrier layer (~15.7M params) exceeds the entire `hs-embed-1` transformer (~13M); layer pruning or quantization cannot reach CPU latency parity.
2. **Student backbone:** **`hotchpotch/bekko-embedding-v1-a25m`** (MIT, ModernBERT, 13 layers, width `384`, 8,192 tokens, 25M active / ~112M total—the exact base `hs-embed-1` was built from).
3. **Distillation objective:** Match **within-batch cosine similarity matrices** (bridges `1,024d` Harrier teacher → `384d` student) with **Matryoshka loss** at `384 / 256 / 128 / 64` dimensions.
4. **Prompt-free multilingual transfer:** Teacher encodes queries **with its prompt**; student encodes queries **bare (prompt-free)** across broad unlabeled + memory-shaped text in all **8 languages** (`en, es, fr, de, pt, ja, ko, zh`), with zero benchmark corpora.
5. **Serving & equal-size 4-column comparison:** Export **int8 ONNX** and serve on **TEI CPU** (identical serving path to `hs-embed-1`). Evaluate 4 columns:
   `hs-embed-1` | `untuned bekko-a25m` | `distilled student` | `tuned Harrier`
   *(The student vs. `hs-embed-1` is the equal-size, cleanest evidence for Goal 1; Rules 2–5 apply unchanged because the student inherits whatever the teacher fitted.)*

---

## 5. Mandatory Order of Work

1. **Reproduce the `hs-embed-1` (and `hs-rerank-1`) cards in our harness** (Rule 1).
2. **Rebuild the comparison table** with 3 columns (`hs-embed-1`, `base Harrier`, `tuned Harrier`), identical datasets, and zero composite means.
3. **Classify every benchmark (`Shaped` vs. `Unshaped`)** and begin logging in [benchmarks/TEST_ACCESS_LOG.md](benchmarks/TEST_ACCESS_LOG.md) (Rules 2 & 7).
4. **Run the BEAM re-chunking invariance test** at `1,500`, `3,000`, and `6,000` chars (Rule 4).
5. **Run the leave-one-family-out (LOFO) training ablation** without the BEAM-shaped slice (Rule 5).
6. **Build the frozen Hindsight memory bank and run Comparison B (2×2)** across embedders and rerankers.
7. **Build and blind-label the real-trace set** (Rule 6 / Comparison C).
8. **Only then decide whether to scale the `mxbai` reranker LoRA** (and later distill the CPU `bekko` student once Harrier is final).

---

## 6. Mandatory Final Report Contents

Every final release report / model card **must** contain:
- [ ] **Every row for every model**, including rows lost.
- [ ] **Parameters, hardware, and measured latency** next to every model.
- [ ] **`Unshaped` and `Shaped` rows in separate, clearly labeled sections** (headline claims strictly from Unshaped + Real Traces).
- [ ] **Paired 95% bootstrap CI** (query-level or conversation-clustered) on every reported difference.
- [ ] **Exact list of any model-card rows not reproduced**, and why (`"protocol differs"`).
- [ ] **Complete [benchmarks/TEST_ACCESS_LOG.md](benchmarks/TEST_ACCESS_LOG.md)** showing every test-suite run and the single release execution of the quarantine suite.
