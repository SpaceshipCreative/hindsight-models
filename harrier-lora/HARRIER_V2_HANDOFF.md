# Technical Handoff & Review Brief: `harrier-oss-v1-0.6b-hindsight-v1` → `v2` (English-Focused Tuning)

**Purpose of this document:** Provide a complete, self-contained audit of the current `SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1` embedding model, its training code, datasets, benchmark harness, and English evaluation results—along with concrete root-cause findings and a proposed `v2` tuning plan—for independent technical review and critique by another model.

---

## 1. Project Context, Constraints & Priorities

- **Base model:** `microsoft/harrier-oss-v1-0.6b` (`Qwen3Model`, 28 layers, `hidden_size=1024`, 16 attn / 8 KV heads, `head_dim=128`, `max_position_embeddings=32768`, `rope_theta=1000000`, `bfloat16`).
- **Pooling & tokenization:** Last-token pooling + L2 normalization (`1_Pooling/config.json`: `pooling_mode_lasttoken=true`). `tokenizer.json` has a `TemplateProcessing` post-processor that automatically appends `<|endoftext|>` (token ID `151643`) to every input.
- **Production role (Hindsight 3-engine memory stack):**
  - Decision Engine (`:8001`): `SpaceshipCreative/GLiDE-2B-hindsight-v2` (~6.1 GiB)
  - **Embedding Engine (`:8002`):** `SpaceshipCreative/harrier-oss-v1-0.6b-hindsight-v1` served via HuggingFace **TEI (`1.9.4`) strictly unprefixed** (~1.8 GiB)
  - Reranker Engine (`:8003`): `jinaai/jina-reranker-v3.5` (~5.4 GiB) — **available locally on-box for offline hard-negative filtering and cross-encoder distillation**.
- **Hardware:**
  - Training: **2× NVIDIA RTX 3090** (48 GiB combined VRAM, DDP + GradCache + gradient checkpointing).
  - Serving / Eval: 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GiB VRAM).
  - Synthetic data generation: Local LLM endpoint (`http://127.0.0.1:30000`, `thinkingmachines/Inkling-2-Mini`) + Ollama Cloud teachers (`glm-5.3`, `deepseek-v4.1-flash`, already used in `glide-lora/generate_v3_teacher_distill.py`).
- **User priority for `v2`:** **Maximize English benchmark and real-world English Hindsight retrieval performance.** Non-English languages (MIRACL non-en, Belebele PT/ZH-TW) are **not** a priority and do not need dedicated synthetic data or training budget.
- **Strict rule:** Zero benchmark contamination (`train`-split-only public datasets and clean-room synthetic data; no overlap with MTEB, NanoBEIR, LongEmbed, BEAM, or LMEB eval sets).

---

## 2. Repository File Map

| File | Role |
| :--- | :--- |
| `harrier-lora/train_harrier_lora.py` | 2-GPU DDP GradCache LoRA trainer (`r=16, alpha=32, dropout=0.05`, all 7 linear projections, `lr=1.5e-4`, `batch_size_per_gpu=32`, `n_hard_negs=3`, `max_len=3072`, `scale=20.0`, `anchor_weight=0.25`, `hard_neg_weight=0.35`) |
| `harrier-lora/build_public_retrieval.py` | Builds HotpotQA (`3,200`), SQuAD 2.0 (`2,400`), and synthetic 1.5K–3.5K token `long_needle` (`1,000`) from `train` splits |
| `harrier-lora/generate_synthetic_retrieval.py` | Builds programmatic `error_code` (`1,200`) & `rare_surname` (`1,000`), plus LLM-generated `cause_chain` (`140` pkts), `temporal_memory` + `beam_chunks`/`beam_turns` (`140` pkts), and `multilingual` (`120` pkts) |
| `harrier-lora/combine_retrieval.py` | Merges & shuffles `pub_*` + `synth_*` into `train.jsonl` (`8,793` rows) / `val.jsonl` (`1,083` rows) |
| `harrier-lora/merge_harrier.py` | Merges LoRA into drop-in TEI/SentenceTransformers checkpoint and verifies cosine parity (`min_cos > 0.999`) |
| `harrier-lora/eval_history.json` | Full held-out validation curve across steps `0, 100, 137 (ep1), 200, 274 (ep2), 300` |
| `harrier-lora/HF_README.md` | Published HuggingFace model card |
| `benchmarks/eval_embed_mteb.py` | Unprefixed eval: NanoBEIR (13), Belebele PT/ZH-TW, MIRACL (7 langs), MTEB Eng v2 Retrieval (10) |
| `benchmarks/eval_embed_long_memory.py` | Unprefixed eval: LongEmbed long docs (4, 32K), LongEmbed needle/passkey (2, 32K), BEAM 100K/1M, LMEB (22 families) |
| `benchmarks/results/embed_mteb_harrier_hindsight_v1.json` | Archived MTEB/NanoBEIR/MIRACL/Belebele scores for Harrier v1 |
| `benchmarks/results/embed_long_harrier_hindsight_v1.json` | Archived LongEmbed/BEAM/LMEB scores for Harrier v1 |

---

## 3. Complete English Benchmark Breakdown (`v1`, Strictly Unprefixed)

### 3.1 Summary vs. `hs-embed-1` (English-Relevant Columns)

| Benchmark Column | Metric | `hs-embed-1` (112M) | `harrier-v1` (0.6B) | Delta |
| :--- | :---: | :---: | :---: | :---: |
| **NanoBEIR** (13 tasks) | nDCG@10 | `61.3` | `63.1` | `+1.8` |
| **MTEB English v2 Retrieval** (10 tasks) | nDCG@10 | `50.8` | `52.0` | `+1.2` |
| **MIRACL English (`en`)** | nDCG@10 | — | `51.17` | — |
| **LongEmbed, long docs** (4 tasks, 32K) | nDCG@10 | `58.6` | `67.7` | `+9.1` |
| **LongEmbed, needle & passkey** (256–32K) | nDCG@1 | `75.1` | `79.6` | `+4.5` |
| **BEAM 100K** (3K-char chunks, 355 Qs) | R@10 / R@1 | `46.5` / — | `76.9` / `26.5` | `+30.4`\* |
| **BEAM 1M** (3K-char chunks, 625 Qs) | R@10 / R@1 | `32.7` / — | `64.3` / `18.7` | `+31.6`\* |
| **BEAM 1M** (turn-level, 625 Qs) | R@10 / R@1 | `37.5` / — | `63.7` / `19.2` | `+26.2`\* |
| **LMEB** (all 22 families; see Harness Bug #1!) | nDCG@10 | `52.3` | `44.9`\* | `−7.4`\* |

*\*BEAM scores hit-any-gold-turn in top 10. LMEB score is severely impacted by the `candidates.jsonl` harness bug described in Section 4.1.*

### 3.2 Granular Per-Task Scores (Sorted Weakest → Strongest)

- **MTEB English v2 Retrieval (`52.0` mean):**
  - **`SCIDOCS`: `8.14`** ← extreme outlier
  - `ClimateFEVERHardNegatives`: `30.05`
  - `FiQA2018`: `42.97`
  - `CQADupstackUnixRetrieval`: `46.39`
  - `Touche2020Retrieval.v3`: `49.75`
  - `ArguAna`: `59.30`
  - `CQADupstackGamingRetrieval`: `60.88`
  - `TRECCOVID`: `66.79`
  - `HotpotQAHardNegatives`: `70.49`
  - `FEVERHardNegatives`: `85.64`
- **NanoBEIR (`63.1` mean):**
  - `NanoNFCorpusRetrieval`: `33.73`
  - `NanoClimateFeverRetrieval`: `38.86`
  - `NanoTouche2020Retrieval`: `41.79`
  - `NanoSCIDOCSRetrieval`: `47.70`
  - `NanoFiQA2018Retrieval`: `55.01`
  - `NanoDBPediaRetrieval`: `62.42`, `NanoMSMARCO`: `62.93`, `NanoArguAna`: `63.42`, `NanoNQ`: `63.85`, `NanoSciFact`: `78.18`, `NanoHotpotQA`: `86.02`, `NanoFEVER`: `92.89`, `NanoQuora`: `93.61`
- **LongEmbed Long Docs (`67.7` mean at 32K):**
  - **`LEMBNarrativeQARetrieval`: `44.86`**
  - **`LEMBQMSumRetrieval`: `45.14`**
  - `LEMBWikimQARetrieval`: `83.64`
  - `LEMBSummScreenFDRetrieval`: `97.31`
- **LongEmbed Needle & Passkey (`79.6` mean, nDCG@1 at 256–32K):**
  - **`LEMBNeedleRetrieval`: `74.50`**
  - `LEMBPasskeyRetrieval`: `84.75`
- **LMEB 22 Families (`44.9` mean, unprefixed, pre-harness-fix):**
  - Dialogue (mean `25.8`): `LongMemEval` `11.28`, `MemBench` `11.53`, `TMD` `21.60`, `REALTALK` `33.28`, `ConvoMem` `36.78`, `LoCoMo` `40.34`
  - Semantic: `QASPER` `24.97`, `NovelQA` `25.35`, `PeerQA` `26.32`, `ESG-Reports` `34.27`, `LooGLE` `55.61`, `Covid-QA` `57.92`, `SciFact` `73.45`, `MLDR` `77.89`
  - Procedural: `DeepPlanning` `25.73`, `Gorilla` `38.07`, `Proced_mem_bench` `52.41`, `ToolBench` `59.34`, `ReMe` `61.78`, `MemGovern` `82.81`
  - Episodic: `KnowMeBench` `45.34`, `EPBench` `91.00`

### 3.3 Internal Validation Curve (`harrier-lora/eval_history.json`, Unprefixed, 1,083 Qs × 4,776 Docs)

| Step (Epoch) | Overall nDCG@10 | Overall R@1 | `general_en_replay` nDCG@10 | `hotpot_multihop` nDCG@10 | `long_needle` R@1 | `beam_chunks` R@1 / nDCG@10 | `cause_chain` R@1 / HN_R@1 | `rare_surname` R@1 / HN_R@1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` (base) | `68.10` | `54.85` | `90.90` | `84.28` | `4.46` | `0.00 / 47.29` | `17.54 / 43.86` | `18.75 / 93.75` |
| `100` (0.73) | `85.26` | `75.81` | `90.80` | `89.41` | `92.86` | `0.00 / 58.77` | `28.07 / 96.49` | `26.79 / 100.0` |
| **`137` (1.00, best)** | **`86.00`** | **`77.47`** | **`91.55`** | **`90.79`** | **`92.86`** | `0.00 / 59.80` | `31.58 / 96.49` | `27.68 / 100.0` |
| `200` (1.46) | `85.33` | `75.99` | `90.09` | `89.65` | `92.86` | `0.00 / 57.17` | `29.82 / 96.49` | `26.79 / 100.0` |
| `274` (2.00) | `85.57` | `76.73` | `90.55` | `89.91` | `92.86` | `0.00 / 59.60` | `29.82 / 96.49` | `27.68 / 100.0` |
| `300` (2.19) | `85.23` | `76.27` | `90.33` | `89.09` | `92.86` | `0.00 / 61.01` | `29.82 / 96.49` | `27.68 / 100.0` |

**OOD Cosine Margin Stress Test (`v1` vs base, unprefixed):**
- 1-char error code (`ERR-9142` vs `ERR-9147`): `+0.0026` → `+0.2231` (86×)
- Unseen rare surname (`Szymankiewicz` vs `Szymanski`): `+0.0158` → `+0.0989` (6.3×)
- Causal chain (504 timeouts → dropped DB index): `+0.1098` → `+0.2509` (2.3×)
- Temporal month (Feb 2026 expiry vs Aug 2025 renewal): `+0.0376` → `+0.1583` (4.2×)

---

## 4. Verified Bugs & Root-Cause Findings

### 4.1 Eval Harness Bug: LMEB Ignores `candidates.jsonl` (`benchmarks/eval_embed_long_memory.py` L265–316)
- Verified directly on `KaLM-Embedding/LMEB`: `Dialogue/LongMemEval` ships `candidates.jsonl` mapping each `scene_id` (e.g., `scene_0`) to its ~40–50 session IDs (`scene_0_session_1`, ...), and queries are scene-scoped (`scene_56_q_0`: *"What degree did I graduate with?"*).
- `eval_embed_long_memory.py` currently ranks every query against the **entire pooled global `corpus.jsonl`** across all ~500 users/scenes, explaining why `Dialogue/LongMemEval` (`11.28`) and `Dialogue/MemBench` (`11.53`) collapsed.
- **Missing baseline:** Base `microsoft/harrier-oss-v1-0.6b` (unprefixed) was never evaluated with `eval_embed_mteb.py` or `eval_embed_long_memory.py`, so we cannot yet separate LoRA v1 regressions (notably `SCIDOCS = 8.14`) from base unprefixed ceilings.

### 4.2 Training Bug: Anchor Loss Pulls Unprefixed Queries Back Toward Base Harrier's Broken Unprefixed Space (`harrier-lora/train_harrier_lora.py` L263–294, L339–350)
- `queries` are formatted 50% unprefixed and 50% prefixed (`HARRIER_QUERY_PREFIX`).
- Then `q_base` is computed via `disable_adapter()` on the **same** `queries` list.
- For the 50% unprefixed queries, `anc_q = (1 - cos(q_ft, q_base)) * am_q` actively pulls the fine-tuned unprefixed query vector **toward base Harrier's degraded unprefixed query vector** instead of toward base Harrier's **prefixed** query vector.
- **Fix:** Always compute `q_base` on the **prefixed** query (`HARRIER_QUERY_PREFIX + r["query"]`, or task-specific instruction prompt from `mteb_v2_eval_prompts.json`), turning the anchor into **prompt-to-promptless self-distillation**.
- **Secondary DDP scaling bug (L339–350):** `contrast_loss` is multiplied by `world_size` to compensate for `dist.all_reduce(..., op=AVG)` on L384, whereas `anc_loss` is added without multiplying by `world_size`—silently halving effective `anchor_weight` on 2 GPUs (`0.125` instead of `0.25`).

### 4.3 Training & Data Bug: Severe False In-Batch Negatives & Query Collisions
Directly visible in `eval_history.json` (`beam_chunks` R@1 = `0.0%`, `cause_chain` R@1 = `31.6%`, `rare_surname` R@1 = `27.7%`):
1. `generate_synthetic_retrieval.py` (L396–408): `cause_chain` writes **3 separate rows (`h1`, `h2`, `joint`) with the identical `query`**. When 2+ land in the same batch, InfoNCE treats another true positive as a negative.
2. `generate_synthetic_retrieval.py` (L432–440): `beam_chunks` and `beam_turns` share the **identical `dialogue_query`**, with the short turn embedded verbatim inside the 3K chunk. They fight each other in InfoNCE (and the turn always wins Rank 1 in val, pinning `beam_chunks` R@1 to `0.0%`).
3. `generate_synthetic_retrieval.py` (L224–259): 1,000 `rare_surname` rows use only 42 train / 8 val surnames (~21 train / ~14 val notes per surname) with underspecified queries (`"Find the note mentioning {surname}."`), guaranteeing multiple valid positives per query collide as false in-batch negatives.
4. `build_public_retrieval.py` (L59): HotpotQA randomly keeps only 1 of the 2 supporting facts (`pos = sup_docs[cnt % 2]`), discarding valid multi-hop evidence.
5. `train_harrier_lora.py` (L269–270): Pads `len(negs) < n_hard_negs` by duplicating `negs[0]` (triggered when LLM packets return 2 negatives).
6. `train_harrier_lora.py` (L283 vs L358): GradCache Pass 1 runs in `.eval()` (dropout 0) while Pass 2 runs in `.train()` (`lora_dropout=0.05`), introducing minor gradient-cache bias.

### 4.4 Severe English Data Skew & Domain Blind Spots
Approximate v1 training composition (`8,793` rows total):
- `~63%` Wikipedia QA (`hotpot_multihop` + `squad2_retrieval`)
- `~31%` narrow 1-to-5 template programmatic data (`error_code`, `rare_surname`, 2-template `long_needle`)
- `~3%` conversational dialogue (`beam_chunks`/`beam_turns`)
- `~3%` non-English (`multilingual_*`)
- **`0%` scientific/citation/title-to-abstract** (`SCIDOCS 8.14`, `QASPER 24.97`, `PeerQA 26.32`, `NanoNFCorpus 33.73`)
- **`0%` claim-verification / argument / non-question queries** (`ClimateFEVER 30.05`, `Touche2020 49.75`, `SCIDOCS` bare paper titles)
- **`0%` technical Q&A / code / API / tool docs** (`CQADupstackUnix 46.39`, `Gorilla 38.07`)
- **`0%` financial / corporate reports** (`FiQA2018 42.97`, `ESG-Reports 34.27`)
- **`0%` long narrative / meeting comprehension (>3K tokens)** (`NarrativeQA 44.86`, `QMSum 45.14`, `NovelQA 25.35`)

### 4.5 Optimization & Length Bottlenecks
- **Early overfitting:** Validation peaked at step `137` (end of epoch 1) and declined at steps `200, 274, 300` (`lr=1.5e-4` on `8.8K` rows is too hot/small).
- **Small contrast batch & heterogeneous shuffling:** `global_bs=64` (`256` docs/step) with random cross-task mixing produces mostly trivial easy in-batch negatives.
- **No teacher/cross-encoder distillation:** Pure hard-label InfoNCE misses graded relevance nuance despite having `jinaai/jina-reranker-v3.5` already deployed locally.
- **Training length ceiling (`max_len=3072`):** Never trains on 4K–16K sequences despite 32K LongEmbed and 4K LMEB evaluation.
- **No WiSE-FT merge sweep:** Unlike GLiDE v3 (`wise03/04/05`), Harrier v1 merged at raw `alpha=1.0`.

---

## 5. Proposed `harrier-oss-v1-0.6b-hindsight-v2` Plan

### Phase 0 — Fast Diagnostics (Zero Retraining)
1. Patch `benchmarks/eval_embed_long_memory.py` to honor `candidates.jsonl` in LMEB whenever present.
2. Run unmodified `microsoft/harrier-oss-v1-0.6b` (unprefixed) on all English columns of `eval_embed_mteb.py` and `eval_embed_long_memory.py` to establish exact base deltas.
3. Add `--merge-alpha` (WiSE-FT: `W = W_base + alpha * ΔW`) to `harrier-lora/merge_harrier.py` and sweep `alpha ∈ {0.4, 0.6, 0.8, 1.0}` on the existing v1 adapter to measure OOD recovery (especially `SCIDOCS`).

### Phase 1 — Trainer & Objective Upgrades (`train_harrier_lora.py`)
1. **Prefixed-teacher self-distillation anchor:** Always encode `q_base` using base Harrier (`disable_adapter()`) with the appropriate query instruction prefix (web search / citation / claim / STS prompt), and fix the `world_size` multiplier on `anc_loss`.
2. **Cross-encoder distillation (`jinaai/jina-reranker-v3.5`):** Offline-score `[pos, hard_neg_1..K]` with local `jina-reranker-v3.5` (and optionally `harrier-oss-v1-27b` or `Qwen3-Embedding-8B` embeddings if practical). Add temperature-scaled **KL divergence + MarginMSE** over local candidate tuples alongside InfoNCE.
3. **False-negative protection & multi-positive InfoNCE:**
   - Assign `group_id` to related pairs and mask same-group in-batch docs (or support multi-positive InfoNCE for HotpotQA 2-hop and `cause_chain`).
   - Add dynamic in-batch false-negative masking (`sim_teacher > 0.95 * sim_pos`).
4. **Larger task-homogeneous GradCache batches:** Increase `global_bs` from `64` → **`256`** (`128/GPU`) with **`5–7` mined hard negatives** (`1,536–2,048` docs/step), sampled in **task/domain-homogeneous batches** so in-batch negatives are genuinely hard. Filter mined negatives via `jina-reranker-v3.5` (`score < pos_score - 0.15`).
5. **Capacity, LR & mode ratio:**
   - Test `r=32` with `use_rslora=True` and `lora_dropout=0.0` (consistent GradCache Pass 1/2), `lr=5e-5`–`8e-5`, vs. full-parameter FT at `1e-5`–`2e-5`.
   - Shift query mode from `50/50` to **`80% unprefixed / 20% prefixed`**.
6. **2-stage length curriculum + WiSE-FT:**
   - Stage 1 (~80–85% steps): `max_len=3072` (fast, huge contrast batches).
   - Stage 2 (~15–20% steps, lower LR): `max_len=8192`–`12288` on real long-doc QA + natural needles.
   - Final merge: WiSE-FT sweep (`alpha ∈ [0.5, 1.0]`) against held-out English benchmarks.

### Phase 2 — English-First `v2` Training Dataset (~50K–80K Rows, Strictly `train` Splits)
Drop non-English synthetic packets; allocate 100% to English:

| Category | Share | Target Benchmarks | Clean `train`-Split / Synthetic Sources |
| :--- | :---: | :--- | :--- |
| General English + query-style diversity | ~25% | NanoBEIR, MTEB Eng v2, MIRACL-en | MS MARCO passages (hard-mined), Natural Questions, HotpotQA (multi-positive), SQuAD 2.0; mix full questions + short keyword queries |
| Scientific / citation / claim / bare-title | ~15% | **SCIDOCS (`8.14`)**, ClimateFEVER, NFCorpus, QASPER, PeerQA | SPECTER2 / S2ORC title→cited-abstract pairs, FEVER `train`, PubMedQA / BioASQ `train` |
| Technical, financial & argumentative | ~15% | FiQA2018, CQADupstackUnix, Touche2020, ESG-Reports, Gorilla | StackExchange Q&A (disjoint from CQADupstack eval forums), FinQA / TAT-QA `train`, synthetic API/tool-doc & debate/argument pairs |
| Multi-session conversational & agent memory | ~20% | BEAM R@1/R@10, LMEB Dialogue (`LongMemEval`, `LoCoMo`, `ConvoMem`, `REALTALK`) | Clean-room LLM multi-session English chats: personal preferences, knowledge updates/superseding facts, relative temporal queries, 3K chunks + turns (with `group_id` masking) |
| Long-doc comprehension & natural needles | ~15% | LongEmbed (`NarrativeQA`, `QMSum`, `Needle`), `NovelQA` | NarrativeQA `train`, QMSum `train`, QuALITY `train`, MuSiQue/2WikiMultihopQA `train` packed to 4K–12K tokens + diverse LLM-written natural needles (replacing 2 rigid passkey templates) |
| Hindsight operational precision | ~10% | OOD stress tests, Hindsight production recall | `error_code`, `rare_surname` (500+ unique names, unambiguous queries), multi-positive `cause_chain`, `temporal_memory` with LLM-varied phrasings |

---

## 6. Specific Questions for the Evaluating Model

Please critique this analysis and proposal, paying special attention to:

1. **Root cause of `SCIDOCS = 8.14`:** Is bare-title unprefixed citation retrieval mostly a base-Harrier prompt-dependency issue, a LoRA v1 question-bias regression, or an MTEB evaluation quirk—and will mixing SPECTER2 bare-title pairs + prefixed-teacher anchoring fix `SCIDOCS` without hurting standard Q&A retrieval (`NanoBEIR` / `BEAM` / `Hindsight`)?
2. **LoRA (`r=32`, `rsLoRA`) vs. Full Fine-Tuning on 0.6B:** At 50K–80K English examples on 2× RTX 3090, is LoRA + WiSE-FT strictly safer for preserving Harrier-0.6B's distilled 27B geometry, or would low-LR full fine-tuning + WiSE-FT yield meaningfully higher MTEB/LMEB gains?
3. **Distillation design:** Using `jinaai/jina-reranker-v3.5` (cross-encoder) as a KL + MarginMSE teacher vs. also distilling from a larger bi-encoder (e.g., `harrier-oss-v1-27b` or `Qwen3-Embedding-8B`)—what loss weighting, temperature ($\tau$), and score calibration do you recommend so cross-encoder logits don't clash with InfoNCE cosine scaling (`scale=20` vs `33–50`)?
4. **Contamination / Leakage Audit:** Are there any subtle leakage risks between the proposed public `train` sources (MS MARCO, NQ, HotpotQA, SPECTER2/S2ORC, FEVER, StackExchange, NarrativeQA `train`, QMSum `train`, QuALITY `train`) and the 5 evaluation suites (`NanoBEIR`, `MTEB(eng, v2)`, `LongEmbed`, `BEAM`, `LMEB`)? For example, `LEMBNarrativeQARetrieval` / `LEMBQMSumRetrieval` splits vs. HF `train` splits, or `CQADupstack` forum overlap.
5. **Long-context training feasibility on 2× RTX 3090:** Best practical recipe for Stage 2 (`max_len=8192`–`12288`) with GradCache + FlashAttention-2 without OOMing or degrading short-query retrieval (e.g., mixed short+long batches vs. pure long Stage 2 + model soup).
6. **Anything missed:** Are there higher-leverage architectural, pooling, prompt-baking, hard-negative mining, or evaluation ideas (e.g., `scale`/temperature tuning, bidirectional InfoNCE, Matryoshka, or Hindsight-specific failure modes) that should be prioritized ahead of anything listed above?
