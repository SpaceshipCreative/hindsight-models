# Technical Proposal: **Vetti Rerank 1.5B v2** (`vetti-rerank-1.5b-v2`)

**Author:** Antigravity Engineering  
**Date:** `2026-12-07`  
**Status:** Proposal (Ready for Review / Execution)  
**Target Model:** **`Vetti Rerank 1.5B v2`** (`vetti-rerank-1.5b-v2`, Apache 2.0)  
**Base Architecture:** `mixedbread-ai/mxbai-rerank-large-v2` (`1.54B` `Qwen2ForCausalLM`, 28 layers, hidden dim `1,536`, Apache 2.0)  
**Build Host:** Blackwell (`RTX PRO 6000 Blackwell Max-Q`, `96 GiB` total; **`18.2 GiB` free VRAM** alongside untouched production containers `:30000`, `:8001`, `:8002`, `:8003`)  
**Governance References:** [RERANKER_PLAN.md](RERANKER_PLAN.md), [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md), [RELEASE_REPORT_V1.md](reranker-lora/RELEASE_REPORT_V1.md), [TEST_ACCESS_LOG.md](benchmarks/TEST_ACCESS_LOG.md)

---

## 1. Executive Summary & V2 Objectives

**Vetti Rerank 1.5B v1** (`vetti-rerank-1.5b`) solved our immediate commercial-licensing objective (replacing `CC BY-NC 4.0` `jinaai/jina-reranker-v3.5` on `:8003`) and achieved **4 statistically significant wins over live `Jina 3.5`** (`LongMemEval +4.53`, `ConvoMem +6.35`, `MemBench +3.24`, `NanoBEIR-13 +1.35`) and **5 statistically significant wins over untuned `mxbai-rerank-large-v2`** (`LongMemEval +0.64`, `KnowMeBench +1.08`, `ConvoMem +1.09`, `Hindsight RRF-50 +3.45`, `Honcho RRF-50 +2.54`), while running `3.8×–27×` faster on native `vllm serve` with **0 OOMs** at the same `10%` GPU memory cap (`9.5 GiB`) where live `Jina 3.5` suffered `718` OOM fallbacks.

However, our complete 5-system measurement exposed **three clear, fixable performance ceilings** in `v1`:
1. **`KnowMeBench`:** `Vetti 1.5B v1` (`56.48`) trails live `Jina 3.5` (`60.47`, `-3.99` SIG) and pointwise `Qwen/Qwen3-Reranker-8B` (`60.11`).
2. **`Honcho RRF-50` (`observation`):** `Vetti 1.5B v1` (`83.15` overall / `72.60` `observation`) trails live `Jina 3.5` (`84.06` / `76.97`) and `Qwen3-Reranker-8B` (`83.24` / `75.26`).
3. **`BRIGHT-12` & `NanoSCIDOCS` (reasoning-intensive & scientific retrieval):** `Vetti 1.5B v1` dipped `-0.50` vs. base on `BRIGHT-12` (`14.86 → 14.34` macro; trailing `Jina 3.5` `16.95` by `-2.62`) and trailed `Jina 3.5` on `NanoSCIDOCS` (`34.01` vs. `40.88`).

### V2 Target Outcomes (Without Changing Serving Footprint or Latency)
1. **Beat live `Jina 3.5` across the board** — closing and reversing the `KnowMeBench` (`56.48 → ≥ 60.5`), `Honcho RRF-50` (`83.15 → ≥ 85.0`, `observation 72.60 → ≥ 77.5`), and `BRIGHT-12` (`14.34 → ≥ 17.5`) gaps while further lifting `LongMemEval` (`90.18 → ≥ 91.0`), `Hindsight RRF-50` (`85.84 → ≥ 87.0`), `ConvoMem` (`74.24 → ≥ 75.5`), `MemBench` (`82.27 → ≥ 83.0`), and `NanoBEIR-13` (`69.15 → ≥ 70.0`).
2. **Preserve zero-regression production deployment:** Identical `1.54B` Apache 2.0 `Qwen2ForSequenceClassification` artifact (`~3.09 GB` `bf16`), identical native `vllm serve` latency (`~66 ms` p50 `N=50`, `~323 ms` `N=300`), `0` OOMs at `--gpu-memory-utilization 0.10 --max-model-len 16384`, exact bitwise `lm_head[[15, 16]]` invariance, and calibrated Profile A / Profile B `--pooler-config`.
3. **Strict Anti-Benchmaxing & Licensing Purity:** Zero MS MARCO, zero CC BY-SA (including **zero StackExchange**), zero proprietary frontier APIs, zero Jina (`CC BY-NC 4.0`) labels, strict pointwise capability boundary (no implicit supersession or relative-time negatives), and fresh untouched evaluation suites (Rule 7).

---

## 2. Empirical Root-Cause Diagnosis of `Vetti Rerank 1.5B v1`

### 2.1 Quantitative Evidence From Saved `v1` Runs

| Suite / Category | Base `mxbai` | `Vetti v1` (`α=0.50`) | `Vetti v1 ep1` (`α=1.0`) | Pointwise `Qwen3-8B` | Live `Jina 3.5` | Diagnosed Root Cause |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `KnowMeBench` — `mnestic_trigger_analysis` | `62.94` | `64.75` | `65.91` | `67.76` | **`71.32`** | Low-lexical-overlap episodic/emotional trigger retrieval absent in `v1` |
| `KnowMeBench` — `information_extraction` | `76.15` | `76.09` | `77.98` | **`83.63`** | `82.01` | Scattered multi-evidence extraction suppressed by 1-pos binary BCE |
| `KnowMeBench` — `temporal_reasoning` | `41.73` | `42.79` | `44.78` | **`47.59`** | `46.33` | Implicit narrative timelines (no `[Date:]` prefix) |
| `KnowMeBench` — `adversarial_abstention` | `46.50` | `48.30` | `48.76` | **`50.31`** | `49.34` | `α=0.50` dilution gave back half of `α=1.0` gain |
| `Honcho RRF-50` — `observation` | `67.79` | `72.60` | `72.25` | `75.26` | **`76.97`** | Abstract inferred preferences/habits vs. explicit ops paraphrases |
| `MemBench` — `preference` | `84.80` | `83.93` | `77.27` | *(75.81 overall)* | **`88.11`** | Hard binary BCE over-sharpening destroyed graded preference ranking at `α=1.0` |
| `BRIGHT-12` (`leetcode`, `robotics`, `bio`, `earth`) | `14.86` | `14.34` (`-0.52`) | — | `~26+` *(lit.)* | **`16.95`** | Anchor MSE pinned to untuned `mxbai`'s weak reasoning ceiling (`14.86`) |
| `NanoSCIDOCS` | `34.90` | `34.01` | — | — | **`40.88`** | Weak scientific concept-matching; `mxbai` anchor cannot teach reasoning |

### 2.2 The Four Structural Bottlenecks in `v1`

1. **Bottleneck 1 — Binary Pairwise BCE Over-Sharpening & Forced WiSE-FT Dilution (`α = 0.50`):**
   - `train_reranker.py` trained on shuffled individual pairs using hard `0/1` `BCEWithLogits(s - 6.0, y; pos_weight=2.5)`.
   - By Epoch 2 (`step 736`), `val_bce` fell to `0.0449` and `val_margin_gap` inflated from `8.06` to **`13.72`** (`pos +11.25`, `neg -2.47`).
   - Because positives and negatives for the same query were not even guaranteed to appear in the same microbatch, and every non-gold candidate was driven hard toward `-2.5`, fine-grained relative ranking among partially relevant candidates collapsed on `MemBench` (`82.30 → 81.28`, `preference` cratering to `77.27` at `α=1.0`) and `LoCoMo_dev` (`70.46 → 69.59`).
   - To recover `MemBench` (`82.27`) and `LoCoMo_dev` (`70.81`), we had to scale the LoRA delta down to **`α = 0.50`**, surrendering `+1.13` pts on `KnowMeBench` (`57.61 → 56.48`) and `+0.69` pts on `ConvoMem` (`74.93 → 74.24`).

2. **Bottleneck 2 — Domain Monoculture, Lexical Mirroring & Single-Positive Bias:**
   - All 20 synthetic domains in [build_dataset.py](reranker-lora/build_dataset.py#L49-L70) were enterprise/STEM operations (`Kubernetes`, `SWIFT`, `qPCR`, `firmware`, `semiconductor packaging`). Zero personal life, coaching, hobbies, family/social, health, travel, or assistant-persona domains existed.
   - Even `consolidated_observations` mirrored explicit topic keywords between query and observation. Real personal memory (`KnowMeBench`, `MemBench preference`, `Honcho observation`) frequently requires **zero-lexical-overlap inference** (query asks an abstract trigger/preference question; positive memory is a concrete episodic anecdote).
   - Over `85%` of `v1` synthetic lists contained **exactly 1 positive**. On multi-evidence queries (`KnowMeBench information_extraction`, `MemBench aggregative`, `LongMemEval multi_session`), single-positive binary training encourages suppressing 2nd/3rd relevant items.

3. **Bottleneck 3 — Anchor Ceiling Trap on Reasoning-Intensive Retrieval:**
   - `v1`'s Anchor Margin MSE (`λ = 0.15 * MSE(s_ft, s_base)`) successfully prevented general-retrieval collapse (`anchor_val_mae = 0.0993`, `Disjoint NanoBEIR-6 = 71.55`), **but mathematically caps general/reasoning performance at untuned `mxbai-rerank-large-v2`** (`BRIGHT-12 = 14.86`, `NanoSCIDOCS = 34.9`).
   - Pointwise **`Qwen/Qwen3-Reranker-8B` (Apache 2.0)** proves that a pointwise cross-encoder *can* beat `Jina 3.5` on `KnowMeBench` (`information_extraction 83.63`, `temporal 47.59`, `abstention 50.31`), nearly match `Jina 3.5` on `Honcho observation` (`75.26`), and dominate `BRIGHT-12`. Earlier we rejected *unconditional* `Qwen3-8B` distillation because it trails `mxbai` on `MemBench`/`ConvoMem`. **Gated / slice-selective distillation** resolves this cleanly: distill `Qwen3-8B` *only* where it is empirically superior, while preserving `mxbai` anchoring on factoid/dialogue slices.

4. **Bottleneck 4 — Low Adapter Capacity (`r=16`), Round-1 Negatives, and Train/Serve BPE Mismatch:**
   - `v1` updated only `1.18%` of parameters (`r=16`, `18.46M` params, `5.78 GiB` VRAM out of `18.2 GiB` available).
   - Negatives were mined solely by Stage-1 (`Harrier v1` + BM25); many are trivial (`p < 0.01`) for `Vetti 1.5B v1`.
   - `train_reranker.py`'s `MxbaiEncoder.encode()` encoded `query:` and `\ndocument:` separately, splitting Qwen2 merged BPE tokens `?\n` (`5267`) and `.\n` (`624`) that vLLM merges when tokenizing `mxbai_rerank_v2.jinja`. We fixed this in [eval_reranker_suite.py](benchmarks/eval_reranker_suite.py#L483-L491), leaving a minor train/serve tokenization mismatch in `v1`.

---

## 3. Architecture, Tokenization Parity & Capacity Plan

### 3.1 Exact Train/Serve BPE Tokenization Parity (`train_reranker.py`)
Replace split-piece encoding in `MxbaiEncoder.encode()` with single-string tokenization matching vLLM (`mxbai_rerank_v2.jinja`) bit-for-bit whenever `len(ids) <= max_length`:

```python
def encode(self, query: str, doc: str) -> list[int]:
    full = f"{MXBAI_PREFIX}query: {query}\ndocument: {doc}\n{MXBAI_TASK_PROMPT}{MXBAI_SUFFIX}"
    ids = self.tok.encode(full, add_special_tokens=False)
    if len(ids) <= self.max_length:
        return ids
    # Budget-preserving fallback only when total length exceeds max_length:
    q_ids = self.tok.encode(f"query: {query}", add_special_tokens=False, truncation=True, max_length=min(1024, self.max_length // 3))
    doc_budget = max(64, self.max_length - self.overhead - len(q_ids) - 4)
    d_trunc = self.tok.decode(
        self.tok.encode(doc, add_special_tokens=False, truncation=True, max_length=doc_budget),
        skip_special_tokens=False,
    )
    return self.tok.encode(
        f"{MXBAI_PREFIX}query: {query}\ndocument: {d_trunc}\n{MXBAI_TASK_PROMPT}{MXBAI_SUFFIX}",
        add_special_tokens=False,
    )[: self.max_length]
```

**Startup assertion added to `train_reranker.py`:** Render `mxbai_rerank_v2.jinja` on a probe pair and assert `enc.encode(q, d) == tok.encode(rendered, add_special_tokens=False)` (0 token diffs).

### 3.2 Adaptation Capacity & Blackwell VRAM Budget (`≤ 18.2 GiB` Free)

In all configurations, **`embed_tokens` and `lm_head` remain strictly frozen** (`tie_word_embeddings=true`; float32 2-row projection $s = h_{\text{last}} \cdot (w_{16} - w_{15})$ never allocates `[B, L, 151936]` vocab logits).

| Configuration | Trainable Params | Optimizer | Est. Peak VRAM (`listwise packed`, `gc=True`) | Pros / Risks | Role in V2 |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **`r=16` LoRA** *(v1 baseline)* | `18.46M` (`1.18%`) | AdamW fp32 | `5.8 GiB` | Low capacity for reasoning distillation | Loss-only ablation (`v2-abl-A`) |
| **`r=64, α=128` LoRA + `RMSNorm`** *(primary)* | `73.94M` (`4.54%`) | AdamW fp32 | `~9.2 GiB` | 4× capacity; exact WiSE-FT scaling; zero base drift risk; clean adapter export | **Primary V2 architecture (`v2-full-lora`)** |
| **Full-Param `bf16` SFT** *(frozen embed/lm_head)* | `1,310M` (`84.9%`) | `bitsandbytes` 8-bit AdamW | `~12.6 GiB` | Max reasoning capacity; higher catastrophic-forgetting risk (mitigated via `lr=6e-6` + WiSE-FT) | Conditional ablation (`v2-full-sft`) if `r=64` plateaus on `BRIGHT` / `KnowMeBench` |

*Note on `RMSNorm` (`modules_to_save` in PEFT):* Making `input_layernorm`, `post_attention_layernorm`, and final `model.norm` trainable adds only `~86K` params while significantly improving logit calibration and cross-domain adaptation under distillation. During WiSE-FT merge (`α`), `RMSNorm` weights are interpolated identically: $\theta_{\text{norm}}(\alpha) = (1 - \alpha)\theta_{\text{norm}}^{\text{base}} + \alpha \theta_{\text{norm}}^{\text{ft}}$.

---

## 4. V2 Training Objective: Listwise Ranking + Gated Dual-Teacher Distillation

### 4.1 List-Packed Batching (`ListPackedBatchSampler`)
A major structural upgrade in `train_reranker.py` is replacing pair-level shuffling with **query-level list packing**:
- Every training step samples whole candidate lists $L_k = (q_k, \{d_{k,1}, \dots, d_{k,M_k}\})$ where $M_k \in [6, 16]$ (all positives + constructed negatives + Round-2 mined negatives for query $q_k$ are evaluated together!).
- **Memory-safe chunked forward/backward for listwise gradients:** For a list of $M_k = 16$ long dialogue/reasoning documents (up to `4,096` tokens each), running all 16 documents in a single GPU batch would spike activations. Instead, we use **GradCache-style exact two-pass listwise accumulation** (or sub-batching with `max_tokens_per_microbatch = 8192`):
  1. **Pass 1 (`torch.no_grad`):** Compute exact float32 margins $s_1, \dots, s_{M_k}$ for all $M_k$ documents in microbatches of `≤ 8,192` tokens (`~6 GiB` VRAM).
  2. **Scalar list loss + exact analytic margin gradients:** Compute $g_j = \frac{\partial \mathcal{L}_{\text{list}}(s_1, \dots, s_{M_k})}{\partial s_j}$ in float32 (exact to machine precision!).
  3. **Pass 2 (with autograd + gradient checkpointing):** Re-forward each microbatch $B \subset \{1, \dots, M_k\}$ and call `(margins_B * g_B.detach()).sum().backward()`.
  - **Mathematical guarantee:** Gradients are **bit-for-bit identical** to fitting all $M_k$ documents in a single giant batch, while capping peak VRAM strictly below `~9.5 GiB` regardless of $M_k$ or sequence length!

### 4.2 Exact Four-Term V2 Loss Formulation

For a query list $L = (q, \{d_j\}_{j=1}^M)$ with binary labels $y_j \in \{0, 1\}$, negative source tags $\text{src}_j \in \{\text{pos}, \text{constructed}, \text{mined}\}$, optional `Qwen3-Reranker-8B` raw teacher margins $t_j$, and untuned `mxbai` base margins $b_j$:

$$\mathcal{L}_{\text{V2}} = w_{\text{list}} \mathcal{L}_{\text{list}} + w_{\text{bce}} \mathcal{L}_{\text{bce}} + w_{\text{kd}} \mathcal{L}_{\text{kd}}^{\text{gated}} + \lambda_{\text{anc}} \mathcal{L}_{\text{anc}}^{\text{hybrid}}$$

#### Term 1 — Multi-Positive Listwise Softmax Cross-Entropy ($\mathcal{L}_{\text{list}}$, answerable lists with $\sum_j y_j \ge 1$)
Normalizes the positive target mass uniformly across all $P = \sum_j y_j \ge 1$ positives in the list so multi-evidence lists (`2–5` positives) learn to lift *every* supporting memory without suppressing secondary evidence:

$$q_j = \frac{y_j}{\sum_{m=1}^M y_m}, \qquad p_j(\tau) = \frac{\exp(s_j / \tau_{\text{list}})}{\sum_{m=1}^M \exp(s_m / \tau_{\text{list}})}, \qquad \mathcal{L}_{\text{list}} = -\sum_{j=1}^M q_j \log p_j(\tau_{\text{list}})$$

- Default $\tau_{\text{list}} = 1.5$ (prevents gradient vanishing when $s_+ - s_- \approx 8$ while preventing the `13.7` margin explosion seen in `v1`).
- Default $w_{\text{list}} = 1.0$.

#### Term 2 — Margin-Controlled Targeted Pointwise BCE ($\mathcal{L}_{\text{bce}}$, all supervised lists including abstentions)
Preserves calibrated absolute score scale around `b0 = 6.0` (critical for abstention AUROC and Hindsight Profile B) without over-sharpening graded memory pairs:

$$\tilde{y}_j = \begin{cases} y_j & \text{if task } \in \{\text{abstention}, \text{attribution\_swaps}, \text{negated\_fact}, \text{role\_transfer}\} \\ (1 - \varepsilon)\,y_j + \frac{\varepsilon}{2} & \text{otherwise } (\varepsilon = 0.04) \end{cases}$$

$$\mathcal{L}_{\text{bce}} = \frac{1}{Z} \sum_{j=1}^M \omega_j \, \text{BCEWithLogits}\!\left(\frac{s_j - b_0}{\gamma_{\text{bce}}},\, \tilde{y}_j;\, \text{pos\_weight}=2.0\right)$$

- **$b_0 = 6.0$** (strictly fixed, never learned).
- **$\gamma_{\text{bce}} = 1.5$** (temperature smoothing on BCE logits keeps `val_margin_gap` in the healthy `9.5–11.0` range rather than `13.7+`).
- Default $w_{\text{bce}} = 0.35$ on answerable lists (so listwise ranking dominates relative ordering) and $w_{\text{bce}} = 1.0$ on `abstention_all_neg` lists (where $\mathcal{L}_{\text{list}}$ is undefined because $\sum y_j = 0$).

#### Term 3 — Gated `Qwen/Qwen3-Reranker-8B` Listwise KL Distillation ($\mathcal{L}_{\text{kd}}^{\text{gated}}$)
Distills graded semantic/reasoning rank order from Apache 2.0 `Qwen/Qwen3-Reranker-8B` **strictly on gated slices** where `Qwen3-8B` empirically outperforms `mxbai-base`, and **NEVER overrides constructed swap/negation/abstention ground truth**:

- **Eligible slices ($\mathcal{G}_{\text{kd}}$):**
  1. `implicit_episodic_and_preferences` (personal/behavioral indirect cues)
  2. `consolidated_observations` + `real_hindsight_observation` + `real_honcho_*`
  3. `multi_evidence_aggregation`
  4. `permissive_reasoning_retrieval` (STEM/code/scientific reasoning)
- **Safety Agreement Gate (Critical Anti-Noise Guard):** For supervised lists in $\mathcal{G}_{\text{kd}}$ that have verified ground-truth positives $P$, let $\bar{t}_+ = \min_{j \in P} t_j$ and $\bar{t}_- = \max_{j \notin P} t_j$. Only apply $\mathcal{L}_{\text{kd}}$ if the teacher ranks the verified gold positive(s) cleanly in the top ranks ($\text{mean}_{j \in P} \sigma(t_j) \ge 0.50$ and $\text{MRR@3}(t, y) \ge 0.50$). On `permissive_reasoning_retrieval` (unlabeled distillation pools), apply unconditionally over the top-16 candidate pool.
- **Formulation (standard Hintons temperature-scaled listwise KL over candidate logits):**

$$p_j^{(T)} = \frac{\exp(t_j / \tau_{\text{kd}})}{\sum_{m=1}^M \exp(t_m / \tau_{\text{kd}})}, \qquad p_j^{(S)} = \frac{\exp(s_j / \tau_{\text{kd}})}{\sum_{m=1}^M \exp(s_m / \tau_{\text{kd}})}$$

$$\mathcal{L}_{\text{kd}}^{\text{gated}} = \mathbb{I}[L \in \mathcal{G}_{\text{kd}} \land \text{gate}(t, y)] \cdot \tau_{\text{kd}}^2 \sum_{j=1}^M p_j^{(T)} \log \frac{p_j^{(T)}}{p_j^{(S)}}$$

- Default $\tau_{\text{kd}} = 2.0$, $w_{\text{kd}} = 0.50$ on supervised eligible slices and $w_{\text{kd}} = 1.0$ on unlabeled reasoning distillation lists.
- **Why this works without hurting `MemBench`/`ConvoMem`:** `atomic_facts_dates_negations`, `attribution_swaps`, `dialogue_chunks`, and `abstention_all_neg` receive **zero** `Qwen3-8B` KL weight (`w_kd = 0`), preserving `mxbai`'s `+6.5`-pt edge over `Qwen3-8B` on `MemBench` and `ConvoMem`.

#### Term 4 — Hybrid General-Retrieval Anchor Regularization ($\mathcal{L}_{\text{anc}}^{\text{hybrid}}$)
Splits the anchor pool into two explicit regimes:
1. **Factoid / Web / Biomedical / Financial Anchor (`MuSiQue`, `PubMedQA`, `FinQA` — `4,400` lists):** Exact Margin MSE against untuned `mxbai-base`: $\frac{1}{|A|}\sum (s_j - b_j)^2$ with $\lambda_{\text{anc}} = 0.12$. Guarantees `NanoBEIR-13` and `MTEB Eng v2` retention (`≥ base - 0.3`).
2. **Scientific / Citation Anchor (Decontaminated `SciRepEval` — `1,800` lists):** Combines `0.5 ×` untuned `mxbai-base` Margin MSE + `0.5 ×` `Qwen3-Reranker-8B` listwise KL over candidate papers — directly turning `NanoSCIDOCS` from a slight drag (`34.01`) into a gain (`~38–41`) without leaking a single `SCIDOCS` or `NanoSciFact` document.

---

## 5. V2 Dataset Engineering Plan (`~26,500` Supervised + `~10,700` Anchor/Reasoning Lists)

### 5.1 Licensing & Provenance Policy (Zero Exceptions)
- **Permitted synthetic generators (open-weight Apache 2.0 / MIT only, via OpenRouter + local):**
  - `deepseek/deepseek-v3.2` (MIT)
  - `qwen/qwen3-235b-a22b-2507` (Apache 2.0)
  - `mistralai/mistral-small-3.2-24b-instruct` (Apache 2.0)
  - `Qwen/Qwen3-14B-AWQ` (Apache 2.0, retained `v1` slice)
  - `Inkling-2-Mini` (Apache 2.0 + Model AUP — disclosed explicitly in model card, retained `v1` slice)
- **Permitted teacher:** `Qwen/Qwen3-Reranker-8B` (Apache 2.0) — strictly local on Blackwell.
- **Explicitly BANNED sources:** MS MARCO, StackExchange / StackOverflow (`CC BY-SA 4.0`), Wikipedia dumps under `CC BY-SA`, proprietary frontier LLM APIs (OpenAI/Anthropic/Google), and Jina (`CC BY-NC 4.0`) scores/labels.

### 5.2 Complete V2 Corpus Composition

| Slice | Origin | Train Lists | Val Lists | Pos / List | Negs / List (Constr + Mined) | `Qwen3-8B` KL? | Target Capability |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v1` Retained Synthetic (6 tasks)** | 5 open-weight families | `12,111` | `970` | `1–2` (`0` abst) | `3–5` constr + `6` **R2 mined** | Only `obs` | Exact dates, negations, swaps, dialogues, causal chains, abstentions |
| **`v1` Retained Real Banks (sym.)** | Hindsight `tr01..128` + Honcho `24` tl | `923` | `70` | `1–3` | `6–8` pos-pool R2 mined | Only `obs` + `honcho` | Native Hindsight/Honcho document formatting |
| **NEW: Real Honcho Messages (sym.)** | `honcho_public_train_v2e` `msg_queries` (`236` non-`current_state`) | `~180` | `~20` | `1–3` | `6–8` pos-pool R2 mined | Yes | Conversational Honcho utterances |
| **NEW: `implicit_episodic_and_preferences`** | 3 OpenRouter families across **30 diverse domains** (20 personal/life + 10 work) | `4,200` | `350` | `1–2` | `4` high-lexical-overlap constr + `6` R2 mined | **Yes (gated)** | `KnowMeBench` triggers/narrative, `MemBench` preferences, `Honcho` observations |
| **NEW: `multi_evidence_aggregation`** | 3 OpenRouter families (20 personal + 10 work domains) | `2,300` | `200` | **`3–4`** | `6` same-persona constr + `6` R2 mined | **Yes (gated)** | `KnowMeBench` IE, `MemBench` aggregative, `LongMemEval` multi-session |
| **NEW: `narrative_implicit_temporal`** | 3 OpenRouter families (relative life milestones, ordered events *without* `[Date:]` prefixes) | `1,800` | `150` | `1–2` | `4` wrong-era/milestone constr + `6` R2 mined | **Yes (gated)** | `KnowMeBench` & `LongMemEval` temporal reasoning without metadata headers |
| **NEW: `permissive_reasoning_retrieval`** | 3 OpenRouter families clean-room STEM/code/math/bio/econ problem → mechanism/algorithm pools + decontaminated arXiv CC-BY | `4,200` | `350` | Teacher soft dist. (1–2 gold) | `12–16` hybrid + `v1`-mined | **Yes (full)** | `BRIGHT-12` (+3 to +6 pts), `NanoSCIDOCS`, zero-lexical-overlap reasoning |
| **Anchor General English** | `MuSiQue` (CC BY 4.0), `PubMedQA` (MIT), `FinQA` (MIT), `SciRepEval` (CC BY 4.0) | `5,702` | `498` | Unlabeled | `5–8` / list | `SciRepEval` blend | `NanoBEIR-13` & `MTEB Eng v2` zero-regression guard |
| **TOTAL V2** | **100% Commercially Clean** | **`~31,416`** | **`~2,608`** | — | **~10–16 / list** | — | — |

### 5.3 Exact Specifications of the 3 New Synthetic Generators (100% Slot-Symmetric)

Every new category MUST preserve our **`v1` 100%-slot-symmetric paired-object JSON invariant** (every memory slot in a scenario is `y=1` for one query and `y=0` for `N-1` sibling queries), guaranteeing mathematical query-blind neutrality (`AUROC ≈ 0.500`).

#### A. `implicit_episodic_and_preferences` (Low-Lexical-Overlap Design)
- **30 Domains:** 20 personal/life/assistant domains (*personal fitness & injury recovery, home cooking & dietary habits, travel planning & lodging preferences, parenting & family routines, personal finance & budgeting, creative writing & reading tastes, music/instrument practice, sleep & stress triggers, pet care, home renovation & gardening, graduate thesis & study habits, career transitions & workplace boundaries, friendships & social energy, photography/outdoor hobbies, chronic migraine/allergy management, language learning, volunteering & community projects, interior design/living spaces, gaming/board-game nights, commuting & daily rituals*) + 10 diverse workplace domains.
- **Paired-Object Schema (`6` slots per scenario + `1` zero-evidence abstention):**
  ```json
  {
    "persona": "Maren",
    "items": [
      {
        "memory": "Concrete 2-4 sentence diary entry, chat excerpt, or episodic recollection showing a specific incident, sensory reaction, or behavioral choice WITHOUT stating the abstract trait label.",
        "abstract_query": "Inferential question asking about a preference, emotional trigger, coping pattern, or implicit constraint answered ONLY by this memory.",
        "surface_trap_keywords": ["2-3 concrete nouns from the memory that MUST also appear in at least one sibling memory in a completely unrelated context"]
      }
    ],
    "abstention_query": "Plausible inferential question about Maren that NONE of the 6 memories support."
  }
  ```
- **Programmatic Anti-Lexical-Cheat Gate (enforced in `_scenario_to_lists`):**
  - Compute content-word Jaccard similarity $J(q, d_+)$ (excluding persona name and stop words). **Reject any item with $J(q, d_+) > 0.20$** (prevents keyword mirroring!).
  - Require mean negative lexical overlap $\bar{J}(q, d_-) \ge 0.7 \cdot J(q, d_+)$ across sibling items so surface overlap alone cannot separate positive from negative!

#### B. `multi_evidence_aggregation` (`3–4` Scattered Positives Per Query)
- **Paired-Object Schema (`3` independent thematic threads × `3–4` scattered episodic memories = `10–12` memories per scenario):**
  ```json
  {
    "persona": "Dante",
    "threads": [
      {
        "query": "Broad multi-session aggregation question (e.g., 'List all the ways Dante adapted his marathon training after the knee setback' or 'What equipment issues came up across Dante's autumn field trips?')",
        "evidence_memories": [
          "Session/entry 1: one distinct partial piece of evidence",
          "Session/entry 2: second distinct partial piece of evidence (different time/context)",
          "Session/entry 3: third distinct partial piece of evidence"
        ]
      }
    ]
  }
  ```
- **100% Slot Symmetry:** Thread A's 3 memories are `y=1` for Query A and `y=0` (`source="constructed"`) for Queries B & C (`6` same-persona constructed negatives), and vice versa. Every single memory serves as `y=1` once and `y=0` twice → exact `AUROC = 0.500`!

#### C. `narrative_implicit_temporal` (Non-Prefixed Event Chronology)
- Unlike `v1` (`[Date: Month DD, YYYY]` Hindsight headers), `KnowMeBench` and `LongMemEval` frequently embed time inside natural prose (*"the summer before we moved to Lyon"*, *"three weeks into the Portugal fellowship"*, *"during my second semester of organic chemistry"*).
- **Schema (`5` chronological life/project eras per scenario, 100% slot-symmetric):** Each item anchors an event to a distinct named life phase or explicit calendar season/year inside natural narrative prose (NO `[Date: ...]` boilerplate). Queries ask about a specific phase/season/year; sibling eras serve as hard same-persona constructed negatives. Strictly **zero** relative-time ("currently", "most recently") queries to preserve the pointwise boundary.

#### D. `permissive_reasoning_retrieval` (BRIGHT-Style Reasoning Without CC BY-SA or Contamination)
- **Why not scrape StackExchange?** StackExchange is **`CC BY-SA 4.0`** (viral share-alike) AND is the direct source of several `BRIGHT` splits (`biology`, `earth_science`, `economics`, `psychology`, `robotics`, `stackoverflow`, `sustainable_living`). Scraping it violates BOTH our Apache 2.0 purity rule AND our zero-benchmaxing rule.
- **Clean-room permissive recipe (`4,550` lists across 12 broad STEM/CS/quantitative domains):**
  1. Generate `1,500` clean-room multi-item scenarios across 3 permissive OpenRouter families (`qwen3-235b`, `deepseek-v3.2`, `mistral-24b`): each scenario produces `3` `(problem_statement, underlying_principle_or_algorithm_explanation)` pairs from the same discipline (e.g., algorithmic complexity/DP/graph patterns, physics/thermodynamics mechanisms, molecular biology pathways, econometrics/causal inference, control theory, numerical linear algebra, distributed consensus, compiler optimization, organic reaction mechanisms, statistical paradoxes, circuit/signal theory, clinical physiology).
  2. Enforce **zero-keyword-overlap problem→mechanism framing**: `problem_statement` describes a concrete applied scenario/bug/symptom WITHOUT naming the textbook theorem/algorithm; `explanation` explains the general mechanism/theorem/pattern cleanly.
  3. Augment with **decontaminated `arXiv` CC BY 4.0 / MIT** paper pairs (query = concrete research problem statement generated from abstract without copying title/keywords; positive = paper abstract) — hard-blocklisted against `BRIGHT`, `NanoBEIR`, and `MTEB Eng v2`.
  4. Mine **`12–16` same-discipline hard negatives** per problem via Hybrid Dense+BM25 + `Vetti 1.5B v1` false positives, then score all `14–18` candidates per list with **`Qwen/Qwen3-Reranker-8B`** to produce smooth listwise teacher targets $p^{(T)}$.

### 5.4 Round-2 Iterative Hard-Negative Mining (Using `Vetti Rerank 1.5B v1`)

Instead of mining cross-scenario negatives only with Stage-1 (`Harrier v1` + BM25), `build_dataset.py mine-r2` runs a **two-stage self-mining funnel** strictly within each split (`train` mines ONLY from `train`; `val` mines ONLY from `val`) and strictly within the **same task family** (preserving length/format distribution for `--query-blind-audit <= 0.55`):

1. **Stage 1 (Recall Pool):** Retrieve top-`40` same-task cross-scenario candidates via Hybrid `Harrier` (`:8002`) Dense + `SimpleBM25` RRF.
2. **Stage 2 (`Vetti 1.5B v1` Hard-Negative Selection):** Score those `40` candidates with merged **`/workspace/models/vetti-rerank-1.5b`**, and pick the top-`10` highest-scoring non-gold candidates (prioritizing `v1` false positives where `v1_prob >= 0.10`, filling remaining slots from top `v1` ranks).
3. **Stage 3 (Apache 2.0 `Qwen3-Reranker-8B` Denoising & Margin Caching):** Score all `10` selected mined negatives (plus positives + constructed negatives for $\mathcal{G}_{\text{kd}}$ slices) with **`Qwen/Qwen3-Reranker-8B`**:
   - Drop any mined candidate with `teacher_prob > 0.35` (tighter false-negative threshold than `v1`'s `0.50`, eliminating label noise on hard negatives).
   - Keep top-`6` verified hard mined negatives per list alongside all untouched `constructed` negatives.
   - Store exact `teacher_margin` (raw logit diff `logit("yes") - logit("no")`) on every candidate in $\mathcal{G}_{\text{kd}}$ slices so `train_reranker.py` runs zero teacher inference during training!

---

## 6. Mandatory Pre-Training Hygiene, Decontamination & Anti-Shortcut Gates

Training **MUST NOT** start until all four automated/manual gates pass on the finalized `v2` dataset:

| Gate | Exact Check | Pass Criterion | Action on Failure |
| :--- | :--- | :--- | :--- |
| **1. Manual Label Audit** | `build_dataset.py audit-export --per-category 50` across all 4 new categories (`200` items total) | `< 5.0%` error rate in **every** category | Fix prompt/validator or drop offending generator family; regenerate |
| **2. Post-Mining Query-Blind Audit** | `eval_reranker_suite.py --query-blind-audit` (5-fold group-CV TF-IDF + LR on document text only) | Overall `AUROC ≤ 0.55` AND every major task family `≤ 0.55` | Check length/prefix/pool mismatch; rebalance positive-pool negatives |
| **3. Lexical-Overlap Anti-Cheat Check** | On `implicit_episodic_and_preferences` & `permissive_reasoning_retrieval`: compare `mean(Jaccard(q, pos))` vs. `mean(Jaccard(q, neg))` | `mean_J_pos <= 0.18` AND `mean_J_pos <= mean_J_neg + 0.03` | Tighten Jaccard filter & distractors; regenerate |
| **4. Zero Contamination Check** | Exact normalized string match + 13-gram shingle overlap against `BRIGHT-12`, `NanoBEIR-13`, `MTEB(eng, v2)` (10 tasks), `LongMemEval`, `KnowMeBench`, `ConvoMem`, `MemBench`, `LoCoMo`, `Hindsight/Honcho eval`, `RESERVED_EVAL_TOKENS` | **0** matching queries or documents | Drop any colliding row before splitting |

---

## 7. Controlled Ablation Ladder & Training Schedule

To ensure every architectural and data change earns its keep (and avoid multi-factor confusion), execute a disciplined 3-to-4-run ladder on Blackwell:

| Run ID | Dataset | Loss & Distillation | Capacity | Hyperparameters | Est. Time (Blackwell) | Question Answered |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **`v2-abl-A`** *(loss/BPE isolation)* | Exact `v1` 14K dataset | Listwise InfoNCE (`w=1.0, τ=1.5`) + Targeted BCE (`w=0.35, γ=1.5`) + Anchor MSE (`0.12`) + **Full-string BPE fix** | `r=16` LoRA | `ep=2`, `lr=6e-5`, `max_tok=8192`, `accum=12` | ~70 min | Does listwise loss + BPE fix eliminate the `α=1.0` `MemBench`/`LoCoMo` collapse? |
| **`v2-abl-B`** *(rank + gated KL isolation)* | `v1` 14K + `permissive_reasoning_retrieval` (4.2K) | `v2-abl-A` + **Gated `Qwen3-8B` KL (`τ=2.0`)** + Hybrid `SciRepEval` anchor | **`r=64` LoRA + `RMSNorm`** | `ep=2`, `lr=4e-5`, `max_tok=8192`, `accum=16` | ~95 min | How much do `r=64` + gated `Qwen3-8B` KL lift `KnowMeBench`, `Honcho obs`, and `BRIGHT-12`? |
| **`v2-full-lora`** *(primary release candidate)* | **Full `v2` (~26.5K sup + 10.7K anc/reason + R2 `v1` mined negs)** | Full 4-term $\mathcal{L}_{\text{V2}}$ | **`r=64` LoRA + `RMSNorm`** | `ep=2`, `lr=3.5e-5`, warmup `6%`, cosine decay | ~150 min | Full V2 performance across all memory & reasoning slices |
| **`v2-full-sft`** *(conditional — run ONLY if `v2-full-lora` `< 59.5` KnowMeBench or `< 17.0` BRIGHT)* | Full `v2` dataset | Full 4-term $\mathcal{L}_{\text{V2}}$ | **Full `bf16` SFT** (`embed`/`lm_head` frozen, 8-bit AdamW) | `ep=1.5`, `lr=6e-6`, `wd=0.01`, `gc=True` | ~180 min | Does full-parameter capacity beat `r=64` LoRA after WiSE-FT? |

### Post-Training Merge Exploration
1. **WiSE-FT Sweep:** Evaluate `epoch_1` and `epoch_2` (`best_adapter`) at `α ∈ {0.50, 0.70, 0.85, 1.00}` on dev suites. With listwise loss + margin smoothing, we expect the optimum to shift up from `0.50` to **`0.75–1.00`** (retaining nearly 100% of learned memory & reasoning gains!).
2. **Optional Adapter Souping (`v1 + v2`):** If `v2` improves `KnowMeBench`/`Honcho`/`BRIGHT` dramatically while `v1` retains a tiny edge on any slice, test a linear weight soup `w_base + β_1 Δ_v1 + β_2 Δ_v2` (zero extra training cost; 5 min eval).

---

## 8. Symmetric Calibration, Merge & Serving Parity Protocol

1. **Disjoint Calibration Splits (Closing a Minor `v1` Hygiene Gap):**
   - In `v1`, Profile B was fit on `public_hindsight_eval_benchmark_rrf_top50.jsonl` (same split reported for Profile B Hindsight). For `v2`, split the 16 Hindsight eval timelines (`ev01..ev16`) strictly **8 cal / 8 test** (or fit Profile B on a disjoint `real_hindsight_val` RRF-50 pool from `tr` validation timelines!) so **Profile B Hindsight scores are 100% out-of-sample** — evaluated symmetrically for `hs-rerank-1`, untuned `mxbai`, `Vetti 1.5B v1`, and `Vetti 1.5B v2`!
   - Profile A (Generic / Honcho): Fit symmetrically on `lmeb_locomo_cal` (5 calibration conversations, disjoint from `LoCoMo_dev`).
2. **Merge & Parity Hard Gates (`merge_and_verify.py`):**
   - `lm_head.weight[[15, 16]]` diff vs. base `== 0.0` (bitwise invariant).
   - `fp32` PEFT vs. merged max abs diff `< 1e-4`.
   - Live `vllm serve` (`v0.34.0`, `--max-model-len 16384`, `--gpu-memory-utilization 0.10`, fixed `<|im_start|>assistant{{ "\n" }}` template embedded in `chat_template.jinja`): median prob diff `< 0.001`, non-tied `Kendall-τ == 1.000`, `0` HTTP 400/500 errors across the full latency + `18K`-char token-dense stress test.

---

## 9. Rule-7 Anti-Benchmaxing Evaluation Protocol for V2

Because `KnowMeBench`/`ConvoMem`/`MemBench` `dev300` were used to select `v1` α and `LongMemEval` was opened once for `v1`'s release, **they are now `Shaped` for V2 development**. To prevent any possibility of subtle benchmaxing in V2, we split V2 evaluation into three strict tiers logged in [TEST_ACCESS_LOG.md](benchmarks/TEST_ACCESS_LOG.md):

### Tier 1 — Dev Selection Suites (Used during ablations & WiSE-FT α selection; explicitly labeled `Shaped`)
- `KnowMeBench` (`dev300`), `ConvoMem` (`dev300`), `MemBench` (`dev300`), `LoCoMo_dev` (`300q`), `Hindsight RRF-50` (`cal` split), `Honcho RRF-50` (`161q`), `Honcho DIALECTIC_RANK` (`20q`), `Disjoint NanoBEIR-6` (`300q`), and a small `BRIGHT-dev-2` hold-in check? **NO — keep ALL 12 `BRIGHT` splits untouched during dev**; monitor reasoning progress strictly via our held-out `permissive_reasoning_retrieval` validation split (`350` lists)!

### Tier 2 — Fresh Strictly Unshaped / Untouched V2 Release Suites (NEVER run until V2 weights & Platt params are frozen!)
1. **Real-Trace Owner Blind Recall Set (`150–200` real Hindsight & Honcho production queries):**
   - Curated from real user/agent sessions (neutral for `hs-rerank-1`, `Jina 3.5`, `mxbai-base`, `Vetti v1`, and `Vetti v2`). Highest-authority ship signal.
2. **Unseen LMEB Memory Families (NEVER evaluated in `v1`):**
   - Select 3–4 completely untouched families from `KaLM-Embedding/LMEB` (e.g., `PerLTQA`, `MSC` / Multi-Session Chat, `DialSim`, `PrefEval` / `PersonaMem` — verified available in `KaLM-Embedding/LMEB` repo before locking) built with Harrier v1 (and Harrier v2) Dense top-50 pools.
3. **Full-Split Unseen LMEB Portions (Zero Overlap with `dev300`):**
   - Full `KnowMeBench` (`2,162` queries — `1,862` strictly unseen), Full `ConvoMem` (`5,867` queries — `5,567` unseen), Full `MemBench` (`10,000` queries — `9,700` unseen), reporting both full-split and unseen-only (`total \ dev300`) scores.
4. **Full Untouched `MTEB(eng, v2)` Retrieval (`10` tasks, BM25/Dense top-100):**
   - Evaluates general English retrieval across all 10 full `MTEB(eng, v2)` tasks (instead of NanoBEIR proxy alone) for `mxbai-base`, `Vetti 1.5B v1`, and `Vetti 1.5B v2`.

### Tier 3 — Regression / Comparison Tracking (All 5 Systems, Paired/Clustered 95% CIs)
- Full `LongMemEval` (`500q`, overall + all 6 categories), Full `BRIGHT-12` (`1,384q`, all 12 splits), Full `NanoBEIR-13` (`649q`), and out-of-sample `Hindsight` / `Honcho` on **both Harrier v1 and Harrier v2 Stage-1 pools**.

---

## 10. Quantified Ship Criteria & Risk Register

### 10.1 V2 Ship Gates (Must Pass to Replace `Vetti Rerank 1.5B v1`)

| Gate | Metric / Suite | Pass Threshold (95% Clustered/Paired Bootstrap CI) |
| :--- | :--- | :--- |
| **G1 — Beat `Vetti 1.5B v1`** | Unseen LMEB families + unseen `KnowMeBench` (`1,862q`) + `Honcho RRF-50` + `BRIGHT-12` | Statistically significant positive gain (`CI_low > 0`) on at least 3 of 4 suites AND zero significant regression on `LongMemEval`, `ConvoMem`, `MemBench`, or `Hindsight` |
| **G2 — Beat Live `Jina 3.5`** | Overall memory + reasoning parity across `LongMemEval`, `KnowMeBench`, `ConvoMem`, `MemBench`, `Hindsight`, `Honcho`, `NanoBEIR-13`, `BRIGHT-12` | Non-inferior or superior on **`KnowMeBench` (`≥ 59.5`)**, **`Honcho RRF-50` (`≥ 84.5`)**, and **`BRIGHT-12` (`≥ 17.0`)**, while preserving `Vetti v1`'s statistically significant wins on `LongMemEval`, `ConvoMem`, `MemBench`, `Hindsight`, and `NanoBEIR-13` |
| **G3 — General Retrieval Guard** | Full `MTEB(eng, v2)` Retrieval (10 tasks) & `NanoBEIR-13` | `≥ untuned mxbai-large-v2 - 0.30` nDCG@10 (target `≥ +0.0`!) |
| **G4 — Real-Trace Owner Set** *(when curated)* | 150–200 real Hindsight/Honcho production queries | Beat `hs-rerank-1` and non-inferior/superior to live `Jina 3.5` and `Vetti 1.5B v1` |
| **G5 — Serving & Calibration Parity** | Native `vllm serve` (`--max-model-len 16384`, `10%` VRAM) | `lm_head[[15,16]]` diff `== 0.0`, `fp32` merge `< 1e-4`, `0` HTTP 400/500 errors, `N=50` p50 `≤ 80 ms`, `N=300` p50 `≤ 350 ms`, abstention AUROC `≥ 0.99` |

### 10.2 Technical Risks & Concrete Mitigations

| Risk | Mechanism | Mitigation |
| :--- | :--- | :--- |
| **1. `Qwen3-8B` KL drags down `MemBench` / `ConvoMem`** | `Qwen3-8B` scores `6.5` pts lower than `mxbai` on `MemBench` (`75.81` vs `82.30`) | Strict **slice gating** (`w_kd = 0` on dialogues, atomic facts, swaps, abstentions) + **teacher-gold agreement gate** + verified in `v2-abl-B` before full run |
| **2. Listwise GradCache VRAM spike or slowdown** | `M=16` × `2,048`-token docs in one pass | Two-pass GradCache exact listwise gradient accumulation capped at `8,192` tokens/microbatch (keeps peak VRAM `< 10 GiB` at `r=64`, only ~1.35× compute overhead vs. 1-pass) |
| **3. Margin drift breaks Hindsight `score × boost`** | Listwise softmax is shift-invariant ($s \mapsto s + c$ leaves $\mathcal{L}_{\text{list}}$ unchanged!) | Coupled with fixed-offset `b0 = 6.0` BCE (`w_bce = 0.35`) AND `mxbai-base` Anchor Margin MSE (`λ = 0.12`) which anchor absolute margin scale tightly |
| **4. Low-overlap `implicit_episodic` produces ambiguous labels** | Hard-to-verify indirect inferences can exceed 5% noise | Enforced paired-object JSON + `Jaccard <= 0.20` + **mandatory `50`-sample manual audit (`< 5%`)** + `Qwen3-8B` positive sanity filter (`prob >= 0.55` on positives only after manual verification) |
| **5. `r=64` / `RMSNorm` overfitting** | 4× more parameters than `v1` | Dropout `0.05`, weight decay `0.02`, lower LR (`3.5e-5`), early-epoch checkpoints (`ep 0.5, 1.0, 1.5, 2.0`), and WiSE-FT sweep |

---

## 11. Exact Code Changes & Execution Timeline on Blackwell

### 11.1 File-by-File Implementation Checklist

| File | Exact Changes Required |
| :--- | :--- |
| [reranker-lora/build_dataset.py](reranker-lora/build_dataset.py) | 1. Add 20 personal/life domains + 12 clean-room STEM/reasoning domains.<br>2. Add 4 new 100%-slot-symmetric prompts & validators: `implicit_episodic_and_preferences` (w/ Jaccard `≤ 0.20` gate), `multi_evidence_aggregation` (`3–4` pos), `narrative_implicit_temporal`, `permissive_reasoning_retrieval`.<br>3. Add `cmd_mine_r2`: Stage-1 Hybrid (`Harrier`+BM25 top-40) → `Vetti 1.5B v1` hard-negative reranking (top-10) → `Qwen3-Reranker-8B` denoising (`drop > 0.35`) & raw teacher margin caching.<br>4. Add `cmd_decontaminate`: exact + 13-gram shingle decontamination against `BRIGHT-12`, `NanoBEIR-13`, `MTEB(eng, v2)`, and all LMEB eval suites.<br>5. Upgrade `score-anchor` to cache both `mxbai-base` margins AND `Qwen3-8B` margins on `SciRepEval`. |
| [reranker-lora/build_real_bank_train.py](reranker-lora/build_real_bank_train.py) | 1. Add Honcho `msg_queries` (`236` non-`current_state` conversational utterances) with positive-pool rebalancing.<br>2. Cache raw `Qwen3-8B` margins on all positives & negatives for gated KL.<br>3. Add `--export-hindsight-cal-pool` to build an out-of-sample Hindsight RRF-50 Profile B calibration pool strictly from `tr` validation timelines. |
| [reranker-lora/train_reranker.py](reranker-lora/train_reranker.py) | 1. Fix `MxbaiEncoder.encode()` to full-string tokenization + startup bit-for-bit parity assertion against `mxbai_rerank_v2.jinja`.<br>2. Implement `ListPackedBatchSampler` + two-pass GradCache exact listwise accumulation (`--listwise-weight`, `--listwise-temp`, `--bce-weight`, `--bce-temp`, `--bce-label-smooth`).<br>3. Implement gated `Qwen3-8B` listwise KL (`--kd-weight`, `--kd-temp`, `--kd-tasks`, teacher-gold agreement gate).<br>4. Support `--train-layernorms` (`modules_to_save`) and optional `--full-sft --optim adamw_8bit`.<br>5. Save checkpoints every `0.5` epoch (`ep0.5`, `ep1.0`, `ep1.5`, `ep2.0`, `best_adapter`). |
| [reranker-lora/merge_and_verify.py](reranker-lora/merge_and_verify.py) | Support WiSE-FT interpolation of `modules_to_save` (`RMSNorm` layers) and full-SFT checkpoint interpolation (`--ft-model-dir`), preserving bitwise `lm_head[[15,16]]` invariance assertion. |
| [benchmarks/eval_reranker_suite.py](benchmarks/eval_reranker_suite.py) | Add `mteb_eng_v2_bm25` runner (all 10 full MTEB Eng v2 retrieval tasks) and unseen LMEB family pool evaluation helper. |

### 11.2 End-to-End Execution Timeline (Zero Disruption to Production Containers)

| Phase | Activity | Resource | Est. Wall Clock |
| :--- | :--- | :--- | :---: |
| **Phase 1 — Code & Unit Tests** | Implement V2 dataset generators, R2 miner, GradCache listwise/KL trainer, BPE parity check, and decontamination verifier | Local + `py_compile` + 20-list smoke test | ~45 min |
| **Phase 2 — Multi-Generator V2 Data Gen** | Generate `13,200` new lists across 3 permissive OpenRouter families (`concurrency=24`) in parallel with Honcho `msg_queries` + `SciRepEval` `Qwen3-8B` scoring on GPU | Blackwell CPU/net + GPU in parallel | ~35 min |
| **Phase 3 — Audits & Decontamination** | Export `200` constructed-negative manual audit samples (`< 5%` gate), run 13-gram decontamination, lexical-overlap check, and pre-mining query-blind audit | CPU + manual review | ~25 min |
| **Phase 4 — Round-2 Mining & `Qwen3-8B` Caching** | Run `mine-r2` (`Vetti 1.5B v1` hard-negative selection + `Qwen3-8B` denoising & margin caching on `~26.5K` lists) + post-mining query-blind audit (`AUROC ≤ 0.55`) | Blackwell GPU (`~16 GiB`) | ~75 min |
| **Phase 5 — Controlled Ablations (`A` & `B`)** | Run `v2-abl-A` (loss+BPE on `v1` data) and `v2-abl-B` (`r=64` + gated KL + reasoning) + dev eval | Blackwell GPU (`~9 GiB`) | ~3.0 hrs |
| **Phase 6 — Full V2 Training & WiSE-FT Sweep** | Train `v2-full-lora` (`r=64` + `RMSNorm`, 2 epochs), sweep WiSE-FT (`ep1.0`/`ep1.5`/`ep2.0` × `α`), optional `v2-full-sft` if gates unmet | Blackwell GPU (`~9.5 GiB`) | ~3.0 hrs |
| **Phase 7 — Disjoint Platt, Merge & vLLM Stress** | Fit disjoint Profile A & Profile B, merge `vetti-rerank-1.5b-v2`, verify `fp32` + live `:8013` vLLM parity & 16K stress | Blackwell GPU (`~10 GiB`) | ~15 min |
| **Phase 8 — Single-Shot Untouched V2 Release Eval** | Run untouched unseen LMEB families, full unseen `KnowMeBench`/`ConvoMem`/`MemBench`, full `MTEB(eng, v2)`, `BRIGHT-12`, `LongMemEval`, `Hindsight`/`Honcho` (Harrier v1 + v2), log in `TEST_ACCESS_LOG.md` | Blackwell GPU | ~90 min |
| **Total (End-to-End)** | **Fully audited, ablated, verified `Vetti Rerank 1.5B v2`** | — | **~9.5–11 hrs** |
