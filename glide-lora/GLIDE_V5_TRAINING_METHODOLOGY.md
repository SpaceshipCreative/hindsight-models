# GLiDE-2B-hindsight-v5 — Training Methodology, Infrastructure & Launch Specification

> **Purpose of this document:** Complete, self-contained technical specification of the `GLiDE-2B-hindsight-v5` training pipeline (architecture, hardware/software infrastructure, dataset construction, Option-B teacher council distillation, loss formulation, optimizer/schedule design, post-training merging, evaluation suites, and exact launch commands), written to enable rigorous external technical critique prior to launching the full training run.

---

## 1. Objective & Problem Statement

We are fine-tuning **`fastino/GLiDE-2B`** (a 1.95B-parameter hybrid non-causal System-1 decision model) via LoRA into **`GLiDE-2B-hindsight-v5`** for **public HuggingFace release**.

### Goals for `v5` (Relative to `GLiDE-2B` Base & `GLiDE-2B-hindsight-v4`)
1. **Preserve or improve Hindsight core memory accuracy** (`95.1` 7-column mean on `v4`, especially `reflect_squad_hotpot: 88.0%` vs `67.5%` base).
2. **Fix `v4`'s OOD recall dip on page refresh** (`2WikiMultihopQA` OOD `ood_new_facts_caught` dropped from `96.5%` base → `88.0%` on `v4`, despite `ood_refreshes_skipped` improving `82.0% → 96.0%`).
3. **Eliminate `v4`'s General Decision Index (`DI 5-Area`) forgetting** (`weighted_di_skill` regressed from `75.31` base → `73.59` on `v4`, specifically `ANLI_r2: 63→57`, `WinoGrande: 76→72`, `GSM8K: 63.5→61`, `CRUXEval: 91→89`, `MMLU-Pro: 49.5→48.5`).
4. **Add native Honcho multi-peer memory capabilities** (`peer_attribution`, `dream_verify` 4-level ordinal, `peer_card_impact`, `dialectic_rank`, `dialectic_sufficiency`) while maintaining calibrated probabilities (low Brier/ECE) and 0% option-order symmetry flips.
5. **100% public-release-safe teacher provenance:** All multi-teacher distillation targets come strictly from **Apache 2.0 / MIT** System-1 decision models (no non-commercial or restricted-distillation teacher outputs).

### Current Baselines (Held-Out Verification Batteries)

| Benchmark Battery | Metric | Base `GLiDE-2B` | `GLiDE-2B-hindsight-v4` | `v5` Target |
| :--- | :--- | :---: | :---: | :---: |
| **B1 — Hindsight 7-Col Suite** | 7-col mean | `92.2` | **`95.1`** | `>= 95.5` |
| ↳ `reflect_squad_hotpot` | accuracy | `67.5` | **`88.0`** | `>= 88.0` |
| ↳ `locomo` / `longmemeval` / `wiki_rev` | accuracy | `97.0 / 97.5 / 96.2` | `96.0 / 97.5 / 96.5` | `>= 96.5 / 97.5 / 96.5` |
| ↳ `refreshes_skipped` / `new_facts_caught` | accuracy | `98.9 / 94.1` | `97.8 / 95.5` | `>= 98.0 / 96.0` |
| **B2 — General DI 5-Area** | weighted skill | **`75.31`** | `73.59` *(-1.72)* | **`>= 75.3`** *(zero regression)* |
| ↳ `ANLI_r2` / `WinoGrande` / `GSM8K` | raw acc | `63.0 / 76.0 / 63.5` | `57.0 / 72.0 / 61.0` | `>= 63 / 76 / 63.5` |
| ↳ `CRUXEval` / `MMLU-Pro` / `When2Call` | raw acc | `91.0 / 49.5 / 91.0` | `89.0 / 48.5 / 91.0` | `>= 91 / 49.5 / 91` |
| **B3 — OOD Page Refresh** (`2Wiki` val, n=400) | overall (`caught`/`skip`) | `89.2` (`96.5` / `82.0`) | `92.0` (`88.0` / `96.0`) | `>= 94.5` (`>= 94` / `>= 95`) |
| **B4 — Production Ops & Pointwise** | ops / `pos_noul_med` | — | `5/5` / `0.2256` | `5/5` / `>= 0.30` |
| **B5 — Honcho Multi-Peer** (held-out, n=160) | 4-area mean (Brier/ECE) | *(to run)* | `96.2` (`0.0709` / `3.11%`) | `>= 97.5` (`< 0.06` / `< 3%`) |
| ↳ `dream_verify` exact / `peer_attr` | accuracy | — | `90.0` / `97.5` | `>= 94.0` / `>= 98.5` |

---

## 2. Infrastructure & Compute Stack

### 2.1 Training Node (`Ampere`)
* **CPU / RAM:** AMD EPYC 7513 (16 vCPU / 16 cores exposed, single NUMA node), `62 GiB` DDR4 RAM (`~59 GiB` available), Ubuntu 26.04.1 LTS (kernel `7.0.0-38-generic`), `~202 GB` free NVMe storage.
* **GPUs:** **2× NVIDIA GeForce RTX 3090 (24,576 MiB GDDR6X each)** over PCIe with P2P enabled (`gpu_unlock` v2.0.0 kernel module loaded, driver `595.99.02`).
* **Power & Thermal Envelope:** Persistently tuned to **`288W` per GPU** (`nvidia-power-limits.service`), validated via live GEMM stress tests at **`101.2 / 101.2` BF16 TFLOPS** (`0.351` TFLOPS/W, bit-exact checksums).
* **Software Environment (`/home/ubuntu/glide-lora-env`):**
  * Python `3.12.16`
  * PyTorch `2.14.0+cu130` (CUDA 13.0)
  * Transformers `5.20.2`
  * PEFT `0.22.0`
  * Flash Linear Attention (`fla`) `0.5.2` + Triton `3.8.0`
  * **Known kernel gap:** `causal_conv1d` is *not* currently installed (`transformers` falls back to reference PyTorch `causal_conv1d_fn` on the 18 linear-attention layers); `flash_attn` and `liger_kernel` are also not installed (full-attention layers use PyTorch memory-efficient SDPA via `torch.backends.cuda.enable_cudnn_sdp(False)`).

### 2.2 Auxiliary Data-Generation & Serving Infrastructure
* **Inference / Local Generation Node (`Blackwell`):** Single NVIDIA RTX PRO 6000 Blackwell (`96 GiB` VRAM) on private Tailscale LAN, serving:
  * `:30000` — `thinkingmachines/Inkling-2-Mini` via SGLang (65% of synthetic scenario generation, `concurrency=16`).
  * `:8001` — `GLiDE-2B-hindsight-v4` (evaluation baseline).
  * `:8002` — `harrier-oss-v1-0.6b-hindsight-v1` (1024-dim embeddings).
* **Cloud Synthetic Diversity (35% of synthetic batches):** Ollama Cloud (`glm-5.3`, `deepseek-v4.1-flash`, `concurrency=8`) to prevent single-generator stylistic collapse.
* **Option-B Teacher Council API:** OpenRouter `/api/v1/systemone` endpoint (`concurrency=12–16` per teacher in parallel).

---

## 3. Base Model Architecture & Inference Contract

`fastino/GLiDE-2B` (`1,949,624,128` total parameters, loaded with `vision=False`, `dtype=torch.bfloat16`):
* **Backbone:** `Qwen3_5TextModel` (24 decoder layers):
  * **18 recurrent Gated DeltaNet (`linear_attention`) layers** (indices `0,1,2, 4,5,6, 8,9,10, 12,13,14, 16,17,18, 20,21,22`), where attention mask only zeroes left-pad positions.
  * **6 non-causal bidirectional full-attention (`full_attention`) layers** (indices `3, 7, 11, 15, 19, 23`), where every non-pad token attends bidirectionally to every other non-pad token (`padding[:, None, None, :].bool()`).
* **Readout Head:** **Frozen** 255-way linear readout evaluated strictly at the final token (`"("` prompt suffix, left-padded batches). Output logits are sliced to `[:n_opts]` and scaled by `decision_config.json`'s `temperature` (`1.0`).
* **Supported Question Primitives (`/v1/systemone`):**
  * `choice`: Categorical selection over 2–255 labeled options.
  * `score`: Ordinal rating over $K$ ordered rubrics (e.g., `0..2` sufficiency, `0..3` dream verification, `0..5` depth).
  * `noul`: Binary truth/relevance judgment (`["true", "false"]`).

### LoRA Adapter Specification
* **Method:** Rank-Stabilized LoRA (`rsLoRA`, Kalajdzievski `arXiv:2312.03732`), where scaling is $\alpha / \sqrt{r}$ instead of $\alpha / r$.
* **Configuration:** `r = 64`, `lora_alpha = 16`, `--cap-gate-rank 16`, `use_rslora = True`, `lora_dropout = 0.05`, `bias = "none"`.
  * **Scaling math check:** $\text{scale} = 16 / \sqrt{64} = 2.0$ on all main projections, intentionally matching `v4`'s proven scaling (`r=16, alpha=32` standard LoRA $\implies 32/16 = 2.0$).
  * **DeltaNet gate rank cap (`--cap-gate-rank 16`):** `in_proj_a` and `in_proj_b` are `2048 × 16` (`linear_num_value_heads = 16`), so PEFT `rank_pattern` / `alpha_pattern` caps those 36 gate layers at `r = 16, alpha = 8` (preserving exact `rsLoRA` scaling $8 / \sqrt{16} = 2.0$ while avoiding overparameterizing the recurrent decay/write gates).
* **Target Modules (all 12 unfused linear projections across all 24 layers):**
  * Linear attention (18 layers): `in_proj_qkv`, `in_proj_z`, `out_proj` (`r=64`), plus `in_proj_a`, `in_proj_b` (`r=16`)
  * Full attention (6 layers): `q_proj`, `k_proj`, `v_proj`, `o_proj` (`r=64`)
  * MLP (all 24 layers): `gate_proj`, `up_proj`, `down_proj` (`r=64`)
* **Trainable Parameters:** **`63,710,208` / `1,949,624,128` (`3.27%`)**.
* **Frozen:** Embeddings, RMSNorms, and the 255-way readout head remain completely frozen so the model remains a drop-in native BF16 GLiDE checkpoint after merging.

---

## 4. Dataset Construction & Option-B Council Distillation

### 4.1 Dataset Composition (~70K–74K Train / ~8.4K Val Before Quarantine)

| Component | Source Script | Approx. Rows (Train / Val) | Labeling / Targets | Primary Objective |
| :--- | :--- | :---: | :--- | :--- |
| **1. `data_v4` Core** | Existing `data_v4` | `35,027` / `4,097` | Hard + v3/v4 soft-KL + ~6K base replay | Preserve `v4` Hindsight (`95.1`) & ops (`5/5`) |
| **2. OOD Additive Positive `page_impact`** | `build_v5_public_and_replay.py` (`2Wiki` train + `MuSiQue` train) | `~1,800` / `~200` | Gold + Option-B Council soft-KL | Fix `v4` OOD over-skipping (`88.0% → 95%+`) |
| **3. Disjoint ANLI Train** | `facebook/anli` `train_r1/r2/r3` (excluding `v4` IDs) | `~3,150` / `~348` | Gold + Option-B Council soft-KL | Recover `ANLI_r2` (`57% → 63%+`) |
| **4. GSM8K Quantitative Choice** | `openai/gsm8k` train only (4/6-way size-matched distractors) | `~1,260` / `~140` | Gold + Option-B Council soft-KL | Recover `GSM8K` (`61% → 64%+`) |
| **5. Expanded Base-GLiDE Anchor Replay** | Base `fastino/GLiDE-2B` logits on CommonsenseQA, RACE, SNLI, MNLI, OpenBookQA, ARC-Challenge, AG News (train splits) | `~8,118` / `~882` | Pure Base-GLiDE `target_probs` (soft-KL anchor, pushes replay `6K → 15K`) | Functional regularization preventing General DI catastrophic forgetting |
| **6. Honcho Multi-Peer Synthetic** | `generate_v5_honcho_and_di.py` (1,050 multi-peer packets across 20 domains) | `~16,065` / `~1,785` | Gold + Option-B Council soft-KL | `honcho_peer_attribution`, `honcho_dream_verify` (0–3), `impact_peer_card`, `honcho_dialectic_rank`, `honcho_dialectic_sufficiency` |
| **7. General DI Weak-Spot Synthetic** | `generate_v5_honcho_and_di.py` (coref minimal pairs, Python trace & STEM 6-way, tool routing / abstention / sarcasm NLI) | `~9,000` / `~1,000` | Gold + Option-B Council soft-KL | Recover `WinoGrande`, `CRUXEval`, `MMLU-Pro`, epistemic calibration |
| **Total (pre-quarantine)** | `combine_v5_datasets.py` | **`~74,400`** / **`~8,450`** | ~50%+ rows carry calibrated `target_probs` | Unified Hindsight + Honcho + General DI |

### 4.2 Leakage & Deduplication Guards
* **Strict Train-Split-Only Public Sources:** Zero overlap with LoCoMo, LongMemEval, Dialogue NLI, SQuAD 2.0 dev, HotpotQA dev, 2WikiMultihopQA val, ANLI dev/test, GSM8K test, MMLU-Pro test, CRUXEval test, WinoGrande val, HellaSwag val, BoolQ val, BANKING77 test, SciQ test, When2Call, or New Yorker Caption val.
* **Honcho Eval Entity Blocklist:** `generate_v5_honcho_and_di.py` enforces a hard token filter rejecting any generated row mentioning the 25 reserved peer/org/project names used in `benchmarks/eval_honcho_suite.py`.
* **Group-Hash Splitting:** All multi-question scenarios (`group_key`) are hashed (`md5 % 1.0 < 0.10`) so sibling questions from the same scenario never split across train and val.
* **Exact Content-Signature Dedup:** `combine_v5_datasets.py` deduplicates `val` first by `sha256(state + question)` and removes any matching signature from `train`, guaranteeing zero train/val leakage.

### 4.3 Option-B System-1 Council of Teachers (100% Apache 2.0 / MIT End-to-End)
All `6,898` public expansion rows + `~27,850` clean-room synthetic rows (`~34.7K` rows total) are scored across **three heterogeneous System-1 decision teachers** via OpenRouter `/api/v1/systemone`. All three upstream base models (including **Gemma 4**, which Google released under Apache 2.0 rather than legacy Gemma Terms of Use) and fine-tuned weights are **Apache 2.0 / MIT**. Every teacher scores every `choice` row with **`--permute-mode both`** (canonical + reversed option order, unpermuted and averaged per teacher, eliminating teacher × order confounding; `score`/`noul` rows send a single call).

| Teacher Preset | Model Slug | Upstream Base & License | Option Permutation Mode |
| :--- | :--- | :--- | :---: |
| `bison1` | `baseten/bison-1` | Gemma 4 31B (Apache 2.0) + Baseten (MIT) | `both` (`canonical` + `reverse` avg) |
| `pplx` | `perplexity/pplx-decider-v1.2` | Qwen (Apache 2.0) + Perplexity (Apache 2.0) | `both` (`canonical` + `reverse` avg) |
| `mammoth1` | `baseten/mammoth-1` | Qwen 3.5 27B (Apache 2.0) + Baseten (MIT) | `both` (`canonical` + `reverse` avg) |

**Calibration, Aggregation & Quarantine Policy (`score_council.py aggregate`):**
1. **Per-Teacher Temperature Calibration (`--calibrate-teachers`) on Public-Gold Rows Only (`--calibration-raw data_v5/v5_public_council_raw.jsonl`):** Fits scalar $T_m \in [e^{-2}, e^2]$ minimizing NLL per teacher strictly on public gold-labeled rows (`impact_ood_pos`, `anli_direct_nli`, `v5_quant_gsm8k_train`) and applies $p^{(m)} \leftarrow \mathrm{norm}((p^{(m)})^{1/T_m})$ **before** both pooling and JSD computation so sharper teachers do not dominate or artificially inflate JSD.
2. **Simplex Weight Fitting (`--calibrate-weights`):** Fits convex pooling weights $w_m \ge 0.05$ (`0.05`-step grid) minimizing pooled NLL on the calibrated public-gold rows.
3. **Weighted Pooled Target & Generalized JSD:**
   $$\bar{p} = \frac{\sum_m w_m p^{(m)}}{\sum_m w_m}, \qquad \mathrm{JSD}_{\mathbf{w}}(\{p^{(m)}\}) = H(\bar{p}) - \sum_m \tilde{w}_m H(p^{(m)})$$
4. **Strict Quarantine & Hard-Majority Upweight Policy (logged per task):**
   * Reject (`split`) if no argmax majority among teachers;
   * Reject (`jsd`) if $\mathrm{JSD} > 0.30$ nats;
   * Reject (`council_vs_gold`) if `gold` is present, `top_vote != gold`, AND $\bar{p}[\text{gold}] < 0.20$ (`--min-gold-prob 0.20`) — blocks confident unanimous/majority teacher consensus contradicting gold;
   * Reject (`majority_unconfirmed`) if 2/3 majority disagrees with gold (`--drop-majority-without-gold`);
   * Upweight (`weight *= 1.25`) if 2/3 majority **agrees** with gold (reachable verified hard boundary cases).
   * `--set-argmax-label` is **never** used.

---

## 5. Training Objective & Loss Function

For each sample $i$ in a micro-batch, logits are sliced to `z = logits_full[:n_opts].float() / temperature`, with `log_probs = log_softmax(z)` and `probs = exp(log_probs)`:

### 5.1 Primary Per-Sample Loss
1. **Soft-Target Distillation (`target_probs` present — Base-GLiDE replay & Council rows):**
   * Uses **DistiLLM Skew-KL** (`arXiv:2402.03898`) with $\alpha = 0.15$:
     $$m = \alpha q + (1 - \alpha) p, \qquad \mathcal{L}_{\text{SkewKL}} = \frac{1}{1 - \alpha} \sum_c q_c \log\frac{q_c}{m_c}$$
     *(Avoids mode-covering over-smoothing of forward KL and gradient instability of reverse KL while keeping gradients bounded when $p_c \to 0$.)*
   * When a gold `label` $y$ is also present (all Council rows; *not* pure Base-GLiDE anchors which have `label=None`):
     $$\mathcal{L}_{\text{base}} = 0.7 \cdot \mathcal{L}_{\text{SkewKL}} + 0.3 \cdot \mathrm{CE}(z, y; \epsilon=0.02)$$
   * When `label=None` (Base-GLiDE anchor replay): pure $\mathcal{L}_{\text{SkewKL}}$.
2. **Ordinal Score Loss (`qtype == "score"` without `target_probs`):**
   * Soft Gaussian/Laplace kernel target $q_{\text{ord}} = (1 - 0.20)\mathbf{e}_y + 0.20 \cdot \mathrm{softmax}(-|k - y|/0.65)$, combined with expected-value MSE:
     $$\mathcal{L}_{\text{base}} = -\sum_k q_{\text{ord},k} \log p_k + 0.15 \cdot \left(\sum_k k p_k - y\right)^2$$
3. **Multi-Positive Choice / Standard Single-Label CE:** Cross-entropy with `label_smoothing = 0.02`.

### 5.2 Calibration, Gate & Uncertainty Auxiliary Terms
1. **Proper-Scoring Brier Calibration Loss (`--brier-weight 0.25`, `arXiv:2611.11480`):**
   $$\mathcal{L}_{\text{brier}} = \lambda_{\text{brier}} \sum_c (p_c - t_c)^2$$
   where $t = q$ (`target_probs`) for soft-target rows and $t = \mathbf{e}_y$ for hard-label rows.
2. **Asymmetric Impact Keep/Skip Gate + Argmax Margin Loss (Hindsight `page_impact` & Honcho `impact_peer_card`):**
   * Binary gate BCE with false-negative penalty $\gamma_{\text{FN}} = 2.0$ (`--impact-gate-weight 0.50`, `--impact-fn-weight 2.0`):
     $$\mathcal{L}_{\text{gate}} = -\big(\gamma_{\text{FN}} y_{\text{keep}} \log(1 - p_{\text{no}}) + (1 - y_{\text{keep}})\log p_{\text{no}}\big)$$
   * Positive argmax margin (`--impact-margin-weight 0.25`): for positive cases ($y_{\text{keep}} = 1$), enforces $\max_{c \neq \text{no}} z_c - z_{\text{no}} \ge 0.5$ via $\mathrm{softplus}(0.5 - (\max_{c \neq \text{no}} z_c - z_{\text{no}}))$.
3. **Council Uncertainty Weighting (`--jsd-beta 2.0`, UIKD / `arXiv:2605.04078`):**
   * Scales total sample loss by:
     $$w_i^{\text{eff}} = w_i \cdot \max\!\big(0.15,\; \exp(-\beta \cdot \mathrm{JSD}_i)\big)$$
     *(At $\beta = 2.0$: unanimous $\mathrm{JSD}=0 \implies 1.0\times$; moderate disagreement $\mathrm{JSD}=0.15 \implies 0.74\times$; near-threshold $\mathrm{JSD}=0.30 \implies 0.55\times$.)*
4. **Symmetric Option-Order Permutation Consistency (`--consistency-weight 0.50`, `--consistency-prob 0.25`):**
   * For 25% of eligible `choice` rows (2–16 options, length $\le \text{max\_len}/2$), encodes a second randomly permuted option view in the **same forward tensor** (DDP-safe), aligns logits back to canonical order, and adds per-example-normalized stop-gradient symmetric KL (`--consistency-weight 0.50` under `step_n` normalization matches the per-pair strength of `~0.15` under micro-batch mean):
     $$\mathcal{L}_{\text{cons}} = \frac{1}{2}\Big(\mathrm{KL}\big(\mathrm{sg}(p_1)\,\|\,p_2\big) + \mathrm{KL}\big(\mathrm{sg}(p_2)\,\|\,p_1\big)\Big)$$

---

## 6. Optimization, Scheduling & Systems Engineering

### 6.1 Optimizer & Schedule
* **Optimizer:** **`CautiousAdamW`** (`arXiv:2411.16085`), `betas=(0.9, 0.95)`, `eps=1e-8`, `weight_decay=0.01`, `fp32` optimizer states:
  * Standard AdamW decoupled weight decay + coordinate-wise cautious alignment mask with **2× max rescale cap** (`clamp(min=0.5)`):
    $$M = \mathbb{I}(m_t \odot g_t > 0), \qquad \tilde{M} = \frac{M}{\max(\mathrm{mean}(M),\, 0.5)}, \qquad u_t = \frac{m_t}{\hat{v}_t^{1/2} + \epsilon} \odot \tilde{M}$$
  * *Rationale:* Suppresses momentum overshooting under multi-task gradient conflict while capping rescaling at `2×` to avoid step spikes on noisy batches.
  * *(Fallback option built in: standard PyTorch `AdamW(..., fused=True)` by omitting `--cautious-adamw`.)*
* **`LoRA+` Asymmetric LR (`arXiv:2402.12354`):**
  * `--lr 4e-5 --loraplus-lr-ratio 4.0` $\implies$ `lora_A` peak LR = `4.0e-5`, `lora_B` peak LR = `1.6e-4`.
* **LR Schedule (`WSD` — Warmup-Stable-Decay) with Exact Full-Dataset Step Estimation:**
  * `est_batches_per_epoch = len(make_length_grouped_batches(sample_rendered, ...)) // world_size` packs the entire dataset identically to training so `total_steps` and WSD cooldown alignment are exact.
  * `--lr-schedule wsd --warmup-ratio 0.08 --wsd-decay-ratio 0.25 --min-lr-ratio 0.05` (`0%→8%` linear warmup, `8%→75%` plateau, `75%→100%` linear cooldown).
* **Gradient Clipping & Monitoring:** Global norm `1.0` across trainable params, logging pre-clip `gnorm` every 10 steps.
* **Precision & Distributed:** 2-GPU `torchrun` DDP (`nccl`, `timeout=2h`), `torch.amp.autocast("cuda", dtype=torch.bfloat16)`, `find_unused_parameters=False`, `no_sync()` on non-accumulation micro-steps, and full `fp32` adapter gradient all-reduce (omitting `--ddp-bf16-compress` so `fp32` PEFT adapter gradients are never rounded to `bf16`).

### 6.2 Per-Example Loss Normalization, Batch Packing & Selective Checkpointing
* **Exact Per-Example Loss Normalization Across `grad_accum × world_size`:**
  * Every rank builds the identical `batches_all` list and computes `step_n[k] = sum(len(b) for b in batches_all[k*blk : min((k+1)*blk, n_usable)])` for `blk = grad_accum * world_size`.
  * Each micro-batch scales summed per-example losses (and consistency KL) by `norm = world_size / step_n[step_idx]`. Combined with DDP gradient averaging across ranks, every example — whether packed in a 16-row short batch, a 1-row long batch, or a short end-of-epoch accumulation window — carries exact equal `1 / step_n` gradient weight.
* **Length-Grouped Packing (`make_length_grouped_batches`):**
  * Mild length jitter ($\pm 64$ tokens) before sorting; accounts for both `input_ids` and consistency-permuted `perm_ids` rows inside `--max-batch-tokens 6144` and `--max-micro-batch 16`.
  * Dataset length verification: `data_v4` max prompt is `8,713` chars (~`2,200` tokens) and `v5_public` max is `2,306` chars (~`600` tokens), so `--max-len 6144` truncates **zero rows** (matching GLiDE's non-truncating serving contract).
* **Static Tokenization Caching:** Pre-tokenizes and caches all non-shuffling training rows once before Epoch 1 and caches all validation encodings across evals, plus verifies option-order alignment between `target_probs` and `glide.prompt.options_for()` before training starts.
* **Selective Gradient Checkpointing (`--grad-ckpt half`):**
  * Checkpoints the **12 odd decoder layers (`1, 3, 5, ..., 23`)** with `use_reentrant=False`, automatically covering **all 6 quadratic `full_attention` layers (`3, 7, 11, 15, 19, 23`)** while disabling recompute on the 12 even `linear_attention` layers.
* **Decoupled Saving & Model Selection:**
  * `--save-every-steps 100` saves rolling cooldown checkpoints on rank 0 without interrupting GPU 1 (`--keep-last-k-ckpts 4`), while full validation runs every `--eval-every-steps 400` + end-of-epoch.
  * Best adapter selection uses **`macro_acc - 0.5 * ece`** (macro-averaged accuracy across all labeled tasks) while logging **`anchor_kl`** on label-less Base-GLiDE replay anchors.

### 6.3 Empirical Ampere RTX 3090 (`288W`) VRAM & Throughput Profile
Measured directly on Ampere GPU 0 (`r=64`, `CautiousAdamW`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`):

| `--grad-ckpt` Mode | `4×384` *(old cap)* | `16×384` (`6,144` tok) | `2×3072` (`6,144` tok) | `1×6144` (long doc) | Peak VRAM @ `6,144` tok |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `all` (24/24 layers) | `3,358 tok/s` (`4.91 GiB`) | `4,175 tok/s` | `3,680 tok/s` | `3,300 tok/s` | `6.35 GiB` |
| **`half` (12/24 layers)** | `3,912 tok/s` (`7.89 GiB`) | **`4,427 tok/s`** *(+31.8% vs old)* | **`4,198 tok/s`** | **`3,714 tok/s`** | **`18.54 GiB`** *(5.0 GiB free)* |
| `full_attn` (6/24 layers) | `4,199 tok/s` (`9.47 GiB`) | OOM | OOM | OOM | `>23.56 GiB` |
| `none` (0/24 layers) | `4,520 tok/s` (`10.46 GiB`) | OOM | OOM | OOM | `>23.56 GiB` |

> **Important VRAM Caveat:** With `--grad-ckpt half`, peak VRAM scales linearly with token budget (~`18.54 GiB` at `6,144` tokens). If `--max-len 8192` is used on rare 6K–8K-token prompts, `--grad-ckpt half` approaches `~23.1 GiB` (OOM risk); therefore **`--grad-ckpt half` must be paired with `--max-len 6144 --max-batch-tokens 6144`**, OR if `--max-len 8192` is required, switch to `--grad-ckpt all` (which stays under `~8.5 GiB` even at `8,192` tokens).

---

## 7. Post-Training Merging, Calibration & Verification Protocol

1. **Rolling Cooldown Checkpoint Souping (`arXiv:2611.26509`):**
   * `--eval-every-steps 120 --keep-last-k-ckpts 4` saves the last 4 checkpoints (spanning the WSD cooldown trajectory) under `runs/glide_hindsight_v5/soup_ckpts/`.
2. **CPU `float32` Multi-Adapter Merge + `WiSE-FT` Sweep (`merge_and_verify.py`):**
   * Computes exact `float32` merged deltas $\Delta W_k = W_{\text{merged},k} - W_{\text{base}}$ per adapter, combines via uniform **Checkpoint Soup** (or **TIES-Merging**, `arXiv:2306.17081`, `--ties-density 0.5`), and applies **WiSE-FT** (`arXiv:2109.01903`):
     $$W_{\text{final}} = \mathrm{bf16}\!\left(W_{\text{base}} + \alpha_{\text{wise}} \cdot \Delta W_{\text{combined}}\right)$$
   * Sweep candidates on held-out dev suites before selecting final release weights:
     1. Single `best_adapter` at $\alpha_{\text{wise}} = 1.0$
     2. 4-checkpoint cooldown `soup` at $\alpha_{\text{wise}} \in \{1.0, 0.85, 0.75\}$
     3. Optional `ties` (`density=0.5`) if soup shows any cross-task interference
3. **Post-Hoc Temperature Scaling (`calibrate_temperature.py`):**
   * Fit scalar `temperature` in `decision_config.json` on held-out `val.jsonl` only if raw `T=1.0` ECE > `3.0%` or Brier degrades; otherwise keep `T=1.0`.
4. **Drop-In Reload Logit Parity Check:**
   * `merge_and_verify.py` reloads the saved native BF16 `GLiDE-2B` checkpoint from disk and verifies max absolute logit difference `< 1e-2` vs. the in-memory PEFT-merged model.
5. **Full 5-Battery Held-Out Evaluation:**
   * Battery 1 (`eval_decision_suite.py` — 8-col Hindsight + DI probe)
   * Battery 2 (`eval_di_5area.py` — General DI 5-Area, 2,200 questions)
   * Battery 3 (`eval_ood_refresh.py` — `2WikiMultihopQA` val OOD refresh, 400 cases)
   * Battery 4 (`eval_b4_ops.py` — 5 prod ops + filler `noul` + LongMemEval pointwise R@1/5/10)
   * Battery 5 (`eval_honcho_suite.py --check-symmetry` — 160 Honcho multi-peer cases + Brier/ECE + 100 symmetry flip pairs)

---

## 8. Exact Commands

### 8.1 Primary `v5` Training Command (`Ampere`, 2× RTX 3090 @ `288W`)

```bash
cd /home/ubuntu/hindsight-glide-lora

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/ubuntu/glide-lora-env/bin/torchrun --nproc_per_node=2 train_glide_lora.py \
  --model-dir /home/ubuntu/models/fastino/GLiDE-2B \
  --train-file data_v5/train.jsonl \
  --val-file data_v5/val.jsonl \
  --output-dir runs/glide_hindsight_v5 \
  --epochs 2 \
  --lr 4e-5 \
  --loraplus-lr-ratio 4.0 \
  --lr-schedule wsd \
  --wsd-decay-ratio 0.25 \
  --min-lr-ratio 0.05 \
  --weight-decay 0.01 \
  --warmup-ratio 0.08 \
  --cautious-adamw \
  --lora-r 64 \
  --lora-alpha 16 \
  --cap-gate-rank 16 \
  --lora-dropout 0.05 \
  --use-rslora \
  --grad-ckpt half \
  --max-len 6144 \
  --max-batch-tokens 6144 \
  --max-micro-batch 16 \
  --grad-accum 4 \
  --max-grad-norm 1.0 \
  --label-smoothing 0.02 \
  --skew-kl-alpha 0.15 \
  --brier-weight 0.25 \
  --jsd-beta 2.0 \
  --impact-gate-weight 0.50 \
  --impact-fn-weight 2.0 \
  --impact-margin-weight 0.25 \
  --consistency-weight 0.50 \
  --consistency-prob 0.25 \
  --eval-every-steps 400 \
  --save-every-steps 100 \
  --keep-last-k-ckpts 4 \
  --seed 42
```

*(Alternative `--max-len 8192` variant if needed: replace `--grad-ckpt half --max-len 6144` with `--grad-ckpt all --max-len 8192 --max-batch-tokens 6144`.)*

### 8.2 Post-Training Soup Merge & Parity Verification Command

```bash
/home/ubuntu/glide-lora-env/bin/python merge_and_verify.py \
  --base-model-dir /home/ubuntu/models/fastino/GLiDE-2B \
  --adapter-dirs runs/glide_hindsight_v5/soup_ckpts/* \
  --merge-method soup \
  --wise-alpha 1.0 \
  --temperature 1.0 \
  --output-dir /home/ubuntu/models/GLiDE-2B-hindsight-v5-soup
```

---

## 9. Specific Questions & Potential Failure Modes for Reviewer Critique

To get the highest-value critique, please scrutinize the following design decisions in particular:

1. **`CautiousAdamW` + `LoRA+` (`4.0×`) + `rsLoRA` (`r=64, alpha=16`) Interaction:**
   * Is `lr_A = 4e-5, lr_B = 1.6e-4` with `rsLoRA` scaling `2.0` properly calibrated for a 2-epoch (~2,000-step) LoRA run on ~72K heterogeneous rows, or is `CautiousAdamW`'s `1 / mask.mean()` rescaling likely to make the effective step size too aggressive (or too conservative) compared to standard fused `AdamW`?
   * Should we test `CautiousAdamW` vs. `AdamW(fused=True)` on a small ablation first, or is `CautiousAdamW` safe as default?
2. **Compound Loss Weighting & Gradient Imbalance:**
   * On Council-scored `impact` rows, a single sample simultaneously activates: `0.7 * SkewKL(0.15) + 0.3 * CE(ls=0.02) + 0.25 * Brier + 0.50 * AsymmetricGateBCE(fn=2.0) + 0.25 * SoftplusMargin`, all scaled by `exp(-2.0 * JSD)` and potentially paired with `0.15 * SymKL` consistency.
   * Could `0.3 * hard CE` fight the calibrated Council soft probabilities (`target_probs`) when a synthetic generator's gold label disagrees slightly with the 3-teacher council, or cause overconfidence that undermines `Brier` calibration? Should Council rows use pure soft distillation (or `0.85/0.15`) and/or `label_smoothing=0.0` on Brier/noul rows?
   * Notice `brier_target` uses `q` (`target_probs`) on soft rows and one-hot `e_y` on hard rows — is `brier_weight=0.25` well-scaled relative to KL/CE nats (`~0.2–1.5`), or will it distort minority-class probabilities?
3. **Effective Batch Size & Packing Distribution Shift:**
   * Because `make_length_grouped_batches` packs short rows (`~16` rows/micro-batch → `~128` rows/opt step) and long docs (`~1–2` rows/micro-batch → `~8–16` rows/opt step) into separate micro-batches, and `batch_loss = torch.stack(losses).mean()`, each *long-document* example currently receives **8×–16× higher gradient weight per optimizer step** than each *short* example (`ANLI`/`GSM8K`/`Honcho` short prompts)!
   * Is this micro-batch-mean length weighting a significant risk for `v5` (e.g., over-weighting long Hindsight documents at the expense of short General DI rows), and should we switch to token- or example-normalized gradient accumulation across the `grad_accum` window?
4. **Truncation (`--max-len 6144` vs `8192`) & `grad-ckpt half` vs `all`:**
   * `render_example` performs head+tail truncation (`head = max_len/2`, `tail = max_len/2`) when `len(ids) > max_len`. Given `v4` trained at `--max-len 8192` and Hindsight retrieval (`LoCoMo` / `LongMemEval`) can have long prompts, is dropping `--max-len` to `6144` just to save ~13% wall-clock time via `--grad-ckpt half` a bad trade?
5. **Single-Stage Mixture vs. Two-Stage Progressive Cooldown (`arXiv:2611.26509`):**
   * Would we gain meaningfully from running Epoch 1 + first half of Epoch 2 on the full ~72K balanced mixture, then running the final 25% WSD cooldown on a cleaner, higher-precision subset (e.g., excluding noisy synthetic rows, lowering `jsd` cutoff, or upweighting `ANLI`/`WinoGrande`/OOD `page_impact`/`dream_verify`), versus one flat 2-epoch run?
6. **Model Selection Metric (`overall_acc - 0.5 * ece`) & Checkpoint Souping Cadence:**
   * `train_glide_lora.py` currently selects `best_adapter` by `overall_acc - 0.5 * ece` across an unweighted pool of `val.jsonl` tasks (which is heavily weighted toward `v4` + Honcho rows and ignores pure-KL Base-GLiDE anchor drift!). Should model selection incorporate anchor KL drift and/or macro-averaged task accuracy + Brier?
   * With `--eval-every-steps 120 --keep-last-k-ckpts 4`, do the last 4 checkpoints align cleanly with the 25% WSD cooldown window (~450–600 steps), or should `--eval-every-steps` be tuned once exact `total_steps` is known?
7. **Option-B Council Teacher Bias & Missing `causal_conv1d`:**
   * Are there any subtle failure modes in pooling `baseten/bison-1` (`0.45`, canonical), `perplexity/pplx-decider-v1.2` (`0.30`, reverse), and `baseten/mammoth-1` (`0.25`, cyclic) — specifically assigning a *fixed* permutation per teacher rather than randomizing permutations across rows per teacher (risking confounding teacher identity with permutation)?
   * Is installing `causal_conv1d` worth doing before launch for the 18 Gated DeltaNet layers?
