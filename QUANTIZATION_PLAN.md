# AMMiE-2B Quantization Plan (FP8-First, Real-Kernel Focus)

> **Scope:** Quantize **`AMMiE-2B`** (`1.88B` hybrid `Qwen3.5-2B` System One decision model) to **FP8 W8A8** first, and proceed to **NVFP4** only if FP8's measured real-kernel gains justify the extra engineering cost.
> **Explicitly out of scope:** `harrier-oss-v1-0.6b-hindsight-v1` (at `0.6B` / `~1.8 GiB` BF16, quantization saves only a few hundred MB and prefill speedup is noise).

---

## 1. What Quantization Actually Buys (Go / No-Go Math)

### Memory Reality
Only the **`~1.37B` quantizable linear parameters** (`24` MLPs = `906M`, `18` DeltaNet `qkv/z/out` = `377.5M`, `6` full-attn `qkv/o` = `88.1M`) shrink. The **`~509M` token embedding** (`248,320 x 2,048` = `~970 MiB`), CUDA context, activations, and DeltaNet recurrent/KV state stay unchanged from our `~5.8 GiB` BF16 FastGlide baseline:

| Precision | Linear Weight Savings | Expected Peak VRAM | Realistic Gate (Savings) |
| :--- | :---: | :---: | :---: |
| **FP8 W8A8** | `~1.28 GiB` | `~4.5 GiB` | **`>= 1.2 GiB` saved vs. BF16** |
| **NVFP4 (16-elem E4M3 scales)** | `~1.83 GiB` | `~4.0 GiB` | **`>= 1.7 GiB` saved vs. BF16** |

* **Optional extra lever:** Storing `embed_tokens` in `FP8`/`INT8` with per-row scales and dequantizing on lookup saves another `~0.47 GiB` if tighter VRAM is needed.

### Speed Ceiling (Amdahl's Law)
If quantizable GEMMs take fraction $f$ of the forward pass and accelerate by $k$, the maximum possible end-to-end speedup (before quantization-kernel overhead) is:

$$\text{Speedup}_{\max} = \frac{1}{(1 - f) + f / k}$$

* At $f = 0.60$, FP8 ($k = 2$) tops out at **`1.43x`** and NVFP4 ($k = 4$) tops out at **`1.82x`**.
* At large batch (`B=16, T=1024`), our existing `nsys` profile shows `f ≈ 0.84` (`84.4%` TC GEMMs on `sm_120`), giving a theoretical ceiling of **`~1.72x`** (FP8) / **`~2.7x`** (NVFP4) before quant overhead.
* At short single-request prompts (`B=1, T=256`, already `5.92 ms` on RTX PRO 6000), $f$ is much lower because kernel launches, DeltaNet scans, attention, norms, and readout dominate (none of which get faster).
* **Step 0 Go/No-Go:** Profile $f$ on the real production mix of batch sizes and prompt lengths first. If the FP8 ceiling on the real workload isn't worth days of kernel engineering, **stop here**.

> **Recommended default:** **FP8 W8A8 only.** It captures most of the achievable speedup and memory savings at a fraction of NVFP4's kernel complexity and calibration risk.

---

## 2. Fidelity-to-BF16 Verification Gates (Low-Variance, Paired)

Raw validation accuracy mixes dataset label noise with quantization noise. Gate every checkpoint on **direct fidelity to native BF16 `AMMiE-2B` on the exact same prompts**, evaluated **on the real quantized kernels** (never trust fake-quant alone).

### Primary Fidelity Metrics (Sliced by Length & Question Type)
Report every metric broken out by **length bucket** (`<=1K`, `1-4K`, `4-8K` tokens) and **question type** (`choice`, `noul`, `score`, `rank`) so a bad long-context DeltaNet bucket cannot hide behind a global mean:
1. **Top-1 flip rate vs. BF16** (fraction of rows where `argmax(p_quant) != argmax(p_bf16)`).
2. **Mean and p99 softmax KL over the first `n_opts` logits** (`KL(p_bf16[:n_opts] || p_quant[:n_opts])`).
3. **`max |Δp|`** across the first `n_opts` probabilities.
4. **Do NOT use 255-logit cosine similarity:** Only the first `n_opts` logits reach the decision; unused slots `n_opts..254` dominate full-vector cosine and cosine is not shift-invariant like softmax (it can read `0.999` while two close options swap).

### Paired Benchmark & Calibration Checks
* **Paired McNemar's test on all 5 batteries:** Score BF16 vs. quantized on identical items across `eval_decision_suite.py`, `eval_di_5area.py`, `eval_ood_refresh.py`, `eval_b4_ops.py`, and `eval_honcho_suite.py`, testing exact item-level disagreements (`b` fixed vs. `c` broken) rather than comparing two independent averages.
* **Powered option-order symmetry check (`>= 2,000` pairs):** `0` flips in `100` pairs still passes a `1%` true flip rate `37%` of the time ($0.99^{100}$). With $n \ge 2,000$ pairs, `0` flips establishes a 95% upper bound near $3/n \approx 0.15\%$.
* **Fixed-temperature calibration first:** Measure **Brier and ECE at the exact same temperature (`T=1.0`) as BF16** first so true calibration drift is visible. Only refit `temperature` in `decision_config.json` afterward (via `glide-lora/calibrate_temperature.py` extended with a standalone `--model-dir` path) if desired.

### Target Pass Thresholds (Real Kernel Path vs. Native BF16)
| Check | **FP8 W8A8 Target** | **NVFP4 Target** |
| :--- | :---: | :---: |
| Top-1 flip rate vs. BF16 (every length bucket & qtype) | `<= 0.5%` | `<= 1.0%` |
| Mean / p99 `n_opts` softmax KL (every length bucket) | `<= 0.003` / `<= 0.03` | `<= 0.008` / `<= 0.06` |
| Paired McNemar across 5 batteries | No significant regression (`p > 0.05` on net losses) | No significant regression (`p > 0.05` on net losses) |
| Symmetry flip rate (`>= 2,000` pairs) | `<= 0.15%` (`0-3` flips) | `<= 0.25%` |
| Fixed-`T=1.0` Honcho Brier drift (`BF16 = 0.0475`) | `<= +0.004` (`<= 0.0515`) | `<= +0.007` (`<= 0.0545`) |
| Pointwise `"voila"` filler `noul` (`BF16 = 0.0056`) | `<= 0.010` | `<= 0.015` |
| VRAM savings vs. BF16 (`~5.8 GiB`) | `>= 1.2 GiB` saved | `>= 1.7 GiB` saved |

---

## 3. Data-Driven Precision Map & Calibration Set

### Stratified Non-Causal Calibration Set (`1,024` train-only prompts)
Sample `1,024` prompts strictly from `data_v5_1/train.jsonl` (zero eval overlap) stratified across `<=1K`, `1-4K`, and `4-8K` lengths and all task families (`rank_long` 40-80 cands, `page_impact`, `sufficient` 0/1/2, `consolidation`, Honcho multi-peer, and 5-Area DI anchors). Run calibration strictly through **`Glide`'s non-causal forward pass** (`glide.network(x, m)`), never causal `Qwen3_5ForCausalLM`.

### Always Kept in `BF16` / `FP32` (Architectural Constraints)
* **`readout.safetensors`** (255-way head), **`embed_tokens`** (unless separately row-quantized), all **RMSNorm / RMSNormGated** layers, and **`conv1d`**.
* **DeltaNet scalar gates `in_proj_a` and `in_proj_b` (`2048 -> 16`):** Too narrow for FP8/FP4 Tensor Core tiles and critical to long-context recurrent decay stability.
* **Layer 23 (`~55 MB` vs. FP8 / `~80 MB` vs. NVFP4):** Keeps `FastGlide` Win 10 ([norms.py](serving/glide/fast_glide/norms.py#L501-L503), Layer-23 last-token pruning zero-copy `qkv_proj` slicing) untouched with **zero** speed penalty (Layer 23 `o_proj` and MLP run on `M = B <= 16` tokens only).

### Pick Any Other `BF16` Layers From Data (Not Guessing)
Keeping 2 layers in `BF16` costs only `~111 MB` vs. FP8 and `~160 MB` vs. NVFP4. Select which (if any) additional layers stay `BF16` via a **per-layer sensitivity sweep** (quantize one layer at a time, or run `ModelOpt AutoQuantize`) measuring **`n_opts` softmax KL broken down by length bucket (`<=1K` / `1-4K` / `4-8K`)**. Because Gated DeltaNet carries recurrent state forward across tokens, long-context buckets will expose sensitive early/middle linear-attention layers that short prompts miss.

---

## 4. Real-Kernel Engineering (`FastGlide` + Custom Loader)

> **Effort reality:** Fake-quant evaluation only dequantizes back to BF16 GEMMs and does not validate real accumulation, dynamic per-token scaling, or fused epilogues. **Building and validating the real quantized `FastGlide` path is the main project. Budget days, not hours.**

Every item below must be built and tested in [serving/glide/fast_glide/](serving/glide/fast_glide/) before trusting real-kernel latency or accuracy:

1. **Split `in_proj_qkvzba` and add a dual-output norm:**
   * [fused_proj.py](serving/glide/fast_glide/fused_proj.py#L7) currently fuses `qkv + z + b + a` into one `in_proj_qkvzba` matrix. Split this into **`in_proj_qkvz` (FP8/FP4)** + **`in_proj_ba` (`BF16`)**.
   * Update the preceding fused `RMSNorm` in [norms.py](serving/glide/fast_glide/norms.py) to emit **both** the quantized activation (for `in_proj_qkvz`) and the `BF16` activation (for `in_proj_ba`) in one kernel pass.
2. **Fuse activation quantization into non-norm epilogues:**
   * `down_proj` and `o_proj` / `out_proj` inputs do not come from an `RMSNorm`.
   * Fuse activation quantization directly into the **SwiGLU epilogue** (for `down_proj`) and into the **attention-output / gated-norm epilogue** (for `o_proj` / `out_proj`). At `1.88B`, a standalone quantize kernel eats most of the GEMM speedup.
3. **Unify scales across fused projections (`qkv_proj`, `gate_up_proj`, `in_proj_qkvz`):**
   * `ModelOpt` calibrates each linear projection independently. For fused NVFP4 (or static FP8) weight groups, compute the **max scale across the group and requantize** so fused GEMMs share a single global scale and input scale.
4. **Fold `pre_quant_scale` (AWQ / SmoothQuant) into upstream weights:**
   * Fold scaling factors into existing weights so zero extra runtime elementwise multiplies exist:
     * `qkv` / `in_proj_qkvz` / `gate_up` -> fold into preceding `RMSNorm` weight
     * `down_proj` -> fold into `up_proj` rows
     * `o_proj` / `out_proj` -> fold into `v_proj` rows or `RMSNormGated` weights
5. **Clamp `amax` floor against NaNs:**
   * All-zero or padded rows produce `amax == 0`, yielding `scale == 0` and `NaN` outputs. Clamp `amax = max(amax, eps)` in every dynamic quantization kernel.
6. **Per-architecture kernel verification & binary targets:**
   * Test `torch._scaled_mm` rowwise scaling independently on every target GPU + PyTorch version (`sm_89` Ada, `sm_90` Hopper, `sm_100` B200, `sm_120` RTX PRO 6000, `sm_121` DGX Spark).
   * Note architecture mapping: **B200 is `sm_100`**, **RTX PRO 6000 is `sm_120`**, and **DGX Spark is `sm_121`**.
   * FP4 binaries compiled for `sm_120a` will **not** run on `sm_121`; compile **`sm_120f`** (or explicit `sm_121a`) when targeting Sparks.
7. **Ship a modified `glide/` loader (do not label as stock drop-in):**
   * Stock `fastino/GLiDE-2B`'s `glide/` package expects native `BF16` weights and will either crash or silently misload quantized tensors/scales.
   * Ship a versioned, modified `glide/` loader inside the quantized checkpoint repository that explicitly recognizes quantized weight/scale keys and fails fast with a clear error if quantized kernels are unavailable.

---

## 5. Escalation Ladder (Only If Plain PTQ Misses Gates)

Do not jump straight to training if PTQ misses a fidelity gate:

1. **Step A (Zero training):** Keep the top 1-2 worst layers from the length-bucketed sensitivity sweep in `BF16` (`~111-160 MB`).
2. **Step B (Zero training, NVFP4 only):** Test **weight-only `W4A16`** or **`W4A8`** before QAD. Both frequently recover full fidelity with zero training (`W4A16` saves VRAM without accelerating compute-bound prefill; `W4A8` keeps FP8 activation dynamic range).
3. **Step C (Last resort: QAD):**
   * Distill from frozen BF16 `AMMiE-2B` using **dense targets**: **final-token hidden states (`2048`-dim before `readout.safetensors`) via MSE + `n_opts` softmax Skew-KL** (not hard labels, and not unused `n_opts..254` logits).
   * Treat a QAD checkpoint as a **new model**: re-run the entire 5-battery evaluation suite, 2,000-pair symmetry test, fixed-`T` ECE/Brier audit, and publish fresh release numbers.

---

## 6. Lean Execution Order & Release Checklist

Run these 4 stages sequentially; stop early if a stage fails its ROI or fidelity gate:

1. **Stage 1: Profile $f$ on real production traffic:**
   Measure exact quantizable-GEMM fraction $f$ across your real batch-size and length mix (`B=1..16`, `T=256..4096`) on RTX PRO 6000. Confirm the Amdahl ceiling justifies multi-day kernel engineering.
2. **Stage 2: FP8 fake-quant fidelity sweep:**
   Build the `1,024`-prompt stratified non-causal calibration set, run FP8 fake-quant + per-layer length-bucketed sensitivity sweep, and verify top-1 flip rate, mean/p99 `n_opts` KL, `max |Δp|`, and fixed-`T` Brier/ECE.
3. **Stage 3: Real FP8 `FastGlide` path & full paired verification:**
   Implement the real FP8 `FastGlide` kernels (Section 4) and custom `glide/` loader. Verify real FP8 matches fake-quant fidelity, benchmark real latency/`tok/s`/VRAM savings, and run paired McNemar 5-battery evals + `>= 2,000`-pair symmetry check.
4. **Stage 4: NVFP4 (conditional on Stage 3):**
   Proceed to NVFP4 (`W4A8` / `NVFP4` + AWQ scale folding + optional QAD) **only** if Stage 3's measured real-world speedup and VRAM savings justify the extra kernel and validation effort.

### Pre-Release Compliance Check
- [ ] Verify **Fastino Community License** naming, attribution, and derivative-work rules for quantized releases (`AMMiE-2B-FP8` / `AMMiE-2B-NVFP4`) alongside Apache 2.0 §4(b) modification notices (`LICENSE`, `NOTICE`, `licenses/Qwen3.5-2B-LICENSE`).
- [ ] Publish paired BF16 vs. quantized fidelity tables (flip rate, `n_opts` KL by length bucket, McNemar p-values, fixed-`T` Brier/ECE, and real-kernel latency/VRAM deltas) in the model card.
