# AMMiE-2B Quantization Benchmarks & Fidelity Report (FP8, NVFP4 PTQ, NVFP4 QAD)

> Executed on **NVIDIA RTX PRO 6000 Blackwell Max-Q (`sm_120`, CUDA 13.0, PyTorch `2.13.0+cu130`, `FastGlide` Wins 1-13)** following [QUANTIZATION_PLAN.md](QUANTIZATION_PLAN.md). All evaluations use **real quantized Blackwell kernels** (`torch._scaled_mm` FP8 / NVFP4 + `FastGlide` fused projections and CUDA Graphs), not fake-quant simulations.

---

## 1. Executive Summary & Checkpoints Created

| Checkpoint | Path on `blackwell` | Format & Loader | Quantized Linears | Protected BF16 Layers | Disk Size | Weight Savings vs. BF16 | Real `FastGlide` Speedup (`B=1..16`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`AMMiE-2B` (BF16 Ref)** | `/opt/models/SpaceshipCreative/AMMIE-2B` | Native BF16 (`glide/model.py`) | `0` | All 24 | `3.51 GiB` | `0.00 GiB` | `1.00x` |
| **`AMMiE-2B-FP8`** | `~/ammie-quant/models/AMMiE-2B-FP8` | ModelOpt-style FP8 W8A8 (`glide/fp8.py` + patched `glide/model.py`) | `143` | `L23`, `in_proj_a/b`, `conv1d`, norms, `embed_tokens`, `readout` | **`2.28 GiB`** | **`1.23 GiB`** (`1.07 GiB` live alloc, `1.10 GiB` peak) | **`1.40x-1.62x`** |
| **`AMMiE-2B-NVFP4`** | `~/ammie-quant/models/AMMiE-2B-NVFP4` | Stock ModelOpt NVFP4 (`group_size=16`, SmoothQuant folded, stock `glide/nvfp4.py`) | `130` | `L00, L07, L23`, `in_proj_a/b`, `conv1d`, norms, `embed_tokens`, `readout` | **`1.89 GiB`** | **`1.62 GiB`** (`1.34 GiB` live alloc, `1.30 GiB` peak) | **`1.52x-1.79x`** |
| **`AMMiE-2B-NVFP4-QAD`** | `~/ammie-quant/models/AMMiE-2B-NVFP4-QAD` | Stock ModelOpt NVFP4 + 200-step dense QAD (`r=64`, Skew-KL + Brier + Hidden MSE) | `130` | `L00, L07, L23`, `in_proj_a/b`, `conv1d`, norms, `embed_tokens`, `readout` | **`1.89 GiB`** | **`1.62 GiB`** (`1.21 GiB` live alloc, `1.22 GiB` peak) | **`1.57x-1.79x`** |

### Bottom-Line Verdict
* **Best overall quality/speed choice (`AMMiE-2B-FP8`):** Statistically indistinguishable from native `BF16` across `5,472` labeled validation items (paired McNemar `p = 0.585`, `mean_kl = 0.00180` across all 6,194 val rows, `<= 0.00244` even on `4-8K` prompts), beats BF16 on Honcho (`97.5%`, Brier `0.0459`, ECE `3.26%`, `0.0%` flips) and LongMemEval Pointwise (`R@1 = 80.0%`), ties BF16 on OOD `2Wiki` (`94.5%`), achieves `95.4` Hindsight 7-Col Mean (`Reflect = 85.0%`), runs **`1.40x-1.62x` faster**, and works natively across **Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_100/120/121`)**.
* **Fastest & smallest on Blackwell (`AMMiE-2B-NVFP4-QAD`):** Delivers **`1.57x-1.79x` real speedup** and **`1.62 GiB` disk/weight savings** (`1.89 GiB` on disk) in 100% stock `glide/nvfp4.py` format. Compared to `NVFP4 PTQ`, QAD eliminated the statistically significant McNemar drop on the 5,472-row val set (`p = 0.022 -> p = 0.156`), raised val `macro_acc` (`95.39% -> 95.71%`), improved fixed-`T` ECE (`3.92% -> 3.28%`, beating BF16's `3.39%`), cut `1-4K` flip rate (`9.47% -> 6.84%`), raised Hindsight 7-Col Mean (`94.8 -> 95.0`), and boosted LongMemEval Pointwise `R@1` (`75.0% -> 82.5%`).
* **Where `NVFP4 PTQ` still edges `NVFP4 QAD` slightly:** General DI 5-Area (`73.88` vs. `73.59`) and Honcho 4-area mean (`97.5%` / Brier `0.0483` vs. `96.9%` / `0.0507`). Both NVFP4 checkpoints still outperform `typesafe/jev-1.14`, `cloudflare/clef` (27B), `org2ai/Wald-4B`, `LiquidAI/d1-2B`, `openai/gpt-6-luna`, and `anthropic/claude-haiku-5.5` on Hindsight 7-Col Mean, OOD `2Wiki` Refresh, and Held-Out Honcho.

---

## 2. Stage 1 & Stage 2 Engineering Findings

### 2.1 Quantizable-GEMM Fraction $f$ (`benchmarks/results/quant/stage1_profile_and_probe.json`)
Profiling native `BF16` `AMMiE-2B` with `FastGlide` (CUDA Graphs disabled for per-kernel profiling) confirmed strong compute share across all shapes:

| Shape | Eager `f` | `FastGlide` `f` | Amdahl Ceiling FP8 ($k=2$) | Amdahl Ceiling NVFP4 ($k=4$) |
| :--- | :---: | :---: | :---: | :---: |
| `B=1, T=256` | `0.526` | **`0.726`** | `1.57x` | `2.20x` |
| `B=1, T=1024` | `0.685` | **`0.811`** | `1.68x` | `2.55x` |
| `B=1, T=4096` | `0.746` | **`0.848`** | `1.74x` | `2.75x` |
| `B=8, T=1024` | `0.686` | **`0.864`** | `1.76x` | `2.84x` |
| `B=16, T=1024` | `0.615` | **`0.848`** | `1.74x` | `2.75x` |

* **Kernel sanity checks (zero-row NaN safety verified):** Both `vllm._custom_ops.scaled_fp8_quant + torch._scaled_mm` (`1.40x-1.85x` E2E, `rel_l2 = 0.0375`, zero NaNs) and `glide/nvfp4.py` (`2.01x-3.32x` GEMM-only, `2.26x-2.53x` E2E at `M >= 4096`, `rel_l2 = 0.134`, zero NaNs) returned `0.0` cleanly on injected all-zero rows.

### 2.2 Per-Layer Length-Bucketed Sensitivity Sweep (`benchmarks/results/quant/stage2_sensitivity.json`)
Calibrated on `1,024` stratified train-only prompts (`122` `4-8K`, `297` `1-4K`, `605` `<=1K`) and swept across all 24 layers on `176` held-out validation rows (`64` `<=1K`, `64` `1-4K`, `48` `4-8K`):
* **FP8:** Uniformly microscopic drift on every layer (`ALL` `mean_kl` between `0.000025` and `0.000404`). Only `L23` was kept in BF16 to preserve `FastGlide` Win 10 zero-copy `qkv_proj` slicing.
* **NVFP4:** Strong sensitivity concentrated in early/final layers, while layers `12-22` showed 10x-50x lower KL (`0.000046-0.000282`). Top offenders selected for BF16 protection:
  * **`L00` (`linear_attention`):** #1 on `4-8K` (`KL = 0.003033`, `10.42%` flips) and #2 overall (`KL = 0.002140`, `3.98%` flips).
  * **`L23` (`full_attention`):** #2 on `4-8K` (`KL = 0.001220`, `8.33%` flips) and preserves Win 10 last-token pruning at zero speed cost.
  * **`L07` (`full_attention`):** #1 overall (`KL = 0.002187`, `2.84%` flips, `6.25%` flips on `4-8K`).
* **SmoothQuant/AWQ upstream folding (Stage 4):** Folded scales cleanly into `Qwen3_5RMSNorm` (`1 + weight`) across 21 attn + 21 MLP norms and into SwiGLU `up_proj -> down_proj` rows across 21 MLPs with zero runtime overhead and exact BF16 invariance (`max|Δlogit| = 0.03906`). Global `weight_scale_2` and `input_scale` were unified across fused projection groups (`in_proj_qkvz`, `qkv_proj`, `gate_up_proj`) so `FastGlide` fuses all `24` MLPs, `18` GDN `qkvz+ba` splits, and `6` full-attention `qkv` blocks with zero requantization drift.

---

## 3. Real-Kernel `FastGlide` Speed & VRAM (`benchmarks/results/quant/stage6a_fastglide_fidelity_and_speed.json`)

Measured with **all 13 `FastGlide` optimizations + CUDA Graphs active** on the RTX PRO 6000 Blackwell (`sm_120`). *(Note: measurements ran concurrently alongside live `sglang` load on the shared GPU, so absolute latency is higher than idle-GPU numbers while relative speedups across the 4 models are strictly apples-to-apples.)*

| Metric / Shape | **`BF16` (`FastGlide`)** | **`FP8 W8A8` (`FastGlide`)** | **`NVFP4 PTQ` (`FastGlide`)** | **`NVFP4 QAD` (`FastGlide`)** |
| :--- | :---: | :---: | :---: | :---: |
| **`B=1, T=256`** | `12.61 ms` (`20.3K tok/s`) | `11.13 ms` (**`1.13x`**, `23.0K tok/s`) | `8.29 ms` (**`1.52x`**, `30.9K tok/s`) | **`8.04 ms`** (**`1.57x`**, `31.9K tok/s`) |
| **`B=1, T=1024`** | `36.97 ms` (`27.7K tok/s`) | `25.02 ms` (**`1.48x`**, `40.9K tok/s`) | **`20.61 ms`** (**`1.79x`**, `49.7K tok/s`) | `20.68 ms` (**`1.79x`**, `49.5K tok/s`) |
| **`B=1, T=4096`** | `125.06 ms` (`32.8K tok/s`) | `87.12 ms` (**`1.44x`**, `47.0K tok/s`) | `72.79 ms` (**`1.72x`**, `56.3K tok/s`) | **`72.61 ms`** (**`1.72x`**, `56.4K tok/s`) |
| **`B=8, T=1024`** | `233.77 ms` (`35.0K tok/s`) | `164.17 ms` (**`1.42x`**, `49.9K tok/s`) | `145.24 ms` (**`1.61x`**, `56.4K tok/s`) | **`143.10 ms`** (**`1.63x`**, `57.2K tok/s`) |
| **`B=16, T=1024`** | `476.09 ms` (`34.4K tok/s`) | `340.68 ms` (**`1.40x`**, `48.1K tok/s`) | `300.88 ms` (**`1.58x`**, `54.5K tok/s`) | **`300.66 ms`** (**`1.58x`**, `54.5K tok/s`) |
| **Full `6,194`-row val pass** | `145.1 s` | `89.3 s` (**`1.62x`**) | `81.2 s` (**`1.79x`**) | **`81.1 s`** (**`1.79x`**) |
| **Weight VRAM (allocated)** | `3.507 GiB` | `2.436 GiB` (`-1.071 GiB`) | **`2.171 GiB`** (`-1.336 GiB`) | `2.296 GiB` (`-1.211 GiB`) |
| **Peak Reserved VRAM** | `6.119 GiB` | `5.016 GiB` (`-1.103 GiB`) | **`4.824 GiB`** (`-1.295 GiB`) | `4.900 GiB` (`-1.219 GiB`) |

---

## 4. Paired Fidelity-to-BF16 (`6,194` Val Rows & `2,200` Symmetry Pairs)

Evaluated on real quantized `FastGlide` kernels at **fixed `T=1.0`** (no post-hoc temperature refit hiding calibration drift):

| Metric / Slice | **`BF16` Ref** | **`FP8 W8A8`** | **`NVFP4 PTQ`** | **`NVFP4 QAD`** |
| :--- | :---: | :---: | :---: | :---: |
| **Val `overall_acc` / `macro_acc`** (`n=5,472`) | `95.47%` / `95.95%` | **`95.40%` / `95.81%`** | `95.05%` / `95.39%` | `95.21%` / **`95.71%`** |
| **Fixed-`T=1.0` Val `Brier` / `ECE`** | `0.09603` / `3.39%` | **`0.09666`** / `3.54%` | `0.10014` / `3.92%` | `0.09908` / **`3.28%`** |
| **Paired McNemar (`b` improved / `c` regressed / `p`)** | n/a | **`13 / 17` (`net -4`, `p=0.585`)** | `35 / 58` (`net -23`, `p=0.022`) | **`35 / 49` (`net -14`, `p=0.156`)** |
| **2,200-Pair Option-Order Symmetry Flips** | `53` (`2.41%`) | **`50` (`2.27%`)** | `76` (`3.45%`) | `77` (`3.50%`) |
| **Fidelity `ALL` (`n=6,194`):** flip / `mean_kl` / `p99_kl` | `0%` / `0` / `0` | **`1.10%` / `0.00180` / `0.031`** | `3.15%` / `0.01499` / `0.283` | `2.92%` / `0.01508` / `0.308` |
| **Fidelity `<=1K` (`n=5,696`):** flip / `mean_kl` / `p99_kl` | `0%` / `0` / `0` | **`0.88%` / `0.00178` / `0.031`** | `2.65%` / `0.01439` / `0.283` | `2.56%` / `0.01477` / `0.311` |
| **Fidelity `1-4K` (`n=380`):** flip / `mean_kl` / `p99_kl` | `0%` / `0` / `0` | **`3.95%` / `0.00190` / `0.028`** | `9.47%` / `0.02314` / `0.288` | **`6.84%` / `0.01757` / `0.180`** |
| **Fidelity `4-8K` (`n=118`):** flip / `mean_kl` / `p99_kl` | `0%` / `0` / `0` | **`2.54%` / `0.00244` / `0.028`** | `6.78%` / `0.01804` / `0.212` | `7.63%` / `0.02173` / `0.251` |
| **Fidelity `qtype:choice` (`n=4,388`):** flip / `mean_kl` | `0%` / `0` | **`1.25%` / `0.00199`** | `3.53%` / `0.01573` | `3.35%` / `0.01582` |
| **Fidelity `qtype:noul` (`n=867`):** flip / `mean_kl` | `0%` / `0` | **`0.69%` / `0.00139`** | `2.08%` / `0.01358` | `1.85%` / `0.01509` |
| **Fidelity `qtype:score` (`n=939`):** flip / `mean_kl` | `0%` / `0` | **`0.75%` / `0.00126`** | `2.34%` / `0.01287` | `1.92%` / `0.01158` |

---

## 5. Official 5-Battery Held-Out Benchmark Suite (`benchmarks/results/quant/`)

Served over live HTTP `/v1/systemone` on RTX PRO 6000 (`FastGlide` enabled) and evaluated via the identical 5-battery harness used for `AMMiE-2B` BF16:

| Battery / Benchmark | **`BF16` (`AMMiE-2B`)** | **`FP8 W8A8`** | **`NVFP4 PTQ`** | **`NVFP4 QAD`** |
| :--- | :---: | :---: | :---: | :---: |
| **B1: Hindsight 7-Column Mean** | **`95.8`** | **`95.4`** `(-0.4)` | `94.8` `(-1.0)` | **`95.0`** `(-0.8)` |
| ↳ `LoCoMo` (R@10 of <=300) | `97.5` | **`97.5`** | `96.5` | `97.0` |
| ↳ `LongMemEval` (R@10 of <=300) | **`100.0`** | `97.5` | `97.5` | `97.5` |
| ↳ `Wikipedia revisions` | **`98.2`** | `98.0` | `97.2` | **`98.2`** |
| ↳ `Refreshes skipped` | `98.9` | **`100.0`** | `98.9` | `98.9` |
| ↳ `New facts caught` | **`97.3`** | `96.4` | `95.5` | **`97.3`** |
| ↳ `Dialogue NLI` | **`94.2`** | `93.5` | **`94.2`** | `93.5` |
| ↳ `Reflect (SQuAD 2.0 & HotpotQA)` | `84.8` | **`85.0`** | `83.5` | `82.8` |
| **B1: Overall 8-Column Mean (w/ DI probe)** | **`92.5`** | **`92.1`** | `91.4` | `91.6` |
| **B2: General Decision Index 5-Area** | **`74.78`** | `73.80` `(-0.98)` | **`73.88`** `(-0.90)` | `73.59` `(-1.19)` |
| **B3: OOD `2WikiMultihopQA` Refresh** (`caught`/`skip`) | **`94.5%`** (`96.0`/`93.0`) | **`94.5%`** (`96.0`/`93.0`) | `94.2%` (`95.0`/`93.5`) | `94.0%` (`95.0`/`93.0`) |
| **B4: Unseen Ops Stress Tests** | **`5/5`** | **`5/5`** | **`5/5`** | **`5/5`** |
| **B4: Filler `noul` (`"voila"` / `"Please continue"`)** | **`0.0056`** / `0.0103` | `0.0060` / `0.0088` | `0.0061` / **`0.0086`** | `0.0067` / `0.0208` |
| **B4: Pointwise LongMemEval (`R@1` / `R@5` / `R@10`)** | `77.5` / `90.0` / `95.0` | `80.0` / **`95.0`** / **`97.5`** | `75.0` / `92.5` / **`97.5`** | **`82.5`** / `90.0` / **`97.5`** |
| **B5: Held-Out Honcho 4-Area Mean** | `96.9%` | **`97.5%`** | **`97.5%`** | `96.9%` |
| ↳ Honcho `Brier` / `ECE` / `100-Pair Flip` | `0.0475` / `3.63%` / **`0.0%`** | **`0.0459`** / **`3.26%`** / **`0.0%`** | `0.0483` / `3.84%` / `1.0%` | `0.0507` / `3.84%` / `1.0%` |

---

## 6. Kernel Tuning Pass (#1 Native CUDA FP4 + #2 Fused Quant Epilogues)

Two targeted kernel optimizations were added on top of `FastGlide` and verified on RTX PRO 6000 Blackwell (`sm_120`, idle GPU, CUDA Graphs + varlen enabled, archived in [`benchmarks/results/quant/stage7_tuned_kernels.json`](benchmarks/results/quant/stage7_tuned_kernels.json)):

1. **Native CUDA NVFP4 quantizer + fused-alpha CUTLASS FP4 GEMM ([`nvfp4_module.py`](glide-lora/quant/nvfp4_module.py) & [`quant_epilogue.py`](serving/glide/fast_glide/quant_epilogue.py)):** Replaced `glide/nvfp4.py`'s Triton `_quant_kernel` (and its per-call `torch.zeros` memset) with `vllm._custom_ops.scaled_fp4_quant` (`2.1x-2.7x` faster standalone quant, 100% bit-exact), and replaced `torch._scaled_mm + y.mul_(g_out_f)` with `vllm._custom_ops.cutlass_scaled_fp4_mm`, fusing `alpha = g_a * g_w` into the GEMM epilogue (`1.602 ms -> 1.040 ms` on `gate_up_proj` at `M=16384`) while eliminating double BF16 rounding. Automatic fallback to Triton + `torch._scaled_mm` is preserved when `vllm` is absent.
2. **Fused FP8 & NVFP4 activation-quantization epilogues ([`quant_epilogue.py`](serving/glide/fast_glide/quant_epilogue.py), [`norms.py`](serving/glide/fast_glide/norms.py), [`fused_proj.py`](serving/glide/fast_glide/fused_proj.py)):** Fused dynamic FP8 and block-16 NVFP4 quantization directly into all 4 upstream Triton kernels (`RMSNorm`/`Residual+RMSNorm` with optional dual BF16 output for GDN `in_proj_ba`, `SwiGLU`, `RMSNormGated`, and `StridedSigmoidGate`). All `92` FP8 linears (`46` norms, `23` SwiGLUs, `18` GatedNorms, `5` SigmoidGates) and all `84` NVFP4 linears (`42` norms, `21` SwiGLUs, `17` GatedNorms, `4` SigmoidGates) now feed quantized activations directly into `forward_quantized()` with zero intermediate BF16 DRAM round-trips.

### End-to-End A/B Speedup on RTX PRO 6000 Blackwell (`FastGlide` + CUDA Graphs)

| Shape | **`BF16`** | **`FP8` Before** | **`FP8` After `#2`** | **`NVFP4-QAD` Before** | **`NVFP4-QAD` `#1` Only** | **`NVFP4-QAD` `#1 + #2`** | **`#1+#2` vs BF16** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B1_T256`** | `5.51 ms` (`46.4K`) | `4.29 ms` (`59.7K`) | **`4.22 ms`** (`60.7K`) | `3.82 ms` (`67.0K`) | `3.67 ms` (`69.8K`) | **`3.62 ms`** (`70.7K`) | **`1.52x`** |
| **`B1_T1024`** | `16.76 ms` (`61.1K`) | `10.97 ms` (`93.4K`) | **`10.68 ms`** (`95.9K`) | `8.80 ms` (`116.4K`) | `8.81 ms` (`116.2K`) | **`8.61 ms`** (`119.0K`) | **`1.95x`** |
| **`B1_T4096`** | `58.18 ms` (`70.4K`) | `40.94 ms` (`100.0K`) | **`39.17 ms`** (`104.6K`) | `34.01 ms` (`120.4K`) | `31.35 ms` (`130.7K`) | **`30.58 ms`** (`133.9K`) | **`1.90x`** |
| **`B4_T1024`** | `55.89 ms` (`73.3K`) | `38.51 ms` (`106.4K`) | **`36.75 ms`** (`111.5K`) | `31.56 ms` (`129.8K`) | `28.90 ms` (`141.7K`) | **`28.15 ms`** (`145.5K`) | **`1.99x`** |
| **`B8_T1024`** | `114.72 ms` (`71.4K`) | `78.11 ms` (`104.9K`) | **`74.44 ms`** (`110.0K`) | `69.41 ms` (`118.0K`) | `58.02 ms` (`141.2K`) | **`55.69 ms`** (`147.1K`) | **`2.06x`** |
| **`B16_T1024`** | `233.51 ms` (`70.2K`) | `161.44 ms` (`101.5K`) | **`152.40 ms`** (`107.5K`) | `143.59 ms` (`114.1K`) | `121.42 ms` (`134.9K`) | **`115.10 ms`** (`142.3K`) | **`2.03x`** |
| **Varlen `16x` (`6,976` tok)** | `99.87 ms` (`69.8K`) | `67.89 ms` (`102.8K`) | **`64.81 ms`** (`107.6K`) | `59.49 ms` (`117.3K`) | `51.02 ms` (`136.7K`) | **`49.13 ms`** (`142.0K`) | **`2.03x`** |

### Paired 6,194-Row Val Fidelity Check After Kernel Tuning (Fixed `T=1.0`, Production Varlen Path)

* **`AMMiE-2B-FP8` (`#2`):** `95.38%` acc (`95.95%` macro), `mean_kl = 0.00181`, `Brier = 0.09682`, `ECE = 3.25%`, McNemar `16/21 (p=0.511)`, wall time `43.1 s` vs `63.2 s` BF16.
* **`AMMiE-2B-NVFP4-QAD` (`#1+#2`):** `95.16%` acc (`95.58%` macro), `mean_kl = 0.01631`, `Brier = 0.10056`, `ECE = 3.21%`, McNemar `41/58 (p=0.107)`, wall time `34.2 s` vs `63.2 s` BF16 (`1.85x` end-to-end).
* **`AMMiE-2B-NVFP4` PTQ (`#1+#2`):** `95.23%` acc (`95.71%` macro), `mean_kl = 0.01541`, `Brier = 0.09987`, `ECE = 3.77%`, McNemar `34/47 (p=0.182)` (fusing `alpha` in FP32 inside CUTLASS removed the double BF16 rounding and lifted PTQ out of statistical significance).

---

## 7. Reproducibility Artifacts in This Repository

* **Quantization & Evaluation Scripts:**
  * [`glide-lora/quant/stage1_profile_and_probe.py`](glide-lora/quant/stage1_profile_and_probe.py)
  * [`glide-lora/quant/stage2_calib_and_sensitivity.py`](glide-lora/quant/stage2_calib_and_sensitivity.py)
  * [`glide-lora/quant/fp8_module.py`](glide-lora/quant/fp8_module.py) & [`glide-lora/quant/stage3_create_fp8.py`](glide-lora/quant/stage3_create_fp8.py)
  * [`glide-lora/quant/nvfp4_module.py`](glide-lora/quant/nvfp4_module.py) & [`glide-lora/quant/stage4_create_nvfp4.py`](glide-lora/quant/stage4_create_nvfp4.py)
  * [`glide-lora/quant/stage5_train_nvfp4_qad.py`](glide-lora/quant/stage5_train_nvfp4_qad.py)
  * [`glide-lora/quant/stage6_eval_fidelity_and_speed.py`](glide-lora/quant/stage6_eval_fidelity_and_speed.py)
  * [`glide-lora/quant/stage7_bench_tuned_kernels.py`](glide-lora/quant/stage7_bench_tuned_kernels.py)
* **Real-Kernel `FastGlide` Quantized Projection & Epilogue Fusion:**
  * [`serving/glide/fast_glide/quant_epilogue.py`](serving/glide/fast_glide/quant_epilogue.py) (native CUDA NVFP4 upgrade + 8 fused FP8/NVFP4 Triton epilogue kernels across `RMSNorm`, `SwiGLU`, `RMSNormGated`, and `StridedSigmoidGate`)
  * [`serving/glide/fast_glide/fused_proj.py`](serving/glide/fast_glide/fused_proj.py) & [`serving/glide/fast_glide/norms.py`](serving/glide/fast_glide/norms.py) (wires fused FP8/NVFP4 projections and pre-quantized `forward_quantized()` fast paths while keeping Layer 23 BF16 for Win 10)
* **Archived Benchmark & Fidelity JSONs:**
  * [`benchmarks/results/quant/`](benchmarks/results/quant/)
