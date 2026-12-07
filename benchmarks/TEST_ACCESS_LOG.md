# Test-Access Log (Rule 7 — Anti-Benchmaxing Audit Trail)

**Rules (per [EVALUATION_PROTOCOL.md](../EVALUATION_PROTOCOL.md)):**
1. Record **every** run of any trained checkpoint on any test suite below before inspecting results.
2. Any test suite consulted for a modeling, hyperparameter, merge, calibration, or data decision **immediately moves from `Unshaped` to `Shaped`** from that date onward.
3. **Quarantine Suite** *(prepared as a single scripted release command; NEVER executed during development; run ONCE at release)*:
   - **Frozen-bank Hindsight 2×2 on untouched `LongMemEval`** (Comparison B)
   - **Real-trace blind recall set** (Comparison C, 100–200 owner queries)

---

## Access Log

| Date (UTC) | Checkpoint / Model | Suite(s) Run | Suite Status After Run | Reason / Decision Taken | Artifact / JSON |
| :--- | :--- | :--- | :--- | :--- | :--- |
| *(historical)* `2026-12-02` | `harrier-oss-v1-0.6b-hindsight-v1` | `NanoBEIR`, `MTEB Eng v2`, `MIRACL`, `Belebele`, `LongEmbed`, `BEAM 100K/1M`, `LMEB (22)` | Baseline audit *(note: `BEAM` & `NanoBEIR` are `Shaped`; `LMEB` had `candidates.jsonl` bug)* | Initial v1 evaluation; exposed `SCIDOCS` & `LMEB` harness bugs | `benchmarks/results/embed_long_harrier_hindsight_v1.json` |
| `2026-12-07` | `hs-rerank-1`, `mxbai-rerank-large-v2` (base), `jina-reranker-v3.5` (live `:8003`), `Qwen3-Reranker-8B` | Phase 0A/0B baselines: `NanoBEIR-13`, `BRIGHT-12`, `KnowMeBench`/`MemBench`/`ConvoMem` (`dev300`), `LoCoMo_cal`/`LoCoMo_dev`, `Hindsight RRF-50`, `Honcho RRF-50`, vLLM stress | Baselines established (`LongMemEval` & untouched `NanoBEIR` MTEB-7 remained quarantined) | Selected `mxbai-rerank-large-v2` (Apache 2.0); ruled out `Qwen3-8B` soft-KL distillation | `blackwell:~/reranker-work/results/p0a_*.json`, `p0b_*.json` |
| `2026-12-07` | `pilot_v1`, `full_v1` (`ep1`/`ep2` × `α ∈ {0.35, 0.50, 0.60, 0.70, 0.85, 1.0}`) | Dev sweep: `KnowMeBench`/`MemBench`/`ConvoMem` (`dev300`), `LoCoMo_dev`, `Hindsight RRF-50`, `Honcho RRF-50`, `Honcho DIALECTIC_RANK`, `Disjoint NanoBEIR-6` | Dev selection completed (`KnowMeBench`/`MemBench`/`ConvoMem` `dev300` consulted for α selection → now `Shaped` for future iterations) | Locked `full_v1` Epoch 2 (`best_adapter`) at WiSE-FT `α = 0.50` — named **`Vetti Rerank 1.5B`** (`vetti-rerank-1.5b`) | `benchmarks/results/reranker_v1/full_v1_ep2_a0.50_dev_eval.json` |
| `2026-12-07` | `Stage-1 (Harrier v1)`, `hs-rerank-1`, `jina-reranker-v3.5` (`:8003`), `mxbai-rerank-large-v2` (base), **`Vetti Rerank 1.5B`** (`vetti-rerank-1.5b`, merged `α=0.50`) | **Single-shot Untouched Release Suite + Complete Live Jina 3.5 Matrix:** Quarantined `LongMemEval` (`500` queries, Harrier v1 top-50), Full `NanoBEIR-13`, Full `BRIGHT-12` BM25-100, plus live Jina 3.5 on LMEB `dev300` & unboosted/boosted `Hindsight RRF-50` | **FINAL RELEASE RUN** (`LongMemEval` quarantine opened once after all weights/hyperparams/Platt params were frozen) | Release verified (**Vetti Rerank 1.5B** beats base `+0.64` SIG & live Jina 3.5 `+4.53` SIG on `LongMemEval`, beats Jina 3.5 SIG on `ConvoMem` `+6.35`, `MemBench` `+3.24`, `NanoBEIR-13` `+1.35`; Jina leads on `KnowMeBench` `-3.99` and `BRIGHT-12` `-2.62` w/ `718` OOM fallbacks) | `benchmarks/results/reranker_v1/final_*.json`, `reranker-lora/RELEASE_REPORT_V1.md` |
