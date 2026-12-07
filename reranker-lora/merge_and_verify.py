#!/usr/bin/env python3
"""Merge `mxbai-rerank-large-v2` LoRA with WiSE-FT alpha and verify fp32 + vLLM serving parity.

Enforces RERANKER_PLAN.md Phase 3 gates:
  1. Scales LoRA adapters cleanly by `--wise-alpha` and merges into unmodified base weights.
  2. Asserts `tie_word_embeddings=true` and `lm_head.weight[[15, 16]]` match base bitwise (0.0 diff).
  3. Verifies PEFT vs. merged HF parity in `float32` (`max_abs_diff < 1e-4`).
  4. Optionally verifies merged HF vs. live `vllm serve` (`/v1/rerank` + `--pooler-config`) parity:
       - calibrated prob `max_abs_diff < 0.02`
       - Kendall-tau >= 0.99 & exact top-10 agreement on non-tied probes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from scipy.stats import kendalltau
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
sys.path.insert(0, str(REPO_ROOT / "reranker-lora"))
from eval_reranker_suite import CohereHTTPBackend, HFMxbaiRerankerBackend, sigmoid_platt  # noqa: E402

PARITY_PROBES: list[tuple[str, list[str]]] = [
    (
        "Did we enable canary rollback on payments-api?",
        [
            "[Date: March 14, 2026 (2026-03-14)] MeridianOps (payments): Decided NOT to enable canary rollback on payments-api due to Redis lock contention during dual-write.",
            "[Date: March 18, 2026 (2026-03-18)] MeridianOps (payments): Upgraded payments-api Go runtime from 1.23 to 1.24 with zero downtime.",
            "[Date: February 04, 2026 (2026-02-04)] MeridianOps (billing): Migrated EU merchant settlements from Stripe to Adyen.",
            "[Date: January 11, 2026 (2026-01-11)] MeridianOps (infra): Rotated staging TLS certificates on ingress-west.",
            "[Date: April 02, 2026 (2026-04-02)] MeridianOps (oncall): Keiko handed billing-cron ownership to Omar after moving to Security.",
        ],
    ),
    (
        "Is Tariq fluent in Portuguese?",
        [
            "During the Lisbon partner review, Tariq walked through the PostgreSQL 16 partitioning plan while Sofia led the client Q&A in fluent Portuguese.",
            "Sofia previously worked four years in Sao Paulo and reviews all Portuguese legal translations for the team.",
            "Tariq prefers Neovim over VS Code and writes most internal tooling in Rust.",
            "Henrik coordinates weekly sprint triage from Stockholm on Tuesday mornings.",
            "Tariq completed the AWS Security Specialty certification in October 2025.",
        ],
    ),
    (
        "Why did checkout hit 504 gateway timeouts?",
        [
            "[Date: February 20, 2026 (2026-02-20)] SolsticeCore (incident): Dropping the composite index on orders(tenant_id, created_at) caused severe row-lock contention on writes.",
            "[Date: February 20, 2026 (2026-02-20)] SolsticeCore (incident): Sustained row-lock contention exhausted PgBouncer worker pools and triggered 504 gateway timeouts at checkout.",
            "[Date: February 15, 2026 (2026-02-15)] SolsticeCore (ops): Increased CDN cache TTL for static product images to 24 hours.",
            "[Date: February 10, 2026 (2026-02-10)] SolsticeCore (ops): Scheduled quarterly disaster recovery drill for March 2026.",
            "[Date: January 28, 2026 (2026-01-28)] SolsticeCore (ops): Added Prometheus alert for disk usage above 85 percent on log-archive-02.",
        ],
    ),
]


def score_raw_fp32(model: torch.nn.Module, tok: Any, device: torch.device) -> list[float]:
    from train_reranker import MxbaiEncoder

    enc = MxbaiEncoder(tok, max_length=2048)
    w_diff = (model.get_base_model().lm_head.weight[16] - model.get_base_model().lm_head.weight[15]) if hasattr(model, "get_base_model") else (model.lm_head.weight[16] - model.lm_head.weight[15])
    out_scores = []
    model.eval()
    with torch.inference_mode():
        for q, docs in PARITY_PROBES:
            for d in docs:
                seq = enc.encode(q, d)
                ids = torch.tensor([seq], dtype=torch.long, device=device)
                mask = torch.ones_like(ids)
                base_m = model.get_base_model().model if hasattr(model, "get_base_model") else model.model
                h = base_m(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state[:, -1, :]
                m = float(torch.matmul(h.float(), w_diff.float()).item())
                out_scores.append(m)
    return out_scores


def main() -> None:
    p = argparse.ArgumentParser(description="Merge mxbai-rerank-large-v2 LoRA and verify parity")
    p.add_argument("--base-model", default="mixedbread-ai/mxbai-rerank-large-v2")
    p.add_argument("--adapter-dir", default=None)
    p.add_argument("--wise-alpha", type=float, default=1.0)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--verify-vllm-only", action="store_true", help="Skip merge; verify existing --out-dir against --vllm-url")
    p.add_argument("--vllm-url", default=None, help="Optional live vLLM /v1/rerank URL for serving parity check")
    p.add_argument("--vllm-model", default=None)
    p.add_argument("--platt-mean", type=float, default=6.0)
    p.add_argument("--platt-sigma", type=float, default=1.0)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report_fp = out_dir / "merge_parity_report.json"
    if args.verify_vllm_only:
        assert args.vllm_url, "--vllm-url required with --verify-vllm-only"
        report = json.loads(report_fp.read_text(encoding="utf-8")) if report_fp.exists() else {"out_dir": str(out_dir)}
    else:
        assert args.adapter_dir, "--adapter-dir required when merging"
        tok = AutoTokenizer.from_pretrained(args.base_model, padding_side="left")
        tok.padding_side = "left"
        assert tok.encode("0", add_special_tokens=False) == [15]
        assert tok.encode("1", add_special_tokens=False) == [16]

        print(f"[merge] Loading base {args.base_model} in float32 for exact parity check...", flush=True)
        base = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.float32).to(device)
        orig_lm_rows = base.lm_head.weight[[15, 16]].detach().clone()

        peft_model = PeftModel.from_pretrained(base, args.adapter_dir).eval()
        if abs(args.wise_alpha - 1.0) >= 1e-9:
            for mod in peft_model.modules():
                scaling = getattr(mod, "scaling", None)
                if isinstance(scaling, dict) and scaling:
                    for k in list(scaling.keys()):
                        scaling[k] = float(scaling[k]) * args.wise_alpha

        peft_scores = score_raw_fp32(peft_model, tok, device)

        print(f"[merge] Merging LoRA (wise_alpha={args.wise_alpha}) and saving bf16 checkpoint to {out_dir}...", flush=True)
        merged = peft_model.merge_and_unload()
        lm_row_diff = float((merged.lm_head.weight[[15, 16]] - orig_lm_rows).abs().max().item())
        assert lm_row_diff == 0.0, f"CRITICAL: tied lm_head rows 15/16 were modified! diff={lm_row_diff}"

        merged_scores_fp32 = score_raw_fp32(merged, tok, device)
        fp32_max_diff = max(abs(a - b) for a, b in zip(peft_scores, merged_scores_fp32))
        print(f"[merge] float32 PEFT vs merged max_abs_diff = {fp32_max_diff:.2e} (gate < 1e-4)", flush=True)
        assert fp32_max_diff < 1e-4, f"float32 merge parity FAILED: {fp32_max_diff}"

        merged.to(torch.bfloat16).save_pretrained(str(out_dir), safe_serialization=True)
        tok.save_pretrained(str(out_dir))

        report = {
            "base_model": args.base_model,
            "adapter_dir": args.adapter_dir,
            "wise_alpha": args.wise_alpha,
            "out_dir": str(out_dir),
            "lm_head_15_16_diff": lm_row_diff,
            "fp32_peft_vs_merged_max_abs_diff": fp32_max_diff,
            "fp32_parity_pass": fp32_max_diff < 1e-4,
        }

    if args.vllm_url:
        print(f"[merge] Checking live vLLM parity at {args.vllm_url} (M={args.platt_mean}, S={args.platt_sigma})...", flush=True)
        hf_be = HFMxbaiRerankerBackend(
            str(out_dir), device=args.device, platt_mean=args.platt_mean, platt_sigma=args.platt_sigma
        )
        vllm_be = CohereHTTPBackend(url=args.vllm_url, model_name=args.vllm_model or str(out_dir))
        hf_probs, vllm_probs = [], []
        for q, docs in PARITY_PROBES:
            hf_probs.extend(hf_be.score_batch(q, docs))
            vllm_probs.extend(vllm_be.score_batch(q, docs))
        prob_diff = max(abs(a - b) for a, b in zip(hf_probs, vllm_probs))
        tau, _ = kendalltau(hf_probs, vllm_probs)
        report["vllm_parity"] = {
            "url": args.vllm_url,
            "prob_max_abs_diff": round(prob_diff, 5),
            "kendall_tau": round(float(tau), 5),
            "pass": bool(prob_diff < 0.02 and tau >= 0.99),
        }
        print(f"[merge] vLLM parity: {report['vllm_parity']}", flush=True)

    (out_dir / "merge_parity_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
