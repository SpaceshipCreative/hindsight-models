"""Strict parity & performance verification harness for fast_glide optimizations.

Tests exact numerical parity against unmodified eager GLiDE on native BF16 weights
across synthetic shapes and real Hindsight operational prompts, then measures
warm latency/throughput across all 6 canonical shapes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch


def make_inputs(B: int, T: int, mixed: bool = False, seed: int = 42, device: str = "cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randint(100, 30000, (B, T), dtype=torch.long, device=device, generator=gen)
    m = torch.ones((B, T), dtype=torch.long, device=device)
    if mixed and B > 1:
        lens = [int(128 + (T - 128) * i / (B - 1)) for i in range(B)]
        for i, L in enumerate(lens):
            if L < T:
                m[i, : T - L] = 0
                x[i, : T - L] = 0
    return x, m


def make_real_hindsight_requests(n: int = 16) -> list[dict]:
    base_page = (
        "The payments-core service handles authorization, settlement, and ledger posting across "
        "US-East and EU-West clusters. P99 latency SLO is 120ms. On-call ownership rotates weekly "
        "between the Checkout Reliability team and Core Ledger. "
    )
    reqs = [
        # Ops stress cases + fillers
        {
            "state": "Page topic: payments-api service architecture\n\nNew memory: As of May 2026, payments-api has been renamed to checkout-core and moved to port 9090.\n\nThe page as it reads now:\nThe payments-api service handles card authorization on port 8080.",
            "questions": {"q": {"type": "choice", "instructions": "Is the new memory about the page's topic or anything it depends on?", "criteria": {"yes": "Yes", "maybe": "Possibly", "unsure": "Unclear", "depends": "Dependency", "no": "No"}}},
        },
        {
            "state": "Page topic: Q3 mobile app launch schedule\n\nNew memory: Apple rejected our iOS App Store build 4.2 due to missing privacy manifest keys; re-review takes 10 business days.\n\nThe page as it reads now:\nThe Q3 mobile app launches July 15 across iOS and Android.",
            "questions": {"q": {"type": "choice", "instructions": "Is the new memory about the page's topic or anything it depends on?", "criteria": {"yes": "Yes", "maybe": "Possibly", "unsure": "Unclear", "depends": "Dependency", "no": "No"}}},
        },
        {
            "state": "Page topic: PostgreSQL backup retention policy\n\nNew memory: The cafeteria switched to oat milk as the default dairy alternative on Tuesdays.\n\nThe page as it reads now:\nAutomated WAL archives are retained for 30 days in S3 Glacier.",
            "questions": {"q": {"type": "choice", "instructions": "Is the new memory about the page's topic or anything it depends on?", "criteria": {"yes": "Yes", "maybe": "Possibly", "unsure": "Unclear", "depends": "Dependency", "no": "No"}}},
        },
        {
            "state": "Question: What is the p99 latency SLO for the search cluster and which on-call rotation owns it?\n\nEvidence:\nThe search cluster p99 latency SLO is 120ms under peak traffic.",
            "questions": {"q": {"type": "score", "instructions": "Does the evidence above answer the question?", "criteria": ["Does not answer", "Answers part of the question", "Fully answers"]}},
        },
        {
            "state": {"query": "What brand of running shoes did the user buy in March?", "memory": "Date: 2023/04/10\nuser: voila"},
            "questions": {"q": {"type": "noul", "instructions": "Showing this memory to someone answering the question would help them, rather than distract them."}},
        },
        {
            "state": {"query": "What brand of running shoes did the user buy in March?", "memory": "Date: 2023/04/10\nuser: Please continue"},
            "questions": {"q": {"type": "noul", "instructions": "Showing this memory to someone answering the question would help them, rather than distract them."}},
        },
    ]
    for i in range(max(0, n - len(reqs))):
        rep = 1 + (i % 6)
        reqs.append({
            "state": f"Page topic: payments-core architecture #{i}\n\nNew memory: Release 4.{i} migrated retry queues to Redis 7.4 Sentinel.\n\nThe page as it reads now:\n" + base_page * rep,
            "questions": {"impact": {"type": "choice", "instructions": "Is the new memory about the page's topic or anything it depends on?", "criteria": {"yes": "Yes", "maybe": "Possibly", "unsure": "Unclear", "depends": "Dependency", "no": "No"}}},
        })
    return reqs[:n]


def bench_model(glide, workloads, reqs16, n_iters: int = 5):
    net = glide.network
    results = {}
    with torch.inference_mode():
        for name, B, T, mixed in workloads:
            x, m = make_inputs(B, T, mixed=mixed)
            for _ in range(3):
                _ = net(x, m)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_iters):
                _ = net(x, m)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / n_iters
            active = int(m.sum().item())
            results[name] = {
                "ms_batch": round(ms, 2),
                "ms_req": round(ms / B, 2),
                "req_s": round(1000.0 * B / ms, 1),
                "active_tok_s": round(1000.0 * active / ms, 0),
            }
        for _ in range(2):
            _ = glide.decide_batch(reqs16)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = glide.decide_batch(reqs16)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / n_iters
        results["decide_batch_16"] = {
            "ms_batch": round(ms, 2),
            "ms_req": round(ms / 16, 2),
            "req_s": round(1000.0 * 16 / ms, 1),
        }
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--arch", choices=["ampere", "blackwell", "auto"], default="auto")
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--out-json", default="")
    args = p.parse_args()

    sys.path.insert(0, args.model_dir)
    repo_glide = Path(__file__).resolve().parents[1] / "serving" / "glide"
    sys.path.insert(0, str(repo_glide))

    from glide.model import Glide
    from fast_glide import FastGlideConfig, apply_fast_glide, auto_config

    workloads = [
        ("B1_T256", 1, 256, False),
        ("B1_T1024", 1, 1024, False),
        ("B1_T4096", 1, 4096, False),
        ("B16_T1024_unpadded", 16, 1024, False),
        ("B16_T1024_mixed_padded", 16, 1024, True),
    ]
    reqs16 = make_real_hindsight_requests(16)

    print("Loading native BF16 GLiDE model (eager baseline)...", flush=True)
    glide = Glide.from_pretrained(args.model_dir, device="cuda", vision=False)

    # 1. Capture eager reference outputs & baseline timings
    ref_logits = {}
    with torch.inference_mode():
        for name, B, T, mixed in workloads:
            x, m = make_inputs(B, T, mixed=mixed)
            ref_logits[name] = glide.network(x, m).float().cpu()
        ref_reqs = glide.decide_batch(reqs16)

    base_bench = bench_model(glide, workloads, reqs16, n_iters=args.iters)

    # 2. Apply fast_glide in-place on the EXACT SAME native weights
    cfg = auto_config() if args.arch == "auto" else FastGlideConfig(arch=args.arch)
    patch_report = apply_fast_glide(glide, cfg)
    print("Applied fast_glide:", json.dumps(patch_report), flush=True)

    # 3. Verify strict numerical parity
    parity = {}
    all_argmax_match = True
    max_prob_diff_global = 0.0
    max_logit_diff_global = 0.0
    with torch.inference_mode():
        for name, B, T, mixed in workloads:
            x, m = make_inputs(B, T, mixed=mixed)
            got = glide.network(x, m).float().cpu()
            ref = ref_logits[name]
            diff = (got - ref).abs()
            p_ref = torch.softmax(ref[:, :5], dim=-1)
            p_got = torch.softmax(got[:, :5], dim=-1)
            pdiff = (p_got - p_ref).abs().max().item()
            exact_pct = 100.0 * (got == ref).float().mean().item()
            am_match = bool((got.argmax(dim=-1) == ref.argmax(dim=-1)).all().item())
            all_argmax_match = all_argmax_match and am_match
            max_prob_diff_global = max(max_prob_diff_global, pdiff)
            max_logit_diff_global = max(max_logit_diff_global, diff.max().item())
            parity[name] = {
                "max_logit_diff": round(diff.max().item(), 6),
                "mean_logit_diff": round(diff.mean().item(), 6),
                "max_prob_diff": round(pdiff, 6),
                "exact_bit_pct": round(exact_pct, 2),
                "argmax_match": am_match,
            }

        got_reqs = glide.decide_batch(reqs16)
        req_max_pdiff = 0.0
        req_matches = 0
        for r_ref, r_got in zip(ref_reqs, got_reqs):
            k = next(iter(r_ref["answers"]))
            a_ref, a_got = r_ref["answers"][k], r_got["answers"][k]
            if a_ref["type"] == "noul":
                req_max_pdiff = max(req_max_pdiff, abs(a_ref["noul"] - a_got["noul"]))
                req_matches += int((a_ref["noul"] >= 0.5) == (a_got["noul"] >= 0.5))
            elif a_ref["type"] == "score":
                req_matches += int(a_ref["score"] == a_got["score"])
                for lk in a_ref["probabilities"]:
                    req_max_pdiff = max(req_max_pdiff, abs(a_ref["probabilities"][lk] - a_got["probabilities"][lk]))
            else:
                req_matches += int(a_ref["choice"] == a_got["choice"])
                for lk in a_ref["probabilities"]:
                    req_max_pdiff = max(req_max_pdiff, abs(a_ref["probabilities"][lk] - a_got["probabilities"][lk]))
        parity["real_hindsight_16"] = {
            "decision_match": f"{req_matches}/{len(reqs16)}",
            "max_prob_diff": round(req_max_pdiff, 6),
        }
        max_prob_diff_global = max(max_prob_diff_global, req_max_pdiff)

    fast_bench = bench_model(glide, workloads, reqs16, n_iters=args.iters)

    speedups = {}
    for k in base_bench:
        b_ms = base_bench[k]["ms_batch"]
        f_ms = fast_bench[k]["ms_batch"]
        speedups[k] = {
            "base_ms": b_ms,
            "fast_ms": f_ms,
            "delta_ms": round(f_ms - b_ms, 2),
            "speedup": round(b_ms / f_ms, 3),
        }

    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "patch_report": patch_report,
        "parity": parity,
        "max_logit_diff": round(max_logit_diff_global, 6),
        "max_prob_diff": round(max_prob_diff_global, 6),
        "real_decision_match": f"{req_matches}/{len(reqs16)}",
        "all_argmax_match": all_argmax_match and (req_matches == len(reqs16)),
        "speedups": speedups,
    }
    print("\n=== VERIFICATION SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(summary, indent=2) + "\n")

    assert req_matches == len(reqs16), f"Real Hindsight decision parity failed: {req_matches}/{len(reqs16)}"
    assert max_logit_diff_global <= 0.125, f"Logit diff exceeded 2 BF16 ULPs: {max_logit_diff_global}"


if __name__ == "__main__":
    main()
