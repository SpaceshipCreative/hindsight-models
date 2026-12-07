"""Stage 6: Comprehensive real-kernel fidelity, 2,200-pair symmetry, paired McNemar,
fixed-T calibration (Brier/ECE), and speed/VRAM benchmark comparing BF16 vs FP8 vs NVFP4 vs NVFP4-QAD.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def len_bucket(n_tok: int) -> str:
    if n_tok <= 1024:
        return "<=1K"
    if n_tok <= 4096:
        return "1-4K"
    return "4-8K"


def compute_ece(confs: np.ndarray, accs: np.ndarray, n_bins: int = 10) -> float:
    if len(confs) == 0:
        return 0.0
    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (confs > b0) & (confs <= b1) if b0 > 0 else (confs >= b0) & (confs <= b1)
        if mask.any():
            ece += float(mask.mean() * abs(accs[mask].mean() - confs[mask].mean()))
    return 100.0 * ece


def mcnemar_exact_p(b_improved: int, c_regressed: int) -> float:
    """Two-sided exact binomial McNemar p-value on discordant pairs (b, c)."""
    n = b_improved + c_regressed
    if n == 0:
        return 1.0
    k = min(b_improved, c_regressed)
    # Sum binomial probabilities <= k
    p_tail = 0.0
    for i in range(k + 1):
        p_tail += math.comb(n, i) * (0.5 ** n)
    return min(1.0, 2.0 * p_tail)


def bench_cuda(fn, warmup=6, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


@torch.no_grad()
def eval_model_on_val_and_sym(
    model_dir: str,
    val_rows: list[dict[str, Any]],
    sym_pairs: list[dict[str, Any]],
    device: torch.device,
    max_len: int = 8192,
    token_budget: int = 16384,
    use_fast_glide: bool = False,
):
    # Cleanly reload glide from model_dir so FP8/NVFP4/BF16 use their exact bundled loader
    for mod_k in list(sys.modules):
        if mod_k == "glide" or mod_k.startswith("glide."):
            del sys.modules[mod_k]
    sys.path.insert(0, str(Path(model_dir).resolve()))
    from glide.model import Glide, left_pad
    from glide.prompt import options_for

    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t_load = time.time()
    glide = Glide.from_pretrained(model_dir, device=str(device), dtype=torch.bfloat16, vision=False)
    net = glide.network.eval()
    quant_kind = getattr(glide, "quantization", None) or "bf16"

    if use_fast_glide:
        if "/opt" not in sys.path:
            sys.path.insert(0, "/opt")
        from fast_glide import apply_fast_glide, for_arch
        fg_report = apply_fast_glide(glide, for_arch("blackwell"))
        print(f"[stage6] Applied FastGlide ({quant_kind}): {fg_report}", flush=True)

    torch.cuda.synchronize()
    weight_vram_gib = round(torch.cuda.memory_allocated(device) / (1024**3), 3)
    print(f"[stage6] Loaded {model_dir} ({quant_kind}, fast={use_fast_glide}) in {time.time()-t_load:.1f}s | weight_vram={weight_vram_gib} GiB", flush=True)

    # 1. Speed & Peak VRAM benchmarks on canonical shapes
    speed = {}
    for B, T in [(1, 256), (1, 1024), (1, 4096), (8, 1024), (16, 1024)]:
        x = torch.randint(100, 10000, (B, T), device=device, dtype=torch.long)
        m = torch.ones((B, T), device=device, dtype=torch.long)
        ms = bench_cuda(lambda: net(x, m), warmup=5, iters=20 if B * T <= 4096 else 12)
        speed[f"B{B}_T{T}"] = {
            "ms": round(ms, 3),
            "k_tok_s": round((B * T) / ms, 2),
        }
    peak_vram_gib = round(torch.cuda.max_memory_reserved(device) / (1024**3), 3)

    # 2. Full held-out val.jsonl pass at fixed T=1.0
    rendered_val = []
    for ex in val_rows:
        q = ex["question"]
        opts = options_for(q)
        txt = glide.prompter.text(ex["state"], q, opts)
        ids = glide.tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) > max_len:
            half = max_len // 2
            ids = ids[:half] + ids[-(max_len - half):]
        rendered_val.append({
            "id": ex.get("id"),
            "task": ex.get("task", "unknown"),
            "qtype": q["type"],
            "n_opts": len(opts),
            "n_tok": len(ids),
            "bucket": len_bucket(len(ids)),
            "input_ids": ids,
            "label": ex.get("label"),
            "positive_indices": ex.get("positive_indices"),
        })

    order = sorted(range(len(rendered_val)), key=lambda i: len(rendered_val[i]["input_ids"]))
    val_probs: list[np.ndarray | None] = [None] * len(rendered_val)
    i = 0
    t_val = time.time()
    while i < len(order):
        j = i + 1
        while j < len(order) and (j - i + 1) * len(rendered_val[order[j]]["input_ids"]) <= token_budget:
            j += 1
        idxs = order[i:j]
        batch = [rendered_val[k] for k in idxs]
        x, m = left_pad([b["input_ids"] for b in batch], glide.pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = net(x, m)
        for ri, orig_i in enumerate(idxs):
            n_opts = rendered_val[orig_i]["n_opts"]
            # Fixed T=1.0 for pure calibration comparison!
            z = out[ri, :n_opts].float()
            val_probs[orig_i] = F.softmax(z, dim=-1).cpu().numpy().astype(np.float64)
        i = j
    print(f"[stage6] Scored {len(rendered_val)} val rows in {time.time()-t_val:.1f}s", flush=True)

    # Compute standalone fixed-T=1.0 accuracy, Brier, ECE
    confs, accs, briers = [], [], []
    per_task = collections.defaultdict(lambda: [0, 0])
    correct_flags: list[int | None] = []
    for item, p in zip(rendered_val, val_probs):
        pred = int(np.argmax(p))
        if item["label"] is not None or item["positive_indices"]:
            valid = set(item["positive_indices"]) if item["positive_indices"] else {int(item["label"])}
            ok = int(pred in valid)
            correct_flags.append(ok)
            per_task[item["task"]][0] += ok
            per_task[item["task"]][1] += 1
            confs.append(float(p[pred]))
            accs.append(float(ok))
            if item["label"] is not None:
                oh = np.zeros_like(p)
                oh[int(item["label"])] = 1.0
                briers.append(float(np.sum((p - oh) ** 2)))
        else:
            correct_flags.append(None)

    overall_acc = round(100.0 * sum(accs) / max(1, len(accs)), 3)
    macro_acc = round(100.0 * float(np.mean([c / n for c, n in per_task.values() if n > 0])), 3)
    fixed_t_brier = round(float(np.mean(briers)), 5) if briers else None
    fixed_t_ece = round(compute_ece(np.asarray(confs), np.asarray(accs)), 3)

    # 3. 2,200-pair option-order symmetry check
    sym_items = []
    for pi, pair in enumerate(sym_pairs):
        for side, q_key in (("canon", "question_canon"), ("rev", "question_rev")):
            q = pair[q_key]
            opts = options_for(q)
            txt = glide.prompter.text(pair["state"], q, opts)
            ids = glide.tokenizer.encode(txt, add_special_tokens=False)
            if len(ids) > max_len:
                half = max_len // 2
                ids = ids[:half] + ids[-(max_len - half):]
            sym_items.append({"pair_idx": pi, "side": side, "n_opts": len(opts), "input_ids": ids})

    s_order = sorted(range(len(sym_items)), key=lambda i: len(sym_items[i]["input_ids"]))
    sym_preds: dict[tuple[int, str], int] = {}
    i = 0
    t_sym = time.time()
    while i < len(s_order):
        j = i + 1
        while j < len(s_order) and (j - i + 1) * len(sym_items[s_order[j]]["input_ids"]) <= token_budget:
            j += 1
        idxs = s_order[i:j]
        batch = [sym_items[k] for k in idxs]
        x, m = left_pad([b["input_ids"] for b in batch], glide.pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = net(x, m)
        for ri, orig_i in enumerate(idxs):
            it = sym_items[orig_i]
            pred = int(torch.argmax(out[ri, :it["n_opts"]].float()).item())
            sym_preds[(it["pair_idx"], it["side"])] = pred
        i = j

    flips = 0
    for pi, pair in enumerate(sym_pairs):
        n = pair["n_opts"]
        p_can = sym_preds[(pi, "canon")]
        p_rev_mapped = (n - 1) - sym_preds[(pi, "rev")]
        if p_can != p_rev_mapped:
            flips += 1
    n_sym = len(sym_pairs)
    sym_summary = {
        "n_pairs": n_sym,
        "flips": flips,
        "flip_pct": round(100.0 * flips / max(1, n_sym), 4),
        "upper_95_rule3_pct": round(100.0 * 3.0 / max(1, n_sym), 4) if flips == 0 else None,
        "elapsed_s": round(time.time() - t_sym, 1),
    }
    print(f"[stage6] Symmetry ({n_sym} pairs): flips={flips} ({sym_summary['flip_pct']}%)", flush=True)

    meta_val = [
        {"bucket": r["bucket"], "qtype": r["qtype"], "task": r["task"]}
        for r in rendered_val
    ]

    del glide, net
    torch.cuda.empty_cache()

    return {
        "model_dir": model_dir,
        "quantization": quant_kind,
        "use_fast_glide": use_fast_glide,
        "weight_vram_gib": weight_vram_gib,
        "peak_vram_gib": peak_vram_gib,
        "speed": speed,
        "val_fixed_T1": {
            "n_labeled": len(accs),
            "overall_acc": overall_acc,
            "macro_acc": macro_acc,
            "brier": fixed_t_brier,
            "ece": fixed_t_ece,
        },
        "symmetry": sym_summary,
    }, val_probs, correct_flags, meta_val


def compare_against_bf16(bf16_probs, bf16_ok, q_probs, q_ok, meta_val):
    """Compute exact paired fidelity metrics by length bucket & question type + McNemar test."""
    groups = collections.defaultdict(lambda: {"kls": [], "flips": [], "max_dp": []})
    b_imp = 0
    c_reg = 0
    for pr, pt, ok_r, ok_t, m in zip(bf16_probs, q_probs, bf16_ok, q_ok, meta_val):
        p0 = np.clip(pr, 1e-12, 1.0)
        p1 = np.clip(pt, 1e-12, 1.0)
        kl = float(np.sum(p0 * np.log(p0 / p1)))
        fl = int(np.argmax(p0) != np.argmax(p1))
        dp = float(np.max(np.abs(p0 - p1)))
        for gk in ("ALL", f"len:{m['bucket']}", f"qtype:{m['qtype']}"):
            groups[gk]["kls"].append(kl)
            groups[gk]["flips"].append(fl)
            groups[gk]["max_dp"].append(dp)
        if ok_r is not None and ok_t is not None:
            if ok_r == 0 and ok_t == 1:
                b_imp += 1
            elif ok_r == 1 and ok_t == 0:
                c_reg += 1

    slices = {}
    for gk in sorted(groups.keys()):
        d = groups[gk]
        kls = np.asarray(d["kls"])
        slices[gk] = {
            "n": len(kls),
            "top1_flip_pct": round(100.0 * float(np.mean(d["flips"])), 4),
            "mean_kl": round(float(np.mean(kls)), 6),
            "p99_kl": round(float(np.percentile(kls, 99)), 6),
            "max_dp": round(float(np.max(d["max_dp"])), 5),
        }

    return {
        "slices": slices,
        "mcnemar": {
            "improved_b": b_imp,
            "regressed_c": c_reg,
            "net_delta": b_imp - c_reg,
            "exact_p": round(mcnemar_exact_p(b_imp, c_reg), 6),
        },
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bf16-dir", default="/model")
    p.add_argument("--models", nargs="+", required=True, help="Pairs of name=path (e.g. fp8=/work/models/AMMiE-2B-FP8)")
    p.add_argument("--val-file", default="/work/data_v5_1/val.jsonl")
    p.add_argument("--sym-file", default="/work/data_v5_1/symmetry_2000.jsonl")
    p.add_argument("--out-json", default="/work/results/stage6_fidelity_and_speed.json")
    p.add_argument("--fast-glide", action="store_true", help="Benchmark and evaluate with FastGlide fused kernels + CUDA graphs enabled")
    args = p.parse_args()

    device = torch.device("cuda:0")
    val_rows = load_jsonl(args.val_file)
    sym_pairs = load_jsonl(args.sym_file)

    # Evaluate native BF16 reference (always run eager BF16 as ground-truth reference, plus FastGlide speed if requested)
    bf16_res, bf16_probs, bf16_ok, meta_val = eval_model_on_val_and_sym(
        args.bf16_dir, val_rows, sym_pairs, device, use_fast_glide=args.fast_glide
    )

    results = {"bf16_ref": bf16_res, "candidates": {}}
    for spec in args.models:
        name, mdir = spec.split("=", 1)
        cand_res, q_probs, q_ok, _ = eval_model_on_val_and_sym(
            mdir, val_rows, sym_pairs, device, use_fast_glide=args.fast_glide
        )
        cand_res["fidelity_vs_bf16"] = compare_against_bf16(bf16_probs, bf16_ok, q_probs, q_ok, meta_val)
        cand_res["weight_vram_saved_gib"] = round(bf16_res["weight_vram_gib"] - cand_res["weight_vram_gib"], 3)
        cand_res["peak_vram_saved_gib"] = round(bf16_res["peak_vram_gib"] - cand_res["peak_vram_gib"], 3)
        results["candidates"][name] = cand_res

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
