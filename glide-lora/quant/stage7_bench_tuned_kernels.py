#!/usr/bin/env python3
"""Stage 7: A/B speed, VRAM, varlen, and 6,194-row paired fidelity verification for
kernel tunings #1 (native CUDA NVFP4 quant + CUTLASS FP4 fused-alpha GEMM) and
#2 (fused FP8 & NVFP4 activation-quantization epilogues in FastGlide).
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


def clear_glide_modules() -> None:
    for k in list(sys.modules.keys()):
        if k == "glide" or k.startswith("glide."):
            del sys.modules[k]


def load_glide_model(model_dir: str, device: str = "cuda", apply_fg: bool = True, fuse_quant_epilogues: bool = True):
    clear_glide_modules()
    while model_dir in sys.path:
        sys.path.remove(model_dir)
    sys.path.insert(0, model_dir)
    from glide import Glide

    g = Glide.from_pretrained(model_dir, device=device)
    fg_report = None
    if apply_fg:
        import fast_glide
        cfg = fast_glide.auto_config(device)
        cfg.fuse_quant_epilogues = fuse_quant_epilogues
        fg_report = fast_glide.apply_fast_glide(g, cfg)
    return g, fg_report


def bench_shapes(g, shapes: list[tuple[int, int]], warmup: int = 8, iters: int = 25) -> dict:
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    torch.cuda.synchronize()
    alloc_before = torch.cuda.memory_allocated(dev) / (1024**3)
    torch.cuda.reset_peak_memory_stats(dev)

    results = {}
    with torch.inference_mode():
        for B, T in shapes:
            ids = torch.randint(100, 30000, (B, T), device=dev, dtype=torch.long)
            pad = torch.ones((B, T), device=dev, dtype=torch.long)
            for _ in range(warmup):
                _ = g.network(ids, pad)
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(iters):
                _ = g.network(ids, pad)
            e.record()
            torch.cuda.synchronize()
            ms = s.elapsed_time(e) / iters
            k_tok_s = (B * T) / ms  # (B*T) / (ms/1000) / 1000
            results[f"B{B}_T{T}"] = {"ms": round(ms, 3), "k_tok_s": round(k_tok_s, 1)}

        # Also benchmark mixed-length varlen batch (16 seqs: 128..1024, avg ~544 toks, total 8704 -> fits or 4096)
        lens = [128, 192, 256, 320, 384, 448, 512, 640, 256, 384, 512, 768, 192, 320, 640, 1024]  # total 6976 <= 8192 (CG!)
        flat_ids = [100 + (i % 20000) for L in lens for i in range(L)]
        flat_pos = [p for L in lens for p in range(L)]
        cu_list = [0]
        for L in lens:
            cu_list.append(cu_list[-1] + L)
        packed_ids = torch.tensor(flat_ids, dtype=torch.long, device=dev).unsqueeze(0)
        pos_ids = torch.tensor(flat_pos, dtype=torch.long, device=dev).unsqueeze(0)
        cu_cpu = torch.tensor(cu_list, dtype=torch.int32)
        cu_dev = cu_cpu.to(dev)
        max_len = max(lens)
        for _ in range(warmup):
            _ = g.network.forward_varlen(packed_ids, pos_ids, cu_dev, max_len, cu_seqlens_cpu=cu_cpu)
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            _ = g.network.forward_varlen(packed_ids, pos_ids, cu_dev, max_len, cu_seqlens_cpu=cu_cpu)
        e.record()
        torch.cuda.synchronize()
        ms_v = s.elapsed_time(e) / iters
        results["varlen_16x_6976tok"] = {
            "ms": round(ms_v, 3),
            "k_tok_s": round(sum(lens) / ms_v, 1),
        }

    peak_alloc = torch.cuda.max_memory_allocated(dev) / (1024**3)
    peak_res = torch.cuda.max_memory_reserved(dev) / (1024**3)
    return {
        "weight_alloc_gib": round(alloc_before, 3),
        "peak_alloc_gib": round(peak_alloc, 3),
        "peak_reserved_gib": round(peak_res, 3),
        "shapes": results,
    }


def eval_probs_on_val(g, val_rows: list[dict], token_budget: int = 8192, max_len: int = 8192) -> tuple[list[np.ndarray], list[dict]]:
    from glide.prompt import options_for
    seqs = []
    meta = []
    for ex in val_rows:
        q = ex["question"]
        opts = options_for(q)
        txt = g.prompter.text(ex["state"], q, opts)
        ids = g.tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) > max_len:
            half = max_len // 2
            ids = ids[:half] + ids[-(max_len - half):]
        seqs.append(ids)
        meta.append({
            "task": ex.get("task", "unknown"),
            "qtype": q["type"],
            "n_opts": len(opts),
            "label": ex.get("label"),
            "positive_indices": ex.get("positive_indices"),
        })
    old_budget = g.token_budget
    g.token_budget = token_budget
    try:
        raw = g._logits(seqs, [None] * len(seqs))
    finally:
        g.token_budget = old_budget
    probs = [softmax_np(np.asarray(r[: m["n_opts"]], dtype=np.float64)) for r, m in zip(raw, meta)]
    return probs, meta


def softmax_np(x: np.ndarray) -> np.ndarray:
    m = x.max()
    e = np.exp(x - m)
    return e / e.sum()


def compute_paired_fidelity(ref_probs: list[np.ndarray], cand_probs: list[np.ndarray], meta: list[dict]) -> dict:
    flips = 0
    kls = []
    max_dps = []
    ref_ok = 0
    cand_ok = 0
    n_labeled = 0
    b_only_ref = 0
    c_only_cand = 0
    briers = []
    confs = []
    accs = []
    per_task = defaultdict(lambda: [0, 0])

    for pr, pc, m in zip(ref_probs, cand_probs, meta):
        ar = int(np.argmax(pr))
        ac = int(np.argmax(pc))
        if ar != ac:
            flips += 1
        p0 = np.clip(pr, 1e-12, 1.0)
        p1 = np.clip(pc, 1e-12, 1.0)
        kls.append(max(0.0, float(np.sum(p0 * np.log(p0 / p1)))))
        max_dps.append(float(np.max(np.abs(pr - pc))))

        if m["label"] is not None or m["positive_indices"]:
            valid = set(m["positive_indices"]) if m["positive_indices"] else {int(m["label"])}
            ok_r = int(ar in valid)
            ok_c = int(ac in valid)
            n_labeled += 1
            ref_ok += ok_r
            cand_ok += ok_c
            if ok_r and not ok_c:
                b_only_ref += 1
            elif ok_c and not ok_r:
                c_only_cand += 1
            per_task[m["task"]][0] += ok_c
            per_task[m["task"]][1] += 1
            confs.append(float(pc[ac]))
            accs.append(float(ok_c))
            if m["label"] is not None:
                onehot = np.zeros_like(pc)
                onehot[int(m["label"])] = 1.0
                briers.append(float(np.sum((pc - onehot) ** 2)))

    n = len(meta)
    confs_a = np.asarray(confs)
    accs_a = np.asarray(accs)
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for i in range(10):
        mask = (confs_a > bins[i]) & (confs_a <= bins[i + 1]) if i > 0 else (confs_a >= 0.0) & (confs_a <= bins[1])
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(accs_a[mask])) - float(np.mean(confs_a[mask])))

    disc = b_only_ref + c_only_cand
    if disc == 0:
        mcnemar_p = 1.0
    else:
        k = min(b_only_ref, c_only_cand)
        p_tail = sum(math.comb(disc, i) * (0.5 ** disc) for i in range(k + 1))
        mcnemar_p = min(1.0, 2.0 * p_tail)

    macro = 100.0 * float(np.mean([c / cnt for c, cnt in per_task.values() if cnt > 0]))
    return {
        "n": n,
        "n_labeled": n_labeled,
        "ref_acc": round(100.0 * ref_ok / max(1, n_labeled), 3),
        "cand_acc": round(100.0 * cand_ok / max(1, n_labeled), 3),
        "macro_acc": round(macro, 3),
        "flip_pct": round(100.0 * flips / n, 3),
        "flips": flips,
        "mean_kl": round(float(np.mean(kls)), 6),
        "p99_kl": round(float(np.percentile(kls, 99)), 6),
        "max_dp": round(float(np.max(max_dps)), 6),
        "brier": round(float(np.mean(briers)), 5) if briers else None,
        "ece": round(100.0 * ece, 3),
        "mcnemar_cand_wins": c_only_cand,
        "mcnemar_ref_wins": b_only_ref,
        "mcnemar_p": round(mcnemar_p, 6),
    }


def main():
    shapes = [(1, 256), (1, 1024), (1, 4096), (4, 1024), (8, 1024), (16, 1024)]
    val_path = Path("/work/data_v5_1/val.jsonl")
    val_rows = [json.loads(line) for line in val_path.read_text().splitlines() if line.strip()]
    print(f"Loaded {len(val_rows)} val rows.")

    out = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "speed": {}, "fidelity": {}}

    # 1. BF16 baseline (speed + ref logits)
    print("\n=== [1/6] BF16 baseline ===")
    g, rep = load_glide_model("/base", apply_fg=True, fuse_quant_epilogues=True)
    out["speed"]["bf16"] = bench_shapes(g, shapes)
    print("BF16 speed:", out["speed"]["bf16"]["shapes"])
    t0 = time.time()
    ref_probs, val_meta = eval_probs_on_val(g, val_rows)
    print(f"BF16 val probs ({len(ref_probs)} rows) in {time.time()-t0:.1f}s")
    del g; gc.collect(); torch.cuda.empty_cache()

    # 2. FP8 BEFORE (#2 off)
    print("\n=== [2/6] FP8 BEFORE (unfused epilogues) ===")
    g, rep = load_glide_model("/work/models/AMMiE-2B-FP8", apply_fg=True, fuse_quant_epilogues=False)
    out["speed"]["fp8_before"] = bench_shapes(g, shapes)
    print("FP8 before:", out["speed"]["fp8_before"]["shapes"])
    del g; gc.collect(); torch.cuda.empty_cache()

    # 3. FP8 AFTER (#2 on) + fidelity
    print("\n=== [3/6] FP8 AFTER (fused epilogues #2) ===")
    g, rep = load_glide_model("/work/models/AMMiE-2B-FP8", apply_fg=True, fuse_quant_epilogues=True)
    print("FP8 quant_epilogues report:", rep.get("quant_epilogues"))
    out["speed"]["fp8_after"] = bench_shapes(g, shapes)
    out["speed"]["fp8_after"]["patch_report"] = rep.get("quant_epilogues")
    print("FP8 after:", out["speed"]["fp8_after"]["shapes"])
    t0 = time.time()
    fp8_probs, _ = eval_probs_on_val(g, val_rows)
    out["fidelity"]["fp8_after"] = compute_paired_fidelity(ref_probs, fp8_probs, val_meta)
    print(f"FP8 after fidelity ({time.time()-t0:.1f}s):", out["fidelity"]["fp8_after"])
    del g; gc.collect(); torch.cuda.empty_cache()

    # 4. NVFP4-QAD BEFORE (stock Triton + torch._scaled_mm + mul_, #1/#2 off)
    # Note: we force Triton + _scaled_mm on the BEFORE run by temporarily toggling _HAS_VLLM_FP4_QUANT/MM on the loaded module!
    print("\n=== [4/6] NVFP4-QAD BEFORE (stock Triton + _scaled_mm + mul_) ===")
    g, rep = load_glide_model("/work/models/AMMiE-2B-NVFP4-QAD", apply_fg=True, fuse_quant_epilogues=False)
    import glide.nvfp4 as _gnv
    if hasattr(_gnv, "_HAS_VLLM_FP4_QUANT"):
        _gnv._HAS_VLLM_FP4_QUANT = False
        _gnv._HAS_VLLM_FP4_MM = False
    out["speed"]["nvfp4_qad_before"] = bench_shapes(g, shapes)
    print("NVFP4-QAD before (stock Triton):", out["speed"]["nvfp4_qad_before"]["shapes"])

    # 5. NVFP4-QAD AFTER #1 ONLY (native CUDA quant + cutlass_scaled_fp4_mm, unfused epilogues)
    print("\n=== [5/6] NVFP4-QAD AFTER #1 ONLY (native CUDA quant + CUTLASS FP4 MM) ===")
    if hasattr(_gnv, "_HAS_VLLM_FP4_QUANT"):
        _gnv._HAS_VLLM_FP4_QUANT = True
        _gnv._HAS_VLLM_FP4_MM = True
    # Re-load cleanly so CUDA graphs capture the new path
    del g; gc.collect(); torch.cuda.empty_cache()
    g, rep = load_glide_model("/work/models/AMMiE-2B-NVFP4-QAD", apply_fg=True, fuse_quant_epilogues=False)
    out["speed"]["nvfp4_qad_after_1"] = bench_shapes(g, shapes)
    print("NVFP4-QAD after #1:", out["speed"]["nvfp4_qad_after_1"]["shapes"])
    del g; gc.collect(); torch.cuda.empty_cache()

    # 6. NVFP4-QAD AFTER #1 + #2 + fidelity
    print("\n=== [6/6] NVFP4-QAD AFTER #1 + #2 (native CUDA + fused epilogues) ===")
    g, rep = load_glide_model("/work/models/AMMiE-2B-NVFP4-QAD", apply_fg=True, fuse_quant_epilogues=True)
    print("NVFP4-QAD quant_epilogues report:", rep.get("quant_epilogues"))
    out["speed"]["nvfp4_qad_after_1_2"] = bench_shapes(g, shapes)
    out["speed"]["nvfp4_qad_after_1_2"]["patch_report"] = rep.get("quant_epilogues")
    print("NVFP4-QAD after #1+#2:", out["speed"]["nvfp4_qad_after_1_2"]["shapes"])
    t0 = time.time()
    nv4_probs, _ = eval_probs_on_val(g, val_rows)
    out["fidelity"]["nvfp4_qad_after_1_2"] = compute_paired_fidelity(ref_probs, nv4_probs, val_meta)
    print(f"NVFP4-QAD after #1+#2 fidelity ({time.time()-t0:.1f}s):", out["fidelity"]["nvfp4_qad_after_1_2"])
    del g; gc.collect(); torch.cuda.empty_cache()

    # Quick speed + fidelity sanity on NVFP4-PTQ AFTER #1+#2 too
    print("\n=== [Bonus] NVFP4-PTQ AFTER #1 + #2 ===")
    g, rep = load_glide_model("/work/models/AMMiE-2B-NVFP4", apply_fg=True, fuse_quant_epilogues=True)
    out["speed"]["nvfp4_ptq_after_1_2"] = bench_shapes(g, shapes)
    nv4p_probs, _ = eval_probs_on_val(g, val_rows)
    out["fidelity"]["nvfp4_ptq_after_1_2"] = compute_paired_fidelity(ref_probs, nv4p_probs, val_meta)
    print("NVFP4-PTQ after #1+#2:", out["speed"]["nvfp4_ptq_after_1_2"]["shapes"])
    print("NVFP4-PTQ fidelity:", out["fidelity"]["nvfp4_ptq_after_1_2"])

    out_path = Path("/work/results/stage7_tuned_kernels.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
