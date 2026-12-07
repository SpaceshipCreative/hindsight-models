"""Stage 2: Build stratified non-causal calibration set (1,024 train rows),
2,000+ option-order symmetry eval pairs, and run per-layer length-bucketed
sensitivity sweep (FP8 & NVFP4) measuring n_opts softmax KL & flip rate vs BF16.
"""
from __future__ import annotations

import collections
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_DIR = os.environ.get("AMMIE_MODEL_DIR", "/model")
TRAIN_FILE = os.environ.get("TRAIN_FILE", "/work/data_v5_1/train.jsonl")
VAL_FILE = os.environ.get("VAL_FILE", "/work/data_v5_1/val.jsonl")
OUT_CALIB = os.environ.get("OUT_CALIB", "/work/data_v5_1/calib_1024.jsonl")
OUT_SYM = os.environ.get("OUT_SYM", "/work/data_v5_1/symmetry_2000.jsonl")
OUT_JSON = os.environ.get("STAGE2_OUT", "/work/results/stage2_sensitivity.json")
MAX_LEN = int(os.environ.get("MAX_LEN", "8192"))
SEED = 42

E2M1_VALS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def len_bucket(n_tok: int) -> str:
    if n_tok <= 1024:
        return "<=1K"
    if n_tok <= 4096:
        return "1-4K"
    return "4-8K"


def task_family(task: str) -> str:
    t = task.lower()
    if "rank" in t or "keep_noul" in t or "compare_noul" in t or "depth" in t:
        return "recall_rank"
    if "impact" in t:
        return "page_impact"
    if "honcho" in t:
        return "honcho"
    if "suf" in t or "consolidation" in t or "triage" in t or "fact_change" in t:
        return "reflect_consol"
    return "general_di"


def render_row(ex: dict[str, Any], prompter: Any, tokenizer: Any, options_for: Any, max_len: int = 8192):
    q = ex["question"]
    qtype = q["type"]
    opts = options_for(q)
    n_opts = len(opts)
    text = prompter.text(ex["state"], q, opts)
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) > max_len:
        half = max_len // 2
        ids = ids[:half] + ids[-(max_len - half):]
    return {
        "id": ex.get("id"),
        "task": ex.get("task", "unknown"),
        "family": task_family(ex.get("task", "unknown")),
        "qtype": qtype,
        "n_opts": n_opts,
        "n_tok": len(ids),
        "bucket": len_bucket(len(ids)),
        "input_ids": ids,
        "label": ex.get("label"),
    }


def build_stratified_calib(train_rows, prompter, tokenizer, options_for, target_n=1024):
    rng = random.Random(SEED)
    # Fast character-length pre-bucket so we don't tokenize all 51K rows unnecessarily
    # Sample up to 6,000 candidates stratified across (family, char_bucket) then tokenize exact
    pre_buckets: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in train_rows:
        fam = task_family(r.get("task", "unknown"))
        clen = len(str(r.get("state", ""))) + len(json.dumps(r.get("question", {}), ensure_ascii=False))
        cb = "short" if clen < 3200 else ("med" if clen < 12000 else "long")
        pre_buckets[(fam, cb)].append(r)

    cand_rows = []
    for key, lst in sorted(pre_buckets.items()):
        rng.shuffle(lst)
        # Keep all long rows (they are rarer!) and up to 450 per other bucket
        cap = len(lst) if key[1] == "long" else min(450, len(lst))
        cand_rows.extend(lst[:cap])

    print(f"[stage2] Tokenizing {len(cand_rows)} train candidates for stratified calib...", flush=True)
    buckets: dict[tuple[str, str], list[tuple[dict[str, Any], int]]] = collections.defaultdict(list)
    for r in cand_rows:
        ren = render_row(r, prompter, tokenizer, options_for, max_len=MAX_LEN)
        buckets[(ren["family"], ren["bucket"])].append((r, ren["n_tok"]))

    # Print available counts
    avail = {f"{k[0]}|{k[1]}": len(v) for k, v in sorted(buckets.items())}
    print(f"[stage2] Available (family|bucket) counts: {avail}", flush=True)

    # Round-robin across all non-empty (family, bucket) cells, prioritizing 4-8K and 1-4K coverage
    chosen = []
    chosen_ids = set()
    # First guarantee strong representation of 4-8K and 1-4K rows
    keys_ordered = sorted(buckets.keys(), key=lambda k: (0 if k[1] == "4-8K" else (1 if k[1] == "1-4K" else 2), k[0]))
    for k in keys_ordered:
        rng.shuffle(buckets[k])

    ptrs = {k: 0 for k in keys_ordered}
    while len(chosen) < target_n:
        progressed = False
        for k in keys_ordered:
            if len(chosen) >= target_n:
                break
            if ptrs[k] < len(buckets[k]):
                row, ntok = buckets[k][ptrs[k]]
                ptrs[k] += 1
                rid = row.get("id") or f"idx_{len(chosen)}"
                if rid not in chosen_ids:
                    chosen_ids.add(rid)
                    row_out = dict(row)
                    row_out["_calib_n_tok"] = ntok
                    row_out["_calib_bucket"] = k[1]
                    chosen.append(row_out)
                    progressed = True
        if not progressed:
            break

    bucket_dist = collections.Counter(r["_calib_bucket"] for r in chosen)
    fam_dist = collections.Counter(task_family(r.get("task", "")) for r in chosen)
    print(f"[stage2] Built calib_{len(chosen)}: buckets={dict(bucket_dist)}, families={dict(fam_dist)}", flush=True)
    return chosen, dict(bucket_dist), dict(fam_dist)


def build_symmetry_pairs(val_rows, target_pairs=2200):
    """Build >=2,000 canonical vs reversed option-order pairs from held-out val choice rows."""
    rng = random.Random(SEED + 7)
    choice_rows = []
    for r in val_rows:
        q = r.get("question", {})
        if q.get("type") == "choice" and isinstance(q.get("criteria"), dict):
            n = len(q["criteria"])
            if 2 <= n <= 20:
                choice_rows.append(r)
    rng.shuffle(choice_rows)
    pairs = []
    for r in choice_rows[:target_pairs]:
        q = r["question"]
        items = list(q["criteria"].items())
        rev_items = list(reversed(items))
        q_rev = dict(q)
        q_rev["criteria"] = {k: v for k, v in rev_items}
        pairs.append({
            "id": r.get("id"),
            "task": r.get("task", "unknown"),
            "n_opts": len(items),
            "state": r["state"],
            "question_canon": q,
            "question_rev": q_rev,
        })
    print(f"[stage2] Built {len(pairs)} option-order symmetry pairs from held-out val.jsonl", flush=True)
    return pairs


def fake_quant_fp8_per_channel(w: torch.Tensor) -> torch.Tensor:
    """Exact round-trip E4M3 per-channel weight quantization (same math as real FP8 checkpoint)."""
    wf = w.float()
    amax = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    scale = amax / 448.0
    q = (wf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * scale).to(w.dtype)


def fake_quant_nvfp4_block16(w: torch.Tensor) -> torch.Tensor:
    """Exact round-trip ModelOpt NVFP4 weight quantization matching glide/nvfp4.py."""
    wf = w.float()
    out_f, in_f = wf.shape
    g_w = wf.abs().amax().clamp(min=1e-12) / (6.0 * 448.0)
    wb = wf.view(out_f, in_f // 16, 16)
    b_amax = wb.abs().amax(dim=-1, keepdim=True)
    s8 = (b_amax / 6.0 / g_w).clamp(max=448.0).to(torch.float8_e4m3fn)
    eff = s8.float() * g_w
    v = torch.where(eff > 0, wb / eff, torch.zeros_like(wb))
    a = v.abs()
    # Exact round-to-nearest-even onto {0, 0.5, 1, 1.5, 2, 3, 4, 6}
    code = (
        (a > 0.25).to(torch.long)
        + (a >= 0.75).to(torch.long)
        + (a > 1.25).to(torch.long)
        + (a >= 1.75).to(torch.long)
        + (a > 2.5).to(torch.long)
        + (a >= 3.5).to(torch.long)
        + (a > 5.0).to(torch.long)
    )
    vals = E2M1_VALS.to(w.device)[code]
    q_val = torch.where(v < 0, -vals, vals) * eff
    return q_val.view(out_f, in_f).to(w.dtype)


@torch.no_grad()
def run_logits(network, rendered, left_pad, pad_id, device, temperature=1.0, token_budget=16384):
    order = sorted(range(len(rendered)), key=lambda i: len(rendered[i]["input_ids"]))
    probs_out: list[np.ndarray | None] = [None] * len(rendered)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and (j - i + 1) * len(rendered[order[j]]["input_ids"]) <= token_budget:
            j += 1
        idxs = order[i:j]
        batch = [rendered[k] for k in idxs]
        x, m = left_pad([b["input_ids"] for b in batch], pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = network(x, m)
        for row_i, orig_idx in enumerate(idxs):
            n_opts = rendered[orig_idx]["n_opts"]
            z = out[row_i, :n_opts].float() / temperature
            p = F.softmax(z, dim=-1).cpu().numpy().astype(np.float64)
            probs_out[orig_idx] = p
        i = j
    return probs_out


def compute_fidelity_metrics(ref_probs, test_probs, rendered):
    buckets = collections.defaultdict(lambda: {"kls": [], "flips": [], "max_dp": []})
    for p_ref, p_tst, item in zip(ref_probs, test_probs, rendered):
        pr = np.clip(p_ref, 1e-12, 1.0)
        pt = np.clip(p_tst, 1e-12, 1.0)
        kl = float(np.sum(pr * np.log(pr / pt)))
        flip = int(np.argmax(pr) != np.argmax(pt))
        mdp = float(np.max(np.abs(pr - pt)))
        for bkey in ("ALL", item["bucket"]):
            buckets[bkey]["kls"].append(kl)
            buckets[bkey]["flips"].append(flip)
            buckets[bkey]["max_dp"].append(mdp)

    summary = {}
    for bkey, d in buckets.items():
        kls = np.asarray(d["kls"])
        summary[bkey] = {
            "n": len(kls),
            "flip_pct": round(100.0 * float(np.mean(d["flips"])), 3),
            "mean_kl": round(float(np.mean(kls)), 6),
            "p99_kl": round(float(np.percentile(kls, 99)), 6),
            "max_dp": round(float(np.max(d["max_dp"])), 5),
        }
    return summary


def main():
    sys.path.insert(0, MODEL_DIR)
    from glide.model import Glide, left_pad
    from glide.prompt import options_for

    device = torch.device("cuda:0")
    t0 = time.time()
    glide = Glide.from_pretrained(MODEL_DIR, device=str(device), dtype=torch.bfloat16, vision=False)
    net = glide.network.eval()

    # 1. Reuse or build stratified 1,024-row train calibration set
    if Path(OUT_CALIB).exists():
        calib_rows = load_jsonl(OUT_CALIB)
        cal_buckets = dict(collections.Counter(r.get("_calib_bucket", "unknown") for r in calib_rows))
        cal_fams = dict(collections.Counter(task_family(r.get("task", "")) for r in calib_rows))
        print(f"[stage2] Reusing existing {OUT_CALIB} ({len(calib_rows)} rows)", flush=True)
    else:
        train_rows = load_jsonl(TRAIN_FILE)
        calib_rows, cal_buckets, cal_fams = build_stratified_calib(
            train_rows, glide.prompter, glide.tokenizer, options_for, target_n=1024
        )
        write_jsonl(OUT_CALIB, calib_rows)
        del train_rows

    # 2. Reuse or build >=2,000 option-order symmetry pairs from held-out val.jsonl
    val_rows = load_jsonl(VAL_FILE)
    if Path(OUT_SYM).exists():
        sym_pairs = load_jsonl(OUT_SYM)
        print(f"[stage2] Reusing existing {OUT_SYM} ({len(sym_pairs)} pairs)", flush=True)
    else:
        sym_pairs = build_symmetry_pairs(val_rows, target_pairs=2200)
        write_jsonl(OUT_SYM, sym_pairs)

    # Apply FastGlide non-projection fusions (norms + gdn_conv + full_attn) for ~2x faster sweep while keeping nn.Linear swappable
    if "/opt" not in sys.path:
        sys.path.insert(0, "/opt")
    from fast_glide import apply_fast_glide, for_arch
    fg_cfg = for_arch("blackwell")
    fg_cfg.fuse_projections = False
    fg_cfg.enable_varlen = False
    fg_cfg.enable_cuda_graphs = False
    fg_cfg.enable_varlen_cuda_graphs = False
    apply_fast_glide(glide, fg_cfg)

    # 3. Render held-out sensitivity subset spanning <=1K, 1-4K, and 4-8K buckets
    val_rendered = [render_row(r, glide.prompter, glide.tokenizer, options_for, max_len=MAX_LEN) for r in val_rows]
    by_b = collections.defaultdict(list)
    for item in val_rendered:
        by_b[item["bucket"]].append(item)
    print(f"[stage2] Full val.jsonl bucket counts: { {k: len(v) for k, v in by_b.items()} }", flush=True)

    rng = random.Random(SEED + 11)
    sweep_items = []
    bucket_caps = {"<=1K": 64, "1-4K": 64, "4-8K": 48}
    for b in ("<=1K", "1-4K", "4-8K"):
        lst = list(by_b[b])
        rng.shuffle(lst)
        sweep_items.extend(lst[:bucket_caps[b]])
    print(f"[stage2] Sensitivity sweep set: {len(sweep_items)} val items across {collections.Counter(x['bucket'] for x in sweep_items)}", flush=True)

    ref_probs = run_logits(net, sweep_items, left_pad, glide.pad_id, device, temperature=glide.temperature)

    # 4. Per-layer sensitivity sweep (layers 0..23) for BOTH FP8 and NVFP4
    layer_types = list(net.backbone.config.layer_types)
    fp8_layer_sens = {}
    nvfp4_layer_sens = {}

    for layer_idx in range(len(net.backbone.layers)):
        layer = net.backbone.layers[layer_idx]
        ltype = layer_types[layer_idx]
        # Identify quantizable linears in this layer (exclude in_proj_a, in_proj_b)
        targets = []
        for n, m in layer.named_modules():
            if isinstance(m, nn.Linear) and not n.endswith(("in_proj_a", "in_proj_b")):
                targets.append((n, m))

        saved = {n: m.weight.data.clone() for n, m in targets}

        # FP8 layer-only
        for n, m in targets:
            m.weight.data.copy_(fake_quant_fp8_per_channel(saved[n]))
        p_fp8 = run_logits(net, sweep_items, left_pad, glide.pad_id, device, temperature=glide.temperature)
        fp8_res = compute_fidelity_metrics(ref_probs, p_fp8, sweep_items)
        fp8_res["layer_type"] = ltype
        fp8_layer_sens[f"layer_{layer_idx:02d}"] = fp8_res

        # NVFP4 layer-only
        for n, m in targets:
            m.weight.data.copy_(fake_quant_nvfp4_block16(saved[n]))
        p_fp4 = run_logits(net, sweep_items, left_pad, glide.pad_id, device, temperature=glide.temperature)
        fp4_res = compute_fidelity_metrics(ref_probs, p_fp4, sweep_items)
        fp4_res["layer_type"] = ltype
        nvfp4_layer_sens[f"layer_{layer_idx:02d}"] = fp4_res

        # Restore exact BF16 weights
        for n, m in targets:
            m.weight.data.copy_(saved[n])

        print(
            f"[stage2] L{layer_idx:02d} ({ltype[:4]}): "
            f"FP8 ALL_kl={fp8_res['ALL']['mean_kl']:.6f} 4-8K_kl={fp8_res.get('4-8K', {}).get('mean_kl', 0):.6f} | "
            f"NVFP4 ALL_kl={fp4_res['ALL']['mean_kl']:.6f} 4-8K_kl={fp4_res.get('4-8K', {}).get('mean_kl', 0):.6f} flip={fp4_res['ALL']['flip_pct']:.2f}%",
            flush=True,
        )

    # Rank layers by worst NVFP4 KL (overall and 4-8K)
    rank_nvfp4_all = sorted(nvfp4_layer_sens.items(), key=lambda kv: kv[1]["ALL"]["mean_kl"], reverse=True)
    rank_nvfp4_long = sorted(
        nvfp4_layer_sens.items(),
        key=lambda kv: kv[1].get("4-8K", kv[1]["ALL"])["mean_kl"],
        reverse=True,
    )

    out = {
        "elapsed_s": round(time.time() - t0, 1),
        "calib_buckets": cal_buckets,
        "calib_families": cal_fams,
        "val_full_buckets": {k: len(v) for k, v in by_b.items()},
        "symmetry_pairs": len(sym_pairs),
        "sweep_n": len(sweep_items),
        "fp8_per_layer": fp8_layer_sens,
        "nvfp4_per_layer": nvfp4_layer_sens,
        "nvfp4_top5_sensitive_all": [(k, v["layer_type"], v["ALL"]["mean_kl"], v["ALL"]["flip_pct"]) for k, v in rank_nvfp4_all[:5]],
        "nvfp4_top5_sensitive_4_8k": [
            (k, v["layer_type"], v.get("4-8K", v["ALL"])["mean_kl"], v.get("4-8K", v["ALL"])["flip_pct"])
            for k, v in rank_nvfp4_long[:5]
        ],
    }
    Path(OUT_JSON).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_JSON).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[stage2] Top-5 NVFP4 sensitive (ALL):", out["nvfp4_top5_sensitive_all"], flush=True)
    print("[stage2] Top-5 NVFP4 sensitive (4-8K):", out["nvfp4_top5_sensitive_4_8k"], flush=True)


if __name__ == "__main__":
    main()
