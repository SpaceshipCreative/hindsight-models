"""Fit post-hoc temperature scaling T on held-out val.jsonl for GLiDE-2B-hindsight-v2."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel


def compute_ece(confs: np.ndarray, accs: np.ndarray, n_bins: int = 10) -> float:
    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (confs > b0) & (confs <= b1) if b0 > 0 else (confs >= b0) & (confs <= b1)
        if mask.any():
            ece += float(mask.mean() * abs(accs[mask].mean() - confs[mask].mean()))
    return 100.0 * ece


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model-dir", required=True)
    p.add_argument("--adapter-dir", required=True)
    p.add_argument("--val-file", required=True)
    p.add_argument("--max-len", type=int, default=8192)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-json", required=True)
    args = p.parse_args()

    sys.path.insert(0, os.path.abspath(args.base_model_dir))
    from glide.model import Glide, left_pad
    from glide.prompt import options_for
    from train_glide_lora import load_jsonl, render_example

    device = torch.device(args.device)
    glide_obj = Glide.from_pretrained(args.base_model_dir, device=str(device), dtype=torch.bfloat16, vision=False)
    glide_obj.network.backbone = PeftModel.from_pretrained(glide_obj.network.backbone, args.adapter_dir)
    network = glide_obj.network.eval()

    val_rows = load_jsonl(args.val_file)
    rendered = []
    for ex in val_rows:
        r = render_example(ex, glide_obj.prompter, glide_obj.tokenizer, options_for, max_len=args.max_len, is_train=False)
        if r is not None and (r["label"] is not None or r["positive_indices"]):
            rendered.append(r)

    order = sorted(range(len(rendered)), key=lambda i: len(rendered[i]["input_ids"]))
    all_logits: list[np.ndarray] = []
    all_labels: list[int] = []
    all_valid: list[set[int]] = []

    i = 0
    with torch.no_grad():
        while i < len(order):
            j = i + 1
            while j < len(order) and (j - i + 1) * len(rendered[order[j]]["input_ids"]) <= 8192:
                j += 1
            batch = [rendered[k] for k in order[i:j]]
            x, m = left_pad([b["input_ids"] for b in batch], glide_obj.pad_id, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = network(x, m)
            for row_idx, item in enumerate(batch):
                logits = out[row_idx, : item["n_opts"]].float().cpu().numpy()
                all_logits.append(logits)
                valid_set = set(item["positive_indices"]) if item["positive_indices"] else {item["label"]}
                all_valid.append(valid_set)
                all_labels.append(item["label"] if item["label"] is not None else next(iter(valid_set)))
            i = j

    def eval_temp(T: float) -> dict[str, float]:
        nll_sum = 0.0
        brier_sum = 0.0
        confs, accs = [], []
        for logits, lbl, vset in zip(all_logits, all_labels, all_valid):
            z = logits / T
            z = z - z.max()
            p_vec = np.exp(z)
            p_vec = p_vec / p_vec.sum()
            pred = int(np.argmax(p_vec))
            nll_sum += -float(np.log(max(1e-12, p_vec[lbl])))
            one_hot = np.zeros_like(p_vec)
            one_hot[lbl] = 1.0
            brier_sum += float(np.sum((p_vec - one_hot) ** 2))
            confs.append(float(p_vec[pred]))
            accs.append(1.0 if pred in vset else 0.0)
        n = len(all_logits)
        return {
            "T": round(T, 3),
            "acc": round(100.0 * sum(accs) / n, 2),
            "nll": round(nll_sum / n, 4),
            "brier": round(brier_sum / n, 4),
            "ece": round(compute_ece(np.asarray(confs), np.asarray(accs)), 2),
        }

    base = eval_temp(1.0)
    grid = [eval_temp(float(t)) for t in np.linspace(0.70, 2.60, 39)]
    best_nll = min(grid, key=lambda r: r["nll"])
    best_ece = min(grid, key=lambda r: r["ece"])
    # Pick minimum NLL (proper scoring rule — guarantees optimal probabilities without distorting sharpness)
    out = {
        "n_val": len(all_logits),
        "T_1.0": base,
        "best_nll": best_nll,
        "best_ece": best_ece,
        "recommended_T": best_nll["T"],
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
