"""Custom non-causal LoRA fine-tuning script for fastino/GLiDE-2B.

Preserves GLiDE-2B's exact architecture and inference contract:
- Non-causal bidirectional full-attention layers + recurrent Gated DeltaNet linear_attn layers
- Unfused linear_attn projections + full_attn projections + MLP projections targeted by LoRA
- Frozen 255-way readout head evaluated strictly at the final "(" token (left-padded)
- Supports single-GPU and 2-GPU DDP via torchrun
- Supports KL soft-target distillation, ordinal-aware score loss, impact gate auxiliary loss,
  option-order shuffling, and ECE calibration evaluation.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.nn.parallel import DistributedDataParallel as DDP

# Exact unfused linear modules verified from fastino/GLiDE-2B/model.safetensors.index.json
GLIDE_LORA_TARGETS = [
    # 18 Gated DeltaNet linear_attn layers (unfused in GLiDE-2B)
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
    # 6 full-attention layers (layers 3, 7, 11, 15, 19, 23)
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    # All 24 MLP blocks
    "gate_proj",
    "up_proj",
    "down_proj",
]


def setup_distributed() -> tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local_rank}"))
        return rank, world_size, local_rank
    return 0, 1, 0


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_jsonl(path: str) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def render_example(
    ex: dict[str, Any],
    prompter: Any,
    tokenizer: Any,
    options_for: Any,
    max_len: int,
    rng: random.Random | None = None,
    is_train: bool = True,
    consistency_prob: float = 0.0,
) -> dict[str, Any] | None:
    """Render one dataset example into token IDs + aligned label/target_probs."""
    q = dict(ex["question"])
    qtype = q["type"]
    opts = options_for(q)
    n_opts = len(opts)
    if n_opts < 2 or n_opts > 255:
        return None

    label = ex.get("label")
    pos_indices = ex.get("positive_indices")
    target_probs = ex.get("target_probs")

    # Optional option-order permutation for choice tasks during training
    shuffle_flag = bool(ex.get("shuffle_options", False))
    if is_train and rng is not None and qtype == "choice" and shuffle_flag:
        # For impact, keep canonical order 70% of the time and permute 30% of the time
        do_shuffle = True
        if str(ex.get("task", "")).startswith("impact"):
            do_shuffle = rng.random() < 0.30
        if do_shuffle:
            perm = list(range(n_opts))
            rng.shuffle(perm)
            inv = {old_i: new_i for new_i, old_i in enumerate(perm)}
            opts = [opts[i] for i in perm]
            if label is not None:
                label = inv[int(label)]
            if pos_indices is not None:
                pos_indices = [inv[int(i)] for i in pos_indices]
            if target_probs is not None:
                target_probs = [target_probs[i] for i in perm]

    # Locate the "no" option index if this is an impact gate example
    no_idx = None
    if str(ex.get("task", "")).startswith("impact"):
        for idx, (k, _) in enumerate(opts):
            if k == "no":
                no_idx = idx
                break

    def encode_opts(cur_opts: list[tuple[str, str]]) -> list[int]:
        txt = prompter.text(ex["state"], q, cur_opts)
        t_ids = tokenizer.encode(txt, add_special_tokens=False)
        if len(t_ids) > max_len:
            tail_keep = min(len(t_ids), max_len // 2)
            head_keep = max_len - tail_keep
            t_ids = t_ids[:head_keep] + t_ids[-tail_keep:]
        return t_ids

    ids = encode_opts(opts)

    # Optional second permuted view for symmetric option-order consistency regularization
    perm_ids = None
    perm_order = None
    if (
        is_train
        and rng is not None
        and consistency_prob > 0.0
        and qtype == "choice"
        and shuffle_flag
        and 2 <= n_opts <= 16
        and len(ids) <= max_len // 2
        and rng.random() < consistency_prob
    ):
        p2 = list(range(n_opts))
        rng.shuffle(p2)
        if p2 != list(range(n_opts)):
            perm_ids = encode_opts([opts[i] for i in p2])
            perm_order = p2  # perm_opts[j] == opts[p2[j]]

    return {
        "input_ids": ids,
        "perm_ids": perm_ids,
        "perm_order": perm_order,
        "n_opts": n_opts,
        "qtype": qtype,
        "task": ex.get("task", "unknown"),
        "label": int(label) if label is not None else None,
        "positive_indices": [int(i) for i in pos_indices] if pos_indices is not None else None,
        "target_probs": [float(p) for p in target_probs] if target_probs is not None else None,
        "council_jsd": float(ex["council_jsd"]) if ex.get("council_jsd") is not None else None,
        "weight": float(ex.get("weight", 1.0)),
        "no_idx": no_idx,
    }


def compute_sample_loss(
    logits_full: torch.Tensor,
    item: dict[str, Any],
    temperature: float = 1.0,
    label_smoothing: float = 0.02,
    noul_label_smoothing: float | None = None,
    ordinal_alpha: float = 0.20,
    impact_gate_weight: float = 0.25,
    impact_fn_weight: float = 1.0,
    impact_margin_weight: float = 0.0,
    skew_kl_alpha: float = 0.0,
    brier_weight: float = 0.0,
    jsd_beta: float = 0.0,
) -> torch.Tensor:
    n_opts = item["n_opts"]
    logits = logits_full[:n_opts].float() / temperature
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    ls = (noul_label_smoothing if (noul_label_smoothing is not None and item["qtype"] == "noul") else label_smoothing)
    brier_target: torch.Tensor | None = None

    # 1. Soft teacher / anchor replay distillation (Forward KL or DistiLLM Skew-KL, arXiv:2402.03898)
    if item["target_probs"] is not None:
        q = torch.tensor(item["target_probs"], device=logits.device, dtype=torch.float32)
        q = q.clamp(min=1e-8)
        q = q / q.sum()
        brier_target = q
        if 0.0 < skew_kl_alpha < 1.0:
            mix = (skew_kl_alpha * q + (1.0 - skew_kl_alpha) * probs).clamp(min=1e-8)
            kl_val = (q * (torch.log(q) - torch.log(mix))).sum() / (1.0 - skew_kl_alpha)
        else:
            kl_val = F.kl_div(log_probs, q, reduction="sum")
        loss = kl_val
        if item["label"] is not None:
            # Blend 70% teacher soft KL + 30% hard CE when both are present
            y = torch.tensor(item["label"], device=logits.device, dtype=torch.long)
            ce = F.cross_entropy(logits.unsqueeze(0), y.unsqueeze(0), label_smoothing=ls)
            loss = 0.7 * loss + 0.3 * ce
    # 2. Ordinal score loss (sufficient 0/1/2, depth 0..5, dream_verify 0..3)
    elif item["qtype"] == "score" and item["label"] is not None:
        y_int = item["label"]
        ks = torch.arange(n_opts, device=logits.device, dtype=torch.float32)
        ord_kernel = torch.softmax(-torch.abs(ks - float(y_int)) / 0.65, dim=-1)
        one_hot = F.one_hot(torch.tensor(y_int, device=logits.device), num_classes=n_opts).float()
        soft_target = (1.0 - ordinal_alpha) * one_hot + ordinal_alpha * ord_kernel
        brier_target = one_hot
        kl_loss = -(soft_target * log_probs).sum()
        expected = (probs * ks).sum()
        mse_loss = F.mse_loss(expected, torch.tensor(float(y_int), device=logits.device))
        loss = kl_loss + 0.15 * mse_loss
    # 3. Multi-positive choice (e.g. rank with multiple supporting candidates)
    elif item["positive_indices"]:
        pos = item["positive_indices"]
        target = torch.full((n_opts,), ls / max(1, n_opts - len(pos)), device=logits.device)
        pos_mass = (1.0 - ls) / len(pos)
        for idx in pos:
            target[idx] = pos_mass
        target = target / target.sum()
        brier_target = target
        loss = -(target * log_probs).sum()
    # 4. Standard single-label choice / noul with per-head label smoothing
    else:
        y = torch.tensor(item["label"], device=logits.device, dtype=torch.long)
        brier_target = F.one_hot(y, num_classes=n_opts).float()
        loss = F.cross_entropy(logits.unsqueeze(0), y.unsqueeze(0), label_smoothing=ls)

    # Proper-scoring calibration auxiliary loss (Brier score, arXiv:2611.11480)
    if brier_weight > 0.0 and brier_target is not None:
        loss = loss + brier_weight * torch.sum((probs - brier_target) ** 2)

    # Auxiliary binary keep/skip gate loss for Hindsight page_impact & Honcho impact_peer_card
    if item["no_idx"] is not None and item["label"] is not None and impact_gate_weight > 0:
        p_no = probs[item["no_idx"]].clamp(1e-6, 1.0 - 1e-6)
        p_keep = (1.0 - p_no).clamp(1e-6, 1.0 - 1e-6)
        y_keep = 0.0 if item["label"] == item["no_idx"] else 1.0
        gate_bce = -(impact_fn_weight * y_keep * torch.log(p_keep) + (1.0 - y_keep) * torch.log(p_no))
        loss = loss + impact_gate_weight * gate_bce
        # Direct argmax alignment: for positive impact cases, best keep option must beat "no" by margin
        if impact_margin_weight > 0 and y_keep > 0.5:
            keep_mask = torch.arange(n_opts, device=logits.device) != item["no_idx"]
            best_keep_logit = logits[keep_mask].max()
            margin_loss = F.softplus(0.5 - (best_keep_logit - logits[item["no_idx"]]))
            loss = loss + impact_margin_weight * margin_loss

    # Uncertainty-weighted multi-teacher distillation (arXiv:2605.04078 / UIKD)
    sample_weight = item["weight"]
    if jsd_beta > 0.0 and item.get("council_jsd") is not None:
        sample_weight = sample_weight * max(0.15, math.exp(-jsd_beta * float(item["council_jsd"])))

    return loss * sample_weight


@torch.no_grad()
def evaluate(
    network: torch.nn.Module,
    val_rows: list[dict[str, Any]],
    prompter: Any,
    tokenizer: Any,
    options_for: Any,
    left_pad: Any,
    pad_id: int,
    max_len: int,
    device: torch.device,
    temperature: float = 1.0,
    token_budget: int = 8192,
) -> dict[str, Any]:
    network.eval()
    rendered = []
    for ex in val_rows:
        r = render_example(ex, prompter, tokenizer, options_for, max_len=max_len, is_train=False)
        if r is not None:
            rendered.append(r)

    # Sort by length for efficient left-padded batching
    order = sorted(range(len(rendered)), key=lambda i: len(rendered[i]["input_ids"]))
    per_task = collections.defaultdict(lambda: {"correct": 0, "total": 0, "loss": 0.0, "kl_sum": 0.0, "kl_n": 0})
    impact_tp = impact_fp = impact_tn = impact_fn = 0
    confs, accs = [], []
    brier_sum = 0.0
    brier_n = 0

    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and (j - i + 1) * len(rendered[order[j]]["input_ids"]) <= token_budget:
            j += 1
        batch_idx = order[i:j]
        batch = [rendered[k] for k in batch_idx]
        x, m = left_pad([b["input_ids"] for b in batch], pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = network(x, m)

        for row_idx, item in enumerate(batch):
            logits = out[row_idx, : item["n_opts"]].float() / temperature
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            pred = int(np.argmax(probs))
            task = item["task"]
            loss_val = float(compute_sample_loss(out[row_idx], item, temperature=temperature).item())
            per_task[task]["loss"] += loss_val

            if item["target_probs"] is not None:
                q = np.asarray(item["target_probs"], dtype=np.float64)
                q = np.clip(q, 1e-8, 1.0)
                q = q / q.sum()
                p = np.clip(probs.astype(np.float64), 1e-8, 1.0)
                kl = float(np.sum(q * np.log(q / p)))
                per_task[task]["kl_sum"] += kl
                per_task[task]["kl_n"] += 1

            if item["label"] is not None or item["positive_indices"]:
                valid_set = set(item["positive_indices"]) if item["positive_indices"] else {item["label"]}
                is_ok = int(pred in valid_set)
                per_task[task]["correct"] += is_ok
                per_task[task]["total"] += 1
                confs.append(float(probs[pred]))
                accs.append(float(is_ok))
                if item["label"] is not None:
                    one_hot = np.zeros(item["n_opts"], dtype=np.float64)
                    one_hot[item["label"]] = 1.0
                    brier_sum += float(np.sum((probs - one_hot) ** 2))
                    brier_n += 1

                if item["no_idx"] is not None and item["label"] is not None:
                    true_keep = item["label"] != item["no_idx"]
                    pred_keep = pred != item["no_idx"]
                    if true_keep and pred_keep:
                        impact_tp += 1
                    elif true_keep and not pred_keep:
                        impact_fn += 1
                    elif not true_keep and pred_keep:
                        impact_fp += 1
                    else:
                        impact_tn += 1
        i = j

    # Compute 10-bin ECE
    ece = 0.0
    if confs:
        c_arr = np.asarray(confs)
        a_arr = np.asarray(accs)
        bins = np.linspace(0.0, 1.0, 11)
        for b0, b1 in zip(bins[:-1], bins[1:]):
            mask = (c_arr > b0) & (c_arr <= b1) if b0 > 0 else (c_arr >= b0) & (c_arr <= b1)
            if mask.any():
                ece += float(mask.mean() * abs(a_arr[mask].mean() - c_arr[mask].mean()))

    task_metrics = {}
    tot_c = tot_n = 0
    for t, st in sorted(per_task.items()):
        tot_c += st["correct"]
        tot_n += st["total"]
        m_dict = {
            "acc": round(100.0 * st["correct"] / max(1, st["total"]), 2) if st["total"] else None,
            "n": st["total"] or st["kl_n"],
            "loss": round(st["loss"] / max(1, st["total"] or st["kl_n"]), 4),
        }
        if st["kl_n"] > 0:
            m_dict["kl"] = round(st["kl_sum"] / st["kl_n"], 4)
        task_metrics[t] = m_dict

    metrics = {
        "overall_acc": round(100.0 * tot_c / max(1, tot_n), 2),
        "ece": round(100.0 * ece, 2),
        "brier": round(brier_sum / max(1, brier_n), 4),
        "impact_catch_recall": round(100.0 * impact_tp / max(1, impact_tp + impact_fn), 2) if (impact_tp + impact_fn) else None,
        "impact_skip_specificity": round(100.0 * impact_tn / max(1, impact_tn + impact_fp), 2) if (impact_tn + impact_fp) else None,
        "impact_counts": {"tp": impact_tp, "fn": impact_fn, "tn": impact_tn, "fp": impact_fp},
        "tasks": task_metrics,
    }
    return metrics


def make_length_grouped_batches(
    items: list[dict[str, Any]],
    max_tokens: int,
    max_batch: int,
    rng: random.Random,
) -> list[list[dict[str, Any]]]:
    """Pack variable-length examples into low-padding micro-batches, then shuffle batch order."""
    indexed = sorted(items, key=lambda r: len(r["input_ids"]))
    # Add mild jitter before sorting so batches vary slightly across epochs
    noisy = sorted(indexed, key=lambda r: len(r["input_ids"]) + rng.randint(-64, 64))
    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_max = 0
    for item in noisy:
        L = len(item["input_ids"])
        next_max = max(cur_max, L)
        if cur and (len(cur) + 1 > max_batch or (len(cur) + 1) * next_max > max_tokens):
            batches.append(cur)
            cur = [item]
            cur_max = L
        else:
            cur.append(item)
            cur_max = next_max
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


def main() -> None:
    p = argparse.ArgumentParser(description="Non-causal LoRA trainer for fastino/GLiDE-2B")
    p.add_argument("--model-dir", required=True, help="Path to local fastino/GLiDE-2B directory")
    p.add_argument("--train-file", required=True, help="Path to train.jsonl")
    p.add_argument("--val-file", required=True, help="Path to val.jsonl")
    p.add_argument("--output-dir", required=True, help="Directory to save LoRA adapter and logs")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.08)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--use-rslora", action="store_true")
    p.add_argument("--use-dora", action="store_true", help="Enable Weight-Decomposed LoRA (DoRA, arXiv:2402.09353)")
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--max-batch-tokens", type=int, default=4096, help="Max padded tokens per micro-batch per GPU")
    p.add_argument("--max-micro-batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--eval-every-steps", type=int, default=100)
    p.add_argument("--keep-last-k-ckpts", type=int, default=0, help="Keep rolling last K eval adapters in soup_ckpts/ for checkpoint averaging (arXiv:2611.26509)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-baseline-eval", action="store_true")
    p.add_argument("--label-smoothing", type=float, default=0.02)
    p.add_argument("--noul-label-smoothing", type=float, default=None, help="Optional separate label smoothing for binary noul tasks (e.g. 0.0)")
    p.add_argument("--skew-kl-alpha", type=float, default=0.0, help="DistiLLM Skew-KL alpha in (0, 1) for soft-target distillation (e.g. 0.15; arXiv:2402.03898)")
    p.add_argument("--brier-weight", type=float, default=0.0, help="Proper-scoring Brier calibration loss weight (e.g. 0.25; arXiv:2611.11480)")
    p.add_argument("--jsd-beta", type=float, default=0.0, help="Uncertainty weighting exp(-beta * council_jsd) for multi-teacher distillation (e.g. 2.0; arXiv:2605.04078)")
    p.add_argument("--impact-gate-weight", type=float, default=0.25)
    p.add_argument("--impact-fn-weight", type=float, default=1.0)
    p.add_argument("--impact-margin-weight", type=float, default=0.0)
    p.add_argument("--keep-pairwise-weight", type=float, default=0.0, help="In-batch pairwise logit margin weight for keep_noul positives vs negatives")
    p.add_argument("--consistency-weight", type=float, default=0.0, help="Symmetric KL weight for option-order permutation consistency")
    p.add_argument("--consistency-prob", type=float, default=0.25, help="Fraction of choice items to pair with a permuted view when consistency-weight > 0")
    args = p.parse_args()

    rank, world_size, local_rank = setup_distributed()
    is_main = rank == 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed + rank)

    # Import glide directly from the model directory
    sys.path.insert(0, os.path.abspath(args.model_dir))
    from glide.model import Glide, left_pad
    from glide.prompt import options_for

    out_dir = Path(args.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[GLiDE-LoRA] Loading {args.model_dir} on {device} (world_size={world_size})...", flush=True)

    glide_obj = Glide.from_pretrained(args.model_dir, device=str(device), dtype=torch.bfloat16, vision=False)
    network = glide_obj.network
    tokenizer = glide_obj.tokenizer
    prompter = glide_obj.prompter
    pad_id = glide_obj.pad_id
    temperature = glide_obj.temperature

    # Freeze readout head & attach LoRA to Qwen3.5 hybrid backbone
    for param in network.parameters():
        param.requires_grad = False

    lora_kwargs: dict[str, Any] = dict(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        use_rslora=args.use_rslora,
        bias="none",
        target_modules=GLIDE_LORA_TARGETS,
    )
    if args.use_dora:
        lora_kwargs["use_dora"] = True
    lora_cfg = LoraConfig(**lora_kwargs)
    network.backbone = get_peft_model(network.backbone, lora_cfg)
    network.backbone.enable_input_require_grads()
    network.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    network.to(device)

    if is_main:
        trainable = sum(p.numel() for p in network.parameters() if p.requires_grad)
        total = sum(p.numel() for p in network.parameters())
        print(
            f"[GLiDE-LoRA] Trainable params: {trainable:,} / {total:,} ({100.0 * trainable / total:.2f}%)",
            flush=True,
        )

    train_rows = load_jsonl(args.train_file)
    val_rows = load_jsonl(args.val_file)
    if is_main:
        print(f"[GLiDE-LoRA] Loaded {len(train_rows)} train, {len(val_rows)} val examples.", flush=True)

    # Baseline evaluation before any updates (rank 0)
    history = []
    best_score = -1e9
    if is_main and not args.skip_baseline_eval:
        t0 = time.time()
        base_metrics = evaluate(
            network, val_rows, prompter, tokenizer, options_for, left_pad, pad_id, args.max_len, device, temperature
        )
        print(f"[Baseline Eval ({time.time()-t0:.1f}s)] {json.dumps(base_metrics)}", flush=True)
        history.append({"step": 0, "epoch": 0.0, "metrics": base_metrics})
        with open(out_dir / "eval_history.json", "w") as fh:
            json.dump(history, fh, indent=2)

    if world_size > 1:
        dist.barrier()
        model_for_train: torch.nn.Module = DDP(
            network, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False
        )
    else:
        model_for_train = network

    # Estimate total optimizer steps
    rng_est = random.Random(args.seed)
    sample_rendered = [
        r for ex in train_rows
        if (r := render_example(ex, prompter, tokenizer, options_for, args.max_len, rng_est, True)) is not None
    ]
    shard_size = math.ceil(len(sample_rendered) / world_size)
    est_batches_per_epoch = len(
        make_length_grouped_batches(sample_rendered[:shard_size], args.max_batch_tokens, args.max_micro_batch, rng_est)
    )
    steps_per_epoch = max(1, math.ceil(est_batches_per_epoch / args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    optimizer = torch.optim.AdamW(
        [p for p in model_for_train.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if is_main:
        print(
            f"[GLiDE-LoRA] ~{steps_per_epoch} opt steps/epoch, {total_steps} total steps, warmup={warmup_steps}",
            flush=True,
        )

    global_step = 0
    soup_ckpts: list[Path] = []
    optimizer.zero_grad(set_to_none=True)

    def _save_soup_ckpt(tag: str) -> None:
        if args.keep_last_k_ckpts <= 0:
            return
        soup_root = out_dir / "soup_ckpts"
        soup_root.mkdir(parents=True, exist_ok=True)
        ckpt_path = soup_root / tag
        network.backbone.save_pretrained(ckpt_path)
        soup_ckpts.append(ckpt_path)
        while len(soup_ckpts) > args.keep_last_k_ckpts:
            old = soup_ckpts.pop(0)
            if old.exists():
                shutil.rmtree(old, ignore_errors=True)
        print(f"  -> Saved soup checkpoint {ckpt_path} (keeping {len(soup_ckpts)}/{args.keep_last_k_ckpts})", flush=True)

    for epoch in range(1, args.epochs + 1):
        rng_ep = random.Random(args.seed + epoch * 1009)
        cons_p = args.consistency_prob if args.consistency_weight > 0 else 0.0
        rendered = [
            r for ex in train_rows
            if (r := render_example(ex, prompter, tokenizer, options_for, args.max_len, rng_ep, True, consistency_prob=cons_p)) is not None
        ]
        # Deterministic shard across ranks
        rng_ep.shuffle(rendered)
        # Pad shard length so DDP ranks have exact same number of micro-batches
        batches_all = make_length_grouped_batches(rendered, args.max_batch_tokens, args.max_micro_batch, rng_ep)
        n_usable = (len(batches_all) // world_size) * world_size
        my_batches = batches_all[rank:n_usable:world_size]

        model_for_train.train()
        running_loss = 0.0
        running_count = 0
        t_start = time.time()

        for b_idx, batch in enumerate(my_batches, start=1):
            # Pack main items + any consistency-permuted views into ONE DDP-safe forward tensor
            seq_list = [b["input_ids"] for b in batch]
            perm_map: list[tuple[int, int]] = []  # (orig_row_idx, perm_row_idx)
            if args.consistency_weight > 0:
                for orig_k, b in enumerate(batch):
                    if b.get("perm_ids") is not None:
                        perm_map.append((orig_k, len(seq_list)))
                        seq_list.append(b["perm_ids"])

            x, m = left_pad(seq_list, pad_id, device)
            is_sync_step = (b_idx % args.grad_accum == 0) or (b_idx == len(my_batches))
            sync_ctx = model_for_train.no_sync() if (world_size > 1 and not is_sync_step) else torch.enable_grad()

            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model_for_train(x, m)
                    losses = [
                        compute_sample_loss(
                            out[k],
                            item,
                            temperature=temperature,
                            label_smoothing=args.label_smoothing,
                            noul_label_smoothing=args.noul_label_smoothing,
                            impact_gate_weight=args.impact_gate_weight,
                            impact_fn_weight=args.impact_fn_weight,
                            impact_margin_weight=args.impact_margin_weight,
                            skew_kl_alpha=args.skew_kl_alpha,
                            brier_weight=args.brier_weight,
                            jsd_beta=args.jsd_beta,
                        )
                        for k, item in enumerate(batch)
                    ]
                    batch_loss = torch.stack(losses).mean()

                    # Optional in-batch pairwise logit margin for keep_noul positives vs negatives
                    if args.keep_pairwise_weight > 0:
                        pos_margins, neg_margins = [], []
                        for k, item in enumerate(batch):
                            if item["qtype"] == "noul" and str(item["task"]).startswith("keep_noul") and item["label"] is not None:
                                z = out[k, :2].float() / temperature
                                margin = z[0] - z[1]
                                if item["label"] == 0:
                                    pos_margins.append(margin)
                                else:
                                    neg_margins.append(margin)
                        if pos_margins and neg_margins:
                            mp = torch.stack(pos_margins).mean()
                            mn = torch.stack(neg_margins).mean()
                            batch_loss = batch_loss + args.keep_pairwise_weight * F.softplus(1.5 - (mp - mn))

                    # Optional symmetric option-order consistency KL
                    if args.consistency_weight > 0 and perm_map:
                        cons_losses = []
                        for orig_k, perm_k in perm_map:
                            item = batch[orig_k]
                            n_o = item["n_opts"]
                            z1 = out[orig_k, :n_o].float() / temperature
                            z2_perm = out[perm_k, :n_o].float() / temperature
                            # Re-index z2_perm back to canonical order: perm_order[j] == orig_idx
                            inv_idx = [0] * n_o
                            for j_new, orig_i in enumerate(item["perm_order"]):
                                inv_idx[orig_i] = j_new
                            z2 = z2_perm[torch.tensor(inv_idx, device=z1.device, dtype=torch.long)]
                            lp1, lp2 = F.log_softmax(z1, dim=-1), F.log_softmax(z2, dim=-1)
                            p1, p2 = lp1.exp().detach(), lp2.exp().detach()
                            sym_kl = 0.5 * (F.kl_div(lp2, p1, reduction="sum") + F.kl_div(lp1, p2, reduction="sum"))
                            cons_losses.append(sym_kl)
                        batch_loss = batch_loss + args.consistency_weight * torch.stack(cons_losses).mean()

                    scaled_loss = batch_loss / args.grad_accum
                scaled_loss.backward()

            running_loss += float(batch_loss.item())
            running_count += 1

            if is_sync_step:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model_for_train.parameters() if p.requires_grad], args.max_grad_norm
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if is_main and (global_step % 10 == 0 or b_idx == len(my_batches)):
                    avg_l = running_loss / max(1, running_count)
                    lr_now = scheduler.get_last_lr()[0]
                    elapsed = time.time() - t_start
                    print(
                        f"  ep={epoch}/{args.epochs} step={global_step}/{total_steps} "
                        f"batch={b_idx}/{len(my_batches)} loss={avg_l:.4f} lr={lr_now:.2e} ({elapsed:.0f}s)",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_count = 0

                if args.eval_every_steps > 0 and global_step % args.eval_every_steps == 0 and b_idx < len(my_batches):
                    if world_size > 1:
                        dist.barrier()
                    if is_main:
                        ev = evaluate(
                            network, val_rows, prompter, tokenizer, options_for, left_pad, pad_id, args.max_len, device, temperature
                        )
                        print(f"[Eval step={global_step}] {json.dumps(ev)}", flush=True)
                        history.append({"step": global_step, "epoch": round(epoch - 1 + b_idx / len(my_batches), 3), "metrics": ev})
                        with open(out_dir / "eval_history.json", "w") as fh:
                            json.dump(history, fh, indent=2)
                        score = ev["overall_acc"] - 0.5 * ev["ece"]
                        if score > best_score:
                            best_score = score
                            network.backbone.save_pretrained(out_dir / "best_adapter")
                            print(f"  -> Saved new best adapter (score={score:.2f})", flush=True)
                        _save_soup_ckpt(f"step_{global_step:06d}")
                    if world_size > 1:
                        dist.barrier()
                    model_for_train.train()

        # End-of-epoch eval & checkpoint
        if world_size > 1:
            dist.barrier()
        if is_main:
            ev = evaluate(
                network, val_rows, prompter, tokenizer, options_for, left_pad, pad_id, args.max_len, device, temperature
            )
            print(f"[End Epoch {epoch} Eval] {json.dumps(ev)}", flush=True)
            history.append({"step": global_step, "epoch": float(epoch), "metrics": ev})
            with open(out_dir / "eval_history.json", "w") as fh:
                json.dump(history, fh, indent=2)
            network.backbone.save_pretrained(out_dir / f"epoch_{epoch}_adapter")
            score = ev["overall_acc"] - 0.5 * ev["ece"]
            if score > best_score:
                best_score = score
                network.backbone.save_pretrained(out_dir / "best_adapter")
                print(f"  -> Saved new best adapter (score={score:.2f})", flush=True)
            _save_soup_ckpt(f"epoch_{epoch}_step_{global_step:06d}")
        if world_size > 1:
            dist.barrier()

    if is_main:
        print(f"[GLiDE-LoRA] Training complete! Best adapter saved to {out_dir / 'best_adapter'}", flush=True)
    cleanup_distributed()


if __name__ == "__main__":
    main()
