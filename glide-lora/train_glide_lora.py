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
import datetime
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


class CautiousAdamW(torch.optim.Optimizer):
    """Cautious AdamW (Liang et al., arXiv:2411.16085).

    Applies decoupled weight decay + AdamW moments masked by coordinate-wise
    sign agreement between momentum and current gradient:
        mask = (exp_avg * grad > 0)
        mask /= mask.mean().clamp(min=0.5)   # capped at 2x max rescale
    Reduces overshooting under multi-task gradient conflict.
    """

    def __init__(
        self,
        params: Any,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameters: {betas}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            eps = group["eps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("CautiousAdamW does not support sparse gradients")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

                state["step"] += 1
                step = state["step"]
                exp_avg: torch.Tensor = state["exp_avg"]
                exp_avg_sq: torch.Tensor = state["exp_avg_sq"]

                g32 = grad.float() if grad.dtype != torch.float32 else grad
                exp_avg.mul_(beta1).add_(g32, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(g32, g32, value=1.0 - beta2)

                bias_correction1 = 1.0 - beta1 ** step
                bias_correction2 = 1.0 - beta2 ** step
                step_size = lr / bias_correction1
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)

                # Since denom > 0 everywhere, sign(exp_avg / denom) == sign(exp_avg)
                # Cap coordinate rescale at 2x (min=0.5) to prevent step spikes under high conflict
                mask = (exp_avg * g32 > 0).to(torch.float32)
                mask.div_(mask.mean().clamp_(min=0.5))
                update = (exp_avg / denom).mul_(mask)

                if p.dtype == torch.float32:
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(update, alpha=-step_size)
                else:
                    p32 = p.float()
                    if wd != 0.0:
                        p32.mul_(1.0 - lr * wd)
                    p32.add_(update, alpha=-step_size)
                    p.copy_(p32.to(p.dtype))

        return loss


def build_optimizer_param_groups(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
    loraplus_lr_ratio: float = 1.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build optimizer param groups with optional LoRA+ asymmetric LR (arXiv:2402.12354)."""
    if loraplus_lr_ratio <= 0.0:
        raise ValueError(f"--loraplus-lr-ratio must be > 0, got {loraplus_lr_ratio}")

    if abs(loraplus_lr_ratio - 1.0) < 1e-9:
        params = [p for p in model.parameters() if p.requires_grad]
        return (
            [{"params": params, "lr": lr, "weight_decay": weight_decay, "name": "all"}],
            {"all": sum(p.numel() for p in params)},
        )

    lora_a: list[torch.nn.Parameter] = []
    lora_b: list[torch.nn.Parameter] = []
    other_decay: list[torch.nn.Parameter] = []
    other_no_decay: list[torch.nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_B" in name or "lora_embedding_B" in name:
            lora_b.append(p)
        elif "lora_A" in name or "lora_embedding_A" in name:
            lora_a.append(p)
        elif p.ndim <= 1 or "lora_magnitude_vector" in name or "bias" in name:
            other_no_decay.append(p)
        else:
            other_decay.append(p)

    groups: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    if lora_a:
        groups.append({"params": lora_a, "lr": lr, "weight_decay": weight_decay, "name": "lora_A"})
        counts["lora_A"] = sum(p.numel() for p in lora_a)
    if lora_b:
        groups.append({"params": lora_b, "lr": lr * loraplus_lr_ratio, "weight_decay": weight_decay, "name": "lora_B"})
        counts["lora_B"] = sum(p.numel() for p in lora_b)
    if other_decay:
        groups.append({"params": other_decay, "lr": lr, "weight_decay": weight_decay, "name": "other"})
        counts["other"] = sum(p.numel() for p in other_decay)
    if other_no_decay:
        groups.append({"params": other_no_decay, "lr": lr, "weight_decay": 0.0, "name": "other_no_decay"})
        counts["other_no_decay"] = sum(p.numel() for p in other_no_decay)
    return groups, counts


def make_lr_lambda(
    total_steps: int,
    warmup_steps: int,
    schedule: str = "cosine",
    wsd_decay_ratio: float = 0.25,
    min_lr_ratio: float = 0.05,
):
    """Build step -> LR multiplier callable for cosine or Warmup-Stable-Decay (WSD)."""
    total_steps = max(1, int(total_steps))
    warmup_steps = max(1, int(warmup_steps))
    if schedule == "cosine":
        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
        return lr_lambda
    if schedule == "wsd":
        decay_steps = max(1, int(round(total_steps * max(0.0, min(1.0, wsd_decay_ratio)))))
        decay_start = max(warmup_steps, total_steps - decay_steps)
        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            if step < decay_start:
                return 1.0
            prog = min(1.0, float(step - decay_start) / float(max(1, total_steps - decay_start)))
            return max(min_lr_ratio, 1.0 - (1.0 - min_lr_ratio) * prog)
        return lr_lambda
    raise ValueError(f"Unknown --lr-schedule: {schedule!r}")


def configure_gradient_checkpointing(backbone: torch.nn.Module, mode: str) -> tuple[int, int]:
    """Configure gradient checkpointing on the PEFT-wrapped Qwen3.5 backbone.

    Modes:
      - 'all': checkpoint all decoder layers (lowest VRAM, legacy default)
      - 'half': checkpoint odd decoder layers (12/24 on GLiDE-2B, covering all 6 full-attention layers)
      - 'full_attn': checkpoint only full-attention layers (6/24 on GLiDE-2B)
      - 'none': disable gradient checkpointing (fastest when VRAM permits)
    """
    base = backbone.get_base_model() if hasattr(backbone, "get_base_model") else backbone
    layers = getattr(base, "layers", None)
    total_layers = len(layers) if layers is not None else 0

    if mode == "none":
        if layers is not None:
            for layer in layers:
                if hasattr(layer, "gradient_checkpointing"):
                    layer.gradient_checkpointing = False
        return 0, total_layers

    backbone.enable_input_require_grads()
    backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if mode == "all" or layers is None:
        return total_layers, total_layers

    layer_types = getattr(getattr(base, "config", None), "layer_types", None)
    ckpt_count = 0
    for idx, layer in enumerate(layers):
        if mode == "half":
            keep = (idx % 2 == 1)
        elif mode == "full_attn":
            ltype = layer_types[idx] if (layer_types is not None and idx < len(layer_types)) else getattr(layer, "layer_type", "")
            keep = (ltype == "full_attention")
        else:
            raise ValueError(f"Unknown --grad-ckpt mode: {mode!r}")
        if hasattr(layer, "gradient_checkpointing"):
            layer.gradient_checkpointing = keep
        if keep:
            ckpt_count += 1
    return ckpt_count, total_layers


def is_dynamic_train_row(ex: dict[str, Any]) -> bool:
    """Return True if render_example output varies across epochs (option shuffling / consistency views)."""
    return ex.get("question", {}).get("type") == "choice" and bool(ex.get("shuffle_options", False))


def verify_option_alignment(rows: list[dict[str, Any]], options_for: Any) -> int:
    """Assert that every soft-target choice/noul row aligns with GLiDE's options_for() order."""
    checked = 0
    for idx, r in enumerate(rows):
        tp = r.get("target_probs")
        if tp is None:
            continue
        q = r["question"]
        qtype = q["type"]
        opts = options_for(q)
        if len(tp) != len(opts):
            raise ValueError(f"Row {r.get('id', idx)}: len(target_probs)={len(tp)} != len(options_for)={len(opts)}")
        opt_keys = [k for k, _ in opts]
        if qtype == "noul":
            if opt_keys != ["true", "false"]:
                raise ValueError(f"Row {r.get('id', idx)}: noul options_for={opt_keys} != ['true', 'false']")
        elif qtype == "choice":
            crit = q.get("criteria")
            expected = list(crit.keys()) if isinstance(crit, dict) else [str(c) for c in (crit or [])]
            if opt_keys != expected:
                raise ValueError(f"Row {r.get('id', idx)}: choice options_for={opt_keys} != canonical={expected}")
        checked += 1
    return checked


def setup_distributed() -> tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl",
            device_id=torch.device(f"cuda:{local_rank}"),
            timeout=datetime.timedelta(hours=2),
        )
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
        if "impact" in str(ex.get("task", "")):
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
    if "impact" in str(ex.get("task", "")):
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
    rendered_cache: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    network.eval()
    if rendered_cache is not None:
        rendered = rendered_cache
    else:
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

    labeled_accs = [m["acc"] for m in task_metrics.values() if m["acc"] is not None]
    anchor_kls = [m["kl"] for m in task_metrics.values() if m["acc"] is None and "kl" in m]
    metrics = {
        "overall_acc": round(100.0 * tot_c / max(1, tot_n), 2),
        "macro_acc": round(float(np.mean(labeled_accs)), 2) if labeled_accs else 0.0,
        "anchor_kl": round(float(np.mean(anchor_kls)), 4) if anchor_kls else None,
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
    include_perm_budget: bool = False,
) -> list[list[dict[str, Any]]]:
    """Pack variable-length examples into low-padding micro-batches, then shuffle batch order.

    When include_perm_budget=True, accounts for consistency-permuted views (perm_ids) in both
    row count and padded token budget so the packed forward tensor never exceeds max_tokens.
    """
    indexed = sorted(items, key=lambda r: len(r["input_ids"]))
    # Add mild jitter before sorting so batches vary slightly across epochs
    noisy = sorted(indexed, key=lambda r: len(r["input_ids"]) + rng.randint(-64, 64))
    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_rows = 0
    cur_max = 0
    for item in noisy:
        has_perm = include_perm_budget and (item.get("perm_ids") is not None)
        item_rows = 2 if has_perm else 1
        L = max(len(item["input_ids"]), len(item["perm_ids"])) if has_perm else len(item["input_ids"])
        next_max = max(cur_max, L)
        if cur and (cur_rows + item_rows > max_batch or (cur_rows + item_rows) * next_max > max_tokens):
            batches.append(cur)
            cur = [item]
            cur_rows = item_rows
            cur_max = L
        else:
            cur.append(item)
            cur_rows += item_rows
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
    p.add_argument("--loraplus-lr-ratio", type=float, default=1.0, help="LoRA+ asymmetric LR ratio lr_B / lr_A (e.g. 4.0; arXiv:2402.12354)")
    p.add_argument("--lr-schedule", choices=["cosine", "wsd"], default="cosine", help="LR schedule: cosine or Warmup-Stable-Decay (wsd)")
    p.add_argument("--wsd-decay-ratio", type=float, default=0.25, help="Fraction of total steps spent in WSD linear cooldown (when --lr-schedule wsd)")
    p.add_argument("--min-lr-ratio", type=float, default=0.05, help="Final LR floor as fraction of peak LR")
    p.add_argument("--cautious-adamw", action="store_true", help="Use Cautious AdamW (arXiv:2411.16085) to mask sign-conflicting momentum updates")
    p.add_argument("--no-fused-adamw", action="store_true", help="Disable fused CUDA AdamW kernel (when not using --cautious-adamw)")
    p.add_argument("--ddp-bf16-compress", action="store_true", help="Enable DDP bf16 gradient all-reduce compression hook")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.08)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--cap-gate-rank", type=int, default=16, help="Cap LoRA rank on 2048x16 DeltaNet gate layers (in_proj_a/in_proj_b) when lora_r > cap (0=disable)")
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--use-rslora", action="store_true")
    p.add_argument("--use-dora", action="store_true", help="Enable Weight-Decomposed LoRA (DoRA, arXiv:2402.09353)")
    p.add_argument("--grad-ckpt", choices=["all", "half", "full_attn", "none"], default="all", help="Gradient checkpointing policy across decoder layers")
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--max-batch-tokens", type=int, default=4096, help="Max padded tokens per micro-batch per GPU")
    p.add_argument("--max-micro-batch", type=int, default=16, help="Max examples packed per micro-batch per GPU (bounded by --max-batch-tokens)")
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--eval-every-steps", type=int, default=100)
    p.add_argument("--save-every-steps", type=int, default=0, help="Save rolling soup checkpoint every N opt steps on rank 0 without eval/barrier (0=save on evals)")
    p.add_argument("--keep-last-k-ckpts", type=int, default=0, help="Keep rolling last K adapters in soup_ckpts/ for checkpoint averaging (arXiv:2611.26509)")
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
    if args.cap_gate_rank > 0 and args.lora_r > args.cap_gate_rank:
        scale = (args.lora_alpha / math.sqrt(args.lora_r)) if args.use_rslora else (args.lora_alpha / float(args.lora_r))
        gate_alpha = (scale * math.sqrt(args.cap_gate_rank)) if args.use_rslora else (scale * args.cap_gate_rank)
        gate_alpha = int(round(gate_alpha)) if abs(gate_alpha - round(gate_alpha)) < 1e-6 else round(gate_alpha, 4)
        lora_kwargs["rank_pattern"] = {"in_proj_a": args.cap_gate_rank, "in_proj_b": args.cap_gate_rank}
        lora_kwargs["alpha_pattern"] = {"in_proj_a": gate_alpha, "in_proj_b": gate_alpha}
    lora_cfg = LoraConfig(**lora_kwargs)
    network.backbone = get_peft_model(network.backbone, lora_cfg)
    ckpt_layers, total_layers = configure_gradient_checkpointing(network.backbone, args.grad_ckpt)
    network.to(device)

    if is_main:
        trainable = sum(p.numel() for p in network.parameters() if p.requires_grad)
        total = sum(p.numel() for p in network.parameters())
        gate_info = f" | gate_rank_cap={args.cap_gate_rank}" if ("rank_pattern" in lora_kwargs) else ""
        print(
            f"[GLiDE-LoRA] Trainable params: {trainable:,} / {total:,} ({100.0 * trainable / total:.2f}%) | "
            f"grad_ckpt={args.grad_ckpt} ({ckpt_layers}/{total_layers} layers){gate_info}",
            flush=True,
        )

    train_rows = load_jsonl(args.train_file)
    val_rows = load_jsonl(args.val_file)
    val_rendered_cache: list[dict[str, Any]] | None = None
    if is_main:
        n_tr_chk = verify_option_alignment(train_rows, options_for)
        n_va_chk = verify_option_alignment(val_rows, options_for)
        t_val_tok = time.time()
        val_rendered_cache = [
            r for ex in val_rows
            if (r := render_example(ex, prompter, tokenizer, options_for, max_len=args.max_len, is_train=False)) is not None
        ]
        print(
            f"[GLiDE-LoRA] Loaded {len(train_rows)} train, {len(val_rows)} val examples "
            f"(verified {n_tr_chk}+{n_va_chk} soft-target alignments; cached {len(val_rendered_cache)} val encodings in {time.time() - t_val_tok:.1f}s).",
            flush=True,
        )

    # Baseline evaluation before any updates (rank 0)
    history = []
    best_score = -1e9
    if is_main and not args.skip_baseline_eval:
        t0 = time.time()
        base_metrics = evaluate(
            network,
            val_rows,
            prompter,
            tokenizer,
            options_for,
            left_pad,
            pad_id,
            args.max_len,
            device,
            temperature,
            rendered_cache=val_rendered_cache,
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
        if args.ddp_bf16_compress:
            from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as ddp_hooks
            model_for_train.register_comm_hook(state=None, hook=ddp_hooks.bf16_compress_hook)
            if is_main:
                print("[GLiDE-LoRA] Enabled DDP bf16_compress_hook for gradient all-reduce.", flush=True)
    else:
        model_for_train = network

    # Pre-tokenize and cache static (non-shuffling) training rows once across all epochs
    t_tok = time.time()
    static_train_cache: dict[int, dict[str, Any] | None] = {}
    for idx, ex in enumerate(train_rows):
        if not is_dynamic_train_row(ex):
            static_train_cache[idx] = render_example(
                ex, prompter, tokenizer, options_for, args.max_len, rng=None, is_train=True
            )

    # Estimate total optimizer steps
    rng_est = random.Random(args.seed)
    cons_p_est = args.consistency_prob if args.consistency_weight > 0 else 0.0
    sample_rendered: list[dict[str, Any]] = []
    for idx, ex in enumerate(train_rows):
        if idx in static_train_cache:
            r = static_train_cache[idx]
        else:
            r = render_example(ex, prompter, tokenizer, options_for, args.max_len, rng_est, True, consistency_prob=cons_p_est)
        if r is not None:
            sample_rendered.append(r)
    if is_main:
        print(
            f"[GLiDE-LoRA] Cached {len(static_train_cache)}/{len(train_rows)} static train rows "
            f"(dynamic={len(train_rows) - len(static_train_cache)}, tok={time.time() - t_tok:.1f}s).",
            flush=True,
        )

    # Pack full dataset identically to the training loop, then split across GPUs
    est_batches_all = make_length_grouped_batches(
        sample_rendered,
        args.max_batch_tokens,
        args.max_micro_batch,
        rng_est,
        include_perm_budget=(args.consistency_weight > 0),
    )
    est_batches_per_epoch = max(1, len(est_batches_all) // world_size)
    steps_per_epoch = max(1, math.ceil(est_batches_per_epoch / args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    param_groups, group_counts = build_optimizer_param_groups(
        model_for_train,
        lr=args.lr,
        weight_decay=args.weight_decay,
        loraplus_lr_ratio=args.loraplus_lr_ratio,
    )
    if args.cautious_adamw:
        optimizer: torch.optim.Optimizer = CautiousAdamW(
            param_groups,
            lr=args.lr,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.95),
        )
        opt_label = "CautiousAdamW"
    else:
        use_fused = (device.type == "cuda") and (not args.no_fused_adamw)
        try:
            optimizer = torch.optim.AdamW(
                param_groups,
                lr=args.lr,
                weight_decay=args.weight_decay,
                betas=(0.9, 0.95),
                fused=use_fused,
            )
            opt_label = f"AdamW(fused={use_fused})"
        except (TypeError, RuntimeError):
            optimizer = torch.optim.AdamW(
                param_groups,
                lr=args.lr,
                weight_decay=args.weight_decay,
                betas=(0.9, 0.95),
            )
            opt_label = "AdamW(fused=False)"

    lr_lambda = make_lr_lambda(
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        schedule=args.lr_schedule,
        wsd_decay_ratio=args.wsd_decay_ratio,
        min_lr_ratio=args.min_lr_ratio,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if is_main:
        grp_summary = ", ".join(f"{k}={v:,}" for k, v in group_counts.items())
        print(
            f"[GLiDE-LoRA] Optimizer={opt_label} (loraplus_ratio={args.loraplus_lr_ratio:g}; {grp_summary}) | "
            f"schedule={args.lr_schedule} (wsd_decay={args.wsd_decay_ratio:g}, min_lr={args.min_lr_ratio:g}) | "
            f"~{steps_per_epoch} opt steps/epoch, {total_steps} total steps, warmup={warmup_steps}",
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
        rendered = []
        for idx, ex in enumerate(train_rows):
            if idx in static_train_cache:
                r = static_train_cache[idx]
            else:
                r = render_example(
                    ex, prompter, tokenizer, options_for, args.max_len, rng_ep, True, consistency_prob=cons_p
                )
            if r is not None:
                rendered.append(r)
        # Deterministic shard across ranks
        rng_ep.shuffle(rendered)
        # Pad shard length so DDP ranks have exact same number of micro-batches
        batches_all = make_length_grouped_batches(
            rendered,
            args.max_batch_tokens,
            args.max_micro_batch,
            rng_ep,
            include_perm_budget=(args.consistency_weight > 0),
        )
        n_usable = (len(batches_all) // world_size) * world_size
        my_batches = batches_all[rank:n_usable:world_size]
        # Exact total examples per optimizer step across all GPUs & grad_accum micro-batches
        blk = args.grad_accum * world_size
        step_n = [
            max(1, sum(len(b) for b in batches_all[s : min(s + blk, n_usable)]))
            for s in range(0, n_usable, blk)
        ]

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
            # Combined with DDP gradient averaging across world_size ranks, multiplying by
            # world_size / step_n[step_idx] gives exact equal 1 / step_n weight to every example.
            norm = float(world_size) / float(step_n[(b_idx - 1) // args.grad_accum])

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
                    losses_t = torch.stack(losses)
                    batch_loss = losses_t.sum() * norm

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
                            batch_loss = batch_loss + args.keep_pairwise_weight * F.softplus(1.5 - (mp - mn)) * (len(batch) * norm)

                    # Optional symmetric option-order consistency KL (per-example normalized across step)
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
                        batch_loss = batch_loss + args.consistency_weight * torch.stack(cons_losses).sum() * norm

                    scaled_loss = batch_loss
                scaled_loss.backward()

            running_loss += float(losses_t.sum().item())
            running_count += len(batch)

            if is_sync_step:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model_for_train.parameters() if p.requires_grad], args.max_grad_norm
                    )
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if is_main and (global_step % 10 == 0 or b_idx == len(my_batches)):
                    avg_l = running_loss / max(1, running_count)
                    lr_map = {
                        g.get("name", str(idx)): lr_v
                        for idx, (g, lr_v) in enumerate(zip(optimizer.param_groups, scheduler.get_last_lr()))
                    }
                    if "lora_A" in lr_map and "lora_B" in lr_map:
                        lr_str = f"A={lr_map['lora_A']:.2e},B={lr_map['lora_B']:.2e}"
                    else:
                        lr_str = f"{scheduler.get_last_lr()[0]:.2e}"
                    elapsed = time.time() - t_start
                    print(
                        f"  ep={epoch}/{args.epochs} step={global_step}/{total_steps} "
                        f"batch={b_idx}/{len(my_batches)} loss={avg_l:.4f} gnorm={grad_norm:.2f} lr={lr_str} ({elapsed:.0f}s)",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_count = 0

                if (
                    is_main
                    and args.save_every_steps > 0
                    and global_step % args.save_every_steps == 0
                    and b_idx < len(my_batches)
                ):
                    _save_soup_ckpt(f"step_{global_step:06d}")

                if args.eval_every_steps > 0 and global_step % args.eval_every_steps == 0 and b_idx < len(my_batches):
                    if world_size > 1:
                        dist.barrier()
                    if is_main:
                        ev = evaluate(
                            network,
                            val_rows,
                            prompter,
                            tokenizer,
                            options_for,
                            left_pad,
                            pad_id,
                            args.max_len,
                            device,
                            temperature,
                            rendered_cache=val_rendered_cache,
                        )
                        print(f"[Eval step={global_step}] {json.dumps(ev)}", flush=True)
                        history.append({"step": global_step, "epoch": round(epoch - 1 + b_idx / len(my_batches), 3), "metrics": ev})
                        with open(out_dir / "eval_history.json", "w") as fh:
                            json.dump(history, fh, indent=2)
                        score = ev["macro_acc"] - 0.5 * ev["ece"]
                        if score > best_score:
                            best_score = score
                            network.backbone.save_pretrained(out_dir / "best_adapter")
                            print(
                                f"  -> Saved new best adapter (score={score:.2f}, macro_acc={ev['macro_acc']:.2f}, "
                                f"ece={ev['ece']:.2f}, anchor_kl={ev['anchor_kl']})",
                                flush=True,
                            )
                        if args.save_every_steps <= 0:
                            _save_soup_ckpt(f"step_{global_step:06d}")
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                    if world_size > 1:
                        dist.barrier()
                    model_for_train.train()

        # End-of-epoch eval & checkpoint
        if world_size > 1:
            dist.barrier()
        if is_main:
            ev = evaluate(
                network,
                val_rows,
                prompter,
                tokenizer,
                options_for,
                left_pad,
                pad_id,
                args.max_len,
                device,
                temperature,
                rendered_cache=val_rendered_cache,
            )
            print(f"[End Epoch {epoch} Eval] {json.dumps(ev)}", flush=True)
            history.append({"step": global_step, "epoch": float(epoch), "metrics": ev})
            with open(out_dir / "eval_history.json", "w") as fh:
                json.dump(history, fh, indent=2)
            network.backbone.save_pretrained(out_dir / f"epoch_{epoch}_adapter")
            score = ev["macro_acc"] - 0.5 * ev["ece"]
            if score > best_score:
                best_score = score
                network.backbone.save_pretrained(out_dir / "best_adapter")
                print(
                    f"  -> Saved new best adapter (score={score:.2f}, macro_acc={ev['macro_acc']:.2f}, "
                    f"ece={ev['ece']:.2f}, anchor_kl={ev['anchor_kl']})",
                    flush=True,
                )
            _save_soup_ckpt(f"epoch_{epoch}_step_{global_step:06d}")
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if world_size > 1:
            dist.barrier()

    if is_main:
        print(f"[GLiDE-LoRA] Training complete! Best adapter saved to {out_dir / 'best_adapter'}", flush=True)
    cleanup_distributed()


if __name__ == "__main__":
    main()
