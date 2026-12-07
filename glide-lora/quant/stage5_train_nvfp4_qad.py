"""Stage 5: Create AMMiE-2B-NVFP4-QAD via Quantization-Aware Distillation (QAD).

Key design (following QUANTIZATION_PLAN.md):
1. Precomputes frozen BF16 AMMiE-2B dense targets on 10,000 stratified train prompts:
   - Final-token hidden state h_bf16 [2048] (before frozen readout.safetensors)
   - Exact n_opts softmax probabilities p_bf16[:n_opts] (never unused slots n_opts..254)
2. Warm-starts from Stage 4's SmoothQuant-folded BF16 weights + calibrated input_scales.
3. Wraps every quantized linear with STE NVFP4 fake-quant matching `glide/nvfp4.py` bit-for-bit
   (16-elem E4M3 weight & activation block scales + E2M1 round-to-nearest-even + static input_scale),
   parameterized with high-rank r=64 low-rank weight updates (`W_eff = W_base + s * B @ A`) folded
   into W_eff BEFORE NVFP4 fake-quant so peak VRAM stays ~7 GiB (safe alongside live services).
4. Trains with dense QAD loss: Skew-KL(p_bf16 || p_qad, alpha=0.10) + 0.25*Brier + 0.50*MSE(h_qad, h_bf16).
5. Folds W_eff in exact FP32, recalibrates final post-QAD input_scales on calib_1024.jsonl,
   exports a stock-compatible ModelOpt NVFP4 checkpoint (`AMMiE-2B-NVFP4-QAD`), and verifies reload.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from stage4_create_nvfp4 import (
    AMAX_EPS,
    BLOCK,
    E2M1_MAX,
    E4M3_MAX,
    export_modelopt_nvfp4,
    load_jsonl,
)

E2M1_LUT = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def nvfp4_fake_quant_ste(t: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Exact differentiable STE matching glide/nvfp4.py's 16-elem E4M3 + E2M1 quantization."""
    orig_shape = t.shape
    tf = t.float()
    K = orig_shape[-1]
    tb = tf.reshape(-1, K // BLOCK, BLOCK)
    b_amax = tb.abs().amax(dim=-1, keepdim=True)
    g_safe = g.clamp(min=AMAX_EPS)
    s8 = (b_amax / E2M1_MAX / g_safe).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
    eff = s8.float() * g_safe
    v = torch.where(eff > 0, tb / eff, torch.zeros_like(tb))
    a = v.abs()
    code = (
        (a > 0.25).to(torch.long)
        + (a >= 0.75).to(torch.long)
        + (a > 1.25).to(torch.long)
        + (a >= 1.75).to(torch.long)
        + (a > 2.5).to(torch.long)
        + (a >= 3.5).to(torch.long)
        + (a > 5.0).to(torch.long)
    )
    lut = E2M1_LUT.to(t.device)
    q = torch.where(v < 0, -lut[code], lut[code]) * eff
    q = q.reshape(orig_shape).to(t.dtype)
    return t + (q - t).detach()


class QADNVFP4Linear(nn.Module):
    """Frozen base weight + trainable low-rank delta (r=64) passed through exact NVFP4 STE."""

    def __init__(self, base_linear: nn.Linear, input_scale: float, rank: int = 64, alpha: float = 64.0):
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = min(rank, min(self.in_features, self.out_features))
        self.scale = alpha / float(self.rank)
        dev = base_linear.weight.device

        self.register_buffer("base_weight", base_linear.weight.detach().clone())
        self.register_buffer("input_scale", torch.tensor(max(AMAX_EPS, float(input_scale)), dtype=torch.float32, device=dev))
        self.freeze_act_scale = False

        # Kaiming-uniform A, zero B -> exact identity at step 0
        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def effective_weight_fp32(self) -> torch.Tensor:
        return self.base_weight.float() + self.scale * (self.lora_B @ self.lora_A)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Keep Stage-4 calibrated input_scale fixed during QAD so STE matches exported NVFP4 exactly
        x_q = nvfp4_fake_quant_ste(x, self.input_scale)
        w_eff = (self.base_weight + (self.scale * (self.lora_B @ self.lora_A)).to(self.base_weight.dtype))
        g_w = w_eff.detach().float().abs().amax().clamp(min=AMAX_EPS) / (E2M1_MAX * E4M3_MAX)
        w_q = nvfp4_fake_quant_ste(w_eff, g_w)
        return F.linear(x_q, w_q)


def swap_to_qad_nvfp4(backbone: nn.Module, quant_names: list[str], input_scales: dict[str, float], rank: int = 64) -> int:
    count = 0
    for n in quant_names:
        parent = backbone
        parts = n.split(".")
        for p in parts[:-1]:
            parent = getattr(parent, p)
        old = getattr(parent, parts[-1])
        assert isinstance(old, nn.Linear)
        setattr(parent, parts[-1], QADNVFP4Linear(old, input_scales[n], rank=rank, alpha=float(rank)))
        count += 1
    return count


def select_qad_train_rows(train_rows: list[dict[str, Any]], target_n: int = 10000, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in train_rows:
        by_task[str(r.get("task", "unknown"))].append(r)
    for lst in by_task.values():
        rng.shuffle(lst)
    out = []
    keys = sorted(by_task.keys())
    ptrs = {k: 0 for k in keys}
    while len(out) < target_n:
        progressed = False
        for k in keys:
            if len(out) >= target_n:
                break
            if ptrs[k] < len(by_task[k]):
                out.append(by_task[k][ptrs[k]])
                ptrs[k] += 1
                progressed = True
        if not progressed:
            break
    rng.shuffle(out)
    return out


@torch.no_grad()
def precompute_bf16_teacher_targets(
    model_dir: str,
    rows: list[dict[str, Any]],
    device: torch.device,
    max_len: int = 4096,
    token_budget: int = 8192,
) -> list[dict[str, Any]]:
    """Precompute BF16 AMMiE-2B dense targets: final-token hidden state [2048] + n_opts probs."""
    sys.path.insert(0, model_dir)
    from glide.model import Glide, left_pad, attention_masks, position_ids
    from glide.prompt import options_for

    glide = Glide.from_pretrained(model_dir, device=str(device), dtype=torch.bfloat16, vision=False)
    net = glide.network.eval()

    rendered = []
    for ex in rows:
        q = ex["question"]
        opts = options_for(q)
        txt = glide.prompter.text(ex["state"], q, opts)
        ids = glide.tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) > max_len:
            half = max_len // 2
            ids = ids[:half] + ids[-(max_len - half):]
        rendered.append({"input_ids": ids, "n_opts": len(opts)})

    order = sorted(range(len(rendered)), key=lambda i: len(rendered[i]["input_ids"]))
    targets: list[dict[str, Any] | None] = [None] * len(rendered)
    temp = float(glide.temperature)

    i = 0
    t0 = time.time()
    while i < len(order):
        j = i + 1
        while j < len(order) and (j - i + 1) * len(rendered[order[j]]["input_ids"]) <= token_budget:
            j += 1
        idxs = order[i:j]
        batch = [rendered[k] for k in idxs]
        x, mask = left_pad([b["input_ids"] for b in batch], glide.pad_id, device)
        amask = attention_masks(mask)
        pos = position_ids(mask)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = net.backbone(input_ids=x, attention_mask=amask, position_ids=pos, use_cache=False).last_hidden_state[:, -1]
            logits = net.readout(h)
        h_cpu = h.detach().to("cpu", dtype=torch.float16)
        for row_i, orig_i in enumerate(idxs):
            n_opts = rendered[orig_i]["n_opts"]
            z = logits[row_i, :n_opts].float() / temp
            p = F.softmax(z, dim=-1).cpu()
            targets[orig_i] = {
                "input_ids": rendered[orig_i]["input_ids"],
                "n_opts": n_opts,
                "h_ref": h_cpu[row_i],
                "p_ref": p,
            }
        i = j

    pad_id = glide.pad_id
    del glide, net
    torch.cuda.empty_cache()
    print(f"[stage5] Precomputed {len(targets)} BF16 teacher targets in {time.time() - t0:.1f}s", flush=True)
    return targets, pad_id, temp


def make_packed_batches(items: list[dict[str, Any]], max_batch_tokens: int, max_micro: int, rng: random.Random):
    idxs = list(range(len(items)))
    idxs.sort(key=lambda i: len(items[i]["input_ids"]) + rng.randint(-64, 64))
    batches = []
    cur = []
    cur_max = 0
    for idx in idxs:
        L = len(items[idx]["input_ids"])
        nm = max(cur_max, L)
        if cur and (len(cur) >= max_micro or (len(cur) + 1) * nm > max_batch_tokens):
            batches.append(cur)
            cur = [idx]
            cur_max = L
        else:
            cur.append(idx)
            cur_max = nm
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


def main():
    p = argparse.ArgumentParser(description="Stage 5: Train AMMiE-2B-NVFP4-QAD and export stock ModelOpt NVFP4")
    p.add_argument("--model-dir", default="/model")
    p.add_argument("--folded-state", default="/work/models/AMMiE-2B-folded-bf16-state.pt")
    p.add_argument("--train-file", default="/work/data_v5_1/train.jsonl")
    p.add_argument("--calib-file", default="/work/data_v5_1/calib_1024.jsonl")
    p.add_argument("--val-file", default="/work/data_v5_1/val.jsonl")
    p.add_argument("--teacher-cache", default="/work/models/qad_teacher_targets_6k.pt")
    p.add_argument("--output-dir", default="/work/models/AMMiE-2B-NVFP4-QAD")
    p.add_argument("--n-train", type=int, default=6000)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--max-batch-tokens", type=int, default=4096)
    p.add_argument("--max-micro", type=int, default=8)
    p.add_argument("--skew-kl-alpha", type=float, default=0.10)
    p.add_argument("--brier-weight", type=float, default=0.25)
    p.add_argument("--hidden-mse-weight", type=float, default=0.50)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda:0")
    src_dir = Path(args.model_dir).resolve()
    out_dir = Path(args.output_dir).resolve()

    # 1. Load or precompute frozen BF16 AMMiE-2B dense targets (train + 150-row val monitor)
    cache_path = Path(args.teacher_cache)
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        targets, val_targets, pad_id, temp = cached["targets"], cached["val_targets"], cached["pad_id"], cached["temp"]
        print(f"[stage5] Loaded cached teacher targets ({len(targets)} train, {len(val_targets)} val)", flush=True)
    else:
        all_train = load_jsonl(args.train_file)
        qad_rows = select_qad_train_rows(all_train, target_n=args.n_train, seed=args.seed)
        del all_train
        all_val = load_jsonl(args.val_file)
        val_monitor_rows = select_qad_train_rows(all_val, target_n=160, seed=args.seed + 99)
        del all_val

        all_targets, pad_id, temp = precompute_bf16_teacher_targets(
            str(src_dir), qad_rows + val_monitor_rows, device, max_len=args.max_len, token_budget=8192
        )
        targets = all_targets[: len(qad_rows)]
        val_targets = all_targets[len(qad_rows) :]
        del qad_rows, val_monitor_rows
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"targets": targets, "val_targets": val_targets, "pad_id": pad_id, "temp": temp}, cache_path)
        print(f"[stage5] Cached teacher targets to {cache_path}", flush=True)

    # 2. Load SmoothQuant-folded BF16 state + calibrated input_scales from Stage 4
    folded = torch.load(args.folded_state, map_location="cpu", weights_only=False)
    quant_names: list[str] = folded["quant_names"]
    init_input_scales: dict[str, float] = folded["input_scales"]
    exclude_set = set(folded["exclude_layers"])

    sys.path.insert(0, str(src_dir))
    from glide.model import Glide, left_pad, attention_masks, position_ids
    from glide.prompt import options_for

    glide = Glide.from_pretrained(str(src_dir), device=str(device), dtype=torch.bfloat16, vision=False)
    net = glide.network
    net.backbone.load_state_dict(folded["backbone_sd"], strict=True)

    # Freeze everything first
    for param in net.parameters():
        param.requires_grad_(False)

    n_swapped = swap_to_qad_nvfp4(net.backbone, quant_names, init_input_scales, rank=args.rank)
    trainable_params = [param for param in net.parameters() if param.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"[stage5] Swapped {n_swapped} QADNVFP4Linear modules (r={args.rank}, {n_trainable/1e6:.2f}M trainable params)", flush=True)

    # Enable full gradient checkpointing so peak VRAM stays ~7 GiB
    net.backbone.enable_input_require_grads()
    net.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    net.train()

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    warmup = max(15, int(args.steps * 0.08))

    def lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = min(1.0, float(step - warmup) / float(max(1, args.steps - warmup)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_mult)
    freeze_step = int(args.steps * 0.80)

    # 3. Helper to evaluate held-out val monitor KL & flips under STE NVFP4
    @torch.no_grad()
    def eval_val_monitor():
        net.eval()
        kls, flips, mses = [], [], []
        v_batches = make_packed_batches(val_targets, 8192, 16, random.Random(0))
        for mb in v_batches:
            items = [val_targets[k] for k in mb]
            x, mask = left_pad([it["input_ids"] for it in items], pad_id, device)
            amask = attention_masks(mask)
            pos = position_ids(mask)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_last = net.backbone(input_ids=x, attention_mask=amask, position_ids=pos, use_cache=False).last_hidden_state[:, -1]
                logits = net.readout(h_last)
            for ri, it in enumerate(items):
                n_opts = it["n_opts"]
                z = logits[ri, :n_opts].float() / temp
                p = F.softmax(z, dim=-1).clamp(min=1e-12)
                q = it["p_ref"].to(device=device, dtype=torch.float32).clamp(min=1e-12)
                q = q / q.sum()
                kls.append(float((q * torch.log(q / p)).sum().item()))
                flips.append(int(torch.argmax(p).item() != torch.argmax(q).item()))
                mses.append(float(F.mse_loss(h_last[ri].float(), it["h_ref"].to(device=device, dtype=torch.float32)).item()))
        net.train()
        return sum(kls) / len(kls), 100.0 * sum(flips) / len(flips), sum(mses) / len(mses)

    best_val_kl, best_val_flip, best_val_mse = eval_val_monitor()
    best_lora_state = {n: p.detach().cpu().clone() for n, p in net.named_parameters() if p.requires_grad}
    print(f"[stage5] Step   0 val monitor (PTQ init): kl={best_val_kl:.6f} flip={best_val_flip:.2f}% h_mse={best_val_mse:.5f}", flush=True)

    # 4. QAD Training Loop
    batches = make_packed_batches(targets, args.max_batch_tokens, args.max_micro, rng)
    b_ptr = 0
    step = 0
    log_loss = log_kl = log_mse = 0.0
    log_n = 0
    t_train = time.time()

    while step < args.steps:
        optimizer.zero_grad(set_to_none=True)
        # Collect grad_accum micro-batches and normalize strictly per example
        acc_batches = []
        for _ in range(args.grad_accum):
            if b_ptr >= len(batches):
                batches = make_packed_batches(targets, args.max_batch_tokens, args.max_micro, rng)
                b_ptr = 0
            acc_batches.append(batches[b_ptr])
            b_ptr += 1

        step_examples = sum(len(b) for b in acc_batches)
        step_loss_val = 0.0
        step_kl_val = 0.0
        step_mse_val = 0.0

        for mb in acc_batches:
            items = [targets[k] for k in mb]
            x, mask = left_pad([it["input_ids"] for it in items], pad_id, device)
            amask = attention_masks(mask)
            pos = position_ids(mask)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_last = net.backbone(input_ids=x, attention_mask=amask, position_ids=pos, use_cache=False).last_hidden_state[:, -1]
                logits = net.readout(h_last)

            mb_loss = torch.zeros((), device=device, dtype=torch.float32)
            mb_kl = 0.0
            mb_mse = 0.0
            for ri, it in enumerate(items):
                n_opts = it["n_opts"]
                z = logits[ri, :n_opts].float() / temp
                log_p = F.log_softmax(z, dim=-1)
                p = log_p.exp()
                q = it["p_ref"].to(device=device, dtype=torch.float32).clamp(min=1e-8)
                q = q / q.sum()

                # DistiLLM Skew-KL
                alpha = args.skew_kl_alpha
                mix = (alpha * q + (1.0 - alpha) * p).clamp(min=1e-8)
                kl = (q * (torch.log(q) - torch.log(mix))).sum() / (1.0 - alpha)
                brier = torch.sum((p - q) ** 2)

                h_ref = it["h_ref"].to(device=device, dtype=torch.float32)
                h_mse = F.mse_loss(h_last[ri].float(), h_ref)

                ex_loss = kl + args.brier_weight * brier + args.hidden_mse_weight * h_mse
                mb_loss = mb_loss + ex_loss
                mb_kl += float(kl.item())
                mb_mse += float(h_mse.item())

            (mb_loss / float(step_examples)).backward()
            step_loss_val += float(mb_loss.item()) / float(step_examples)
            step_kl_val += mb_kl / float(step_examples)
            step_mse_val += mb_mse / float(step_examples)

        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 0.5).item())
        optimizer.step()
        scheduler.step()
        step += 1

        log_loss += step_loss_val
        log_kl += step_kl_val
        log_mse += step_mse_val
        log_n += 1

        if step % 20 == 0 or step == 1 or step == args.steps:
            lr_now = scheduler.get_last_lr()[0]
            peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
            print(
                f"[stage5] step {step:3d}/{args.steps} | loss={log_loss/log_n:.5f} kl={log_kl/log_n:.5f} "
                f"h_mse={log_mse/log_n:.5f} gnorm={gnorm:.3f} lr={lr_now:.2e} vram={peak_gib:.2f}GiB ({time.time()-t_train:.0f}s)",
                flush=True,
            )
            log_loss = log_kl = log_mse = 0.0
            log_n = 0

        if step % 50 == 0 or step == args.steps:
            v_kl, v_flip, v_mse = eval_val_monitor()
            tag = ""
            if v_kl < best_val_kl:
                best_val_kl = v_kl
                best_lora_state = {n: p.detach().cpu().clone() for n, p in net.named_parameters() if p.requires_grad}
                tag = " *NEW BEST*"
            print(f"[stage5] Step {step:3d} val monitor: kl={v_kl:.6f} flip={v_flip:.2f}% h_mse={v_mse:.5f}{tag}", flush=True)

    # Restore best-val-KL QAD weights before folding & export
    with torch.no_grad():
        for n, p in net.named_parameters():
            if n in best_lora_state:
                p.copy_(best_lora_state[n].to(device))
    print(f"[stage5] Restored best val-KL QAD state (best_val_kl={best_val_kl:.6f})", flush=True)

    # 4. Fold learned QAD deltas into exact FP32 weights, swap back to nn.Linear for exact post-QAD calib
    net.eval()
    net.backbone.gradient_checkpointing_disable()
    with torch.no_grad():
        for n in quant_names:
            parent = net.backbone
            parts = n.split(".")
            for p_name in parts[:-1]:
                parent = getattr(parent, p_name)
            qmod: QADNVFP4Linear = getattr(parent, parts[-1])
            w_final = qmod.effective_weight_fp32().to(torch.bfloat16)
            lin = nn.Linear(qmod.in_features, qmod.out_features, bias=False, device=device, dtype=torch.bfloat16)
            lin.weight.copy_(w_final)
            setattr(parent, parts[-1], lin)

    # 5. Re-measure exact post-QAD activation input_scale on calib_1024.jsonl
    from stage4_create_nvfp4 import collect_activation_stats
    calib_rows = load_jsonl(args.calib_file)
    cal_rendered = []
    for ex in calib_rows:
        q = ex["question"]
        opts = options_for(q)
        txt = glide.prompter.text(ex["state"], q, opts)
        ids = glide.tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) > 8192:
            half = 4096
            ids = ids[:half] + ids[-half:]
        cal_rendered.append({"input_ids": ids, "n_opts": len(opts)})
    _, post_amax = collect_activation_stats(net, cal_rendered, left_pad, pad_id, device, set(quant_names), token_budget=8192)
    final_input_scales = {n: max(AMAX_EPS, post_amax[n] / (E2M1_MAX * E4M3_MAX)) for n in quant_names}

    # Unify fused-group input_scales
    for li in range(len(net.backbone.layers)):
        if li in exclude_set:
            continue
        for grp in (
            (f"layers.{li}.linear_attn.in_proj_qkv", f"layers.{li}.linear_attn.in_proj_z"),
            (f"layers.{li}.self_attn.q_proj", f"layers.{li}.self_attn.k_proj", f"layers.{li}.self_attn.v_proj"),
            (f"layers.{li}.mlp.gate_proj", f"layers.{li}.mlp.up_proj"),
        ):
            present = [g for g in grp if g in final_input_scales]
            if len(present) > 1:
                shared = max(final_input_scales[g] for g in present)
                for g in present:
                    final_input_scales[g] = shared

    backbone_sd = {k: v.detach().cpu() for k, v in net.backbone.state_dict().items()}
    manifest = export_modelopt_nvfp4(
        src_dir=src_dir,
        out_dir=out_dir,
        backbone_sd=backbone_sd,
        quant_names=quant_names,
        input_scales=final_input_scales,
        exclude_layers=exclude_set,
        extra_manifest={
            "method": "NVFP4_QAD",
            "qad_steps": args.steps,
            "qad_n_train": args.n_train,
            "qad_rank": args.rank,
            "qad_lr": args.lr,
            "qad_loss": f"SkewKL({args.skew_kl_alpha}) + {args.brier_weight}*Brier + {args.hidden_mse_weight}*HiddenMSE",
            "total_elapsed_s": round(time.time() - t0, 1),
        },
    )
    print("[stage5] NVFP4-QAD export manifest:", json.dumps(manifest, indent=2), flush=True)

    # 6. Verify real stock Glide reload
    del glide, net, backbone_sd, optimizer
    torch.cuda.empty_cache()

    for mod_k in list(sys.modules):
        if mod_k == "glide" or mod_k.startswith("glide."):
            del sys.modules[mod_k]
    sys.path.insert(0, str(out_dir))
    from glide.model import Glide as ReloadGlide

    g = ReloadGlide.from_pretrained(str(out_dir), device="cuda:0", dtype=torch.bfloat16, vision=False)
    assert g.quantization == "nvfp4"
    res = g.decide(
        state="Page topic: billing-core\nNew memory: Quartz returned HTTP 503 on nightly invoices.\nPage: billing-core (codename Quartz) runs nightly invoices.",
        questions={
            "impact": {
                "type": "choice",
                "instructions": "Does the new memory affect this page?",
                "criteria": {"yes": "Yes", "no": "No"},
            }
        },
    )
    alloc_gib = round(torch.cuda.memory_allocated() / (1024**3), 3)
    print(f"[stage5] Verified NVFP4-QAD reload OK! modules={len(g.quantized_modules)}, alloc_gib={alloc_gib}, smoke={res['answers']}", flush=True)


if __name__ == "__main__":
    main()
