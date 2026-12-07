"""Merge one or more trained GLiDE-2B LoRA/rsLoRA/DoRA adapters into a standalone GLiDE checkpoint.

Single unified path:
- Extracts exact float32 weight deltas per adapter (`Glide.from_pretrained(..., dtype=torch.float32)`)
  so soup averaging and WiSE-FT scaling never suffer double bf16 rounding.
- Copies all non-weight base files (`config.json`, `decision_config.json`, `readout.safetensors`,
  tokenizer, `glide/`, `LICENSE`, `NOTICE`, `licenses/`, `assets/`, etc.) unchanged, while skipping
  `.cache/`, `__pycache__/`, and the base `README.md` (write your own model card before publishing).
- Patches only the exact tensors touched by the adapter(s) inside the base safetensors shard(s),
  leaving every untouched tensor (including any vision tower or fp32 parameters) byte-identical with
  its original key, dtype, and `{"format": "pt"}` metadata.
- Logs bf16 grid-snap diagnostics (`erased_frac`, `rel_l2_err`) and supports optional unbiased
  stochastic rounding (`--rounding stochastic`).
- Optionally runs the full `train_glide_lora.evaluate()` verification on the reloaded checkpoint.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from safetensors import safe_open
from safetensors.torch import save_file


def sr_bf16(x: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """Unbiased stochastic rounding from float32 -> bfloat16 (weights are finite, no inf/overflow)."""
    x32 = x.to(torch.float32).contiguous()
    noise = torch.randint(0, 1 << 16, x32.shape, dtype=torch.int32, device=x32.device, generator=gen)
    rounded = (x32.view(torch.int32) + noise) & (-65536)
    return rounded.view(torch.float32).to(torch.bfloat16)


def snap_stats(w_orig: torch.Tensor, scaled_delta: torch.Tensor, stored: torch.Tensor) -> tuple[float, float]:
    """Return (fraction of nonzero delta entries erased by cast, relative L2 error of stored delta)."""
    w32 = w_orig.float()
    kept = stored.float() - w32
    d_norm = scaled_delta.norm().item()
    erased = (kept == 0).float().mean().item()
    rel_err = ((kept - scaled_delta).norm().item() / d_norm) if d_norm > 0 else 0.0
    return erased, rel_err


def extract_adapter_deltas_fp32(
    base_dir: Path,
    adapter_dir: str,
    device: str,
    glide_cls: type,
) -> dict[str, torch.Tensor]:
    """Extract exact float32 ΔW = W_merged - W_base for every backbone tensor touched by the adapter."""
    g = glide_cls.from_pretrained(str(base_dir), device=device, dtype=torch.float32, vision=False)
    base_sd = {
        k: v.detach().to("cpu", dtype=torch.float32, copy=True)
        for k, v in g.network.backbone.state_dict().items()
        if v.is_floating_point() and not (k.endswith(".inv_freq") or k.endswith(".original_inv_freq"))
    }
    merged_bb = PeftModel.from_pretrained(g.network.backbone, adapter_dir).merge_and_unload()
    merged_sd = merged_bb.state_dict()
    deltas: dict[str, torch.Tensor] = {}
    for k, b_t in base_sd.items():
        m_t = merged_sd[k].detach().to("cpu", dtype=torch.float32)
        if not torch.equal(m_t, b_t):
            deltas[k] = m_t - b_t
    del g, merged_bb, merged_sd, base_sd
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return deltas


def main() -> None:
    p = argparse.ArgumentParser(description="Merge GLiDE-2B LoRA/rsLoRA/DoRA adapter(s) into a drop-in GLiDE directory")
    p.add_argument("--base-model-dir", required=True, help="Path to local base fastino/GLiDE-2B directory")
    p.add_argument("--adapter-dir", default=None, help="Single adapter directory")
    p.add_argument("--adapter-dirs", nargs="+", default=None, help="Multiple adapter directories for checkpoint souping")
    p.add_argument("--adapter-weights", nargs="+", type=float, default=None, help="Optional per-adapter soup weights")
    p.add_argument("--wise-alpha", type=float, default=1.0, help="WiSE-FT base interpolation alpha (W = W_base + alpha * ΔW)")
    p.add_argument("--rounding", choices=["nearest", "stochastic"], default="nearest", help="Final bf16 rounding mode")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for stochastic bf16 rounding")
    p.add_argument("--output-dir", required=True, help="Destination directory for merged GLiDE checkpoint")
    p.add_argument("--device", default="cuda:0", help="Device used for fp32 adapter delta extraction and optional eval")
    p.add_argument("--verify-val-file", default=None, help="Optional val.jsonl to evaluate reloaded merged model via train_glide_lora.evaluate()")
    p.add_argument("--verify-max-len", type=int, default=6144, help="max_len passed to evaluate() when --verify-val-file is set")
    p.add_argument("--verify-out-json", default=None, help="Optional path to save full verification eval metrics JSON")
    args = p.parse_args()

    adapters: list[str] = []
    if args.adapter_dirs:
        adapters.extend(args.adapter_dirs)
    elif args.adapter_dir:
        adapters.append(args.adapter_dir)
    else:
        p.error("Provide either --adapter-dir or --adapter-dirs")

    if args.adapter_weights is not None:
        if len(args.adapter_weights) != len(adapters):
            p.error("--adapter-weights length must match number of adapters")
        raw_weights = list(args.adapter_weights)
    else:
        raw_weights = [1.0] * len(adapters)
    w_sum = sum(raw_weights)
    norm_weights = [w / w_sum for w in raw_weights]

    base_dir = Path(args.base_model_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(base_dir))
    from glide.model import Glide, LM_PREFIX

    # 1. Stream exact fp32 deltas one adapter at a time (keeps RAM bounded)
    t0 = time.time()
    print(
        f"[merge] Streaming fp32 soup over {len(adapters)} adapter(s) "
        f"(weights={[round(w, 4) for w in norm_weights]}, wise_alpha={args.wise_alpha}, rounding={args.rounding})",
        flush=True,
    )
    comb: dict[str, torch.Tensor] = {}
    for idx, (wi, adir) in enumerate(zip(norm_weights, adapters)):
        print(f"[merge] ({idx + 1}/{len(adapters)}) Extracting exact fp32 deltas from {adir} (w={wi:.4f})...", flush=True)
        d_map = extract_adapter_deltas_fp32(base_dir, adir, args.device, Glide)
        print(f"  -> {len(d_map)} modified backbone tensors", flush=True)
        for k, d_t in d_map.items():
            if k in comb:
                comb[k].add_(d_t, alpha=wi)
            else:
                comb[k] = d_t.mul(wi)
        del d_map

    if not comb:
        raise RuntimeError("No modified backbone tensors found — check adapter paths!")

    # 2. Copy all non-weight base files verbatim (skipping base README.md, caches, and weight shards)
    shutil.copytree(
        base_dir,
        out_dir,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("model*.safetensors", "README.md", ".cache", "__pycache__", "*.pyc"),
    )

    # 3. Patch only touched tensors in each original safetensors shard, preserving exact layout/dtypes/metadata
    idx_path = base_dir / "model.safetensors.index.json"
    if idx_path.exists():
        weight_map = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        shards = sorted(set(weight_map.values()))
    else:
        shards = [p_sh.name for p_sh in sorted(base_dir.glob("model*.safetensors"))]
        if not shards:
            raise FileNotFoundError(f"No model*.safetensors found in {base_dir}")

    gen = torch.Generator(device="cpu").manual_seed(args.seed) if args.rounding == "stochastic" else None
    applied: set[str] = set()
    snap_erased_list: list[float] = []
    snap_rel_err_list: list[float] = []
    tot_d_sq = 0.0
    tot_err_sq = 0.0
    tot_elems = 0
    tot_erased_elems = 0

    for shard in shards:
        with safe_open(str(base_dir / shard), framework="pt", device="cpu") as f:
            meta = f.metadata() or {"format": "pt"}
            if "format" not in meta:
                meta["format"] = "pt"
            out_tensors: dict[str, torch.Tensor] = {}
            for k in f.keys():
                t = f.get_tensor(k)
                bk = k.removeprefix(LM_PREFIX) if k.startswith(LM_PREFIX) else None
                if bk is not None and bk in comb:
                    scaled_d = comb[bk] * float(args.wise_alpha)
                    updated_f32 = t.float() + scaled_d
                    if t.dtype == torch.bfloat16 and args.rounding == "stochastic":
                        new_t = sr_bf16(updated_f32, gen=gen).contiguous()
                    else:
                        new_t = updated_f32.to(t.dtype).contiguous()

                    # Accumulate exact grid-snap diagnostics
                    kept_d = new_t.float() - t.float()
                    tot_d_sq += float((scaled_d ** 2).sum().item())
                    tot_err_sq += float(((kept_d - scaled_d) ** 2).sum().item())
                    tot_elems += scaled_d.numel()
                    tot_erased_elems += int((kept_d == 0).sum().item())
                    er, re = snap_stats(t, scaled_d, new_t)
                    snap_erased_list.append(er)
                    snap_rel_err_list.append(re)

                    out_tensors[k] = new_t
                    applied.add(bk)
                else:
                    out_tensors[k] = t

        save_file(out_tensors, str(out_dir / shard), metadata=meta)
        print(f"[merge] Wrote {out_dir / shard} ({len(out_tensors)} tensors, metadata={meta})", flush=True)

    assert applied == set(comb), f"Deltas not written to shard(s): {sorted(set(comb) - applied)[:5]}"

    global_erased = tot_erased_elems / max(1, tot_elems)
    global_rel_err = (tot_err_sq ** 0.5) / max(1e-12, tot_d_sq ** 0.5)
    mean_tensor_erased = sum(snap_erased_list) / max(1, len(snap_erased_list))
    mean_tensor_rel_err = sum(snap_rel_err_list) / max(1, len(snap_rel_err_list))
    print(
        f"[merge] Patched {len(applied)} tensors in {time.time() - t0:.1f}s | "
        f"bf16 snap: erased={100.0 * global_erased:.2f}% (tensor_avg={100.0 * mean_tensor_erased:.2f}%), "
        f"rel_L2_err={100.0 * global_rel_err:.2f}% (tensor_avg={100.0 * mean_tensor_rel_err:.2f}%)",
        flush=True,
    )

    # Save merge provenance manifest (useful for model card & reproducibility)
    manifest = {
        "base_model_dir": str(base_dir),
        "adapters": adapters,
        "weights": norm_weights,
        "wise_alpha": args.wise_alpha,
        "rounding": args.rounding,
        "patched_tensors": len(applied),
        "snap_erased_frac": round(global_erased, 6),
        "snap_rel_l2_err": round(global_rel_err, 6),
    }
    (out_dir / "merge_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    del comb
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Optional full validation verification using train_glide_lora.evaluate() on the reloaded checkpoint
    if args.verify_val_file:
        script_dir = str(Path(__file__).resolve().parent)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        from glide.model import left_pad
        from glide.prompt import options_for
        from train_glide_lora import evaluate, load_jsonl

        print(f"[verify] Reloading {out_dir} in bf16 and evaluating on {args.verify_val_file}...", flush=True)
        t_ev = time.time()
        g_rel = Glide.from_pretrained(str(out_dir), device=args.device, dtype=torch.bfloat16, vision=False)
        val_rows = load_jsonl(args.verify_val_file)
        metrics = evaluate(
            g_rel.network,
            val_rows,
            g_rel.prompter,
            g_rel.tokenizer,
            options_for,
            left_pad,
            g_rel.pad_id,
            args.verify_max_len,
            torch.device(args.device),
            g_rel.temperature,
        )
        t_rep = metrics.get("tasks", {}).get("replay_general", {})
        print(
            f"[verify ({time.time() - t_ev:.1f}s)] overall_acc={metrics['overall_acc']} macro_acc={metrics['macro_acc']} "
            f"ece={metrics['ece']} brier={metrics['brier']} "
            f"catch={metrics['impact_catch_recall']} skip={metrics['impact_skip_specificity']} "
            f"replay_kl={t_rep.get('kl')}",
            flush=True,
        )
        if args.verify_out_json:
            Path(args.verify_out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.verify_out_json).write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        del g_rel
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"[merge] SUCCESS! Drop-in merged GLiDE-2B ready at {out_dir}", flush=True)


if __name__ == "__main__":
    main()
