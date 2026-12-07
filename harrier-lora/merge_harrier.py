"""Merge trained Harrier-0.6B LoRA adapter into a drop-in TEI / SentenceTransformers checkpoint.

Supports:
- WiSE-FT weight-space interpolation via --merge-alpha (W = W_base + alpha * DeltaW)
- Pre-merge PEFT vs reloaded SentenceTransformer cosine parity assertion
- Optional live TEI 1.9.4 vs SentenceTransformer parity & truncation check via --tei-url
"""
from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer


def scale_lora_adapters(peft_model: Any, merge_alpha: float) -> int:
    """Scale PEFT LoRA adapter scaling factors in-place for exact WiSE-FT (W_base + alpha * DeltaW)."""
    if abs(merge_alpha - 1.0) < 1e-9:
        return 0
    scaled_modules = 0
    for module in peft_model.modules():
        scaling = getattr(module, "scaling", None)
        if isinstance(scaling, dict) and scaling:
            for key in list(scaling.keys()):
                scaling[key] = float(scaling[key]) * merge_alpha
            scaled_modules += 1
    return scaled_modules


def verify_tei_parity(
    tei_url: str,
    texts: list[str],
    st_emb: torch.Tensor,
) -> dict[str, Any]:
    """Compare live TEI /embed output against SentenceTransformer embeddings."""
    base = tei_url.rstrip("/")
    info: dict[str, Any] = {}
    try:
        with urllib.request.urlopen(f"{base}/info", timeout=10) as resp:
            info = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print(f"[merge-harrier] Warning: could not fetch {base}/info: {exc}", flush=True)

    payload = json.dumps({"inputs": texts, "normalize": True, "truncate": True}).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        tei_vecs = json.loads(resp.read().decode("utf-8"))

    tei_emb = F.normalize(torch.tensor(tei_vecs, dtype=torch.float32), p=2, dim=-1)
    cos_parity = F.cosine_similarity(st_emb.float().cpu(), tei_emb).tolist()
    min_cos = min(cos_parity)
    print(
        f"[merge-harrier] TEI parity ({base}, max_input_length={info.get('max_input_length')}): "
        f"min_cos={min_cos:.6f}, all={[round(x, 6) for x in cos_parity]}",
        flush=True,
    )
    assert min_cos > 0.995, f"TEI vs SentenceTransformer diverged! min_cos={min_cos}"
    return {
        "tei_url": base,
        "tei_info": {
            k: info.get(k)
            for k in ("model_id", "model_dtype", "max_input_length", "max_batch_tokens", "max_client_batch_size", "version")
            if k in info
        },
        "min_cos_parity": round(float(min_cos), 6),
        "cos_parity": [round(float(x), 6) for x in cos_parity],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model-dir", required=True)
    p.add_argument("--adapter-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--merge-alpha",
        type=float,
        default=1.0,
        help="WiSE-FT merge weight: W = W_base + alpha * DeltaW (default 1.0 = full LoRA; e.g. 0.4, 0.6, 0.8)",
    )
    p.add_argument(
        "--tei-url",
        default=None,
        help="Optional live TEI base URL (e.g. http://127.0.0.1:8002) serving this checkpoint to verify TEI parity",
    )
    args = p.parse_args()

    base_dir = Path(args.base_model_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[merge-harrier] Loading base Harrier from {base_dir}...", flush=True)
    base_model = AutoModel.from_pretrained(str(base_dir), dtype=torch.bfloat16).to(args.device)
    tok = AutoTokenizer.from_pretrained(str(base_dir))
    peft_model = PeftModel.from_pretrained(base_model, args.adapter_dir).eval()

    if abs(args.merge_alpha - 1.0) >= 1e-9:
        n_scaled = scale_lora_adapters(peft_model, args.merge_alpha)
        print(f"[merge-harrier] Applied WiSE-FT merge_alpha={args.merge_alpha} across {n_scaled} LoRA modules.", flush=True)

    # Include short operational probes, a bare title, AND long-context documents (~2K and ~6K tokens)
    # so both pre-merge LoRA parity and live TEI parity verify long-context RoPE & truncation behavior.
    filler_para = (
        "Quarterly infrastructure review note: regional gateway nodes processed steady webhook traffic "
        "with p99 latency under 42ms while automated snapshot verification completed across all replicas. "
    )
    long_2k_doc = (
        "Background archive log:\n"
        + (filler_para * 35)
        + "\nKey finding: Vault override token for Boreal-19 is 774219.\n"
        + (filler_para * 35)
    )
    long_6k_doc = (
        "Extended multi-session audit transcript:\n"
        + (filler_para * 105)
        + "\nKey finding: Primary settlement failover moved to Frankfurt on 2026-09-14.\n"
        + (filler_para * 105)
    )

    test_texts = [
        "What caused error ERR-4821 in ledger-sync?",
        "During the March 2026 rollout of ledger-sync, workers logged ERR-4821 due to TLS mismatch.",
        "During the March 2026 rollout of ledger-sync, workers logged ERR-4827 due to clock skew.",
        "Find the note mentioning Przybylski.",
        "Meeting note: Elena Przybylski approved extending the retention window to 180 days.",
        "Attention Is All You Need",
        long_2k_doc,
        long_6k_doc,
    ]
    test_labels = ["err_q", "err_pos", "err_neg", "sur_q", "sur_pos", "bare_title", "long_2k", "long_6k"]

    with torch.no_grad():
        inp = tok(test_texts, padding=True, truncation=True, max_length=8192, return_tensors="pt").to(args.device)
        tok_lens = inp["attention_mask"].sum(dim=1).tolist()
        h = peft_model(**inp).last_hidden_state
        lens = inp["attention_mask"].sum(dim=1) - 1
        ref_emb = F.normalize(h[torch.arange(h.size(0), device=h.device), lens].float(), p=2, dim=-1).cpu()
    print(f"[merge-harrier] Test token lengths: {dict(zip(test_labels, tok_lens))}", flush=True)

    print(f"[merge-harrier] Merging LoRA adapter (alpha={args.merge_alpha}) into base Qwen3Model...", flush=True)
    merged = peft_model.merge_and_unload()
    merged.to("cpu", dtype=torch.bfloat16)
    merged.save_pretrained(str(out_dir), safe_serialization=True)

    # Copy SentenceTransformers + TEI metadata files unchanged
    for fn in [
        "config_sentence_transformers.json",
        "modules.json",
        "chat_template.jinja",
        "added_tokens.json",
        "merges.txt",
        "vocab.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "mteb_v2_eval_prompts.json",
        "README.md",
    ]:
        src = base_dir / fn
        if src.exists():
            shutil.copy2(src, out_dir / fn)

    pool_src = base_dir / "1_Pooling"
    pool_dst = out_dir / "1_Pooling"
    if pool_src.exists():
        if pool_dst.exists():
            shutil.rmtree(pool_dst)
        shutil.copytree(pool_src, pool_dst)

    del peft_model, merged, base_model
    torch.cuda.empty_cache()

    print(f"[merge-harrier] Verifying clean reload via SentenceTransformer({out_dir})...", flush=True)
    st = SentenceTransformer(str(out_dir), device=args.device, model_kwargs={"dtype": torch.bfloat16})
    st.default_prompt_name = None
    st.max_seq_length = 8192
    rel_emb = st.encode(test_texts, batch_size=2, normalize_embeddings=True, convert_to_tensor=True).float().cpu()
    cos_parity = F.cosine_similarity(ref_emb, rel_emb).tolist()
    min_cos = min(cos_parity)
    print(
        f"[merge-harrier] Cosine parity (pre-merge LoRA vs reloaded SentenceTransformer): "
        f"{dict(zip(test_labels, [round(x, 6) for x in cos_parity]))}",
        flush=True,
    )
    assert min_cos > 0.999, f"Merged checkpoint diverged! min_cos={min_cos}"

    sim_err_pos = float((rel_emb[0] * rel_emb[1]).sum())
    sim_err_neg = float((rel_emb[0] * rel_emb[2]).sum())
    sim_sur_pos = float((rel_emb[3] * rel_emb[4]).sum())
    print(
        f"[merge-harrier] Sanity sims: err_pos={sim_err_pos:.4f} vs err_1char_neg={sim_err_neg:.4f} "
        f"(margin={sim_err_pos - sim_err_neg:+.4f}), surname_pos={sim_sur_pos:.4f}",
        flush=True,
    )

    meta: dict[str, Any] = {
        "base_model_dir": str(base_dir),
        "adapter_dir": str(Path(args.adapter_dir).resolve()),
        "merge_alpha": args.merge_alpha,
        "min_st_cos_parity": round(float(min_cos), 6),
    }
    if args.tei_url:
        meta["tei_parity"] = verify_tei_parity(args.tei_url, test_texts, rel_emb)

    with open(out_dir / "merge_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    print(f"[merge-harrier] SUCCESS! Drop-in TEI checkpoint ready at {out_dir}", flush=True)


if __name__ == "__main__":
    main()
