"""Merge trained Harrier-0.6B LoRA adapter into a drop-in TEI / SentenceTransformers checkpoint."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model-dir", required=True)
    p.add_argument("--adapter-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    base_dir = Path(args.base_model_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[merge-harrier] Loading base Harrier from {base_dir}...", flush=True)
    base_model = AutoModel.from_pretrained(str(base_dir), dtype=torch.bfloat16).to(args.device)
    tok = AutoTokenizer.from_pretrained(str(base_dir))
    peft_model = PeftModel.from_pretrained(base_model, args.adapter_dir).eval()

    test_texts = [
        "What caused error ERR-4821 in ledger-sync?",
        "During the March 2026 rollout of ledger-sync, workers logged ERR-4821 due to TLS mismatch.",
        "During the March 2026 rollout of ledger-sync, workers logged ERR-4827 due to clock skew.",
        "Find the note mentioning Przybylski.",
        "Meeting note: Elena Przybylski approved extending the retention window to 180 days.",
    ]

    with torch.no_grad():
        inp = tok(test_texts, padding=True, truncation=True, return_tensors="pt").to(args.device)
        h = peft_model(**inp).last_hidden_state
        lens = inp["attention_mask"].sum(dim=1) - 1
        ref_emb = F.normalize(h[torch.arange(h.size(0), device=h.device), lens].float(), p=2, dim=-1).cpu()

    print("[merge-harrier] Merging LoRA adapter into base Qwen3Model...", flush=True)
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
    rel_emb = st.encode(test_texts, normalize_embeddings=True, convert_to_tensor=True).float().cpu()
    cos_parity = F.cosine_similarity(ref_emb, rel_emb).tolist()
    min_cos = min(cos_parity)
    print(f"[merge-harrier] Cosine parity (pre-merge LoRA vs reloaded SentenceTransformer): {cos_parity}", flush=True)
    assert min_cos > 0.999, f"Merged checkpoint diverged! min_cos={min_cos}"

    sim_err_pos = float((rel_emb[0] * rel_emb[1]).sum())
    sim_err_neg = float((rel_emb[0] * rel_emb[2]).sum())
    sim_sur_pos = float((rel_emb[3] * rel_emb[4]).sum())
    print(
        f"[merge-harrier] Sanity sims: err_pos={sim_err_pos:.4f} vs err_1char_neg={sim_err_neg:.4f} "
        f"(margin={sim_err_pos - sim_err_neg:+.4f}), surname_pos={sim_sur_pos:.4f}",
        flush=True,
    )
    print(f"[merge-harrier] SUCCESS! Drop-in TEI checkpoint ready at {out_dir}", flush=True)


if __name__ == "__main__":
    main()
