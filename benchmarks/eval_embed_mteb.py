"""Run MTEB-based Hindsight Embedding benchmark columns (1-5 of 12) on harrier-oss-v1-0.6b-hindsight-v1:
1. NanoBEIR (nDCG@10, 13 tasks)
2. Belebele, Portuguese (nDCG@10, por_Latn-por_Latn)
3. Belebele, Traditional Chinese (nDCG@10, zho_Hant-zho_Hant)
4. MIRACL (nDCG@10, 7 languages: de, en, es, fr, ja, ko, zh via MIRACLRetrievalHardNegatives)
5. MTEB English v2 retrieval (nDCG@10, 10 tasks)

Evaluated strictly UNPREFIXED (matching Hindsight TEI / hs-embed-1 protocol).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import mteb
import torch
from sentence_transformers import SentenceTransformer


def extract_main_score(task_res: Any, subset: str | None = None) -> float | None:
    scores = task_res.scores
    # Check preferred splits first, then fall back to any split (e.g. NanoBEIR uses "train")
    ordered_splits = [s for s in ("test", "dev", "validation") if s in scores] + [
        s for s in scores if s not in ("test", "dev", "validation")
    ]
    for split_name in ordered_splits:
        entries = scores.get(split_name) or []
        if not entries:
            continue
        if subset is not None:
            for e in entries:
                if e.get("hf_subset") == subset:
                    return float(e.get("ndcg_at_10", e.get("main_score")))
        else:
            vals = [float(e.get("ndcg_at_10", e.get("main_score"))) for e in entries if e.get("main_score") is not None]
            if vals:
                return sum(vals) / len(vals)
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cache = mteb.ResultCache(cache_path=str(out_path.parent / "mteb_cache"))

    print(f"[embed-mteb] Loading {args.model_dir} on {args.device} (unprefixed)...", flush=True)
    model = SentenceTransformer(
        args.model_dir,
        device=args.device,
        model_kwargs={"dtype": torch.bfloat16},
    )
    # Enforce prompt-free encoding (exact Hindsight TEI default)
    model.default_prompt_name = None
    model.max_seq_length = 8192

    results: dict[str, Any] = {"model": args.model_dir, "mode": "unprefixed"}

    def save() -> None:
        with open(out_path, "w") as fh:
            json.dump(results, fh, indent=2)

    # 1. NanoBEIR (13 tasks)
    t0 = time.time()
    print("[embed-mteb] Running NanoBEIR (13 tasks)...", flush=True)
    nb_tasks = list(mteb.get_benchmark("NanoBEIR").tasks)
    nb_res = mteb.evaluate(model, tasks=nb_tasks, encode_kwargs={"batch_size": args.batch_size}, cache=cache, show_progress_bar=False)
    nb_scores = {tr.task_name: round(100.0 * extract_main_score(tr), 2) for tr in nb_res.task_results}
    results["nanobeir"] = round(sum(nb_scores.values()) / len(nb_scores), 1)
    results["nanobeir_detail"] = nb_scores
    print(f"  -> NanoBEIR={results['nanobeir']:.1f} ({time.time()-t0:.0f}s)", flush=True)
    save()

    # 2 & 3. Belebele Portuguese + Traditional Chinese
    t0 = time.time()
    print("[embed-mteb] Running BelebeleRetrieval (por_Latn-por_Latn & zho_Hant-zho_Hant)...", flush=True)
    bel_task = mteb.get_task("BelebeleRetrieval", hf_subsets=["por_Latn-por_Latn", "zho_Hant-zho_Hant"])
    bel_res = mteb.evaluate(model, tasks=[bel_task], encode_kwargs={"batch_size": args.batch_size}, cache=cache, show_progress_bar=False)
    tr = bel_res.task_results[0]
    pt_sc = extract_main_score(tr, subset="por_Latn-por_Latn")
    zh_sc = extract_main_score(tr, subset="zho_Hant-zho_Hant")
    results["belebele_pt"] = round(100.0 * pt_sc, 1) if pt_sc is not None else None
    results["belebele_zh_hant"] = round(100.0 * zh_sc, 1) if zh_sc is not None else None
    print(f"  -> Belebele PT={results['belebele_pt']}, ZH-TW={results['belebele_zh_hant']} ({time.time()-t0:.0f}s)", flush=True)
    save()

    # 4. MIRACL (7 Hindsight languages: de, en, es, fr, ja, ko, zh)
    t0 = time.time()
    langs7 = ["de", "en", "es", "fr", "ja", "ko", "zh"]
    print(f"[embed-mteb] Running MIRACLRetrievalHardNegatives ({langs7})...", flush=True)
    mir_task = mteb.get_task("MIRACLRetrievalHardNegatives", hf_subsets=langs7)
    mir_res = mteb.evaluate(model, tasks=[mir_task], encode_kwargs={"batch_size": args.batch_size}, cache=cache, show_progress_bar=False)
    mtr = mir_res.task_results[0]
    mir_detail = {}
    for l in langs7:
        v = extract_main_score(mtr, subset=l)
        if v is not None:
            mir_detail[l] = round(100.0 * v, 2)
    results["miracl"] = round(sum(mir_detail.values()) / max(1, len(mir_detail)), 1)
    results["miracl_detail"] = mir_detail
    print(f"  -> MIRACL (7 langs)={results['miracl']} detail={mir_detail} ({time.time()-t0:.0f}s)", flush=True)
    save()

    # 5. MTEB English v2 Retrieval (10 tasks)
    t0 = time.time()
    print("[embed-mteb] Running MTEB(eng, v2) Retrieval (10 tasks)...", flush=True)
    eng_tasks = [t for t in mteb.get_benchmark("MTEB(eng, v2)").tasks if t.metadata.type == "Retrieval"]
    eng_scores = {}
    for et in eng_tasks:
        t1 = time.time()
        er = mteb.evaluate(model, tasks=[et], encode_kwargs={"batch_size": args.batch_size}, cache=cache, show_progress_bar=False)
        sc = extract_main_score(er.task_results[0])
        if sc is not None:
            eng_scores[et.metadata.name] = round(100.0 * sc, 2)
            print(f"    {et.metadata.name}: {eng_scores[et.metadata.name]} ({time.time()-t1:.0f}s)", flush=True)
            results["mteb_eng_v2_retrieval_detail"] = eng_scores
            results["mteb_eng_v2_retrieval"] = round(sum(eng_scores.values()) / len(eng_scores), 1)
            save()
    print(f"  -> MTEB English v2 Retrieval={results['mteb_eng_v2_retrieval']} ({time.time()-t0:.0f}s)", flush=True)
    print("\n=== EMBED MTEB (COLS 1-5) COMPLETE ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
