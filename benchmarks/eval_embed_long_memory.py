"""Run Long-Context & Memory Embedding benchmark columns (6-12 of 12) on harrier-oss-v1-0.6b-hindsight-v1:
6. LongEmbed, long documents (nDCG@10: NarrativeQA, QMSum, SummScreenFD, 2WikiMultihopQA at 32K)
7. LongEmbed, needle and passkey (nDCG@1: Needle & Passkey, 256 to 32,768 tokens)
8. BEAM 100K, Hindsight-sized chunks (Recall@10, 3,000-char chunks)
9. BEAM 1M (Recall@10, turn-level evidence turns in top 10)
10. BEAM 1M, Hindsight-sized chunks (Recall@10, 3,000-char chunks)
11. LMEB (nDCG@10 across all dataset families in KaLM-Embedding/LMEB)

Evaluated strictly UNPREFIXED (matching Hindsight TEI / hs-embed-1 protocol).
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import mteb
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer


def extract_metric(task_res: Any, metric_key: str = "ndcg_at_10") -> float | None:
    scores = task_res.scores
    vals = []
    for split_name, entries in scores.items():
        if not entries:
            continue
        for e in entries:
            v = e.get(metric_key, e.get("main_score"))
            if v is not None:
                vals.append(float(v))
    return (sum(vals) / len(vals)) if vals else None


@torch.no_grad()
def encode_texts_fast(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    max_len: int = 8192,
) -> np.ndarray:
    """Length-sorted adaptive-batch encoding (exact Harrier last-token pooling + L2 norm)."""
    n = len(texts)
    if n == 0:
        return np.zeros((0, 1024), dtype=np.float32)
    order = sorted(range(n), key=lambda i: len(texts[i]))
    out = np.empty((n, 1024), dtype=np.float32)
    i = 0
    while i < n:
        longest = len(texts[order[min(n - 1, i + 31)]])
        if longest > 24000:
            bs = 1
        elif longest > 8000:
            bs = 2
        elif longest > 3000:
            bs = 8
        elif longest > 1000:
            bs = 16
        else:
            bs = 32
        idx = order[i : i + bs]
        tok = tokenizer(
            [texts[k] for k in idx],
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        tok = {k: v.to(device, non_blocking=True) for k, v in tok.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model(**tok).last_hidden_state
            lens = tok["attention_mask"].sum(dim=1) - 1
            pooled = h[torch.arange(h.size(0), device=device), lens]
        emb = F.normalize(pooled.float(), p=2, dim=-1).cpu().numpy()
        out[idx] = emb
        i += bs
    return out


def extract_beam_gold_chat_ids(q: dict[str, Any]) -> set[int]:
    """Extract all referenced chat/turn indices from BEAM probing question metadata."""
    ids: set[int] = set()
    for field in ("source_chat_ids", "conversation_references"):
        raw = q.get(field)
        if not raw:
            continue
        if isinstance(raw, str):
            for m in re.findall(r"\d+", raw):
                ids.add(int(m))
        elif isinstance(raw, list):
            for x in raw:
                for m in re.findall(r"\d+", str(x)):
                    ids.add(int(m))
        elif isinstance(raw, dict):
            for v in raw.values():
                for m in re.findall(r"\d+", str(v)):
                    ids.add(int(m))
    return ids


def eval_beam_split(
    raw_model: torch.nn.Module,
    tokenizer: Any,
    device: torch.device,
    split_name: str,
    chunk_chars: int | None = None,
) -> dict[str, Any]:
    """Evaluate Recall@10 on Mohammadta/BEAM split (either turn-level or 3,000-char Hindsight chunks)."""
    tag = f"BEAM {split_name}" + (f" ({chunk_chars}-char chunks)" if chunk_chars else " (turns)")
    t0 = time.time()
    print(f"[embed-long] Running {tag}...", flush=True)
    ds = load_dataset("Mohammadta/BEAM", split=split_name)

    total_q = 0
    hits_r10 = 0
    hits_r1 = 0

    for conv_i, row in enumerate(ds):
        # Flatten conversation turns with their exact numeric ids
        turns: list[tuple[int, str]] = []
        running_idx = 0
        for session in row["chat"]:
            for m in session:
                tid = m.get("id")
                if tid is None:
                    tid = m.get("index", running_idx)
                try:
                    tid_int = int(re.findall(r"\d+", str(tid))[-1]) if re.findall(r"\d+", str(tid)) else running_idx
                except Exception:
                    tid_int = running_idx
                anchor = m.get("time_anchor")
                prefix = f"[{anchor}] " if anchor and anchor != "None" else ""
                txt = f"{prefix}{m.get('role', 'user')}: {m.get('content', '')}"
                turns.append((tid_int, txt))
                running_idx += 1

        # Build corpus units: either individual turns or ~chunk_chars Hindsight chunks
        units_text: list[str] = []
        units_tids: list[set[int]] = []
        if chunk_chars is None:
            for tid_int, txt in turns:
                units_text.append(txt)
                units_tids.append({tid_int})
        else:
            cur_parts: list[str] = []
            cur_tids: set[int] = set()
            cur_len = 0
            for tid_int, txt in turns:
                if cur_parts and cur_len + len(txt) > chunk_chars:
                    units_text.append("\n".join(cur_parts))
                    units_tids.append(cur_tids)
                    cur_parts = [txt]
                    cur_tids = {tid_int}
                    cur_len = len(txt)
                else:
                    cur_parts.append(txt)
                    cur_tids.add(tid_int)
                    cur_len += len(txt) + 1
            if cur_parts:
                units_text.append("\n".join(cur_parts))
                units_tids.append(cur_tids)

        # Extract non-abstention questions with gold chat ids
        pq = row["probing_questions"]
        if isinstance(pq, str):
            pq = ast.literal_eval(pq)
        q_texts: list[str] = []
        q_golds: list[set[int]] = []
        for ability, qlist in pq.items():
            if ability == "abstention":
                continue
            for q in qlist:
                gids = extract_beam_gold_chat_ids(q)
                qtxt = str(q.get("question") or "").strip()
                if qtxt and gids:
                    q_texts.append(qtxt)
                    q_golds.append(gids)
        if not q_texts or not units_text:
            continue

        d_emb = encode_texts_fast(raw_model, tokenizer, units_text, device, max_len=2048)
        q_emb = encode_texts_fast(raw_model, tokenizer, q_texts, device, max_len=512)
        sims = q_emb @ d_emb.T  # [Nq, Nunits]

        for qi, gids in enumerate(q_golds):
            top10 = np.argsort(-sims[qi])[:10]
            total_q += 1
            if any(units_tids[u] & gids for u in top10):
                hits_r10 += 1
            if units_tids[top10[0]] & gids:
                hits_r1 += 1

        if (conv_i + 1) % 5 == 0 or (conv_i + 1) == len(ds):
            print(
                f"  [{tag}] conv {conv_i+1}/{len(ds)} Qs={total_q} R@10={100.0*hits_r10/max(1,total_q):.1f}% ({time.time()-t0:.0f}s)",
                flush=True,
            )

    return {
        "questions": total_q,
        "recall_at_10": round(100.0 * hits_r10 / max(1, total_q), 1),
        "recall_at_1": round(100.0 * hits_r1 / max(1, total_q), 1),
    }


def ndcg_at_k(ranked_doc_ids: list[str], rel_map: dict[str, float], k: int = 10) -> float:
    dcg = 0.0
    for rank, did in enumerate(ranked_doc_ids[:k], start=1):
        rel = rel_map.get(did, 0.0)
        if rel > 0:
            dcg += (2.0 ** rel - 1.0) / math.log2(rank + 1)
    ideal_rels = sorted([r for r in rel_map.values() if r > 0], reverse=True)[:k]
    idcg = sum((2.0 ** r - 1.0) / math.log2(rank + 1) for rank, r in enumerate(ideal_rels, start=1))
    return (dcg / idcg) if idcg > 0 else 0.0


def eval_lmeb(raw_model: torch.nn.Module, tokenizer: Any, device: torch.device) -> dict[str, Any]:
    """Evaluate nDCG@10 across all dataset families in KaLM-Embedding/LMEB."""
    t0 = time.time()
    print("[embed-long] Listing KaLM-Embedding/LMEB tasks...", flush=True)
    api = HfApi()
    files = api.list_repo_files("KaLM-Embedding/LMEB", repo_type="dataset")
    files_set = set(files)
    subdirs = sorted(set("/".join(f.split("/")[:-1]) for f in files if f.endswith("queries.jsonl")))

    # Group subdirs by top-2-level dataset family (e.g. Dialogue/LoCoMo, Semantic/SciFact, etc.)
    by_family: dict[str, list[str]] = {}
    for sd in subdirs:
        parts = sd.split("/")
        fam = "/".join(parts[:2])
        by_family.setdefault(fam, []).append(sd)

    print(f"[embed-long] Found {len(by_family)} LMEB dataset families across {len(subdirs)} subdirs.", flush=True)
    corpus_emb_cache: dict[str, tuple[list[str], np.ndarray]] = {}
    fam_scores: dict[str, float] = {}

    for fam_idx, (fam, fam_subdirs) in enumerate(sorted(by_family.items()), start=1):
        sub_ndcgs = []
        for sd in fam_subdirs:
            if f"{sd}/qrels.tsv" not in files_set:
                continue
            # Find corpus.jsonl
            cur = sd
            c_rel = None
            while cur:
                cand = f"{cur}/corpus.jsonl"
                if cand in files_set:
                    c_rel = cand
                    break
                cur = cur.rsplit("/", 1)[0] if "/" in cur else ""
            if c_rel is None:
                continue

            if c_rel not in corpus_emb_cache:
                c_fp = hf_hub_download("KaLM-Embedding/LMEB", c_rel, repo_type="dataset")
                c_ids, c_txts = [], []
                with open(c_fp, encoding="utf-8") as f:
                    for line in f:
                        o = json.loads(line)
                        c_ids.append(str(o.get("_id", o.get("id"))))
                        c_txts.append((o.get("title", "") + " " + o.get("text", "")).strip())
                c_emb = encode_texts_fast(raw_model, tokenizer, c_txts, device, max_len=4096)
                corpus_emb_cache[c_rel] = (c_ids, c_emb)
                # Keep cache bounded
                if len(corpus_emb_cache) > 4:
                    oldest = next(iter(corpus_emb_cache))
                    if oldest != c_rel:
                        del corpus_emb_cache[oldest]

            c_ids, c_emb = corpus_emb_cache[c_rel]
            q_fp = hf_hub_download("KaLM-Embedding/LMEB", f"{sd}/queries.jsonl", repo_type="dataset")
            r_fp = hf_hub_download("KaLM-Embedding/LMEB", f"{sd}/qrels.tsv", repo_type="dataset")

            qrels: dict[str, dict[str, float]] = {}
            with open(r_fp, encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) >= 3 and parts[0] != "query-id":
                        sc = float(parts[2])
                        if sc > 0:
                            qrels.setdefault(parts[0], {})[parts[1]] = sc

            q_ids, q_txts = [], []
            with open(q_fp, encoding="utf-8") as f:
                for line in f:
                    o = json.loads(line)
                    qid = str(o.get("_id", o.get("id")))
                    if qid in qrels:
                        q_ids.append(qid)
                        q_txts.append(o["text"])
            if not q_ids:
                continue

            q_emb = encode_texts_fast(raw_model, tokenizer, q_txts, device, max_len=512)
            # Chunked matmul in case corpus is large
            q_scores = []
            for start in range(0, len(q_ids), 256):
                sims = q_emb[start : start + 256] @ c_emb.T
                top_k = min(10, sims.shape[1])
                part_idx = np.argpartition(-sims, top_k - 1, axis=1)[:, :top_k]
                for row_i in range(sims.shape[0]):
                    cand_idxs = part_idx[row_i]
                    cand_idxs = cand_idxs[np.argsort(-sims[row_i, cand_idxs])]
                    ranked_ids = [c_ids[ci] for ci in cand_idxs]
                    q_scores.append(ndcg_at_k(ranked_ids, qrels[q_ids[start + row_i]], k=10))
            if q_scores:
                sub_ndcgs.append(sum(q_scores) / len(q_scores))

        if sub_ndcgs:
            fam_scores[fam] = round(100.0 * (sum(sub_ndcgs) / len(sub_ndcgs)), 2)
            print(f"  [LMEB {fam_idx}/{len(by_family)}] {fam}: nDCG@10={fam_scores[fam]:.2f} ({time.time()-t0:.0f}s)", flush=True)

    overall = round(sum(fam_scores.values()) / max(1, len(fam_scores)), 1)
    print(f"  -> LMEB overall ({len(fam_scores)} families)={overall:.1f} ({time.time()-t0:.0f}s)", flush=True)
    return {"overall_ndcg10": overall, "n_families": len(fam_scores), "families": fam_scores}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {"model": args.model_dir, "mode": "unprefixed"}

    def save() -> None:
        with open(out_path, "w") as fh:
            json.dump(results, fh, indent=2)

    device = torch.device(args.device)

    # Part A: LongEmbed via MTEB at full 32,768-token context!
    print(f"[embed-long] Loading SentenceTransformer({args.model_dir}) at max_seq_length=32768...", flush=True)
    st_model = SentenceTransformer(
        args.model_dir,
        device=args.device,
        model_kwargs={"dtype": torch.bfloat16},
    )
    st_model.default_prompt_name = None
    st_model.max_seq_length = 32768
    cache = mteb.ResultCache(cache_path=str(out_path.parent / "mteb_long_cache"))

    # 6. LongEmbed Long Documents (4 tasks, nDCG@10)
    t0 = time.time()
    long_doc_names = ["LEMBNarrativeQARetrieval", "LEMBQMSumRetrieval", "LEMBSummScreenFDRetrieval", "LEMBWikimQARetrieval"]
    ld_scores = {}
    for tname in long_doc_names:
        t1 = time.time()
        print(f"[embed-long] Running {tname} (max_seq_length=32768)...", flush=True)
        task = mteb.get_task(tname)
        res = mteb.evaluate(st_model, tasks=[task], encode_kwargs={"batch_size": 1}, cache=cache, show_progress_bar=False)
        sc = extract_metric(res.task_results[0], "ndcg_at_10")
        if sc is not None:
            ld_scores[tname] = round(100.0 * sc, 2)
            print(f"    {tname}: nDCG@10={ld_scores[tname]} ({time.time()-t1:.0f}s)", flush=True)
            results["longembed_long_docs_detail"] = ld_scores
            results["longembed_long_docs"] = round(sum(ld_scores.values()) / len(ld_scores), 1)
            save()
    print(f"  -> LongEmbed Long Docs={results.get('longembed_long_docs')} ({time.time()-t0:.0f}s)", flush=True)

    # 7. LongEmbed Needle & Passkey (2 tasks, nDCG@1 across 256 to 32,768 tokens)
    t0 = time.time()
    np_names = ["LEMBNeedleRetrieval", "LEMBPasskeyRetrieval"]
    np_scores = {}
    for tname in np_names:
        t1 = time.time()
        print(f"[embed-long] Running {tname} (nDCG@1, up to 32,768 tokens)...", flush=True)
        task = mteb.get_task(tname)
        res = mteb.evaluate(st_model, tasks=[task], encode_kwargs={"batch_size": 1}, cache=cache, show_progress_bar=False)
        sc = extract_metric(res.task_results[0], "ndcg_at_1")
        if sc is not None:
            np_scores[tname] = round(100.0 * sc, 2)
            print(f"    {tname}: nDCG@1={np_scores[tname]} ({time.time()-t1:.0f}s)", flush=True)
            results["longembed_needle_passkey_detail"] = np_scores
            results["longembed_needle_passkey"] = round(sum(np_scores.values()) / len(np_scores), 1)
            save()
    print(f"  -> LongEmbed Needle & Passkey={results.get('longembed_needle_passkey')} ({time.time()-t0:.0f}s)", flush=True)

    # Switch to raw AutoModel for fast adaptive-batch BEAM + LMEB
    del st_model
    torch.cuda.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    raw_model = AutoModel.from_pretrained(args.model_dir, dtype=torch.bfloat16).to(device).eval()

    # 8-10. BEAM 100K (3,000-char chunks), BEAM 1M (turns), BEAM 1M (3,000-char chunks)
    results["beam_100k_chunks"] = eval_beam_split(raw_model, tokenizer, device, "100K", chunk_chars=3000)
    save()
    results["beam_1m_chunks"] = eval_beam_split(raw_model, tokenizer, device, "1M", chunk_chars=3000)
    save()
    results["beam_1m_turns"] = eval_beam_split(raw_model, tokenizer, device, "1M", chunk_chars=None)
    save()

    # 11. LMEB (all dataset families)
    results["lmeb"] = eval_lmeb(raw_model, tokenizer, device)
    save()

    print("\n=== EMBED LONG & MEMORY (COLS 6-12) COMPLETE ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
