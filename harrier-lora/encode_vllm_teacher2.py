"""Encode a fast second non-Qwen3 teacher (e.g. nvidia/Nemotron-3.5-Embed-8B-NVFP4 via vLLM /v2/embed)
aligned 1-to-1 with data_v2b's existing Qwen3-8B teacher cache, and build a 2-teacher ensemble mined dataset.

Outputs inside `--data-dir`:
- `teacher2_q.npy` ([N_unique_q, D_t2], float16, L2-normalized query embeddings)
- `teacher2_d.npy` ([N_unique_d, D_t2], float16, L2-normalized document embeddings)
- `train_mined_ens.jsonl`: the exact Jina-verified rows from `train_mined.jsonl` with 7 hard negatives
  re-mined via the 2-teacher ensemble (mean score across Qwen3-8B + Nemotron-3.5-8B; conservative FN
  filter drops any candidate > fn_ratio * sim_pos under EITHER teacher; preserves structural negatives
  and excludes same-entity superseded-fact updates on hindsight_facts/temporal_memory).
- `teacher2_meta.json`: exact encoding & ensemble mining stats.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch


def vllm_v2_embed_batch(
    vllm_url: str,
    model_name: str,
    texts: list[str],
    input_type: str,
) -> np.ndarray:
    clean = [t if t.strip() else " " for t in texts]
    payload = json.dumps(
        {
            "model": model_name,
            "input_type": input_type,
            "inputs": [{"content": [{"type": "text", "text": s}]} for s in clean],
            "embedding_types": ["float"],
            "truncate": "END",
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{vllm_url.rstrip('/')}/v2/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                vecs = json.loads(resp.read().decode("utf-8"))["embeddings"]["float"]
            arr = np.asarray(vecs, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=-1, keepdims=True).clip(min=1e-12)
            return (arr / norms).astype(np.float16)
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (400, 413, 422, 500) and len(clean) > 1:
                mid = len(clean) // 2
                return np.concatenate(
                    [
                        vllm_v2_embed_batch(vllm_url, model_name, clean[:mid], input_type),
                        vllm_v2_embed_batch(vllm_url, model_name, clean[mid:], input_type),
                    ],
                    axis=0,
                )
            time.sleep(1.0 * (attempt + 1))
        except Exception as exc:
            last_exc = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"vLLM /v2/embed failed after 3 attempts (n={len(clean)}): {last_exc}")


def encode_all_vllm(
    vllm_url: str,
    model_name: str,
    texts: list[str],
    input_type: str,
    max_batch: int = 32,
    max_est_tokens: int = 12000,
    workers: int = 4,
    tag: str = "t2",
) -> np.ndarray:
    n = len(texts)
    if n == 0:
        return np.zeros((0, 1), dtype=np.float16)
    # Length-sort into well-packed batches for high GPU throughput on Blackwell NVFP4
    order = sorted(range(n), key=lambda i: len(texts[i]))
    batches: list[list[int]] = []
    i = 0
    while i < n:
        est = 0
        end = i
        while end < n and (end - i) < max_batch:
            t_est = max(8, len(texts[order[end]]) // 3 + 8)
            if end > i and est + t_est > max_est_tokens:
                break
            est += t_est
            end += 1
        batches.append(order[i:end])
        i = end

    print(f"  [{tag}] Encoding {n:,} texts in {len(batches):,} batches (workers={workers})...", flush=True)
    t0 = time.time()
    out: np.ndarray | None = None
    done_texts = 0

    def run_one(idxs: list[int]) -> tuple[list[int], np.ndarray]:
        embs = vllm_v2_embed_batch(vllm_url, model_name, [texts[k] for k in idxs], input_type)
        return idxs, embs

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(run_one, b) for b in batches]
        for f in concurrent.futures.as_completed(futs):
            idxs, embs = f.result()
            if out is None:
                out = np.empty((n, embs.shape[-1]), dtype=np.float16)
            out[idxs] = embs
            done_texts += len(idxs)
            if done_texts % 5000 < len(idxs) or done_texts >= n:
                rate = done_texts / max(0.1, time.time() - t0)
                print(f"  [{tag}] {done_texts:,}/{n:,} ({time.time()-t0:.0f}s, {rate:.0f} texts/s)", flush=True)
    assert out is not None
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True, help="data_v2b dir containing train_decontam.jsonl, train_mined.jsonl, teacher_q.npy, teacher_d.npy")
    p.add_argument("--vllm-url", required=True, help="e.g. http://127.0.0.1:8004")
    p.add_argument("--model-name", default="nvidia/Nemotron-3.5-Embed-8B-NVFP4")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--n-mined-negs", type=int, default=7)
    p.add_argument("--fn-ratio", type=float, default=0.95)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--reuse-cache", action="store_true")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    raw_rows = [json.loads(l) for l in open(data_dir / "train_decontam.jsonl", encoding="utf-8") if l.strip()]
    mined_rows = [json.loads(l) for l in open(data_dir / "train_mined.jsonl", encoding="utf-8") if l.strip()]

    # Reconstruct exact deterministic q_texts and d_texts ordering from mine_and_score_teacher.py
    q_to_idx: dict[str, int] = {}
    q_texts: list[str] = []
    d_to_idx: dict[str, int] = {}
    d_texts: list[str] = []
    task_doc_idxs: dict[str, set[int]] = collections.defaultdict(set)
    raw_orig_negs_by_id: dict[str, list[str]] = {}

    def add_q(q: str) -> int:
        if q not in q_to_idx:
            q_to_idx[q] = len(q_texts)
            q_texts.append(q)
        return q_to_idx[q]

    def add_d(d: str, task: str) -> int:
        if d not in d_to_idx:
            d_to_idx[d] = len(d_texts)
            d_texts.append(d)
        idx = d_to_idx[d]
        task_doc_idxs[task].add(idx)
        return idx

    for r in raw_rows:
        t = r.get("task", "unknown")
        add_q(r["query"].strip())
        for p_txt in (r.get("positives") or [r["positive"]]):
            if p_txt:
                add_d(p_txt, t)
        for ng in (r.get("negatives") or []):
            if ng:
                add_d(ng, t)
        raw_orig_negs_by_id[str(r.get("id", ""))] = list(r.get("negatives") or [])

    # Strictly verify 100% index alignment with existing teacher_q.npy / teacher_d.npy and train_mined.jsonl
    t1_q = np.load(data_dir / "teacher_q.npy")
    t1_d = np.load(data_dir / "teacher_d.npy")
    assert t1_q.shape[0] == len(q_texts), f"Query count mismatch: t1={t1_q.shape[0]} vs reconstructed={len(q_texts)}"
    assert t1_d.shape[0] == len(d_texts), f"Doc count mismatch: t1={t1_d.shape[0]} vs reconstructed={len(d_texts)}"
    for r in mined_rows:
        assert q_texts[int(r["tq_idx"])] == r["query"].strip(), "tq_idx alignment mismatch!"
        assert d_texts[int(r["td_pos_idx"])] == r["positive"], "td_pos_idx alignment mismatch!"
    print(f"[t2] Verified 100% index alignment: {len(q_texts):,} queries, {len(d_texts):,} docs, {len(mined_rows):,} Jina-verified rows.", flush=True)

    # Preflight check
    probe = vllm_v2_embed_batch(args.vllm_url, args.model_name, ["preflight query check"], "query")
    print(f"[t2] vLLM preflight OK at {args.vllm_url}: dim={probe.shape[-1]}", flush=True)

    q2_path = data_dir / "teacher2_q.npy"
    d2_path = data_dir / "teacher2_d.npy"
    if args.reuse_cache and q2_path.exists() and d2_path.exists():
        t2_q = np.load(q2_path)
        t2_d = np.load(d2_path)
        print(f"[t2] Reused teacher2 cache: q={t2_q.shape}, d={t2_d.shape}", flush=True)
    else:
        t2_q = encode_all_vllm(args.vllm_url, args.model_name, q_texts, "query", max_batch=64, max_est_tokens=10000, workers=args.workers, tag="t2-q")
        np.save(q2_path, t2_q)
        print(f"[t2] Saved {q2_path} ({t2_q.shape})", flush=True)
        t2_d = encode_all_vllm(args.vllm_url, args.model_name, d_texts, "document", max_batch=32, max_est_tokens=12000, workers=args.workers, tag="t2-d")
        np.save(d2_path, t2_d)
        print(f"[t2] Saved {d2_path} ({t2_d.shape})", flush=True)

    # 2-Teacher Ensemble Hard-Negative Re-Mining (keeping the exact Jina-verified positive rows!)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    q1_f32 = t1_q.astype(np.float32)
    d1_f32 = t1_d.astype(np.float32)
    q2_f32 = t2_q.astype(np.float32)
    d2_f32 = t2_d.astype(np.float32)

    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in mined_rows:
        by_task[r.get("task", "unknown")].append(r)

    ens_rows: list[dict[str, Any]] = []
    fn_skipped_t1 = 0
    fn_skipped_t2 = 0
    for task, trows in sorted(by_task.items()):
        pool_idxs = sorted(task_doc_idxs[task])
        q_idxs = [int(r["tq_idx"]) for r in trows]

        p1 = torch.from_numpy(d1_f32[pool_idxs]).to(device)
        q1 = torch.from_numpy(q1_f32[q_idxs]).to(device)
        p2 = torch.from_numpy(d2_f32[pool_idxs]).to(device)
        q2 = torch.from_numpy(q2_f32[q_idxs]).to(device)

        top_m = min(40, len(pool_idxs))
        top_local_list, top_s1_list, top_s2_list = [], [], []
        for s in range(0, len(trows), 512):
            s1 = q1[s : s + 512] @ p1.T
            s2 = q2[s : s + 512] @ p2.T
            s_ens = 0.5 * (s1 + s2)
            _, inds = torch.topk(s_ens, k=top_m, dim=-1)
            g1 = torch.gather(s1, 1, inds)
            g2 = torch.gather(s2, 1, inds)
            top_local_list.append(inds.cpu().numpy())
            top_s1_list.append(g1.cpu().numpy())
            top_s2_list.append(g2.cpu().numpy())
        top_local = np.concatenate(top_local_list, axis=0)
        top_s1 = np.concatenate(top_s1_list, axis=0)
        top_s2 = np.concatenate(top_s2_list, axis=0)

        for ri, r in enumerate(trows):
            qi = q_idxs[ri]
            pos_list = [p for p in (r.get("positives") or [r["positive"]]) if p]
            pos_idx = int(r["td_pos_idx"])
            pos_set = {d_to_idx[p] for p in pos_list if p in d_to_idx}
            pos_set.add(pos_idx)
            sim1_pos = float(np.dot(q1_f32[qi], d1_f32[pos_idx]))
            sim2_pos = float(np.dot(q2_f32[qi], d2_f32[pos_idx]))
            th1 = args.fn_ratio * sim1_pos
            th2 = args.fn_ratio * sim2_pos

            orig_negs = raw_orig_negs_by_id.get(str(r.get("id", "")), list(r.get("negatives") or []))
            preserve_k = 4 if task in ("error_code", "rare_surname", "long_needle", "beam_chunks") else (
                2 if task == "scirepeval_cite" else (
                    0 if task in ("nq_en", "pubmed_bio", "hindsight_facts", "temporal_memory") else 1
                )
            )
            excluded_same_entity: set[int] = set()
            if task in ("hindsight_facts", "temporal_memory"):
                for ng in orig_negs:
                    ni = d_to_idx.get(ng)
                    if ni is not None:
                        excluded_same_entity.add(ni)

            chosen: list[int] = []
            for ng in orig_negs[:preserve_k]:
                ni = d_to_idx.get(ng)
                if ni is not None and ni not in pos_set and ni not in chosen:
                    if preserve_k == 1:
                        if float(np.dot(q1_f32[qi], d1_f32[ni])) > th1:
                            fn_skipped_t1 += 1
                            continue
                        if float(np.dot(q2_f32[qi], d2_f32[ni])) > th2:
                            fn_skipped_t2 += 1
                            continue
                    chosen.append(ni)

            for lp, sc1, sc2 in zip(top_local[ri], top_s1[ri], top_s2[ri]):
                if len(chosen) >= args.n_mined_negs:
                    break
                cand = pool_idxs[int(lp)]
                if cand in pos_set or cand in chosen or cand in excluded_same_entity:
                    continue
                if float(sc1) > th1:
                    fn_skipped_t1 += 1
                    continue
                if float(sc2) > th2:
                    fn_skipped_t2 += 1
                    continue
                chosen.append(cand)

            # Fallback to existing mined negs if conservative union filter dropped too many
            for ni in (r.get("td_neg_idxs") or []):
                if len(chosen) >= args.n_mined_negs:
                    break
                if ni not in pos_set and ni not in chosen and ni not in excluded_same_entity:
                    chosen.append(int(ni))

            nr = dict(r)
            nr["negatives"] = [d_texts[ni] for ni in chosen[: args.n_mined_negs]]
            nr["td_neg_idxs"] = chosen[: args.n_mined_negs]
            ens_rows.append(nr)

        del p1, q1, p2, q2
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"  [ens-mine] {task:20s}: {len(trows):5d} rows (cum FN skip t1={fn_skipped_t1}, t2={fn_skipped_t2})", flush=True)

    out_jsonl = data_dir / "train_mined_ens.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as fh:
        for r in ens_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {
        "teacher2_model": args.model_name,
        "vllm_url": args.vllm_url,
        "unique_queries": len(q_texts),
        "unique_docs": len(d_texts),
        "teacher2_dim": int(t2_q.shape[-1]),
        "output_rows": len(ens_rows),
        "n_mined_negs": args.n_mined_negs,
        "fn_ratio": args.fn_ratio,
        "fn_skipped_t1": fn_skipped_t1,
        "fn_skipped_t2": fn_skipped_t2,
    }
    (data_dir / "teacher2_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[t2] DONE! Saved {len(ens_rows):,} ensemble-mined rows to {out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
