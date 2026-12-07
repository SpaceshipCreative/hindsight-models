"""Offline teacher embedding, hard-negative mining, Jina within-list rank filtering, and
teacher cache export for Harrier v2b (mining + NV-Retriever FN masking) & v2c (listwise KL).

Outputs inside `--out-dir`:
- `train_mined.jsonl`: filtered rows with teacher-mined hard negatives (each row carries `tq_idx` and
  `td_pos_idx` / `td_neg_idxs` pointing into the saved fp16 teacher embedding tables)
- `teacher_q.npy` ([N_unique_q, D_t], float16, L2-normalized prompted teacher query embeddings)
- `teacher_d.npy` ([N_unique_d, D_t], float16, L2-normalized raw teacher doc embeddings)
- `teacher_meta.json`: exact mining & Jina filtering statistics
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import multiprocessing as mp
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

DEFAULT_QUERY_PROMPT = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
)


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    seq_lens = attention_mask.sum(dim=1) - 1
    batch_indices = torch.arange(last_hidden_states.size(0), device=last_hidden_states.device)
    return last_hidden_states[batch_indices, seq_lens]


@torch.no_grad()
def encode_texts(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    max_len: int = 3072,
    base_bs: int = 32,
    tag: str = "teacher-enc",
) -> np.ndarray:
    n = len(texts)
    if n == 0:
        return np.zeros((0, 1), dtype=np.float16)
    order = sorted(range(n), key=lambda i: len(texts[i]))
    out: np.ndarray | None = None
    i = 0
    t0 = time.time()
    while i < n:
        longest = len(texts[order[min(n - 1, i + base_bs - 1)]])
        if longest > 6500:
            bs = 1
        elif longest > 2500:
            bs = 2
        elif longest > 1200:
            bs = 4
        elif longest > 500:
            bs = 8
        else:
            bs = min(16, base_bs)
        idx = order[i : i + bs]
        while True:
            try:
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
                    pooled = last_token_pool(h, tok["attention_mask"])
                emb = F.normalize(pooled.float(), p=2, dim=-1).cpu().numpy().astype(np.float16)
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(idx) == 1:
                    raise
                bs = max(1, len(idx) // 2)
                idx = order[i : i + bs]
        if out is None:
            out = np.empty((n, emb.shape[-1]), dtype=np.float16)
        out[idx] = emb
        i += len(idx)
        if i % 4000 < len(idx) or i >= n:
            print(f"  [{tag}] {i}/{n} ({time.time()-t0:.0f}s)", flush=True)
    return out


def _shard_encode_process(
    rank: int,
    dev_str: str,
    model_path: str,
    q_texts: list[str],
    q_idxs: list[int],
    d_texts: list[str],
    d_idxs: list[int],
    max_len: int,
    shard_path: str,
) -> None:
    """Isolated OS process per GPU so CUDA contexts never contend across threads."""
    dev = torch.device(dev_str)
    torch.cuda.set_device(dev)
    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    print(f"[mine] [proc {rank}] Loading teacher {model_path} on {dev}...", flush=True)
    model = AutoModel.from_pretrained(model_path, dtype=torch.bfloat16).to(dev).eval()
    q_sub = encode_texts(model, tok, q_texts, device=dev, max_len=512, base_bs=64, tag=f"q-{dev_str}")
    d_sub = encode_texts(model, tok, d_texts, device=dev, max_len=max_len, base_bs=32, tag=f"d-{dev_str}")
    np.savez(shard_path, q_idxs=np.asarray(q_idxs, dtype=np.int64), q_sub=q_sub, d_idxs=np.asarray(d_idxs, dtype=np.int64), d_sub=d_sub)
    print(f"[mine] [proc {rank}] Saved shard {shard_path} (q={q_sub.shape}, d={d_sub.shape})", flush=True)


def encode_texts_multi_gpu(
    model_path: str,
    devices: list[str],
    q_texts: list[str],
    d_texts: list[str],
    max_len: int = 3072,
    out_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode queries & documents in parallel across 1+ GPUs using isolated spawned OS processes."""
    if len(devices) == 1:
        dev = torch.device(devices[0])
        tok = AutoTokenizer.from_pretrained(model_path)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModel.from_pretrained(model_path, dtype=torch.bfloat16).to(dev).eval()
        q_embs = encode_texts(model, tok, q_texts, device=dev, max_len=512, base_bs=64, tag=f"q-{devices[0]}")
        d_embs = encode_texts(model, tok, d_texts, device=dev, max_len=max_len, base_bs=32, tag=f"d-{devices[0]}")
        del model
        torch.cuda.empty_cache()
        return q_embs, d_embs

    n_dev = len(devices)
    q_order = sorted(range(len(q_texts)), key=lambda i: len(q_texts[i]))
    d_order = sorted(range(len(d_texts)), key=lambda i: len(d_texts[i]))
    shard_dir = out_dir or Path(".")
    ctx = mp.get_context("spawn")
    procs = []
    shard_paths: list[Path] = []
    for r, dev_str in enumerate(devices):
        sp = shard_dir / f".teacher_shard_{r}.npz"
        shard_paths.append(sp)
        q_idxs = q_order[r::n_dev]
        d_idxs = d_order[r::n_dev]
        proc = ctx.Process(
            target=_shard_encode_process,
            args=(r, dev_str, model_path, [q_texts[i] for i in q_idxs], q_idxs, [d_texts[i] for i in d_idxs], d_idxs, max_len, str(sp)),
        )
        proc.start()
        procs.append(proc)

    for r, proc in enumerate(procs):
        proc.join()
        if proc.exitcode != 0:
            raise RuntimeError(f"Teacher shard process {r} exited with code {proc.exitcode}")

    loaded = [np.load(sp) for sp in shard_paths]
    dim = int(loaded[0]["q_sub"].shape[-1])
    q_embs = np.empty((len(q_texts), dim), dtype=np.float16)
    d_embs = np.empty((len(d_texts), dim), dtype=np.float16)
    for z in loaded:
        q_embs[z["q_idxs"]] = z["q_sub"]
        d_embs[z["d_idxs"]] = z["d_sub"]
    for sp in shard_paths:
        sp.unlink(missing_ok=True)
    return q_embs, d_embs


def jina_pos_rank(jina_url: str, query: str, pos: str, negs: list[str]) -> int:
    """Return 1-indexed within-list rank of `pos` (index 0) from live Jina reranker v3.5."""
    docs = [pos] + negs
    payload = json.dumps({"query": query, "documents": docs, "top_n": len(docs)}).encode("utf-8")
    req = urllib.request.Request(
        f"{jina_url.rstrip('/')}/v1/rerank",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    for rank, item in enumerate(res.get("results") or [], start=1):
        if int(item["index"]) == 0:
            return rank
    return len(docs) + 1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--teacher-model", required=True, help="HF ID or local path (e.g. Qwen/Qwen3-Embedding-8B or harrier-0.6b)")
    p.add_argument("--train-file", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--devices", default=None, help="Optional comma-separated devices for multi-GPU encoding, e.g. cuda:0,cuda:1")
    p.add_argument("--reuse-cache", action="store_true", help="Reuse existing teacher_q.npy and teacher_d.npy in --out-dir if shapes match")
    p.add_argument("--jina-workers", type=int, default=3, help="Concurrent HTTP workers for live Jina rank filtering")
    p.add_argument("--query-prompt", default=DEFAULT_QUERY_PROMPT)
    p.add_argument("--max-len", type=int, default=3072)
    p.add_argument("--n-mined-negs", type=int, default=7)
    p.add_argument("--fn-ratio", type=float, default=0.95, help="Drop mined negs with sim > fn_ratio * sim_pos")
    p.add_argument("--jina-url", default=None, help="Optional live Jina reranker URL (e.g. http://127.0.0.1:8003)")
    p.add_argument("--jina-max-rank", type=int, default=2, help="Keep row only if positive ranks <= this in Jina list")
    p.add_argument("--jina-sample-tasks", default="msmarco_en,nq_en,scirepeval_cite,pubmed_bio",
                   help="Comma-separated tasks to apply Jina positive rank filtering (empty = all)")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(args.train_file, encoding="utf-8") if l.strip()]
    print(f"[mine] Loaded {len(rows)} train rows from {args.train_file}", flush=True)

    # Deduplicate queries and documents
    q_to_idx: dict[str, int] = {}
    q_texts: list[str] = []
    d_to_idx: dict[str, int] = {}
    d_texts: list[str] = []
    task_doc_idxs: dict[str, set[int]] = collections.defaultdict(set)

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

    for r in rows:
        t = r.get("task", "unknown")
        add_q(r["query"].strip())
        for p_txt in (r.get("positives") or [r["positive"]]):
            if p_txt:
                add_d(p_txt, t)
        for ng in (r.get("negatives") or []):
            if ng:
                add_d(ng, t)

    print(f"[mine] Unique queries={len(q_texts):,}, unique docs={len(d_texts):,}", flush=True)

    devices = [d.strip() for d in args.devices.split(",") if d.strip()] if args.devices else [args.device]
    device = torch.device(devices[0])
    q_cache_path = out_dir / "teacher_q.npy"
    d_cache_path = out_dir / "teacher_d.npy"
    prompted_qs = [args.query_prompt + q for q in q_texts]

    if args.reuse_cache and q_cache_path.exists() and d_cache_path.exists():
        q_embs = np.load(q_cache_path)
        d_embs = np.load(d_cache_path)
        if q_embs.shape[0] == len(q_texts) and d_embs.shape[0] == len(d_texts):
            print(f"[mine] Reused cached teacher embeddings: q={q_embs.shape}, d={d_embs.shape}", flush=True)
        else:
            q_embs, d_embs = encode_texts_multi_gpu(args.teacher_model, devices, prompted_qs, d_texts, max_len=args.max_len, out_dir=out_dir)
            np.save(q_cache_path, q_embs)
            np.save(d_cache_path, d_embs)
    else:
        print(f"[mine] Encoding teacher queries & docs across devices={devices}...", flush=True)
        q_embs, d_embs = encode_texts_multi_gpu(args.teacher_model, devices, prompted_qs, d_texts, max_len=args.max_len, out_dir=out_dir)
        np.save(q_cache_path, q_embs)
        np.save(d_cache_path, d_embs)
        print(f"[mine] Saved teacher cache: q={q_embs.shape}, d={d_embs.shape}", flush=True)

    # Keep exact existing hard negatives for structured synthetic tasks (error_code, rare_surname, long_needle, scirepeval_cite's bare-title neg)
    # and augment / mine top-K hard negatives from the same-task corpus pool using the teacher!
    q_f32 = q_embs.astype(np.float32)
    d_f32 = d_embs.astype(np.float32)

    # Pre-build per-task GPU tensors for blazing fast top-K mining
    by_task_rows: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_task_rows[r.get("task", "unknown")].append(r)

    mined_rows: list[dict[str, Any]] = []
    fn_filtered_count = 0
    for task, trows in sorted(by_task_rows.items()):
        pool_idxs = sorted(task_doc_idxs[task])
        pool_mat = torch.from_numpy(d_f32[pool_idxs]).to(device)  # [N_pool, D]
        q_idxs = [q_to_idx[r["query"].strip()] for r in trows]
        q_mat = torch.from_numpy(q_f32[q_idxs]).to(device)  # [N_t, D]

        top_m = min(32, len(pool_idxs))
        # Chunked matmul on GPU
        all_top_local = []
        all_top_sims = []
        for s in range(0, len(trows), 512):
            sims = q_mat[s : s + 512] @ pool_mat.T
            vals, inds = torch.topk(sims, k=top_m, dim=-1)
            all_top_local.append(inds.cpu().numpy())
            all_top_sims.append(vals.cpu().numpy())
        top_local = np.concatenate(all_top_local, axis=0)
        top_sims = np.concatenate(all_top_sims, axis=0)

        for row_i, r in enumerate(trows):
            qi = q_idxs[row_i]
            pos_list = [p for p in (r.get("positives") or [r["positive"]]) if p]
            pos_txt = r["positive"]
            pos_idx = d_to_idx[pos_txt]
            pos_set = {d_to_idx[p] for p in pos_list if p in d_to_idx}
            sim_pos = float(np.dot(q_f32[qi], d_f32[pos_idx]))
            thresh = args.fn_ratio * sim_pos

            # Keep curated structural hard negatives for structural tasks (error_code, rare_surname,
            # long_needle, beam_chunks, scirepeval_cite), while using 100% teacher-mined FN-filtered
            # negatives for random-neg tasks (nq_en, pubmed_bio) and link-graph-sensitive memory tasks
            # (hindsight_facts, temporal_memory — where we ALSO exclude same-row superseded-fact updates
            # from being mined back so the embedder never pushes a memory away from its own update!).
            chosen_neg_idxs: list[int] = []
            preserve_k = 4 if task in ("error_code", "rare_surname", "long_needle", "beam_chunks") else (
                2 if task == "scirepeval_cite" else (
                    0 if task in ("nq_en", "pubmed_bio", "hindsight_facts", "temporal_memory") else 1
                )
            )
            excluded_same_entity_idxs: set[int] = set()
            if task in ("hindsight_facts", "temporal_memory"):
                for ng in (r.get("negatives") or []):
                    ni = d_to_idx.get(ng)
                    if ni is not None:
                        excluded_same_entity_idxs.add(ni)

            for ng in (r.get("negatives") or [])[:preserve_k]:
                ni = d_to_idx.get(ng)
                if ni is not None and ni not in pos_set and ni not in chosen_neg_idxs:
                    sim_ng = float(np.dot(q_f32[qi], d_f32[ni]))
                    # Only apply FN filter to non-structural tasks
                    if preserve_k == 1 and sim_ng > thresh:
                        fn_filtered_count += 1
                        continue
                    chosen_neg_idxs.append(ni)

            for local_pos, sc in zip(top_local[row_i], top_sims[row_i]):
                if len(chosen_neg_idxs) >= args.n_mined_negs:
                    break
                cand_didx = pool_idxs[int(local_pos)]
                if cand_didx in pos_set or cand_didx in chosen_neg_idxs or cand_didx in excluded_same_entity_idxs:
                    continue
                if float(sc) > thresh:
                    fn_filtered_count += 1
                    continue
                chosen_neg_idxs.append(cand_didx)

            # Fallback if FN threshold was very strict: include remaining existing negatives (except excluded same-entity updates)
            for ng in (r.get("negatives") or []):
                if len(chosen_neg_idxs) >= args.n_mined_negs:
                    break
                ni = d_to_idx.get(ng)
                if ni is not None and ni not in pos_set and ni not in chosen_neg_idxs and ni not in excluded_same_entity_idxs:
                    chosen_neg_idxs.append(ni)

            new_r = dict(r)
            new_r["negatives"] = [d_texts[ni] for ni in chosen_neg_idxs[: args.n_mined_negs]]
            new_r["tq_idx"] = qi
            new_r["td_pos_idx"] = pos_idx
            new_r["td_neg_idxs"] = chosen_neg_idxs[: args.n_mined_negs]
            mined_rows.append(new_r)

        del pool_mat, q_mat
        torch.cuda.empty_cache()
        print(f"  [mine] {task:20s}: {len(trows):5d} rows mined (cumulative FN skipped={fn_filtered_count})", flush=True)

    # Optional within-list positive verification using live Jina reranker v3.5
    jina_dropped = 0
    jina_checked = 0
    jina_errors = 0
    if args.jina_url:
        filter_tasks = {t.strip() for t in args.jina_sample_tasks.split(",") if t.strip()}
        # Preflight check: fail fast if Jina endpoint is down or returning errors
        probe_row = next((r for r in mined_rows if (not filter_tasks or r.get("task") in filter_tasks)), None)
        if probe_row is not None:
            probe_rank = jina_pos_rank(args.jina_url, probe_row["query"], probe_row["positive"], probe_row["negatives"][:5])
            print(f"[mine] Jina preflight OK at {args.jina_url} (sample pos rank={probe_rank})", flush=True)

        t0 = time.time()

        def check_one(r: dict[str, Any]) -> tuple[bool, bool, bool]:
            """Returns (was_checked, keep_row, had_error)."""
            if filter_tasks and r.get("task") not in filter_tasks:
                return False, True, False
            last_exc: Exception | None = None
            for attempt in range(3):
                try:
                    rank = jina_pos_rank(args.jina_url, r["query"], r["positive"], r["negatives"][:5])
                    return True, (rank <= args.jina_max_rank), False
                except Exception as exc:
                    last_exc = exc
                    time.sleep(0.5 * (attempt + 1))
            print(f"  [jina-filter] ERROR after 3 retries (row {r.get('id')}): {last_exc}", flush=True)
            return True, True, True

        # Preserve row order cleanly using indexed results; abort if error rate > 5%
        results_flags: list[tuple[bool, bool, bool]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jina_workers)) as ex:
            for res_flag in ex.map(check_one, mined_rows):
                results_flags.append(res_flag)
                if res_flag[0]:
                    jina_checked += 1
                    if res_flag[2]:
                        jina_errors += 1
                    if not res_flag[1]:
                        jina_dropped += 1
                    if jina_checked >= 20 and (jina_errors / jina_checked) > 0.05:
                        raise RuntimeError(
                            f"Jina reranker error rate exceeded 5% ({jina_errors}/{jina_checked}); aborting rather than silently passing rows!"
                        )
                    if jina_checked % 1000 == 0:
                        print(
                            f"  [jina-filter] checked={jina_checked} dropped={jina_dropped} "
                            f"({100.0*jina_dropped/max(1,jina_checked):.1f}%) errors={jina_errors} ({time.time()-t0:.0f}s)",
                            flush=True,
                        )
        kept = [r for r, (_, keep, _) in zip(mined_rows, results_flags) if keep]
        mined_rows = kept
        print(
            f"[mine] Jina within-list rank filter (top-{args.jina_max_rank}): "
            f"checked={jina_checked}, dropped={jina_dropped} ({100.0*jina_dropped/max(1,jina_checked):.1f}%), errors={jina_errors}",
            flush=True,
        )

    if not q_cache_path.exists():
        np.save(q_cache_path, q_embs)
    if not d_cache_path.exists():
        np.save(d_cache_path, d_embs)
    with open(out_dir / "train_mined.jsonl", "w", encoding="utf-8") as fh:
        for r in mined_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {
        "teacher_model": args.teacher_model,
        "query_prompt": args.query_prompt,
        "input_rows": len(rows),
        "output_rows": len(mined_rows),
        "unique_queries": len(q_texts),
        "unique_docs": len(d_texts),
        "teacher_dim": int(q_embs.shape[-1]),
        "n_mined_negs": args.n_mined_negs,
        "fn_ratio": args.fn_ratio,
        "fn_filtered_count": fn_filtered_count,
        "jina_url": args.jina_url,
        "jina_checked": jina_checked,
        "jina_dropped": jina_dropped,
        "jina_errors": jina_errors,
    }
    with open(out_dir / "teacher_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(f"[mine] DONE! Saved {len(mined_rows)} mined rows + teacher cache to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
