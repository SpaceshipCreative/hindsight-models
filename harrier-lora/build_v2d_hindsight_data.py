#!/usr/bin/env python3
"""
Build the zero-PII Harrier v2d Hindsight-native refinement dataset (`data_v2d/`)
combining:
  1. Real Hindsight-pipeline recall examples from `harrier-public-train`
     (700 verified queries -> ~1,000 rows including multi-gold fact + observation pairs,
      exact Hindsight `| When: | Where: ... (happened in Month Year) [Entities]` format,
      exact production systemd query prefix trained 50/50 with unprefixed)
  2. Real Hindsight observation <-> source_fact link-graph pairs (`~300` symmetric rows
     teaching Hindsight's >=0.70 semantic link geometry with zero same-timeline negatives)
  3. Stratified general-English + long-memory replay (`~3,900` rows from `data_v2b/train_mined_ens.jsonl`)

Encodes the new Hindsight-native queries & corpus units with BOTH teachers:
  - Teacher 1: Qwen/Qwen3-Embedding-8B (local BF16 on Ampere)
  - Teacher 2: nvidia/Nemotron-3.5-Embed-8B-NVFP4 (live vLLM on Blackwell :8004)
Appends them cleanly into `data_v2d/teacher{,2}_{q,d}.npy` and mines ensemble hard
negatives for every new row (strictly excluding gold & same-timeline linked units).
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

PROD_QUERY_PREFIX = (
    "Instruct: Given a search query, retrieve relevant memories that answer the query\nQuery: "
)
TEACHER1_QUERY_PREFIX = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
)


def encode_qwen3_8b(model_dir: str, texts: list[str], batch_size: int = 8, max_len: int = 2048, device: str = "cuda:0") -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModel.from_pretrained(model_dir, dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()

    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = None
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            batch = [texts[i] for i in idxs]
            enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
            h = model(**enc).last_hidden_state
            emb = F.normalize(h[:, -1, :].float(), p=2, dim=-1).cpu().numpy().astype(np.float16)
            if out is None:
                out = np.zeros((len(texts), emb.shape[1]), dtype=np.float16)
            out[idxs] = emb
    del model
    torch.cuda.empty_cache()
    return out


def encode_vllm(vllm_url: str, model: str, texts: list[str], batch_size: int = 64) -> np.ndarray:
    vecs = []
    for i in range(0, len(texts), batch_size):
        payload = {"model": model, "input": texts[i : i + batch_size]}
        req = urllib.request.Request(
            vllm_url,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        vecs.extend([d["embedding"] for d in sorted(data["data"], key=lambda x: x["index"])])
    arr = np.asarray(vecs, dtype=np.float32)
    arr = arr / np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12, None)
    return arr.astype(np.float16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hindsight-train-bench", required=True, help="public_hindsight_train_benchmark.json")
    ap.add_argument("--v2b-dir", required=True, help="Directory with train_mined_ens.jsonl and teacher{,2}_{q,d}.npy")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--teacher1-dir", default="/home/ubuntu/models/Qwen/Qwen3-Embedding-8B")
    ap.add_argument("--teacher2-url", default="http://127.0.0.1:8004/v1/embeddings")
    ap.add_argument("--teacher2-model", default="nvidia/Nemotron-3.5-Embed-8B-NVFP4")
    ap.add_argument("--replay-count", type=int, default=3900)
    ap.add_argument("--obs-link-count", type=int, default=300)
    ap.add_argument("--n-hard-negs", type=int, default=8)
    ap.add_argument("--fn-ratio", type=float, default=0.95)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v2b_dir = Path(args.v2b_dir)

    # 1. Load existing v2b dual-teacher caches and stratified replay rows
    t0 = time.time()
    with (v2b_dir / "train_mined_ens.jsonl").open(encoding="utf-8") as fh:
        v2b_rows = [json.loads(l) for l in fh if l.strip()]
    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in v2b_rows:
        by_task[r.get("task", "unknown")].append(r)

    total_v2b = len(v2b_rows)
    replay_rows: list[dict[str, Any]] = []
    for task, rows in sorted(by_task.items()):
        k = max(30, round(args.replay_count * len(rows) / total_v2b))
        k = min(k, len(rows))
        chosen = rng.sample(rows, k)
        replay_rows.extend(chosen)
        print(f"  [replay] {task:20s}: {k:4d} / {len(rows)}", flush=True)
    print(f"[v2d-data] Sampled {len(replay_rows)} stratified replay rows from {total_v2b}", flush=True)

    # 2. Load zero-PII public Hindsight train bank
    bench = json.loads(Path(args.hindsight_train_bench).read_text())
    assert bench["bank_id"] == "harrier-public-train", f"Refusing non-train bank: {bench['bank_id']}"
    units = bench["units"]
    queries = bench["queries"]
    graph_pairs = bench["graph_pairs"]
    uid_to_idx = {u["id"]: i for i, u in enumerate(units)}
    uid_to_unit = {u["id"]: u for u in units}
    doc_texts = [u["embedding_text"] for u in units]

    # Build real Hindsight recall items (expand up to 2 gold units when both fact & observation exist)
    raw_hs_items: list[dict[str, Any]] = []
    for q in queries:
        tid = q["timeline_id"]
        gold_ids = [g for g in q["gold_unit_ids"] if g in uid_to_idx]
        if not gold_ids:
            continue
        # Primary gold
        chosen_golds = [gold_ids[0]]
        # If there is an observation gold in addition to a world/experience gold (or vice versa), include both!
        ft0 = uid_to_unit[gold_ids[0]]["fact_type"]
        for g in gold_ids[1:]:
            if uid_to_unit[g]["fact_type"] != ft0:
                chosen_golds.append(g)
                break
        # Protect all gold units + linked observations/sources from ever being mined as negatives
        excl_uids = set(gold_ids)
        for g in gold_ids:
            u = uid_to_unit[g]
            for sid in u.get("source_memory_ids") or []:
                excl_uids.add(sid)
        for u in units:
            if u["fact_type"] == "observation" and set(u.get("source_memory_ids") or []) & set(gold_ids):
                excl_uids.add(u["id"])

        for gi, g_uid in enumerate(chosen_golds):
            raw_hs_items.append({
                "id": f"hs_train_{q['qid']}_{gi}",
                "task": "hindsight_native",
                "group_id": f"hs_tl_{tid}",
                "query": q["query"],
                "query_prefix": PROD_QUERY_PREFIX,
                "symmetric": False,
                "pos_local_idx": uid_to_idx[g_uid],
                "excl_local_idxs": {uid_to_idx[x] for x in excl_uids if x in uid_to_idx},
                "same_tl_neg_local_idxs": [
                    uid_to_idx[x] for x in (q.get("same_tl_neg_unit_ids") or [])
                    if x in uid_to_idx and x not in excl_uids
                ],
                "timeline_id": tid,
                "weight": 1.0,
            })

    # Add real Hindsight observation <-> source_fact symmetric link-graph pairs
    obs_pairs = [p for p in graph_pairs.get("obs_to_source", []) if p[0] in uid_to_idx and p[1] in uid_to_idx]
    rng.shuffle(obs_pairs)
    for pi, (obs_uid, src_uid) in enumerate(obs_pairs[: args.obs_link_count]):
        obs_u = uid_to_unit[obs_uid]
        src_u = uid_to_unit[src_uid]
        tid = src_u.get("timeline_id") or obs_u.get("timeline_id") or f"obs_{pi}"
        # Exclude ALL units from the same timeline so link-graph pairs never push apart related memories!
        same_tl_idxs = {i for i, u in enumerate(units) if u.get("timeline_id") == tid}
        same_tl_idxs.add(uid_to_idx[obs_uid])
        same_tl_idxs.add(uid_to_idx[src_uid])
        raw_hs_items.append({
            "id": f"hs_obs_link_{pi:04d}",
            "task": "hindsight_obs_link",
            "group_id": f"hs_tl_{tid}",
            "query": obs_u["embedding_text"],
            "query_prefix": None,
            "symmetric": True,
            "pos_local_idx": uid_to_idx[src_uid],
            "excl_local_idxs": same_tl_idxs,
            "same_tl_neg_local_idxs": [],
            "timeline_id": tid,
            "weight": 0.75,
        })

    n_recall = sum(1 for x in raw_hs_items if x["task"] == "hindsight_native")
    n_obs = sum(1 for x in raw_hs_items if x["task"] == "hindsight_obs_link")
    print(f"[v2d-data] Built {len(raw_hs_items)} Hindsight-native items ({n_recall} recall, {n_obs} obs_link) over {len(doc_texts)} units", flush=True)

    # 3. Encode new queries & docs with BOTH teachers
    unique_q_texts = []
    q_text_to_local: dict[tuple[bool, str], int] = {}
    t1_q_inputs = []
    t2_q_inputs = []
    for it in raw_hs_items:
        key = (it["symmetric"], it["query"])
        if key not in q_text_to_local:
            q_text_to_local[key] = len(unique_q_texts)
            unique_q_texts.append(key)
            if it["symmetric"]:
                t1_q_inputs.append(it["query"])
                t2_q_inputs.append(it["query"])
            else:
                t1_q_inputs.append(TEACHER1_QUERY_PREFIX + it["query"])
                t2_q_inputs.append(PROD_QUERY_PREFIX + it["query"])

    print(f"[v2d-data] Encoding {len(t1_q_inputs)} queries + {len(doc_texts)} docs with Teacher 1 (Qwen3-8B)...", flush=True)
    new_t1_q = encode_qwen3_8b(args.teacher1_dir, t1_q_inputs, batch_size=16, device=args.device)
    new_t1_d = encode_qwen3_8b(args.teacher1_dir, doc_texts, batch_size=16, device=args.device)

    print(f"[v2d-data] Encoding {len(t2_q_inputs)} queries + {len(doc_texts)} docs with Teacher 2 (Nemotron-3.5-8B-NVFP4)...", flush=True)
    new_t2_q = encode_vllm(args.teacher2_url, args.teacher2_model, t2_q_inputs, batch_size=64)
    new_t2_d = encode_vllm(args.teacher2_url, args.teacher2_model, doc_texts, batch_size=64)

    # 4. Mine dual-teacher ensemble hard negatives for each new Hindsight-native item
    s1 = new_t1_q.astype(np.float32) @ new_t1_d.astype(np.float32).T  # [Q, D]
    s2 = new_t2_q.astype(np.float32) @ new_t2_d.astype(np.float32).T  # [Q, D]
    s_ens = 0.5 * (s1 + s2)

    # Load existing v2b teacher arrays and concatenate cleanly into data_v2d/
    old_t1_q = np.load(v2b_dir / "teacher_q.npy")
    old_t1_d = np.load(v2b_dir / "teacher_d.npy")
    old_t2_q = np.load(v2b_dir / "teacher2_q.npy")
    old_t2_d = np.load(v2b_dir / "teacher2_d.npy")
    q_offset = int(old_t1_q.shape[0])
    d_offset = int(old_t1_d.shape[0])

    full_t1_q = np.concatenate([old_t1_q, new_t1_q], axis=0)
    full_t1_d = np.concatenate([old_t1_d, new_t1_d], axis=0)
    full_t2_q = np.concatenate([old_t2_q, new_t2_q], axis=0)
    full_t2_d = np.concatenate([old_t2_d, new_t2_d], axis=0)
    np.save(out_dir / "teacher_q.npy", full_t1_q)
    np.save(out_dir / "teacher_d.npy", full_t1_d)
    np.save(out_dir / "teacher2_q.npy", full_t2_q)
    np.save(out_dir / "teacher2_d.npy", full_t2_d)
    print(f"[v2d-data] Saved extended dual-teacher caches: q={full_t1_q.shape}, d={full_t1_d.shape}", flush=True)

    new_rows: list[dict[str, Any]] = []
    fn_skipped = 0
    for it in raw_hs_items:
        qloc = q_text_to_local[(it["symmetric"], it["query"])]
        p_loc = it["pos_local_idx"]
        excl = it["excl_local_idxs"]
        p_s1 = float(s1[qloc, p_loc])
        p_s2 = float(s2[qloc, p_loc])
        thr1 = p_s1 * args.fn_ratio
        thr2 = p_s2 * args.fn_ratio

        # Rank all 2,134 Hindsight units by ensemble score; prioritize safe same-timeline negatives + top cross-timeline confusers
        order = np.argsort(-s_ens[qloc])
        chosen_neg_locs: list[int] = []
        # First take up to 3 Jina-verified same-timeline non-gold distractors (passing 2-teacher FN check!)
        for cand in it["same_tl_neg_local_idxs"]:
            if cand in excl or cand in chosen_neg_locs:
                continue
            if float(s1[qloc, cand]) > thr1 or float(s2[qloc, cand]) > thr2:
                fn_skipped += 1
                continue
            chosen_neg_locs.append(cand)
            if len(chosen_neg_locs) >= 3:
                break
        # Fill remaining hard-negative slots from ensemble top-ranked Hindsight units
        for cand_np in order[:80]:
            cand = int(cand_np)
            if cand in excl or cand in chosen_neg_locs:
                continue
            if float(s1[qloc, cand]) > thr1 or float(s2[qloc, cand]) > thr2:
                fn_skipped += 1
                continue
            chosen_neg_locs.append(cand)
            if len(chosen_neg_locs) >= args.n_hard_negs:
                break

        row = {
            "id": it["id"],
            "task": it["task"],
            "group_id": it["group_id"],
            "query": it["query"],
            "positive": doc_texts[p_loc],
            "negatives": [doc_texts[c] for c in chosen_neg_locs],
            "tq_idx": q_offset + qloc,
            "td_pos_idx": d_offset + p_loc,
            "td_neg_idxs": [d_offset + c for c in chosen_neg_locs],
            "weight": it["weight"],
            "symmetric": it["symmetric"],
        }
        if it["query_prefix"]:
            row["query_prefix"] = it["query_prefix"]
        new_rows.append(row)

    all_rows = replay_rows + new_rows
    rng.shuffle(all_rows)
    out_jsonl = out_dir / "train_v2d.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    meta = {
        "total_rows": len(all_rows),
        "replay_rows": len(replay_rows),
        "hindsight_native_rows": n_recall,
        "hindsight_obs_link_rows": n_obs,
        "fn_skipped": fn_skipped,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "v2d_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[v2d-data] DONE -> {out_jsonl}: {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
