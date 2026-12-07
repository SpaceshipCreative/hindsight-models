#!/usr/bin/env python3
"""
Build the unified zero-PII Harrier v2e dataset (`data_v2e/`) combining:
  1. Real Hindsight-pipeline recall + obs<->source link rows from `harrier-public-train`
     (128 diverse timelines: tr01..tr128 — world/experience/observation units with exact
      `| When: | Where: ... (happened in Month Year) [Entities]` format, trained 50/50
      with exact Hindsight production systemd query prefix & unprefixed!)
  2. Real Honcho-pipeline conclusion recall + raw message recall + dream/source link rows
     from Honcho `harrier-public-train` (48 diverse timelines — explicit + dreamed
     inductive/deductive conclusions + raw chat turns, trained 100% UNPREFIXED matching
     exact Honcho runtime, upweighting abstract/dreamed conclusions & raw message R@1!)
  3. Stratified general-English + long-memory replay (`~6,500` rows from `data_v2b/train_mined_ens.jsonl`)

Encodes all new Hindsight & Honcho queries + corpus units with BOTH teachers:
  - Teacher 1: Qwen/Qwen3-Embedding-8B (local BF16 on Ampere)
  - Teacher 2: nvidia/Nemotron-3.5-Embed-8B-NVFP4 (live vLLM on Blackwell :8004)
Appends cleanly onto `data_v2b` teacher caches into `data_v2e/` and mines dual-teacher
ensemble hard negatives with union FN masking (`0.95`) and strict same-timeline/gold protection.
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

PROD_HINDSIGHT_PREFIX = (
    "Instruct: Given a search query, retrieve relevant memories that answer the query\nQuery: "
)
TEACHER1_QUERY_PREFIX = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
)


def encode_qwen3_8b(model_dir: str, texts: list[str], batch_size: int = 16, max_len: int = 2048, device: str = "cuda:0") -> np.ndarray:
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
    ap.add_argument("--hindsight-train-bench", required=True)
    ap.add_argument("--honcho-train-bench", required=True)
    ap.add_argument("--v2b-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--teacher1-dir", default="/home/ubuntu/models/Qwen/Qwen3-Embedding-8B")
    ap.add_argument("--teacher2-url", default="http://127.0.0.1:8004/v1/embeddings")
    ap.add_argument("--teacher2-model", default="nvidia/Nemotron-3.5-Embed-8B-NVFP4")
    ap.add_argument("--replay-count", type=int, default=6500)
    ap.add_argument("--hs-obs-link-count", type=int, default=450)
    ap.add_argument("--honcho-link-count", type=int, default=250)
    ap.add_argument("--n-hard-negs", type=int, default=8)
    ap.add_argument("--fn-ratio", type=float, default=0.95)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v2b_dir = Path(args.v2b_dir)
    t0 = time.time()

    # 1. Stratified replay from data_v2b
    with (v2b_dir / "train_mined_ens.jsonl").open(encoding="utf-8") as fh:
        v2b_rows = [json.loads(l) for l in fh if l.strip()]
    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in v2b_rows:
        by_task[r.get("task", "unknown")].append(r)
    replay_rows: list[dict[str, Any]] = []
    for task, rows in sorted(by_task.items()):
        k = min(len(rows), max(50, round(args.replay_count * len(rows) / len(v2b_rows))))
        replay_rows.extend(rng.sample(rows, k))
    print(f"[v2e-data] Sampled {len(replay_rows)} stratified replay rows from {len(v2b_rows)}", flush=True)

    # 2. Load Hindsight public train bank (strictly train!)
    hs = json.loads(Path(args.hindsight_train_bench).read_text())
    assert hs["bank_id"] == "harrier-public-train", f"Refusing {hs['bank_id']}"
    hs_units = hs["units"]
    hs_uid_to_idx = {u["id"]: i for i, u in enumerate(hs_units)}
    hs_uid_to_unit = {u["id"]: u for u in hs_units}
    hs_doc_texts = [u["embedding_text"] for u in hs_units]

    # 3. Load Honcho public train workspace (strictly train!)
    ho = json.loads(Path(args.honcho_train_bench).read_text())
    assert ho["workspace_id"] == "harrier-public-train", f"Refusing {ho['workspace_id']}"
    ho_docs = ho["documents"]
    ho_msgs = ho["messages"]
    ho_doc_id_to_idx = {d["id"]: i for i, d in enumerate(ho_docs)}
    ho_doc_by_id = {d["id"]: d for d in ho_docs}
    ho_msg_id_to_idx = {m["public_id"]: i for i, m in enumerate(ho_msgs)}
    ho_msg_by_id = {m["public_id"]: m for m in ho_msgs}

    # Build unified corpus pools per domain (so hard-negative mining stays within real Hindsight or real Honcho corpus!)
    # Pool A: Hindsight units (0 .. len(hs_doc_texts)-1)
    # Pool B: Honcho docs    (off_hd ..)
    # Pool C: Honcho msgs    (off_hm ..)
    off_hd = len(hs_doc_texts)
    off_hm = off_hd + len(ho_docs)
    all_new_docs = hs_doc_texts + [d["content"] for d in ho_docs] + [m["content"] for m in ho_msgs]

    raw_items: list[dict[str, Any]] = []

    # 2a. Hindsight recall items
    for q in hs["queries"]:
        tid = q["timeline_id"]
        golds = [g for g in q["gold_unit_ids"] if g in hs_uid_to_idx]
        if not golds:
            continue
        chosen = [golds[0]]
        ft0 = hs_uid_to_unit[golds[0]]["fact_type"]
        for g in golds[1:]:
            if hs_uid_to_unit[g]["fact_type"] != ft0:
                chosen.append(g)
                break
        excl = set(golds)
        for g in golds:
            for sid in hs_uid_to_unit[g].get("source_memory_ids") or []:
                excl.add(sid)
        for u in hs_units:
            if u["fact_type"] == "observation" and (set(u.get("source_memory_ids") or []) & set(golds)):
                excl.add(u["id"])
        for gi, g_uid in enumerate(chosen):
            raw_items.append({
                "id": f"hs_v2e_{q['qid']}_{gi}",
                "task": "hindsight_native",
                "pool": "hs",
                "group_id": f"tl_{tid}",
                "query": q["query"],
                "query_prefix": PROD_HINDSIGHT_PREFIX,
                "symmetric": False,
                "pos_loc": hs_uid_to_idx[g_uid],
                "excl_locs": {hs_uid_to_idx[x] for x in excl if x in hs_uid_to_idx},
                "same_tl_negs": [hs_uid_to_idx[x] for x in (q.get("same_tl_neg_unit_ids") or []) if x in hs_uid_to_idx and x not in excl],
                "weight": 1.15 if q.get("query_type") in ("observation", "keyword") else 1.0,
            })

    # 2b. Hindsight obs <-> source link items
    hs_obs_pairs = [p for p in hs["graph_pairs"].get("obs_to_source", []) if p[0] in hs_uid_to_idx and p[1] in hs_uid_to_idx]
    rng.shuffle(hs_obs_pairs)
    for pi, (ou, su) in enumerate(hs_obs_pairs[: args.hs_obs_link_count]):
        tid = hs_uid_to_unit[su].get("timeline_id") or hs_uid_to_unit[ou].get("timeline_id") or f"hso_{pi}"
        same_tl = {i for i, u in enumerate(hs_units) if u.get("timeline_id") == tid}
        same_tl.update({hs_uid_to_idx[ou], hs_uid_to_idx[su]})
        raw_items.append({
            "id": f"hs_obs_link_{pi:04d}",
            "task": "hindsight_obs_link",
            "pool": "hs",
            "group_id": f"tl_{tid}",
            "query": hs_uid_to_unit[ou]["embedding_text"],
            "query_prefix": None,
            "symmetric": True,
            "pos_loc": hs_uid_to_idx[su],
            "excl_locs": same_tl,
            "same_tl_negs": [],
            "weight": 0.75,
        })

    # 3a. Honcho Conclusion recall items (100% UNPREFIXED — exact Honcho runtime!)
    for q in ho["doc_queries"]:
        tid = q["timeline_id"]
        golds = [g for g in q["gold_ids"] if g in ho_doc_id_to_idx]
        if not golds:
            continue
        chosen = [golds[0]]
        # Prefer also including a dreamed (inductive/deductive) gold if present
        for g in golds[1:]:
            if ho_doc_by_id[g].get("level") in ("inductive", "deductive"):
                chosen.append(g)
                break
        excl_locs = {off_hd + ho_doc_id_to_idx[g] for g in golds}
        same_tl_docs = [off_hd + i for i, d in enumerate(ho_docs) if d.get("timeline_id") == tid and (off_hd + i) not in excl_locs]
        for gi, g_id in enumerate(chosen):
            is_dream = ho_doc_by_id[g_id].get("level") in ("inductive", "deductive")
            raw_items.append({
                "id": f"ho_conc_{q['qid']}_{gi}",
                "task": "honcho_conclusion",
                "pool": "ho_doc",
                "group_id": f"tl_{tid}",
                "query": q["query"],
                "query_prefix": None,
                "symmetric": False,
                "force_unprefixed_query": True,
                "teacher_is_query": True,
                "pos_loc": off_hd + ho_doc_id_to_idx[g_id],
                "excl_locs": excl_locs,
                "same_tl_negs": same_tl_docs[:6],
                "weight": 1.25 if (is_dream or q.get("query_type") == "observation") else 1.0,
            })

    # 3b. Honcho Raw Message recall items (100% UNPREFIXED — directly boosts raw message R@1!)
    for q in ho["msg_queries"]:
        tid = q["timeline_id"]
        golds = [g for g in q["gold_ids"] if g in ho_msg_id_to_idx]
        if not golds:
            continue
        excl_locs = {off_hm + ho_msg_id_to_idx[g] for g in golds}
        same_tl_msgs = [off_hm + i for i, m in enumerate(ho_msgs) if m.get("timeline_id") == tid and (off_hm + i) not in excl_locs]
        raw_items.append({
            "id": f"ho_msg_{q['qid']}",
            "task": "honcho_message",
            "pool": "ho_msg",
            "group_id": f"tl_{tid}",
            "query": q["query"],
            "query_prefix": None,
            "symmetric": False,
            "force_unprefixed_query": True,
            "teacher_is_query": True,
            "pos_loc": off_hm + ho_msg_id_to_idx[golds[0]],
            "excl_locs": excl_locs,
            "same_tl_negs": same_tl_msgs[:6],
            "weight": 1.0,
        })

    # 3c. Honcho dreamed <-> source conclusion & conclusion <-> message symmetric link pairs
    ho_link_cands = []
    for a, b in ho["pairs"].get("dreamed_to_source_doc", []):
        if a in ho_doc_id_to_idx and b in ho_doc_id_to_idx:
            ho_link_cands.append(("dream_src", a, b))
    for a, b in ho["pairs"].get("conclusion_to_message", []):
        if a in ho_doc_id_to_idx and b in ho_msg_id_to_idx:
            ho_link_cands.append(("conc_msg", a, b))
    rng.shuffle(ho_link_cands)
    for pi, (kind, a, b) in enumerate(ho_link_cands[: args.honcho_link_count]):
        da = ho_doc_by_id[a]
        tid = da.get("timeline_id") or f"hol_{pi}"
        if kind == "dream_src":
            same_tl = {off_hd + i for i, d in enumerate(ho_docs) if d.get("timeline_id") == tid}
            raw_items.append({
                "id": f"ho_dream_link_{pi:04d}",
                "task": "honcho_link",
                "pool": "ho_doc",
                "group_id": f"tl_{tid}",
                "query": da["content"],
                "query_prefix": None,
                "symmetric": True,
                "teacher_is_query": False,
                "pos_loc": off_hd + ho_doc_id_to_idx[b],
                "excl_locs": same_tl | {off_hd + ho_doc_id_to_idx[a], off_hd + ho_doc_id_to_idx[b]},
                "same_tl_negs": [],
                "weight": 0.75,
            })
        else:
            same_tl = {off_hm + i for i, m in enumerate(ho_msgs) if m.get("timeline_id") == tid}
            raw_items.append({
                "id": f"ho_cm_link_{pi:04d}",
                "task": "honcho_link",
                "pool": "ho_msg",
                "group_id": f"tl_{tid}",
                "query": da["content"],
                "query_prefix": None,
                "symmetric": True,
                "teacher_is_query": False,
                "pos_loc": off_hm + ho_msg_id_to_idx[b],
                "excl_locs": same_tl | {off_hm + ho_msg_id_to_idx[b]},
                "same_tl_negs": [],
                "weight": 0.75,
            })

    task_counts = collections.Counter(it["task"] for it in raw_items)
    print(f"[v2e-data] Built {len(raw_items)} unified Hindsight+Honcho items: {dict(task_counts)} over {len(all_new_docs)} corpus docs", flush=True)

    # 4. Dual-teacher encode all new queries + docs
    unique_qs: list[tuple[bool, str]] = []
    q_to_loc: dict[tuple[bool, str], int] = {}
    t1_q_in: list[str] = []
    t2_q_in: list[str] = []
    for it in raw_items:
        is_t_query = it.get("teacher_is_query", not it["symmetric"])
        key = (is_t_query, it["query"])
        if key not in q_to_loc:
            q_to_loc[key] = len(unique_qs)
            unique_qs.append(key)
            if is_t_query:
                t1_q_in.append(TEACHER1_QUERY_PREFIX + it["query"])
                t2_q_in.append(PROD_HINDSIGHT_PREFIX + it["query"])
            else:
                t1_q_in.append(it["query"])
                t2_q_in.append(it["query"])

    print(f"[v2e-data] Encoding {len(t1_q_in)} queries + {len(all_new_docs)} docs with Teacher 1 (Qwen3-8B)...", flush=True)
    new_t1_q = encode_qwen3_8b(args.teacher1_dir, t1_q_in, batch_size=16, device=args.device)
    new_t1_d = encode_qwen3_8b(args.teacher1_dir, all_new_docs, batch_size=16, device=args.device)

    print(f"[v2e-data] Encoding {len(t2_q_in)} queries + {len(all_new_docs)} docs with Teacher 2 (Nemotron-3.5-8B-NVFP4)...", flush=True)
    new_t2_q = encode_vllm(args.teacher2_url, args.teacher2_model, t2_q_in, batch_size=64)
    new_t2_d = encode_vllm(args.teacher2_url, args.teacher2_model, all_new_docs, batch_size=64)

    # Append onto data_v2b caches cleanly into data_v2e/
    old_t1_q = np.load(v2b_dir / "teacher_q.npy")
    old_t1_d = np.load(v2b_dir / "teacher_d.npy")
    old_t2_q = np.load(v2b_dir / "teacher2_q.npy")
    old_t2_d = np.load(v2b_dir / "teacher2_d.npy")
    q_off = int(old_t1_q.shape[0])
    d_off = int(old_t1_d.shape[0])

    np.save(out_dir / "teacher_q.npy", np.concatenate([old_t1_q, new_t1_q], axis=0))
    np.save(out_dir / "teacher_d.npy", np.concatenate([old_t1_d, new_t1_d], axis=0))
    np.save(out_dir / "teacher2_q.npy", np.concatenate([old_t2_q, new_t2_q], axis=0))
    np.save(out_dir / "teacher2_d.npy", np.concatenate([old_t2_d, new_t2_d], axis=0))

    # Pool slices for domain-matched hard-negative mining
    pool_ranges = {
        "hs": (0, off_hd),
        "ho_doc": (off_hd, off_hm),
        "ho_msg": (off_hm, len(all_new_docs)),
    }
    s1_all = new_t1_q.astype(np.float32) @ new_t1_d.astype(np.float32).T
    s2_all = new_t2_q.astype(np.float32) @ new_t2_d.astype(np.float32).T
    s_ens = 0.5 * (s1_all + s2_all)

    new_rows: list[dict[str, Any]] = []
    fn_skipped = 0
    for it in raw_items:
        is_t_query = it.get("teacher_is_query", not it["symmetric"])
        qloc = q_to_loc[(is_t_query, it["query"])]
        p_loc = it["pos_loc"]
        excl = it["excl_locs"]
        thr1 = float(s1_all[qloc, p_loc]) * args.fn_ratio
        thr2 = float(s2_all[qloc, p_loc]) * args.fn_ratio

        lo, hi = pool_ranges[it["pool"]]
        sub_scores = s_ens[qloc, lo:hi]
        top_local = np.argsort(-sub_scores)[:100]

        chosen_negs: list[int] = []
        # Up to 3 verified same-timeline non-gold distractors
        for c in it["same_tl_negs"]:
            if c in excl or c in chosen_negs:
                continue
            if float(s1_all[qloc, c]) > thr1 or float(s2_all[qloc, c]) > thr2:
                fn_skipped += 1
                continue
            chosen_negs.append(c)
            if len(chosen_negs) >= 3:
                break
        # Fill remaining hard-neg slots from same-pool dual-teacher top confusers
        for rel in top_local:
            c = lo + int(rel)
            if c in excl or c in chosen_negs:
                continue
            if float(s1_all[qloc, c]) > thr1 or float(s2_all[qloc, c]) > thr2:
                fn_skipped += 1
                continue
            chosen_negs.append(c)
            if len(chosen_negs) >= args.n_hard_negs:
                break

        row = {
            "id": it["id"],
            "task": it["task"],
            "group_id": it["group_id"],
            "query": it["query"],
            "positive": all_new_docs[p_loc],
            "negatives": [all_new_docs[c] for c in chosen_negs],
            "tq_idx": q_off + qloc,
            "td_pos_idx": d_off + p_loc,
            "td_neg_idxs": [d_off + c for c in chosen_negs],
            "weight": it["weight"],
            "symmetric": it["symmetric"],
            "force_unprefixed_query": bool(it.get("force_unprefixed_query", False)),
        }
        if it["query_prefix"]:
            row["query_prefix"] = it["query_prefix"]
        new_rows.append(row)

    all_rows = replay_rows + new_rows
    rng.shuffle(all_rows)
    out_jsonl = out_dir / "train_v2e.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    meta = {
        "total_rows": len(all_rows),
        "replay_rows": len(replay_rows),
        "new_rows_by_task": dict(task_counts),
        "fn_skipped": fn_skipped,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "v2e_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[v2e-data] DONE -> {out_jsonl}: {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
