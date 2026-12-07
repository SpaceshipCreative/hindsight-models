#!/usr/bin/env python3
"""
Zero-PII Honcho-Native Benchmark Builder & Evaluator on an isolated workspace
(`harrier-public-eval` / `harrier-public-train`).

Safety guarantee:
  Hard allowlist: ALLOWED_WORKSPACES = {"harrier-public-eval", "harrier-public-train"}.
  Never reads, modifies, or queries any other workspace on Honcho.

Subcommands:
  ingest  --timelines-json ... --workspace harrier-public-eval --reset
  export  --timelines-json ... --workspace harrier-public-eval --out-json ...
  build   --export-json ...    --out-json ...
  eval    --bench-json ...     --out-json ... --models label=/path ...
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import time
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

ALLOWED_WORKSPACES = frozenset({"harrier-public-eval", "harrier-public-train"})


def honcho_req(base_url: str, method: str, path: str, body: dict | None = None, timeout: int = 120) -> tuple[int, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"}
    r = urllib.request.Request(base_url.rstrip("/") + path, data=data, method=method, headers=headers)
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return resp.status, (json.loads(raw) if raw.strip() else {})


def parse_turns(content: str, user_peer: str, assistant_peer: str = "assistant") -> list[tuple[str, str]]:
    """Split 'User: ...\\nAssistant: ...' text into ordered (peer_id, text) turns."""
    lines = content.splitlines()
    turns: list[tuple[str, str]] = []
    cur_peer: str | None = None
    cur_buf: list[str] = []
    for ln in lines:
        m = re.match(r"^\s*(User|Assistant|Human|AI)\s*:\s*(.*)$", ln, flags=re.IGNORECASE)
        if m:
            if cur_peer is not None and cur_buf:
                turns.append((cur_peer, "\n".join(cur_buf).strip()))
            role = m.group(1).lower()
            cur_peer = user_peer if role in ("user", "human") else assistant_peer
            cur_buf = [m.group(2)]
        else:
            if cur_peer is None:
                cur_peer = user_peer
            cur_buf.append(ln)
    if cur_peer is not None and cur_buf:
        turns.append((cur_peer, "\n".join(cur_buf).strip()))
    return [(p, t) for p, t in turns if t]


def load_timelines(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        obj = json.loads(raw)
        return obj["timelines"] if isinstance(obj, dict) and "timelines" in obj else obj
    return [json.loads(l) for l in raw.splitlines() if l.strip()]


def wait_queue(base_url: str, wid: str, label: str, max_wait_s: int = 1800, task_filter: str | None = None) -> None:
    t0 = time.time()
    last_print = -999.0
    while time.time() - t0 < max_wait_s:
        try:
            sql = f"SELECT task_type, processed, COUNT(*) FROM queue WHERE workspace_name='{wid}' GROUP BY task_type, processed;"
            out = subprocess.check_output(
                ["docker", "exec", "honcho-database-1", "psql", "-U", "postgres", "-d", "postgres", "-t", "-A", "-c", sql],
                text=True,
            )
            counts: dict[str, int] = {}
            for line in out.splitlines():
                if "|" in line:
                    t, p, c = line.split("|")
                    counts[f"{t}_{p}"] = int(c)
            if task_filter:
                rem = counts.get(f"{task_filter}_f", 0)
            else:
                rem = sum(v for k, v in counts.items() if k.endswith("_f") and not k.startswith("webhook"))
        except Exception as e:
            print(f"  [{label}] queue check error: {e}", flush=True)
            time.sleep(5)
            continue
        if time.time() - last_print >= 20 or rem == 0:
            print(f"  [{label}] ({time.time()-t0:.0f}s): rem={rem} counts={counts}", flush=True)
            last_print = time.time()
        if rem == 0:
            return
        time.sleep(10)
    print(f"  [{label}] WARNING: timed out waiting for queue after {max_wait_s}s", flush=True)


def cmd_ingest(args: argparse.Namespace) -> None:
    wid = args.workspace
    if wid not in ALLOWED_WORKSPACES:
        raise ValueError(f"REFUSED: workspace={wid!r} not in ALLOWED_WORKSPACES={sorted(ALLOWED_WORKSPACES)}")
    base = args.honcho_url
    timelines = load_timelines(Path(args.timelines_json))

    if args.reset:
        try:
            st, _ = honcho_req(base, "DELETE", f"/v3/workspaces/{wid}")
            print(f"[honcho-ingest:{wid}] Deleted existing public workspace (HTTP {st})", flush=True)
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise

    st, res = honcho_req(base, "POST", "/v3/workspaces", {"id": wid, "metadata": {"zero_pii": True}})
    print(f"[honcho-ingest:{wid}] Created workspace (HTTP {st}): {res.get('id')}", flush=True)

    # Create assistant peer once
    honcho_req(base, "POST", f"/v3/workspaces/{wid}/peers", {"id": "assistant", "metadata": {"role": "assistant"}})

    total_msgs = 0
    total_sess = 0
    t0 = time.time()
    for tl in timelines:
        tid = tl["timeline_id"]
        user_peer = f"{tid}_user"
        honcho_req(
            base,
            "POST",
            f"/v3/workspaces/{wid}/peers",
            {"id": user_peer, "metadata": {"persona": tl["persona"], "org": tl["org"], "domain": tl["domain"]}},
        )
        sessions_sorted = sorted(tl["sessions"], key=lambda x: x["session_idx"])
        g = max(1, int(args.group_sessions))
        for gi in range(0, len(sessions_sorted), g):
            chunk = sessions_sorted[gi : gi + g]
            sid = chunk[0]["document_id"] if g == 1 else f"{tid}_g{gi//g + 1:02d}"
            honcho_req(
                base,
                "POST",
                f"/v3/workspaces/{wid}/sessions",
                {
                    "id": sid,
                    "metadata": {"timeline_id": tid, "domain": tl["domain"], "sessions": [s["document_id"] for s in chunk]},
                    "peers": {
                        user_peer: {"observe_me": True, "observe_others": False},
                        "assistant": {"observe_me": False, "observe_others": True},
                    },
                },
            )
            msgs = []
            for sess in chunk:
                turns = parse_turns(sess["content"], user_peer, "assistant")
                base_ts = datetime.fromisoformat(sess["timestamp"].replace("Z", "+00:00"))
                for idx, (peer_id, txt) in enumerate(turns):
                    ts = (base_ts + timedelta(seconds=30 * idx)).isoformat()
                    msgs.append({
                        "content": txt,
                        "peer_id": peer_id,
                        "created_at": ts,
                        "metadata": {"timeline_id": tid, "session_id": sess["document_id"], "turn_idx": idx},
                    })
            honcho_req(base, "POST", f"/v3/workspaces/{wid}/sessions/{sid}/messages", {"messages": msgs})
            total_msgs += len(msgs)
            total_sess += 1
        print(f"  [honcho-ingest:{wid}] {tid}: posted {len(sessions_sorted)} eps in {(len(sessions_sorted)+g-1)//g} sess (cumul {total_sess} sess, {total_msgs} msgs, {time.time()-t0:.1f}s)", flush=True)

    print(f"[honcho-ingest:{wid}] Waiting for Honcho deriver queue to finish...", flush=True)
    wait_queue(base, wid, f"deriver:{wid}", max_wait_s=args.max_wait)

    if not args.skip_dream:
        print(f"[honcho-ingest:{wid}] Scheduling Honcho omni dreams for {len(timelines)} personas...", flush=True)
        for tl in timelines:
            tid = tl["timeline_id"]
            user_peer = f"{tid}_user"
            try:
                honcho_req(
                    base,
                    "POST",
                    f"/v3/workspaces/{wid}/schedule_dream",
                    {"observer": "assistant", "observed": user_peer, "dream_type": "omni"},
                )
            except Exception as e:
                print(f"  [dream:{tid}] warning: {e}", flush=True)
        # Brief pause for dream tasks to enqueue, then wait for queue to drain
        time.sleep(5)
        wait_queue(base, wid, f"dream:{wid}", max_wait_s=args.max_wait)
    print(f"[honcho-ingest:{wid}] INGEST + DERIVE + DREAM COMPLETE ({time.time()-t0:.1f}s)", flush=True)


def run_docker_pg_json(container: str, sql: str) -> list[dict[str, Any]]:
    wrapped = f"SELECT COALESCE(json_agg(t), '[]'::json) FROM ({sql}) t;"
    res = subprocess.run(
        ["docker", "exec", container, "psql", "-U", "postgres", "-d", "postgres", "-t", "-A", "-c", wrapped],
        capture_output=True,
        text=True,
        check=True,
    )
    raw = res.stdout.strip()
    start = raw.find("[")
    end = raw.rfind("]")
    if start >= 0 and end > start:
        return json.loads(raw[start : end + 1])
    raise RuntimeError(f"Failed to parse JSON from psql:\n{raw[:400]}\n{res.stderr[:400]}")


def cmd_export(args: argparse.Namespace) -> None:
    wid = args.workspace
    if wid not in ALLOWED_WORKSPACES:
        raise ValueError(f"REFUSED: workspace={wid!r} not in ALLOWED_WORKSPACES")
    c = args.pg_container

    docs_sql = f"""
        SELECT id, content, session_name, observer, observed, level, times_derived, source_ids, created_at::text AS created_at
        FROM documents
        WHERE workspace_name = '{wid}' AND deleted_at IS NULL
        ORDER BY created_at, id
    """
    msgs_sql = f"""
        SELECT id::text AS id, public_id, content, peer_name, session_name, seq_in_session, created_at::text AS created_at
        FROM messages
        WHERE workspace_name = '{wid}' AND deleted_at IS NULL
        ORDER BY session_name, seq_in_session
    """
    csm_sql = f"""
        SELECT conclusion_id, message_id
        FROM conclusion_source_messages
        WHERE workspace_name = '{wid}'
    """
    ds_sql = f"""
        SELECT derived_id, source_id
        FROM document_sources
        WHERE workspace_name = '{wid}'
    """
    docs = run_docker_pg_json(c, docs_sql)
    msgs = run_docker_pg_json(c, msgs_sql)
    csm = run_docker_pg_json(c, csm_sql)
    ds = run_docker_pg_json(c, ds_sql)

    for d in docs:
        obs = d.get("observed") or ""
        sn = d.get("session_name") or ""
        if obs.endswith("_user"):
            d["timeline_id"] = obs[:-5]
        elif "_s" in sn:
            d["timeline_id"] = sn.split("_s")[0]
        elif "_g" in sn:
            d["timeline_id"] = sn.split("_g")[0]
        else:
            d["timeline_id"] = ""

    for m in msgs:
        sn = m.get("session_name") or ""
        if "_s" in sn:
            m["timeline_id"] = sn.split("_s")[0]
        elif "_g" in sn:
            m["timeline_id"] = sn.split("_g")[0]
        else:
            m["timeline_id"] = ""

    by_level: dict[str, int] = defaultdict(int)
    for d in docs:
        by_level[str(d.get("level"))] += 1

    # Parity check on 3 documents + 2 messages against TEI :8002
    parity = []
    if args.tei_url:
        sample_docs = docs[:3]
        if sample_docs:
            ids_str = ",".join("'" + d["id"] + "'" for d in sample_docs)
            stored_rows = run_docker_pg_json(
                c,
                f"SELECT id, embedding::text AS emb FROM documents WHERE workspace_name = '{wid}' AND id IN ({ids_str}) AND embedding IS NOT NULL",
            )
            stored = {r["id"]: json.loads(r["emb"]) for r in stored_rows}
            present = [d for d in sample_docs if d["id"] in stored]
            if present:
                req = urllib.request.Request(
                    args.tei_url.rstrip("/") + "/embed",
                    data=json.dumps({"inputs": [d["content"] for d in present]}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                vecs = json.loads(urllib.request.urlopen(req, timeout=30).read().decode())
                for d, v in zip(present, vecs):
                    sv = stored[d["id"]]
                    dot = sum(a * b for a, b in zip(v, sv))
                    na = math.sqrt(sum(a * a for a in v))
                    nb = math.sqrt(sum(b * b for b in sv))
                    parity.append({"type": "document", "level": d["level"], "cos": round(dot / (na * nb), 6), "sample": d["content"][:90]})

    timelines = load_timelines(Path(args.timelines_json))
    out = {
        "workspace_id": wid,
        "counts": {
            "documents": len(docs),
            "by_level": dict(by_level),
            "messages": len(msgs),
            "conclusion_source_messages": len(csm),
            "document_sources": len(ds),
        },
        "tei_parity": parity,
        "documents": docs,
        "messages": msgs,
        "conclusion_source_messages": csm,
        "document_sources": ds,
        "timelines": timelines,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[honcho-export:{wid}] counts={json.dumps(out['counts'])}", flush=True)
    if parity:
        print(f"[honcho-export:{wid}] TEI parity: {parity}", flush=True)


def jina_rerank(rerank_url: str, model: str, query: str, documents: list[str], max_retries: int = 3) -> list[float]:
    if not documents:
        return []
    payload = {"model": model, "query": query, "documents": documents, "top_n": len(documents)}
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(
                rerank_url,
                data=json.dumps(payload).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            scores = [0.0] * len(documents)
            for item in data.get("results", []):
                scores[item["index"]] = float(item["relevance_score"])
            return scores
        except Exception as e:
            last_err = e
            time.sleep(1.0 * attempt)
    raise RuntimeError(f"Jina rerank failed: {last_err}")


def cmd_build(args: argparse.Namespace) -> None:
    exp = json.loads(Path(args.export_json).read_text())
    docs = exp["documents"]
    msgs = exp["messages"]
    timelines = exp["timelines"]
    csm = exp["conclusion_source_messages"]
    ds = exp["document_sources"]

    # Preflight Jina
    _ = jina_rerank(args.rerank_url, args.rerank_model, "ping", ["pong"])
    print(f"[honcho-build] Jina preflight OK ({args.rerank_url})", flush=True)

    tl_to_docs: dict[str, list[dict]] = defaultdict(list)
    for d in docs:
        if d.get("timeline_id"):
            tl_to_docs[d["timeline_id"]].append(d)

    tl_to_msgs: dict[str, list[dict]] = defaultdict(list)
    for m in msgs:
        if m.get("timeline_id"):
            tl_to_msgs[m["timeline_id"]].append(m)

    doc_queries = []
    msg_queries = []
    skipped_doc = 0
    skipped_msg = 0

    for tl in timelines:
        tid = tl["timeline_id"]
        t_docs = tl_to_docs.get(tid, [])
        t_msgs = tl_to_msgs.get(tid, [])
        for qi, qobj in enumerate(tl["queries"]):
            q_text = qobj["query"].strip()
            q_type = qobj.get("query_type", "general")
            exp_ans = qobj.get("expected_answer", "")
            src_sess = {f"{tid}_s{int(s):02d}" for s in (qobj.get("source_sessions") or [])}
            verify_q = f"{q_text} (Answer: {exp_ans})" if exp_ans else q_text

            # 1) Honcho Conclusions (documents)
            if t_docs:
                c_texts = [d["content"] for d in t_docs]
                sq = jina_rerank(args.rerank_url, args.rerank_model, q_text, c_texts)
                sv = jina_rerank(args.rerank_url, args.rerank_model, verify_q, c_texts)
                sc = [0.5 * a + 0.5 * b for a, b in zip(sq, sv)]
                ranked = sorted(zip(t_docs, sc), key=lambda x: x[1], reverse=True)
                top = ranked[0][1]
                if top >= args.min_gold_score:
                    golds = [d["id"] for d, s in ranked[:5] if s >= max(args.min_gold_score, top * 0.78)][:4]
                    doc_queries.append({
                        "qid": f"{tid}_q{qi+1:02d}",
                        "timeline_id": tid,
                        "domain": tl["domain"],
                        "query": q_text,
                        "query_type": q_type,
                        "expected_answer": exp_ans,
                        "gold_ids": golds,
                        "top_score": round(top, 4),
                    })
                else:
                    skipped_doc += 1

            # 2) Honcho Messages (raw turns)
            if t_msgs:
                m_texts = [m["content"] for m in t_msgs]
                sq = jina_rerank(args.rerank_url, args.rerank_model, q_text, m_texts)
                sv = jina_rerank(args.rerank_url, args.rerank_model, verify_q, m_texts)
                sc = [0.5 * a + 0.5 * b for a, b in zip(sq, sv)]
                ranked = sorted(zip(t_msgs, sc), key=lambda x: x[1], reverse=True)
                top = ranked[0][1]
                if top >= args.min_gold_score:
                    golds = []
                    for m, s in ranked[:6]:
                        in_src = m.get("session_name") in src_sess
                        thr = max(args.min_gold_score, top * (0.75 if in_src else 0.85))
                        if s >= thr and len(golds) < 4:
                            golds.append(m["public_id"])
                    if golds:
                        msg_queries.append({
                            "qid": f"{tid}_q{qi+1:02d}",
                            "timeline_id": tid,
                            "domain": tl["domain"],
                            "query": q_text,
                            "query_type": q_type,
                            "expected_answer": exp_ans,
                            "gold_ids": golds,
                            "top_score": round(top, 4),
                        })
                    else:
                        skipped_msg += 1
                else:
                    skipped_msg += 1

    # Link pairs: conclusion <-> source message, derived <-> source doc, unrelated conclusions
    doc_ids = {d["id"] for d in docs}
    msg_pub_ids = {m["public_id"] for m in msgs}
    msg_id_to_pub = {m["id"]: m["public_id"] for m in msgs}

    conc_msg_pairs = []
    for row in csm:
        cid = row["conclusion_id"]
        mid = row["message_id"]
        mpub = mid if mid in msg_pub_ids else msg_id_to_pub.get(mid)
        if cid in doc_ids and mpub:
            conc_msg_pairs.append([cid, mpub])

    dream_src_pairs = [
        [r["derived_id"], r["source_id"]]
        for r in ds
        if r["derived_id"] in doc_ids and r["source_id"] in doc_ids
    ]

    rng = random.Random(42)
    unrel_doc_pairs = []
    for _ in range(3000):
        if len(unrel_doc_pairs) >= 600 or len(docs) < 2:
            break
        a, b = rng.sample(docs, 2)
        if a["timeline_id"] != b["timeline_id"]:
            unrel_doc_pairs.append([a["id"], b["id"]])

    out = {
        "workspace_id": exp["workspace_id"],
        "counts": {
            "documents": len(docs),
            "by_level": exp["counts"]["by_level"],
            "messages": len(msgs),
            "doc_queries": len(doc_queries),
            "skipped_doc_queries": skipped_doc,
            "msg_queries": len(msg_queries),
            "skipped_msg_queries": skipped_msg,
            "conc_msg_pairs": len(conc_msg_pairs),
            "dream_src_pairs": len(dream_src_pairs),
        },
        "documents": docs,
        "messages": msgs,
        "doc_queries": doc_queries,
        "msg_queries": msg_queries,
        "pairs": {
            "conclusion_to_message": conc_msg_pairs[:1000],
            "dreamed_to_source_doc": dream_src_pairs[:1000],
            "unrelated_docs": unrel_doc_pairs,
        },
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[honcho-build] Saved -> {args.out_json}: {json.dumps(out['counts'])}", flush=True)


def encode_hf(model_dir: str, texts: list[str], batch_size: int = 32, max_len: int = 2048, device: str = "cuda:0") -> np.ndarray:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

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
            emb = F.normalize(h[:, -1, :].float(), p=2, dim=-1).cpu().numpy()
            if out is None:
                out = np.zeros((len(texts), emb.shape[1]), dtype=np.float32)
            out[idxs] = emb
    del model
    torch.cuda.empty_cache()
    return out


def encode_tei(url: str, texts: list[str], batch_size: int = 32) -> np.ndarray:
    vecs = []
    for i in range(0, len(texts), batch_size):
        req = urllib.request.Request(
            url.rstrip("/") + "/embed",
            data=json.dumps({"inputs": texts[i : i + batch_size]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        vecs.extend(json.loads(urllib.request.urlopen(req, timeout=60).read().decode()))
    arr = np.asarray(vecs, dtype=np.float32)
    return arr / np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12, None)


def encode_vllm(url: str, model: str, texts: list[str], batch_size: int = 32) -> np.ndarray:
    vecs = []
    for i in range(0, len(texts), batch_size):
        req = urllib.request.Request(
            url,
            data=json.dumps({"model": model, "input": texts[i : i + batch_size]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        data = json.loads(urllib.request.urlopen(req, timeout=120).read().decode())
        vecs.extend([d["embedding"] for d in sorted(data["data"], key=lambda x: x["index"])])
    arr = np.asarray(vecs, dtype=np.float32)
    return arr / np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12, None)


def score_retrieval(q_emb: np.ndarray, d_emb: np.ndarray, queries: list[dict], id_to_idx: dict[str, int]) -> dict[str, Any]:
    sims = q_emb @ d_emb.T
    n_docs = sims.shape[1]
    rng = random.Random(42)

    def calc(idxs: list[int]) -> dict[str, Any]:
        r1 = r10 = r50 = mrr10 = ndcg10 = 0.0
        pos_m = []
        rand_v = []
        for qi in idxs:
            q = queries[qi]
            golds = {id_to_idx[g] for g in q["gold_ids"] if g in id_to_idx}
            if not golds:
                continue
            row = sims[qi]
            k50 = min(50, n_docs)
            top = np.argpartition(-row, k50 - 1)[:k50]
            top = top[np.argsort(-row[top])]
            r1 += 1.0 if int(top[0]) in golds else 0.0
            r10 += len(set(top[:10].tolist()) & golds) / len(golds)
            r50 += len(set(top[:50].tolist()) & golds) / len(golds)
            rr = dcg = 0.0
            for rank, di in enumerate(top[:10], 1):
                if int(di) in golds:
                    if rr == 0.0:
                        rr = 1.0 / rank
                    dcg += 1.0 / math.log2(rank + 1)
            idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(golds), 10) + 1))
            mrr10 += rr
            ndcg10 += dcg / idcg if idcg > 0 else 0.0
            pos_m.append(max(float(row[g]) for g in golds))
            got = 0
            while got < 10:
                ri = rng.randrange(n_docs)
                if ri not in golds:
                    rand_v.append(float(row[ri]))
                    got += 1
        n = len(pos_m)
        pa = np.asarray(pos_m, dtype=np.float32)
        ra = np.asarray(rand_v, dtype=np.float32)
        return {
            "n": n,
            "R@1": round(100.0 * r1 / n, 2),
            "R@10": round(100.0 * r10 / n, 2),
            "R@50": round(100.0 * r50 / n, 2),
            "MRR@10": round(100.0 * mrr10 / n, 2),
            "nDCG@10": round(100.0 * ndcg10 / n, 2),
            "pos_mean": round(float(pa.mean()), 4),
            "rand_mean": round(float(ra.mean()), 4),
            "margin": round(float(pa.mean() - ra.mean()), 4),
        }

    overall = calc(list(range(len(queries))))
    by_type = {}
    buckets = defaultdict(list)
    for i, q in enumerate(queries):
        buckets[q["query_type"]].append(i)
    for qt, idxs in sorted(buckets.items()):
        by_type[qt] = calc(idxs)
    return {"overall": overall, "by_query_type": by_type}


def cmd_eval(args: argparse.Namespace) -> None:
    bench = json.loads(Path(args.bench_json).read_text())
    docs = bench["documents"]
    msgs = bench["messages"]
    doc_queries = bench["doc_queries"]
    msg_queries = bench["msg_queries"]

    doc_id_to_idx = {d["id"]: i for i, d in enumerate(docs)}
    msg_id_to_idx = {m["public_id"]: i for i, m in enumerate(msgs)}

    doc_texts = [d["content"] for d in docs]
    msg_texts = [m["content"] for m in msgs]
    dq_texts = [q["query"] for q in doc_queries]
    mq_texts = [q["query"] for q in msg_queries]

    def run_encoder(spec_val: str, texts: list[str]) -> np.ndarray:
        if spec_val.startswith("tei:"):
            return encode_tei(spec_val[4:], texts, batch_size=args.batch_size)
        if spec_val.startswith("vllm:"):
            _, model_name, url = spec_val.split("|", 2)
            return encode_vllm(url, model_name, texts, batch_size=args.batch_size)
        return encode_hf(spec_val, texts, batch_size=args.batch_size, device=args.device)

    results = {}
    for spec in args.models:
        label, target = spec.split("=", 1)
        t0 = time.time()
        print(f"\n[honcho-eval] {label} (UNPREFIXED — exact Honcho runtime)...", flush=True)
        d_emb = run_encoder(target, doc_texts) if doc_texts else np.zeros((0, 1))
        m_emb = run_encoder(target, msg_texts) if msg_texts else np.zeros((0, 1))
        dq_emb = run_encoder(target, dq_texts) if dq_texts else np.zeros((0, 1))
        mq_emb = run_encoder(target, mq_texts) if mq_texts else np.zeros((0, 1))

        res_doc = score_retrieval(dq_emb, d_emb, doc_queries, doc_id_to_idx) if doc_queries else {}
        res_msg = score_retrieval(mq_emb, m_emb, msg_queries, msg_id_to_idx) if msg_queries else {}

        # Pairwise cosine checks
        pairs = bench["pairs"]
        cm_vals = [float(np.dot(d_emb[doc_id_to_idx[a]], m_emb[msg_id_to_idx[b]])) for a, b in pairs["conclusion_to_message"] if a in doc_id_to_idx and b in msg_id_to_idx]
        ds_vals = [float(np.dot(d_emb[doc_id_to_idx[a]], d_emb[doc_id_to_idx[b]])) for a, b in pairs["dreamed_to_source_doc"] if a in doc_id_to_idx and b in doc_id_to_idx]
        un_vals = [float(np.dot(d_emb[doc_id_to_idx[a]], d_emb[doc_id_to_idx[b]])) for a, b in pairs["unrelated_docs"] if a in doc_id_to_idx and b in doc_id_to_idx]
        pair_stats = {
            "conclusion_to_message": round(float(np.mean(cm_vals)), 4) if cm_vals else None,
            "dreamed_to_source_doc": round(float(np.mean(ds_vals)), 4) if ds_vals else None,
            "unrelated_docs": round(float(np.mean(un_vals)), 4) if un_vals else None,
        }
        results[label] = {
            "conclusions": res_doc,
            "messages": res_msg,
            "pair_cosines": pair_stats,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        od = res_doc.get("overall", {})
        om = res_msg.get("overall", {})
        print(
            f"  [{label:18s}] CONCLUSIONS: nDCG@10={od.get('nDCG@10',0):5.2f} R@1={od.get('R@1',0):5.2f} R@10={od.get('R@10',0):5.2f} (margin={od.get('margin',0):.3f}) | "
            f"MESSAGES: nDCG@10={om.get('nDCG@10',0):5.2f} R@1={om.get('R@1',0):5.2f} R@10={om.get('R@10',0):5.2f} | pairs={pair_stats}",
            flush=True,
        )

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps({"workspace_id": bench["workspace_id"], "counts": bench["counts"], "results": results}, indent=2))
    print(f"\n[honcho-eval] Saved -> {args.out_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("ingest")
    pi.add_argument("--timelines-json", required=True)
    pi.add_argument("--workspace", default="harrier-public-eval")
    pi.add_argument("--honcho-url", default="http://127.0.0.1:8000")
    pi.add_argument("--reset", action="store_true")
    pi.add_argument("--skip-dream", action="store_true")
    pi.add_argument("--group-sessions", type=int, default=1, help="Group N episodes per Honcho session (>512 tokens triggers immediate derivation)")
    pi.add_argument("--max-wait", type=int, default=900)

    pe = sub.add_parser("export")
    pe.add_argument("--timelines-json", required=True)
    pe.add_argument("--workspace", default="harrier-public-eval")
    pe.add_argument("--pg-container", default="honcho-database-1")
    pe.add_argument("--tei-url", default="http://127.0.0.1:8002")
    pe.add_argument("--out-json", required=True)

    pb = sub.add_parser("build")
    pb.add_argument("--export-json", required=True)
    pb.add_argument("--out-json", required=True)
    pb.add_argument("--rerank-url", default="http://127.0.0.1:8003/v1/rerank")
    pb.add_argument("--rerank-model", default="jinaai/jina-reranker-v3.5")
    pb.add_argument("--min-gold-score", type=float, default=0.35)

    pv = sub.add_parser("eval")
    pv.add_argument("--bench-json", required=True)
    pv.add_argument("--out-json", required=True)
    pv.add_argument("--device", default="cuda:0")
    pv.add_argument("--batch-size", type=int, default=32)
    pv.add_argument("--models", nargs="+", required=True)

    args = ap.parse_args()
    if args.cmd == "ingest":
        cmd_ingest(args)
    elif args.cmd == "export":
        cmd_export(args)
    elif args.cmd == "build":
        cmd_build(args)
    elif args.cmd == "eval":
        cmd_eval(args)


if __name__ == "__main__":
    main()
