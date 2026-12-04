"""Option-B (Apache 2.0 / MIT) System-1 Council of Teachers scoring & consensus aggregation.

Scores clean-room Hindsight / Honcho / General-DI JSONL datasets against multiple non-GLiDE
27B-31B System-1 decision models speaking `/v1/systemone`, then pools calibrated probabilities
into soft-KL + JSD uncertainty-weighted targets directly consumable by `train_glide_lora.py`.

Default Option-B Council (100% Apache 2.0 / MIT — clean for public HuggingFace releases):
  1. `bison1` : baselabs/bison-1 (31B Gemma 4, 128K, weight 0.40) — OpenRouter/Baseten API or local vLLM
  2. `karpo`  : MachinePulseAI/karpo-decision-31B (31B Gemma 4, 32K, weight 0.30) — local Blackwell server
  3. `pplx`   : perplexity-ai/pplx-decider-v1.3 (27B Qwen3.8, 262K, weight 0.30) — OpenRouter/Perplexity API or local vLLM

Examples:
  # 1. Score with Bison-1 via OpenRouter (with reversed choice order for AA-Symmetry)
  python score_council.py score --preset bison1 --input data_v5/raw.jsonl \\
      --output data_v5/scores_bison1.jsonl --permute-mode reverse --api-key-env OPENROUTER_API_KEY

  # 2. Score with Karpo-31B locally on Blackwell (canonical choice order)
  python score_council.py score --preset karpo --input data_v5/raw.jsonl \\
      --output data_v5/scores_karpo.jsonl --base-url http://127.0.0.1:8001/v1/systemone

  # 3. Score with Perplexity Decider v1.3 via OpenRouter (cyclic choice order)
  python score_council.py score --preset pplx --input data_v5/raw.jsonl \\
      --output data_v5/scores_pplx.jsonl --permute-mode cyclic --api-key-env OPENROUTER_API_KEY

  # 4. Aggregate council probabilities + JSD uncertainty scores -> train-ready JSONL
  python score_council.py aggregate \\
      --raw data_v5/raw.jsonl \\
      --scores bison1=data_v5/scores_bison1.jsonl karpo=data_v5/scores_karpo.jsonl pplx=data_v5/scores_pplx.jsonl \\
      --weights bison1=0.40 karpo=0.30 pplx=0.30 \\
      --output data_v5/council_train.jsonl \\
      --quarantine data_v5/council_quarantine.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx

OPTION_B_PRESETS: dict[str, dict[str, Any]] = {
    "bison1": {
        "model": "baselabs/bison-1",
        "base_url": "https://openrouter.ai/api/v1/systemone",
        "default_weight": 0.40,
        "license": "Apache-2.0 + MIT",
    },
    "karpo": {
        "model": "MachinePulseAI/karpo-decision-31B",
        "base_url": "http://127.0.0.1:8001/v1/systemone",
        "default_weight": 0.30,
        "license": "Apache-2.0",
    },
    "pplx": {
        "model": "perplexity-ai/pplx-decider-v1.3",
        "base_url": "https://openrouter.ai/api/v1/systemone",
        "default_weight": 0.30,
        "license": "Apache-2.0",
    },
}


def row_key(row: dict[str, Any], idx: int) -> str:
    if row.get("id") is not None:
        return str(row["id"])
    blob = json.dumps({"state": row["state"], "question": row["question"]}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16] + f"_{idx}"


def canonical_option_keys(question: dict[str, Any]) -> list[str]:
    qtype = question["type"]
    if qtype == "noul":
        return ["true", "false"]
    if qtype == "choice":
        crit = question.get("criteria")
        if isinstance(crit, dict):
            return list(crit.keys())
        if isinstance(crit, list):
            return [str(c) for c in crit]
    if qtype == "score":
        crit = question.get("criteria") or []
        return [str(i) for i in range(len(crit))]
    raise ValueError(f"Unsupported question type: {qtype}")


def permute_question(question: dict[str, Any], mode: str, shift: int = 1) -> tuple[dict[str, Any], list[int]]:
    """Return a permuted copy of `question` and `perm` where `perm_opts[j] == orig_opts[perm[j]]`."""
    qtype = question["type"]
    keys = canonical_option_keys(question)
    n = len(keys)
    ident = list(range(n))
    if qtype != "choice" or mode == "canonical" or n < 2:
        return dict(question), ident

    if mode == "reverse":
        perm = list(reversed(ident))
    elif mode == "cyclic":
        s = shift % n
        if s == 0:
            s = 1
        perm = ident[s:] + ident[:s]
    else:
        return dict(question), ident

    q_copy = dict(question)
    crit = question["criteria"]
    if isinstance(crit, dict):
        items = list(crit.items())
        q_copy["criteria"] = {items[i][0]: items[i][1] for i in perm}
    elif isinstance(crit, list):
        q_copy["criteria"] = [crit[i] for i in perm]
    return q_copy, perm


def extract_probs(ans: dict[str, Any], question: dict[str, Any]) -> list[float]:
    """Normalize `/v1/systemone` response formats across providers into canonical probability vector."""
    qtype = question["type"]
    keys = canonical_option_keys(question)
    n = len(keys)
    raw_probs = ans.get("probabilities")

    if qtype == "noul":
        if isinstance(raw_probs, dict):
            p_true = raw_probs.get("true", raw_probs.get("yes", raw_probs.get(True)))
            p_false = raw_probs.get("false", raw_probs.get("no", raw_probs.get(False)))
            if p_true is not None and p_false is not None:
                vec = [float(p_true), float(p_false)]
            elif p_true is not None:
                pt = max(0.0, min(1.0, float(p_true)))
                vec = [pt, 1.0 - pt]
            else:
                vals = list(raw_probs.values())
                vec = [float(vals[0]), float(vals[1])]
        elif isinstance(raw_probs, list) and len(raw_probs) >= 2:
            vec = [float(raw_probs[0]), float(raw_probs[1])]
        elif "probability" in ans:
            pt = max(0.0, min(1.0, float(ans["probability"])))
            vec = [pt, 1.0 - pt]
        elif "noul" in ans and isinstance(ans["noul"], (int, float)):
            pt = max(0.0, min(1.0, float(ans["noul"])))
            vec = [pt, 1.0 - pt]
        else:
            raise ValueError(f"Cannot parse noul probabilities from: {ans}")
    elif qtype == "score":
        if isinstance(raw_probs, list) and len(raw_probs) == n:
            vec = [float(x) for x in raw_probs]
        elif isinstance(raw_probs, dict):
            crit_texts = question.get("criteria") or []
            vec = []
            for idx in range(n):
                if str(idx) in raw_probs:
                    vec.append(float(raw_probs[str(idx)]))
                elif idx in raw_probs:
                    vec.append(float(raw_probs[idx]))
                elif idx < len(crit_texts) and crit_texts[idx] in raw_probs:
                    vec.append(float(raw_probs[crit_texts[idx]]))
                else:
                    raise ValueError(f"Missing score bin {idx} in {raw_probs}")
        else:
            raise ValueError(f"Cannot parse score probabilities from: {ans}")
    else:  # choice
        if isinstance(raw_probs, dict):
            vec = [float(raw_probs[k]) for k in keys]
        elif isinstance(raw_probs, list) and len(raw_probs) == n:
            vec = [float(x) for x in raw_probs]
        else:
            raise ValueError(f"Cannot parse choice probabilities from: {ans}")

    vec = [max(1e-8, float(v)) for v in vec]
    s = sum(vec)
    return [v / s for v in vec]


def unpermute_probs(probs: list[float], perm: list[int]) -> list[float]:
    """Map probabilities from permuted order back to canonical order."""
    out = [0.0] * len(probs)
    for j_perm, orig_i in enumerate(perm):
        out[orig_i] = probs[j_perm]
    return out


def compute_jsd(prob_vecs: list[list[float]], weights: list[float]) -> float:
    """Weighted generalized Jensen-Shannon Divergence in nats (bounded by ln(M))."""
    if len(prob_vecs) < 2:
        return 0.0
    w_sum = sum(weights)
    nw = [w / w_sum for w in weights]
    n_opts = len(prob_vecs[0])
    m_vec = [sum(nw[t] * prob_vecs[t][i] for t in range(len(prob_vecs))) for i in range(n_opts)]
    jsd = 0.0
    for t, pv in enumerate(prob_vecs):
        kl = 0.0
        for p, m in zip(pv, m_vec):
            if p > 1e-12:
                kl += p * math.log(max(1e-12, p) / max(1e-12, m))
        jsd += nw[t] * kl
    return max(0.0, jsd)


async def post_systemone(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    state: Any,
    question: dict[str, Any],
    headers: dict[str, str],
    max_retries: int = 4,
) -> dict[str, Any]:
    payload = {"model": model, "state": state, "questions": {"q": question}}
    delay = 1.0
    for attempt in range(max_retries):
        try:
            resp = await client.post(url, json=payload, headers=headers)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                await asyncio.sleep(delay)
                delay = min(16.0, delay * 2.0)
                continue
            resp.raise_for_status()
            data = resp.json()
            answers = data.get("answers") or data.get("decisions") or data
            return answers["q"] if isinstance(answers, dict) and "q" in answers else answers
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            if attempt + 1 >= max_retries:
                raise RuntimeError(f"Request failed after {max_retries} attempts: {exc}") from exc
            await asyncio.sleep(delay)
            delay = min(16.0, delay * 2.0)
    raise RuntimeError("Unreachable")


async def run_score(args: argparse.Namespace) -> None:
    preset = OPTION_B_PRESETS.get(args.preset, {}) if args.preset else {}
    model = args.model or preset.get("model")
    base_url = args.base_url or preset.get("base_url")
    if not model or not base_url:
        raise SystemExit("Must specify either --preset (bison1|karpo|pplx) or both --model and --base-url")

    headers: dict[str, str] = {"Content-Type": "application/json"}
    if args.api_key_env:
        key = os.environ.get(args.api_key_env, "").strip()
        if not key:
            raise SystemExit(f"Environment variable {args.api_key_env} is not set")
        headers["Authorization"] = f"Bearer {key}"

    raw_rows = [json.loads(line) for line in open(args.input, encoding="utf-8") if line.strip()]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids: set[str] = set()
    if out_path.exists():
        with open(out_path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    done_ids.add(str(rec["row_id"]))
        print(f"[score] Resuming {out_path}: {len(done_ids)}/{len(raw_rows)} already scored", flush=True)

    pending = [(idx, row_key(r, idx), r) for idx, r in enumerate(raw_rows) if row_key(r, idx) not in done_ids]
    if args.limit and args.limit > 0:
        pending = pending[: args.limit]
    if not pending:
        print("[score] Nothing left to score.", flush=True)
        return

    sem = asyncio.Semaphore(args.concurrency)
    write_lock = asyncio.Lock()
    t0 = time.time()
    ok_cnt = err_cnt = 0

    async with httpx.AsyncClient(timeout=args.timeout) as client:
        with open(out_path, "a", encoding="utf-8") as out_fh:

            async def handle(idx: int, rid: str, row: dict[str, Any]) -> None:
                nonlocal ok_cnt, err_cnt
                q = row["question"]
                modes = ["canonical", "reverse"] if args.permute_mode == "both" else [args.permute_mode]
                try:
                    vecs: list[list[float]] = []
                    for m in modes:
                        q_perm, perm = permute_question(q, m, shift=(idx % max(1, len(canonical_option_keys(q)) - 1)) + 1)
                        async with sem:
                            ans = await post_systemone(client, base_url, model, row["state"], q_perm, headers)
                        p_perm = extract_probs(ans, q_perm)
                        vecs.append(unpermute_probs(p_perm, perm))
                    avg_p = [sum(v[i] for v in vecs) / len(vecs) for i in range(len(vecs[0]))]
                    s = sum(avg_p)
                    avg_p = [p / s for p in avg_p]
                    rec = {
                        "row_id": rid,
                        "index": idx,
                        "model": model,
                        "permute_mode": args.permute_mode,
                        "probs": [round(p, 6) for p in avg_p],
                        "argmax": int(max(range(len(avg_p)), key=lambda i: avg_p[i])),
                    }
                    async with write_lock:
                        out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        ok_cnt += 1
                        if ok_cnt % 100 == 0 or ok_cnt == len(pending):
                            out_fh.flush()
                            dt = max(0.1, time.time() - t0)
                            print(
                                f"[score:{model}] {ok_cnt}/{len(pending)} ok, {err_cnt} err ({ok_cnt/dt:.1f} req/s)",
                                flush=True,
                            )
                except Exception as exc:
                    async with write_lock:
                        err_cnt += 1
                        print(f"[score:ERR] row={rid}: {exc}", file=sys.stderr, flush=True)

            await asyncio.gather(*[handle(i, rid, r) for i, rid, r in pending])

    print(f"[score] Done: {ok_cnt} scored, {err_cnt} errors -> {out_path}", flush=True)


def run_aggregate(args: argparse.Namespace) -> None:
    raw_rows = [json.loads(line) for line in open(args.raw, encoding="utf-8") if line.strip()]

    score_maps: dict[str, dict[str, dict[str, Any]]] = {}
    for spec in args.scores:
        name, path = spec.split("=", 1)
        m: dict[str, dict[str, Any]] = {}
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    m[str(rec["row_id"])] = rec
        score_maps[name] = m

    weights_map: dict[str, float] = {}
    if args.weights:
        for spec in args.weights:
            name, w = spec.split("=", 1)
            weights_map[name] = float(w)
    else:
        for name in score_maps:
            weights_map[name] = OPTION_B_PRESETS.get(name, {}).get("default_weight", 1.0)

    kept_rows: list[dict[str, Any]] = []
    quarantine_rows: list[dict[str, Any]] = []
    stats = collections.Counter()

    for idx, row in enumerate(raw_rows):
        rid = row_key(row, idx)
        avail_names = [n for n in score_maps if rid in score_maps[n]]
        if len(avail_names) < args.min_teachers:
            stats["missing_teachers"] += 1
            continue

        p_vecs = [score_maps[n][rid]["probs"] for n in avail_names]
        w_vecs = [weights_map.get(n, 1.0) for n in avail_names]
        n_opts = len(p_vecs[0])
        if any(len(pv) != n_opts for pv in p_vecs):
            stats["length_mismatch"] += 1
            continue

        w_sum = sum(w_vecs)
        pooled = [sum(w_vecs[t] * p_vecs[t][i] for t in range(len(p_vecs))) / w_sum for i in range(n_opts)]
        s = sum(pooled)
        pooled = [p / s for p in pooled]
        jsd = compute_jsd(p_vecs, w_vecs)

        votes = [int(max(range(n_opts), key=lambda i: pv[i])) for pv in p_vecs]
        top_vote, top_cnt = collections.Counter(votes).most_common(1)[0]
        if top_cnt == len(votes):
            consensus = "unanimous"
        elif top_cnt > len(votes) / 2.0:
            consensus = "majority"
        else:
            consensus = "split"

        out_row = dict(row)
        out_row["target_probs"] = [round(p, 6) for p in pooled]
        out_row["council_jsd"] = round(jsd, 6)
        out_row["council_meta"] = {
            "teachers": avail_names,
            "votes": dict(zip(avail_names, votes)),
            "consensus": consensus,
        }
        if out_row.get("label") is None and args.set_argmax_label:
            out_row["label"] = int(max(range(n_opts), key=lambda i: pooled[i]))

        # Quarantine policy
        gold = row.get("label")
        is_rejected = False
        if consensus == "split":
            is_rejected = True
        elif jsd > args.max_jsd:
            is_rejected = True
        elif consensus == "majority" and args.drop_majority_without_gold:
            if gold is None or int(gold) != top_vote:
                is_rejected = True
        elif consensus == "majority" and gold is not None and int(gold) == top_vote:
            # Confirmed hard disagreement case: slight upweight
            out_row["weight"] = round(float(out_row.get("weight", 1.0)) * args.hard_majority_weight, 4)

        stats[f"consensus_{consensus}"] += 1
        if is_rejected:
            stats["quarantined"] += 1
            quarantine_rows.append(out_row)
        else:
            stats["kept"] += 1
            kept_rows.append(out_row)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for r in kept_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    if args.quarantine:
        q_path = Path(args.quarantine)
        q_path.parent.mkdir(parents=True, exist_ok=True)
        with open(q_path, "w", encoding="utf-8") as fh:
            for r in quarantine_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[aggregate] Summary: {json.dumps(dict(stats), indent=2)}", flush=True)
    print(f"[aggregate] Wrote {len(kept_rows)} kept -> {out_path}", flush=True)
    if args.quarantine:
        print(f"[aggregate] Wrote {len(quarantine_rows)} quarantined -> {args.quarantine}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Option-B System-1 Council scorer & aggregator for GLiDE-2B LoRA")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("score", help="Score a raw JSONL dataset with one System-1 teacher")
    ps.add_argument("--preset", choices=sorted(OPTION_B_PRESETS.keys()), default=None)
    ps.add_argument("--model", default=None, help="Override model ID")
    ps.add_argument("--base-url", default=None, help="Override /v1/systemone URL")
    ps.add_argument("--api-key-env", default=None, help="Env var holding Bearer API key (e.g. OPENROUTER_API_KEY)")
    ps.add_argument("--input", required=True, help="Input raw JSONL")
    ps.add_argument("--output", required=True, help="Output teacher scores JSONL")
    ps.add_argument("--permute-mode", choices=["canonical", "reverse", "cyclic", "both"], default="canonical")
    ps.add_argument("--concurrency", type=int, default=16)
    ps.add_argument("--timeout", type=float, default=60.0)
    ps.add_argument("--limit", type=int, default=0, help="Optional cap for smoke-testing")

    pa = sub.add_parser("aggregate", help="Pool multi-teacher scores into soft-KL + JSD training JSONL")
    pa.add_argument("--raw", required=True, help="Original raw JSONL")
    pa.add_argument("--scores", nargs="+", required=True, help="Pairs of name=path.jsonl")
    pa.add_argument("--weights", nargs="+", default=None, help="Optional pairs of name=weight")
    pa.add_argument("--output", required=True, help="Output filtered train JSONL")
    pa.add_argument("--quarantine", default=None, help="Optional JSONL for high-JSD / split rows (for System-2 tie-breaking)")
    pa.add_argument("--min-teachers", type=int, default=2)
    pa.add_argument("--max-jsd", type=float, default=0.28, help="Drop/quarantine items with inter-teacher JSD above this (nats)")
    pa.add_argument("--drop-majority-without-gold", action="store_true", help="Quarantine 2/3 majority splits unless confirmed by gold label")
    pa.add_argument("--hard-majority-weight", type=float, default=1.25, help="Upweight factor for gold-confirmed majority hard cases")
    pa.add_argument("--set-argmax-label", action="store_true", help="Populate `label` from pooled argmax when unlabeled")

    args = p.parse_args()
    if args.cmd == "score":
        asyncio.run(run_score(args))
    else:
        run_aggregate(args)


if __name__ == "__main__":
    main()
