"""Option-B (Apache 2.0 / MIT) System-1 Council of Teachers scoring & consensus aggregation.

Scores clean-room Hindsight / Honcho / General-DI JSONL datasets against multiple non-GLiDE
27B-31B System-1 decision models speaking `/v1/systemone`, fits per-teacher calibration
temperatures and pooling weights on public-gold rows, and pools calibrated probabilities
into soft-KL + JSD uncertainty-weighted targets directly consumable by `train_glide_lora.py`.

Active Option-B Council (100% Apache 2.0 / MIT end-to-end — clean for public HuggingFace releases):
  1. `bison1`   : baseten/bison-1 (Gemma 4 31B Apache-2.0 base + MIT weights, default weight 0.45)
  2. `pplx`     : perplexity/pplx-decider-v1.2 (Qwen Apache-2.0 base + Apache-2.0 weights, default weight 0.30)
  3. `mammoth1` : baseten/mammoth-1 (Qwen 3.5 27B Apache-2.0 base + MIT weights, default weight 0.25)

Examples:
  # 1. Score with each Option-B teacher via OpenRouter using --permute-mode both (canonical + reverse averaged)
  python score_council.py score --preset bison1   --permute-mode both --input data_v5/raw.jsonl \\
      --output data_v5/scores_bison1.jsonl   --api-key-file ~/.openrouter_api_key
  python score_council.py score --preset pplx     --permute-mode both --input data_v5/raw.jsonl \\
      --output data_v5/scores_pplx.jsonl     --api-key-file ~/.openrouter_api_key
  python score_council.py score --preset mammoth1 --permute-mode both --input data_v5/raw.jsonl \\
      --output data_v5/scores_mammoth1.jsonl --api-key-file ~/.openrouter_api_key

  # 2. Calibrate teachers on public-gold rows, aggregate soft targets + JSD -> train-ready JSONL
  python score_council.py aggregate \\
      --raw data_v5/council_queue.jsonl \\
      --calibration-raw data_v5/v5_public_council_raw.jsonl \\
      --calibrate-teachers --calibrate-weights \\
      --scores bison1=data_v5/scores_all_bison1.jsonl pplx=data_v5/scores_all_pplx.jsonl mammoth1=data_v5/scores_all_mammoth1.jsonl \\
      --max-jsd 0.30 --min-gold-prob 0.20 --hard-majority-weight 1.25 \\
      --output data_v5/council_scored.jsonl \\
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
import random
import sys
import time
from pathlib import Path
from typing import Any

import httpx

OPTION_B_PRESETS: dict[str, dict[str, Any]] = {
    "bison1": {
        "model": "baseten/bison-1",
        "base_url": "https://openrouter.ai/api/v1/systemone",
        "default_weight": 0.45,
        "license": "Apache-2.0 + MIT",
    },
    "pplx": {
        "model": "perplexity/pplx-decider-v1.2",
        "base_url": "https://openrouter.ai/api/v1/systemone",
        "default_weight": 0.30,
        "license": "Apache-2.0",
    },
    "mammoth1": {
        "model": "baseten/mammoth-1",
        "base_url": "https://openrouter.ai/api/v1/systemone",
        "default_weight": 0.25,
        "license": "MIT",
    },
    "karpo": {
        "model": "MachinePulseAI/karpo-decision-31B",
        "base_url": "http://127.0.0.1:8001/v1/systemone",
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
            norm = {str(k).strip().lower(): v for k, v in raw_probs.items()}
            p_true = norm.get("true", norm.get("yes"))
            p_false = norm.get("false", norm.get("no"))
            if p_true is not None and p_false is not None:
                vec = [float(p_true), float(p_false)]
            elif p_true is not None:
                pt = max(0.0, min(1.0, float(p_true)))
                vec = [pt, 1.0 - pt]
            elif p_false is not None:
                pf = max(0.0, min(1.0, float(p_false)))
                vec = [1.0 - pf, pf]
            else:
                raise ValueError(f"Unrecognized noul probability keys in: {raw_probs}")
        elif isinstance(raw_probs, list) and len(raw_probs) == 2:
            vec = [float(raw_probs[0]), float(raw_probs[1])]
        elif "noul" in ans and isinstance(ans["noul"], (int, float)):
            # Verified live across OpenRouter systemone teachers: `noul` == P(true)
            pt = max(0.0, min(1.0, float(ans["noul"])))
            vec = [pt, 1.0 - pt]
        else:
            raise ValueError(f"Cannot parse noul probabilities strictly from: {ans}")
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


def apply_temperature(probs: list[float], temperature: float) -> list[float]:
    """Apply scalar temperature scaling to a probability vector (p^(1/T), renormalized)."""
    if abs(temperature - 1.0) < 1e-9:
        return list(probs)
    inv_t = 1.0 / max(1e-6, float(temperature))
    scaled = [max(1e-8, float(p)) ** inv_t for p in probs]
    s = sum(scaled)
    return [x / s for x in scaled]


def fit_teacher_temperature(pairs: list[tuple[list[float], int]]) -> tuple[float, float, float]:
    """Fit scalar temperature T in [e^-2, e^2] minimizing NLL on gold-labeled rows.

    Returns (best_T, raw_mean_nll, calibrated_mean_nll).
    """
    if not pairs:
        return 1.0, 0.0, 0.0

    def mean_nll(t: float) -> float:
        tot = 0.0
        for pv, g in pairs:
            sp = apply_temperature(pv, t)
            tot -= math.log(max(1e-8, sp[g]))
        return tot / len(pairs)

    raw_nll = mean_nll(1.0)
    grid = [math.exp(i / 20.0) for i in range(-40, 41)]
    best_t = min(grid, key=mean_nll)
    return best_t, raw_nll, mean_nll(best_t)


def fit_pooling_weights(
    names: list[str],
    cal_items: list[tuple[dict[str, list[float]], int]],
    min_weight: float = 0.05,
) -> tuple[dict[str, float], float]:
    """Fit convex pooling weights (0.05-step simplex grid) minimizing pooled NLL."""
    m = len(names)
    if not cal_items or m < 2:
        return {n: 1.0 / max(1, m) for n in names}, 0.0

    candidates: list[tuple[float, ...]] = []
    if m == 2:
        for i in range(1, 20):
            w0 = round(i * 0.05, 2)
            w1 = round(1.0 - w0, 2)
            if w0 >= min_weight and w1 >= min_weight:
                candidates.append((w0, w1))
    elif m == 3:
        for i in range(1, 19):
            w0 = round(i * 0.05, 2)
            for j in range(1, 20 - i):
                w1 = round(j * 0.05, 2)
                w2 = round(1.0 - w0 - w1, 2)
                if w0 >= min_weight and w1 >= min_weight and w2 >= min_weight - 1e-9:
                    candidates.append((w0, w1, max(0.0, w2)))
    else:
        return {n: 1.0 / m for n in names}, 0.0

    def eval_w(ws: tuple[float, ...]) -> float:
        tot = 0.0
        for p_map, g in cal_items:
            p_gold = sum(ws[k] * p_map[names[k]][g] for k in range(m))
            tot -= math.log(max(1e-8, p_gold))
        return tot / len(cal_items)

    best_w = min(candidates, key=eval_w)
    return {names[k]: best_w[k] for k in range(m)}, eval_w(best_w)


async def post_systemone(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    state: Any,
    question: dict[str, Any],
    headers: dict[str, str],
    max_retries: int = 6,
) -> dict[str, Any]:
    payload = {"model": model, "state": state, "questions": {"q": question}}
    delay = 1.0
    for attempt in range(max_retries):
        try:
            resp = await client.post(url, json=payload, headers=headers)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                retry_after = resp.headers.get("Retry-After")
                wait_s = float(retry_after) if (retry_after and retry_after.replace(".", "", 1).isdigit()) else delay
                wait_s = min(30.0, max(0.5, wait_s)) + random.uniform(0.0, 0.5)
                await asyncio.sleep(wait_s)
                delay = min(24.0, delay * 2.0)
                continue
            resp.raise_for_status()
            data = resp.json()
            answers = data.get("answers") or data.get("decisions") or data
            return answers["q"] if isinstance(answers, dict) and "q" in answers else answers
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            if attempt + 1 >= max_retries:
                raise RuntimeError(f"Request failed after {max_retries} attempts: {exc}") from exc
            await asyncio.sleep(delay + random.uniform(0.0, 0.5))
            delay = min(24.0, delay * 2.0)
    raise RuntimeError("Unreachable")


async def run_score(args: argparse.Namespace) -> None:
    preset = OPTION_B_PRESETS.get(args.preset, {}) if args.preset else {}
    model = args.model or preset.get("model")
    base_url = args.base_url or preset.get("base_url")
    if not model or not base_url:
        raise SystemExit("Must specify either --preset (bison1|karpo|pplx) or both --model and --base-url")

    headers: dict[str, str] = {"Content-Type": "application/json"}
    api_key = ""
    if args.api_key_file:
        kp = Path(args.api_key_file).expanduser()
        if not kp.exists():
            raise SystemExit(f"API key file not found: {kp}")
        api_key = kp.read_text(encoding="utf-8").strip()
    elif args.api_key_env:
        api_key = os.environ.get(args.api_key_env, "").strip()
        if not api_key:
            raise SystemExit(f"Environment variable {args.api_key_env} is not set")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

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
                modes = (
                    ["canonical", "reverse"]
                    if (args.permute_mode == "both" and q.get("type") == "choice")
                    else [args.permute_mode]
                )
                try:
                    vecs: list[list[float]] = []
                    async with sem:
                        for m in modes:
                            q_perm, perm = permute_question(
                                q, m, shift=(idx % max(1, len(canonical_option_keys(q)) - 1)) + 1
                            )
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

    # Optional per-teacher temperature calibration & weight fitting on public-gold rows ONLY
    teacher_temps: dict[str, float] = {name: 1.0 for name in score_maps}
    if args.calibrate_teachers or args.calibrate_weights:
        cal_source = (
            [json.loads(line) for line in open(args.calibration_raw, encoding="utf-8") if line.strip()]
            if args.calibration_raw
            else raw_rows
        )
        cal_gold_by_id: dict[str, int] = {}
        for idx, row in enumerate(cal_source):
            if row.get("label") is not None:
                cal_gold_by_id[row_key(row, idx)] = int(row["label"])

        if args.calibrate_teachers:
            for name, smap in score_maps.items():
                pairs: list[tuple[list[float], int]] = []
                for rid, g in cal_gold_by_id.items():
                    if rid in smap and 0 <= g < len(smap[rid]["probs"]):
                        pairs.append((smap[rid]["probs"], g))
                t_fit, raw_nll, cal_nll = fit_teacher_temperature(pairs)
                teacher_temps[name] = t_fit
                print(
                    f"[calibrate] teacher={name} n_gold={len(pairs)} T={t_fit:.4f} "
                    f"NLL: {raw_nll:.4f} -> {cal_nll:.4f}",
                    flush=True,
                )

        if args.calibrate_weights:
            names_all = list(score_maps.keys())
            cal_items: list[tuple[dict[str, list[float]], int]] = []
            for rid, g in cal_gold_by_id.items():
                if all(rid in score_maps[n] for n in names_all):
                    n0 = len(score_maps[names_all[0]][rid]["probs"])
                    if 0 <= g < n0 and all(len(score_maps[n][rid]["probs"]) == n0 for n in names_all):
                        p_map = {
                            n: apply_temperature(score_maps[n][rid]["probs"], teacher_temps[n])
                            for n in names_all
                        }
                        cal_items.append((p_map, g))
            fitted_w, pool_nll = fit_pooling_weights(names_all, cal_items)
            weights_map.update(fitted_w)
            print(
                f"[calibrate] fitted pooling weights (n_gold={len(cal_items)}, pooled NLL={pool_nll:.4f}): "
                f"{json.dumps(fitted_w)}",
                flush=True,
            )

    kept_rows: list[dict[str, Any]] = []
    quarantine_rows: list[dict[str, Any]] = []
    stats = collections.Counter()

    for idx, row in enumerate(raw_rows):
        rid = row_key(row, idx)
        avail_names = [n for n in score_maps if rid in score_maps[n]]
        if len(avail_names) < args.min_teachers:
            stats["missing_teachers"] += 1
            continue

        p_vecs = [apply_temperature(score_maps[n][rid]["probs"], teacher_temps[n]) for n in avail_names]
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
            "teacher_temps": {n: round(teacher_temps[n], 4) for n in avail_names},
            "teacher_weights": {n: round(weights_map.get(n, 1.0), 4) for n in avail_names},
        }
        if out_row.get("label") is None and args.set_argmax_label:
            out_row["label"] = int(max(range(n_opts), key=lambda i: pooled[i]))

        # Quarantine & hard-majority upweight policy
        gold = None if row.get("label") is None else int(row["label"])
        reason: str | None = None
        if consensus == "split":
            reason = "split"
        elif jsd > args.max_jsd:
            reason = "jsd"
        elif gold is not None and top_vote != gold and pooled[gold] < args.min_gold_prob:
            reason = "council_vs_gold"
        elif consensus == "majority" and args.drop_majority_without_gold and gold != top_vote:
            reason = "majority_unconfirmed"
        elif consensus == "majority" and gold == top_vote:
            out_row["weight"] = round(float(out_row.get("weight", 1.0)) * args.hard_majority_weight, 4)

        out_row["council_meta"]["reject"] = reason
        stats[f"consensus_{consensus}"] += 1
        stats[f"task:{row.get('task', '?')}:{reason or 'kept'}"] += 1
        if reason:
            stats[f"reject_{reason}"] += 1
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
    ps.add_argument("--api-key-file", default=None, help="File holding Bearer API key (e.g. ~/.openrouter_api_key)")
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
    pa.add_argument("--min-gold-prob", type=float, default=0.20, help="Quarantine when council top vote != gold AND pooled prob on gold < this")
    pa.add_argument("--drop-majority-without-gold", action="store_true", help="Quarantine 2/3 majority splits unless confirmed by gold label")
    pa.add_argument("--hard-majority-weight", type=float, default=1.25, help="Upweight factor for gold-confirmed majority hard cases")
    pa.add_argument("--calibrate-teachers", action="store_true", help="Fit per-teacher scalar temperature on gold rows before pooling and JSD")
    pa.add_argument("--calibrate-weights", action="store_true", help="Fit 0.05-grid convex teacher pooling weights on gold rows")
    pa.add_argument("--calibration-raw", default=None, help="Optional subset JSONL (e.g. public-gold only) used for temperature/weight calibration")
    pa.add_argument("--set-argmax-label", action="store_true", help="Populate `label` from pooled argmax when unlabeled")

    args = p.parse_args()
    if args.cmd == "score":
        asyncio.run(run_score(args))
    else:
        run_aggregate(args)


if __name__ == "__main__":
    main()
