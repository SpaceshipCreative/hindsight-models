"""Run MTEB-based Hindsight Embedding benchmark columns (1-5 of 12) on Harrier models:
1. NanoBEIR (nDCG@10, 13 tasks)
2. Belebele, Portuguese (nDCG@10, por_Latn-por_Latn) [skipped with --english-only]
3. Belebele, Traditional Chinese (nDCG@10, zho_Hant-zho_Hant) [skipped with --english-only]
4. MIRACL (nDCG@10, 7 languages or English-only with --english-only)
5. MTEB English v2 retrieval (nDCG@10, 10 tasks)

Supports Phase 0 diagnostics:
- --prompt-mode none | web_search_query | mteb_task | custom
- --english-only and --dev-only (NanoBEIR only)
- --scidocs-diag: top-10 hubness, empty-abstract rate, and cosine calibration on full SCIDOCS
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import mteb
import numpy as np
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

HARRIER_WEB_SEARCH_PROMPT = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
)

# 6 NanoBEIR tasks with zero task overlap against MTEB(eng, v2) Retrieval (10 tasks)
DISJOINT_NANOBEIR6_TASKS = frozenset({
    "NanoMSMARCORetrieval",
    "NanoNQRetrieval",
    "NanoDBPediaRetrieval",
    "NanoQuoraRetrieval",
    "NanoSciFactRetrieval",
    "NanoNFCorpusRetrieval",
})


from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta


class TEIModel(AbsEncoder):
    """MTEB AbsEncoder-compatible wrapper routing embeddings through a live TEI /embed server."""

    def __init__(self, tei_url: str, model_name: str, batch_size: int = 32) -> None:
        self.tei_url = tei_url.rstrip("/")
        self.model_name = model_name
        self.batch_size = batch_size
        self.prompts: dict[str, str] = {}
        self.default_prompt_name: str | None = None
        self.max_seq_length: int = 8192
        self.tei_info: dict[str, Any] = {}
        try:
            with urllib.request.urlopen(f"{self.tei_url}/info", timeout=10) as resp:
                self.tei_info = json.loads(resp.read().decode("utf-8"))
                if "max_input_length" in self.tei_info:
                    self.max_seq_length = int(self.tei_info["max_input_length"])
        except Exception as exc:
            print(f"[embed-mteb] Warning: could not query {self.tei_url}/info: {exc}", flush=True)
        self.mteb_model_meta = ModelMeta.create_empty(
            overwrites={
                "name": f"tei/{Path(model_name).name}",
                "revision": str(self.tei_info.get("version", "1.9.4")),
            }
        )

    def _extract_texts(self, inputs: Any) -> list[str]:
        if isinstance(inputs, list):
            if not inputs:
                return []
            if isinstance(inputs[0], str):
                return inputs
            if isinstance(inputs[0], dict):
                return [((d.get("title") or "") + " " + (d.get("text") or "")).strip() for d in inputs]
        # Handle MTEB v2 DataLoader / iterable of batch dicts
        out: list[str] = []
        for batch in inputs:
            if isinstance(batch, str):
                out.append(batch)
            elif isinstance(batch, dict):
                texts = batch.get("text") or []
                titles = batch.get("title")
                if titles is not None:
                    out.extend(((t or "") + " " + (x or "")).strip() for t, x in zip(titles, texts))
                else:
                    out.extend(str(x) for x in texts)
            elif isinstance(batch, (list, tuple)):
                out.extend(str(x) for x in batch)
        return out

    def encode(
        self,
        sentences: Any,
        prompt_name: str | None = None,
        prompt: str | None = None,
        prompt_type: Any = None,
        batch_size: int | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        texts = self._extract_texts(sentences)
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        active_prefix = prompt or ""
        if not active_prefix:
            key = prompt_name
            if key is None and prompt_type is not None:
                key = getattr(prompt_type, "value", str(prompt_type))
            if key and key in self.prompts:
                active_prefix = self.prompts[key]
        if active_prefix:
            texts = [active_prefix + t for t in texts]

        bs = min(batch_size or self.batch_size, int(self.tei_info.get("max_client_batch_size", 64)))
        max_batch_tokens = int(self.tei_info.get("max_batch_tokens", 16384))
        # Sanitize empty/whitespace strings (TEI rejects empty inputs with HTTP 400)
        clean_texts = [t if t.strip() else " " for t in texts]

        def send_batch(sub: list[str]) -> np.ndarray:
            payload = json.dumps({"inputs": sub, "normalize": True, "truncate": True}).encode("utf-8")
            req = urllib.request.Request(
                f"{self.tei_url}/embed",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    vecs = json.loads(resp.read().decode("utf-8"))
                arr = np.asarray(vecs, dtype=np.float32)
                norms = np.linalg.norm(arr, axis=-1, keepdims=True).clip(min=1e-12)
                return arr / norms
            except urllib.error.HTTPError as exc:
                if exc.code in (400, 413, 422) and len(sub) > 1:
                    mid = len(sub) // 2
                    return np.concatenate([send_batch(sub[:mid]), send_batch(sub[mid:])], axis=0)
                raise

        chunks: list[np.ndarray] = []
        i = 0
        while i < len(clean_texts):
            # Respect TEI max_batch_tokens conservatively (~3 chars/token)
            est_tokens = 0
            end = i
            while end < len(clean_texts) and (end - i) < bs:
                t_est = max(8, len(clean_texts[end]) // 3 + 4)
                if end > i and est_tokens + t_est > int(max_batch_tokens * 0.8):
                    break
                est_tokens += t_est
                end += 1
            chunks.append(send_batch(clean_texts[i:end]))
            i = end
        return np.concatenate(chunks, axis=0)


class VLLMEmbedModel(TEIModel):
    """MTEB AbsEncoder wrapper routing embeddings through a live vLLM /v2/embed server (e.g. Nemotron-3.5-Embed)."""

    def __init__(self, vllm_url: str, model_name: str, batch_size: int = 32, max_seq_length: int = 32768) -> None:
        self.vllm_url = vllm_url.rstrip("/")
        self.tei_url = self.vllm_url
        self.model_name = model_name
        self.batch_size = batch_size
        self.prompts: dict[str, str] = {}
        self.default_prompt_name: str | None = None
        self.max_seq_length: int = max_seq_length
        self.tei_info: dict[str, Any] = {}
        self.mteb_model_meta = ModelMeta.create_empty(
            overwrites={
                "name": f"vllm/{model_name.replace('/', '_')}",
                "revision": "vllm-v2-embed",
            }
        )

    def encode(
        self,
        sentences: Any,
        prompt_name: str | None = None,
        prompt: str | None = None,
        prompt_type: Any = None,
        batch_size: int | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        texts = self._extract_texts(sentences)
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        key = prompt_name
        if key is None and prompt_type is not None:
            key = getattr(prompt_type, "value", str(prompt_type))
        input_type = "query" if (key and "query" in str(key).lower()) else "document"
        bs = min(batch_size or self.batch_size, 32)
        clean_texts = [t if t.strip() else " " for t in texts]

        def send_batch(sub: list[str]) -> np.ndarray:
            payload = json.dumps(
                {
                    "model": self.model_name,
                    "input_type": input_type,
                    "inputs": [{"content": [{"type": "text", "text": s}]} for s in sub],
                    "embedding_types": ["float"],
                    "truncate": "END",
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{self.vllm_url}/v2/embed",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    vecs = json.loads(resp.read().decode("utf-8"))["embeddings"]["float"]
                arr = np.asarray(vecs, dtype=np.float32)
                norms = np.linalg.norm(arr, axis=-1, keepdims=True).clip(min=1e-12)
                return arr / norms
            except urllib.error.HTTPError as exc:
                if exc.code in (400, 413, 422, 500) and len(sub) > 1:
                    mid = len(sub) // 2
                    return np.concatenate([send_batch(sub[:mid]), send_batch(sub[mid:])], axis=0)
                raise

        chunks: list[np.ndarray] = []
        i = 0
        while i < len(clean_texts):
            est_tokens = 0
            end = i
            while end < len(clean_texts) and (end - i) < bs:
                t_est = max(8, len(clean_texts[end]) // 3 + 8)
                if end > i and est_tokens + t_est > 14000:
                    break
                est_tokens += t_est
                end += 1
            chunks.append(send_batch(clean_texts[i:end]))
            i = end
        return np.concatenate(chunks, axis=0)


def summarize_cosines(vals: list[float] | np.ndarray) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float32)
    if arr.size == 0:
        return {}
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "frac_lt_030": round(float((arr < 0.30).mean()), 4),
        "frac_ge_030": round(float((arr >= 0.30).mean()), 4),
        "frac_ge_070": round(float((arr >= 0.70).mean()), 4),
    }


def load_mteb_task_prompts(model_dir: str) -> dict[str, str]:
    """Load Harrier's mteb_v2_eval_prompts.json from local dir or HuggingFace hub."""
    local_p = Path(model_dir) / "mteb_v2_eval_prompts.json"
    if local_p.exists():
        raw = json.loads(local_p.read_text(encoding="utf-8"))
    else:
        from huggingface_hub import hf_hub_download

        fp = hf_hub_download(model_dir, "mteb_v2_eval_prompts.json")
        raw = json.loads(Path(fp).read_text(encoding="utf-8"))
    formatted: dict[str, str] = {}
    for k, v in raw.items():
        if isinstance(v, str) and v.strip():
            formatted[k] = f"Instruct: {v.strip()}\nQuery: "
    return formatted


def configure_model_prompts(
    model: SentenceTransformer,
    prompt_mode: str,
    custom_prompt: str | None,
    task_prompts: dict[str, str] | None = None,
    task_name: str | None = None,
) -> str:
    """Configure query-only prompt on SentenceTransformer (documents stay raw) and return active prompt."""
    active_prompt = ""
    if prompt_mode == "none":
        active_prompt = ""
    elif prompt_mode == "web_search_query":
        active_prompt = HARRIER_WEB_SEARCH_PROMPT
    elif prompt_mode == "custom":
        if not custom_prompt:
            raise ValueError("--query-prompt is required when --prompt-mode=custom")
        active_prompt = custom_prompt
    elif prompt_mode == "mteb_task":
        tp = task_prompts or {}
        if task_name:
            base_stem = task_name.replace("Nano", "").replace("Retrieval", "")
            # Exact key, "{task}-query", stripped Nano/Retrieval/HardNegatives variants, and case-insensitive stem match
            candidates = [
                f"{task_name}-query",
                task_name,
                f"{base_stem}-query",
                base_stem,
                f"{base_stem}HardNegatives-query",
                f"{base_stem}HardNegatives",
                f"{base_stem}Retrieval-query",
                f"{base_stem}Retrieval",
                f"{task_name.replace('HardNegatives', '')}-query",
                task_name.replace("HardNegatives", ""),
                f"{task_name.split('.')[0]}-query",
                task_name.split(".")[0],
            ]
            for c in candidates:
                if c in tp:
                    active_prompt = tp[c]
                    break
            if not active_prompt:
                # Case-insensitive prefix fallback (e.g. NanoClimateFeverRetrieval -> ClimateFEVERHardNegatives-query)
                low_stem = base_stem.lower()
                for k, v in tp.items():
                    k_clean = k.replace("-query", "").lower()
                    if k_clean == low_stem or k_clean.startswith(low_stem):
                        active_prompt = v
                        break
        if not active_prompt:
            active_prompt = HARRIER_WEB_SEARCH_PROMPT
    else:
        raise ValueError(f"Unknown prompt_mode: {prompt_mode}")

    if active_prompt:
        model.prompts = {
            "query": active_prompt,
            "document": "",
            "passage": "",
        }
    else:
        model.prompts = {}
    model.default_prompt_name = None
    return active_prompt


def ndcg_at_k(ranked_doc_ids: list[str], rel_map: dict[str, float], k: int = 10) -> float:
    dcg = 0.0
    for rank, did in enumerate(ranked_doc_ids[:k], start=1):
        rel = rel_map.get(did, 0.0)
        if rel > 0:
            dcg += (2.0 ** rel - 1.0) / math.log2(rank + 1)
    ideal_rels = sorted([r for r in rel_map.values() if r > 0], reverse=True)[:k]
    idcg = sum((2.0 ** r - 1.0) / math.log2(rank + 1) for rank, r in enumerate(ideal_rels, start=1))
    return (dcg / idcg) if idcg > 0 else 0.0


def run_scidocs_diagnostic(
    model: SentenceTransformer,
    query_prompt: str,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Diagnose SCIDOCS hubness, empty abstracts, and cosine distribution on full mteb/scidocs."""
    t0 = time.time()
    print(f"[embed-mteb] Running SCIDOCS hubness & cosine diagnostic (prompt={bool(query_prompt)})...", flush=True)
    corpus_ds = load_dataset("mteb/scidocs", "corpus", split="corpus")
    queries_ds = load_dataset("mteb/scidocs", "queries", split="queries")
    qrels_ds = load_dataset("mteb/scidocs", split="test")

    qrels: dict[str, dict[str, float]] = collections.defaultdict(dict)
    for row in qrels_ds:
        sc = float(row["score"])
        if sc > 0:
            qrels[str(row["query-id"])][str(row["corpus-id"])] = sc

    c_ids: list[str] = []
    c_txts: list[str] = []
    c_empty_abs: list[bool] = []
    c_lens: list[int] = []
    for row in corpus_ds:
        cid = str(row["_id"])
        title = (row.get("title") or "").strip()
        text = (row.get("text") or "").strip()
        full = (title + " " + text).strip()
        c_ids.append(cid)
        c_txts.append(full)
        c_empty_abs.append(len(text) == 0)
        c_lens.append(len(full))
    cid_to_idx = {cid: i for i, cid in enumerate(c_ids)}

    q_ids: list[str] = []
    q_txts: list[str] = []
    for row in queries_ds:
        qid = str(row["_id"])
        if qid in qrels:
            q_ids.append(qid)
            raw_q = (row.get("text") or "").strip()
            q_txts.append((query_prompt + raw_q) if query_prompt else raw_q)

    # Encode directly without SentenceTransformer prompt overrides so we control exact text
    saved_prompts = dict(model.prompts)
    model.prompts = {}
    model.default_prompt_name = None
    try:
        if isinstance(model, VLLMEmbedModel):
            q_emb = model.encode(q_txts, prompt_name="query", batch_size=batch_size)
            c_emb = model.encode(c_txts, prompt_name="document", batch_size=batch_size)
        else:
            q_emb = model.encode(q_txts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
            c_emb = model.encode(c_txts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    finally:
        model.prompts = saved_prompts

    q_emb = np.asarray(q_emb, dtype=np.float32)
    c_emb = np.asarray(c_emb, dtype=np.float32)
    sims = q_emb @ c_emb.T  # [Nq, Nc]

    top10_counts: collections.Counter[int] = collections.Counter()
    top1_counts: collections.Counter[int] = collections.Counter()
    empty_in_top10_slots = 0
    ndcgs: list[float] = []
    pos_cosines: list[float] = []
    top1_cosines: list[float] = []
    rand_cosines: list[float] = []
    rng = np.random.default_rng(42)

    empty_mask = np.asarray(c_empty_abs, dtype=bool)
    ndcgs_no_empty: list[float] = []

    for qi, qid in enumerate(q_ids):
        row = sims[qi]
        part = np.argpartition(-row, 9)[:10]
        top10 = part[np.argsort(-row[part])]
        ranked_ids = [c_ids[ci] for ci in top10]
        ndcgs.append(ndcg_at_k(ranked_ids, qrels[qid], k=10))

        # Re-score with the 344 empty-abstract documents masked out (isolates empty-abstract hubness vs general unprefixed gap)
        row_no_empty = np.where(empty_mask, -1e9, row)
        part_ne = np.argpartition(-row_no_empty, 9)[:10]
        top10_ne = part_ne[np.argsort(-row_no_empty[part_ne])]
        ndcgs_no_empty.append(ndcg_at_k([c_ids[ci] for ci in top10_ne], qrels[qid], k=10))

        top1_counts[int(top10[0])] += 1
        top1_cosines.append(float(row[top10[0]]))
        for ci in top10:
            ci_int = int(ci)
            top10_counts[ci_int] += 1
            if c_empty_abs[ci_int]:
                empty_in_top10_slots += 1

        gold_idxs = [cid_to_idx[gd] for gd in qrels[qid] if gd in cid_to_idx]
        if gold_idxs:
            pos_cosines.append(float(max(row[g] for g in gold_idxs)))
        rand_idxs = rng.integers(0, len(c_ids), size=10)
        rand_cosines.extend(float(row[ri]) for ri in rand_idxs)

    total_slots = max(1, len(q_ids) * 10)
    top_hubs = []
    for ci, cnt in top10_counts.most_common(15):
        top_hubs.append({
            "doc_id": c_ids[ci],
            "top10_hits": cnt,
            "pct_of_queries": round(100.0 * cnt / max(1, len(q_ids)), 2),
            "top1_hits": top1_counts.get(ci, 0),
            "char_len": c_lens[ci],
            "empty_abstract": c_empty_abs[ci],
            "preview": c_txts[ci][:120],
        })

    diag = {
        "n_queries": len(q_ids),
        "n_corpus": len(c_ids),
        "n_empty_abstract_docs": int(sum(c_empty_abs)),
        "corpus_empty_abstract_pct": round(100.0 * sum(c_empty_abs) / max(1, len(c_empty_abs)), 2),
        "ndcg_at_10": round(100.0 * float(np.mean(ndcgs)), 2),
        "ndcg_at_10_no_empty_abstracts": round(100.0 * float(np.mean(ndcgs_no_empty)), 2),
        "unique_docs_in_top10": len(top10_counts),
        "unique_docs_in_top1": len(top1_counts),
        "top10_slots_empty_abstract_pct": round(100.0 * empty_in_top10_slots / total_slots, 2),
        "top5_hubs_share_of_top10_slots_pct": round(
            100.0 * sum(c for _, c in top10_counts.most_common(5)) / total_slots, 2
        ),
        "top_hubs": top_hubs,
        "cosine_calibration": {
            "positive_max": summarize_cosines(pos_cosines),
            "top1_retrieved": summarize_cosines(top1_cosines),
            "random_corpus": summarize_cosines(rand_cosines),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  -> SCIDOCS diag: nDCG@10={diag['ndcg_at_10']}, unique_top1={diag['unique_docs_in_top1']}/{len(q_ids)}, "
        f"top5_hub_share={diag['top5_hubs_share_of_top10_slots_pct']}%, "
        f"empty_abs_top10={diag['top10_slots_empty_abstract_pct']}% ({diag['elapsed_s']}s)",
        flush=True,
    )
    return diag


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
    p.add_argument(
        "--prompt-mode",
        choices=["none", "web_search_query", "mteb_task", "custom"],
        default="none",
        help="Query prompt mode: none (TEI unprefixed), web_search_query (single Harrier prompt), mteb_task (per-task prompts), custom",
    )
    p.add_argument("--query-prompt", default=None, help="Custom query prefix when --prompt-mode=custom")
    p.add_argument("--max-seq-length", type=int, default=8192)
    p.add_argument("--english-only", action="store_true", help="Skip Belebele PT/ZH-TW and MIRACL non-English")
    p.add_argument("--dev-only", action="store_true", help="Run only fast dev suite (NanoBEIR + optional SCIDOCS diag)")
    p.add_argument(
        "--disjoint-nanobeir6",
        action="store_true",
        help="Restrict NanoBEIR to the 6 tasks disjoint from MTEB(eng, v2) Retrieval (Rule 2 hygiene)",
    )
    p.add_argument("--only-mteb-v2", action="store_true", help="Run ONLY MTEB(eng, v2) Retrieval (10 tasks)")
    p.add_argument("--scidocs-diag", action="store_true", help="Run SCIDOCS hubness, empty-abstract, and cosine diagnostic")
    p.add_argument(
        "--save-predictions",
        action="store_true",
        help="Persist per-query MTEB retrieval predictions under <out_dir>/mteb_preds_<stem> for paired bootstrap CIs",
    )
    p.add_argument(
        "--tei-url",
        default=None,
        help="Optional live TEI base URL (e.g. http://127.0.0.1:8002) to run MTEB/NanoBEIR/SCIDOCS directly through TEI",
    )
    p.add_argument(
        "--vllm-embed-url",
        default=None,
        help="Optional live vLLM /v2/embed base URL (e.g. http://127.0.0.1:8004) for Nemotron-3.5-Embed",
    )
    args = p.parse_args()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    backend_tag = "vllm" if args.vllm_embed_url else ("tei" if args.tei_url else "st")
    cache_dir = out_path.parent / f"mteb_cache_{out_path.stem}"
    cache = mteb.ResultCache(cache_path=str(cache_dir))

    print(
        f"[embed-mteb] Loading {args.model_dir} (backend={backend_tag}, "
        f"prompt_mode={args.prompt_mode}, english_only={args.english_only}, dev_only={args.dev_only})...",
        flush=True,
    )
    if args.vllm_embed_url:
        model: Any = VLLMEmbedModel(args.vllm_embed_url, args.model_dir, batch_size=args.batch_size, max_seq_length=args.max_seq_length)
    elif args.tei_url:
        model = TEIModel(args.tei_url, args.model_dir, batch_size=args.batch_size)
    else:
        model = SentenceTransformer(
            args.model_dir,
            device=args.device,
            model_kwargs={"dtype": torch.bfloat16},
        )
        model.max_seq_length = args.max_seq_length

    task_prompts = load_mteb_task_prompts(args.model_dir) if args.prompt_mode == "mteb_task" else None
    default_active_prompt = configure_model_prompts(model, args.prompt_mode, args.query_prompt, task_prompts)

    results: dict[str, Any] = {
        "model": args.model_dir,
        "backend": backend_tag,
        "tei_url": args.tei_url,
        "mode": "unprefixed" if args.prompt_mode == "none" else args.prompt_mode,
        "query_prompt_default": default_active_prompt,
        "max_seq_length": model.max_seq_length,
        "english_only": args.english_only,
    }

    def save() -> None:
        with open(out_path, "w") as fh:
            json.dump(results, fh, indent=2)

    pred_folder = str(out_path.parent / f"mteb_preds_{out_path.stem}") if args.save_predictions else None

    def run_mteb_eval(tasks_list: list[Any]) -> Any:
        kwargs: dict[str, Any] = {
            "tasks": tasks_list,
            "encode_kwargs": {"batch_size": args.batch_size},
            "cache": cache,
            "show_progress_bar": False,
        }
        if pred_folder is not None:
            kwargs["prediction_folder"] = pred_folder
        try:
            return mteb.evaluate(model, **kwargs)
        except TypeError:
            kwargs.pop("prediction_folder", None)
            return mteb.evaluate(model, **kwargs)

    # 1. NanoBEIR (13 tasks, or Disjoint NanoBEIR-6)
    if not args.only_mteb_v2:
        t0 = time.time()
        nb_tasks = list(mteb.get_benchmark("NanoBEIR").tasks)
        if args.disjoint_nanobeir6:
            nb_tasks = [t for t in nb_tasks if t.metadata.name in DISJOINT_NANOBEIR6_TASKS]
        print(f"[embed-mteb] Running NanoBEIR ({len(nb_tasks)} tasks)...", flush=True)
        nb_scores: dict[str, float] = {}
        if args.prompt_mode == "mteb_task":
            for nt in nb_tasks:
                configure_model_prompts(model, args.prompt_mode, args.query_prompt, task_prompts, nt.metadata.name)
                nr = run_mteb_eval([nt])
                sc = extract_main_score(nr.task_results[0])
                if sc is not None:
                    nb_scores[nt.metadata.name] = round(100.0 * sc, 2)
        else:
            configure_model_prompts(model, args.prompt_mode, args.query_prompt, task_prompts)
            nb_res = run_mteb_eval(nb_tasks)
            nb_scores = {tr.task_name: round(100.0 * extract_main_score(tr), 2) for tr in nb_res.task_results}
        results["nanobeir"] = round(sum(nb_scores.values()) / max(1, len(nb_scores)), 1)
        d6_vals = [v for k, v in nb_scores.items() if k in DISJOINT_NANOBEIR6_TASKS]
        if d6_vals:
            results["nanobeir_disjoint6"] = round(sum(d6_vals) / len(d6_vals), 1)
        results["nanobeir_detail"] = nb_scores
        print(
            f"  -> NanoBEIR={results['nanobeir']:.1f} "
            f"(disjoint6={results.get('nanobeir_disjoint6')}) ({time.time()-t0:.0f}s)",
            flush=True,
        )
        save()

    if args.scidocs_diag:
        scidocs_prompt = configure_model_prompts(model, args.prompt_mode, args.query_prompt, task_prompts, "SCIDOCS")
        results["scidocs_diag"] = run_scidocs_diagnostic(model, scidocs_prompt, batch_size=args.batch_size)
        save()

    if args.dev_only:
        print("\n=== EMBED MTEB (DEV-ONLY) COMPLETE ===")
        print(json.dumps(results, indent=2))
        return

    # 2 & 3. Belebele Portuguese + Traditional Chinese (skipped in --english-only / --only-mteb-v2)
    if not args.english_only and not args.only_mteb_v2:
        t0 = time.time()
        print("[embed-mteb] Running BelebeleRetrieval (por_Latn-por_Latn & zho_Hant-zho_Hant)...", flush=True)
        configure_model_prompts(model, args.prompt_mode, args.query_prompt, task_prompts, "BelebeleRetrieval")
        bel_task = mteb.get_task("BelebeleRetrieval", hf_subsets=["por_Latn-por_Latn", "zho_Hant-zho_Hant"])
        bel_res = run_mteb_eval([bel_task])
        tr = bel_res.task_results[0]
        pt_sc = extract_main_score(tr, subset="por_Latn-por_Latn")
        zh_sc = extract_main_score(tr, subset="zho_Hant-zho_Hant")
        results["belebele_pt"] = round(100.0 * pt_sc, 1) if pt_sc is not None else None
        results["belebele_zh_hant"] = round(100.0 * zh_sc, 1) if zh_sc is not None else None
        print(f"  -> Belebele PT={results['belebele_pt']}, ZH-TW={results['belebele_zh_hant']} ({time.time()-t0:.0f}s)", flush=True)
        save()

    # 4. MIRACL (7 langs or English-only; skipped with --only-mteb-v2)
    if not args.only_mteb_v2:
        t0 = time.time()
        langs = ["en"] if args.english_only else ["de", "en", "es", "fr", "ja", "ko", "zh"]
        print(f"[embed-mteb] Running MIRACLRetrievalHardNegatives ({langs})...", flush=True)
        configure_model_prompts(model, args.prompt_mode, args.query_prompt, task_prompts, "MIRACLRetrievalHardNegatives")
        mir_task = mteb.get_task("MIRACLRetrievalHardNegatives", hf_subsets=langs)
        mir_res = run_mteb_eval([mir_task])
        mtr = mir_res.task_results[0]
        mir_detail = {}
        for l in langs:
            v = extract_main_score(mtr, subset=l)
            if v is not None:
                mir_detail[l] = round(100.0 * v, 2)
        results["miracl"] = round(sum(mir_detail.values()) / max(1, len(mir_detail)), 1)
        results["miracl_detail"] = mir_detail
        print(f"  -> MIRACL ({len(langs)} lang)={results['miracl']} detail={mir_detail} ({time.time()-t0:.0f}s)", flush=True)
        save()

    # 5. MTEB English v2 Retrieval (10 tasks)
    t0 = time.time()
    print("[embed-mteb] Running MTEB(eng, v2) Retrieval (10 tasks)...", flush=True)
    eng_tasks = [t for t in mteb.get_benchmark("MTEB(eng, v2)").tasks if t.metadata.type == "Retrieval"]
    eng_scores = {}
    for et in eng_tasks:
        t1 = time.time()
        configure_model_prompts(model, args.prompt_mode, args.query_prompt, task_prompts, et.metadata.name)
        er = run_mteb_eval([et])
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
