#!/usr/bin/env python3
"""Unified Phase-0 / Phase-3 Reranker Evaluation & Stress-Test Harness.

Implements RERANKER_PLAN.md & EVALUATION_PROTOCOL.md:
  1. Rule 1 card reproduction for `hindsight-ai/hs-rerank-1`:
       - BM25 top-100: NanoBEIR (card 0.713), BRIGHT (card 0.151)
       - Dense top-100 (e.g. KaLM-Embedding / Harrier): KnowMeBench (0.523),
         MemBench (0.771), ConvoMem (0.667)
  2. Production-shaped hybrid pools (`Harrier vN` + BM25 RRF k=60 at N=50 & N=300)
     with exact pool Recall@N ceiling logged on every task.
  3. Honcho held-out `DIALECTIC_RANK` (R@1 / MRR) + `DIALECTIC_SUFFICIENCY`
     (Level-0 vs Level-2 abstention AUROC) directly from `eval_honcho_suite.py`.
  4. Hindsight `apply_combined_scoring()` simulation on custom exported pools
     (e.g. LoCoMo dev / LongMemEval test with `recency`, `temporal`, `proof_count`).
  5. Six interchangeable reranker backends:
       - `stage1`           (No reranker — Kill Switch #1)
       - `cohere_http`      (vLLM `/v1/rerank`, Jina `:8003/v1/rerank`, Cohere API)
       - `hf_mxbai`         (`mxbai-rerank-large-v2` exact "0"/"1" IDs 15/16 + in-memory WiSE-FT `--wise-alpha`)
       - `hf_qwen3`         (`Qwen3-Reranker-4B` exact "yes"/"no" teacher ceiling)
       - `hf_cross_encoder` (`hindsight-ai/hs-rerank-1` via SentenceTransformers CrossEncoder)
       - `hf_jina`          (`jinaai/jina-reranker-v3.5` via AutoModel trust_remote_code)
  6. Blackwell vLLM latency & over-length stress test (`--latency-stress`):
       - 50×60 tok, 300×60 tok, 50×800 tok, 50×2000 tok (multi-wave queueing)
       - 10K-tok doc inside a 300-doc call (raw vs 6,000-tok truncated)

Outputs:
  - Summary JSON (`--out-json`) with Unshaped vs. Shaped separation & Rule-1 card audit
  - Per-query JSONL (`<out_stem>_per_query.jsonl`) for paired / conversation-clustered 95% CIs
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Published hindsight-ai/hs-rerank-1 model-card reference scores (percentage points)
HS_RERANK_CARD_TARGETS: dict[str, tuple[float, float, str]] = {
    "nanobeir_bm25_100": (71.3, 1.0, "BM25 top-100, nDCG@10"),
    "bright_bm25_100": (15.1, 1.0, "BM25 top-100, nDCG@10"),
    "knowmebench_dense_100": (52.3, 1.0, "KaLM-Embedding top-100, nDCG@10"),
    "membench_dense_100": (77.1, 1.0, "KaLM-Embedding top-100, nDCG@10"),
    "convomem_dense_100": (66.7, 1.0, "KaLM-Embedding top-100, nDCG@10"),
}

DISJOINT_NANOBEIR6 = frozenset({
    "NanoMSMARCORetrieval",
    "NanoNQRetrieval",
    "NanoDBPediaRetrieval",
    "NanoQuoraRetrieval",
    "NanoSciFactRetrieval",
    "NanoNFCorpusRetrieval",
})

UNSHAPED_SUITES = frozenset({
    "bright",
    "knowmebench",
    "membench",
    "convomem",
    "lmeb",
    "mteb_eng_v2",
    "longmemeval_hindsight",
    "real_traces",
})

SHAPED_SUITES = frozenset({
    "nanobeir",
    "nanobeir_disjoint6",
    "beam_100k",
    "beam_1m",
    "locomo_hindsight",
    "honcho_rank",
    "honcho_abstention",
})

# Exact verified MxbaiRerankV2 prompt template (matches mxbai_rerank_v2.py & vLLM mxbai_rerank_v2.jinja)
MXBAI_PREFIX = (
    "<|im_start|>system\n"
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\n"
)
MXBAI_TASK_PROMPT = (
    "You are a search relevance expert who evaluates how well documents match search queries. "
    "For each query-document pair, carefully analyze the semantic relationship between them, "
    "then provide your binary relevance judgment (0 for not relevant, 1 for relevant).\nRelevance:"
)
MXBAI_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"

# Exact Qwen3-Reranker-4B prompt template
QWEN3_SYS = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    'Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
QWEN3_INSTRUCT = "Given a web search query, retrieve relevant passages that answer the query"
QWEN3_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

_TOKEN_RE = re.compile(r"[a-z0-9]+")


# ===========================================================================
# 1. Pure-Python Okapi BM25 & RRF (zero extra dependencies)
# ===========================================================================
def _bm25_tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class SimpleBM25:
    """Fast inverted-index Okapi BM25 (k1=1.5, b=0.75).

    Uses scipy.sparse CSR matvec when available (~200x faster on 400K-doc BRIGHT splits
    like leetcode), with exact pure-Python stdlib fallback.
    """

    def __init__(self, corpus_texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(corpus_texts)
        self.doc_lens: list[int] = [0] * self.n_docs
        self._csr = None
        self._vocab: dict[str, int] = {}
        self._idf_arr = None

        try:
            import numpy as np
            from scipy import sparse

            vocab: dict[str, int] = {}
            df_counts: list[int] = []
            indptr = [0]
            indices_list: list[int] = []
            data_list: list[float] = []
            total_len = 0
            for doc_idx, text in enumerate(corpus_texts):
                toks = _bm25_tokenize(text)
                dl = len(toks)
                self.doc_lens[doc_idx] = dl
                total_len += dl
                tf = collections.Counter(toks)
                for term, cnt in tf.items():
                    tid = vocab.get(term)
                    if tid is None:
                        tid = len(vocab)
                        vocab[term] = tid
                        df_counts.append(1)
                    else:
                        df_counts[tid] += 1
                    indices_list.append(tid)
                    data_list.append(float(cnt))
                indptr.append(len(indices_list))

            self.avgdl = total_len / max(1, self.n_docs)
            n_vocab = len(vocab)
            if n_vocab > 0 and self.n_docs > 0:
                df_np = np.asarray(df_counts, dtype=np.float32)
                self._idf_arr = np.log(1.0 + (self.n_docs - df_np + 0.5) / (df_np + 0.5)).astype(np.float32)
                mat = sparse.csr_matrix(
                    (np.asarray(data_list, dtype=np.float32), np.asarray(indices_list, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
                    shape=(self.n_docs, n_vocab),
                    dtype=np.float32,
                )
                # Precompute per-entry BM25 TF weight: (tf*(k1+1)) / (tf + k1*(1 - b + b*dl/avgdl))
                dl_np = np.asarray(self.doc_lens, dtype=np.float32)
                row_norms = np.repeat(self.k1 * (1.0 - self.b + self.b * dl_np / max(1e-9, self.avgdl)), np.diff(mat.indptr))
                mat.data = (mat.data * (self.k1 + 1.0)) / np.maximum(1e-9, mat.data + row_norms)
                self._csc = mat.tocsc()
                self._vocab = vocab
                self._np = np
                return
        except ImportError:
            pass

        self.postings: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
        total_len = 0
        for doc_idx, text in enumerate(corpus_texts):
            toks = _bm25_tokenize(text)
            dl = len(toks)
            self.doc_lens[doc_idx] = dl
            total_len += dl
            tf = collections.Counter(toks)
            for term, cnt in tf.items():
                self.postings[term].append((doc_idx, cnt))
        self.avgdl = total_len / max(1, self.n_docs)
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - len(pl) + 0.5) / (len(pl) + 0.5))
            for term, pl in self.postings.items()
        }

    def top_k(self, query: str, k: int = 100) -> list[tuple[int, float]]:
        if getattr(self, "_csc", None) is not None:
            np = self._np
            q_counts = collections.Counter(_bm25_tokenize(query))
            q_ids = []
            q_vals = []
            for term, qtf in q_counts.items():
                tid = self._vocab.get(term)
                if tid is not None:
                    q_ids.append(tid)
                    q_vals.append(float(qtf) * float(self._idf_arr[tid]))
            if not q_ids:
                return [(i, 0.0) for i in range(min(k, self.n_docs))]
            # O(nnz(query_terms)) via CSC column slice + C-level sparse dot!
            scores = self._csc[:, q_ids].dot(np.asarray(q_vals, dtype=np.float32))
            kk = min(k, self.n_docs)
            if kk < self.n_docs:
                top_idx = np.argpartition(-scores, kk - 1)[:kk]
            else:
                top_idx = np.arange(self.n_docs)
            top_idx = top_idx[np.argsort(-scores[top_idx])]
            return [(int(idx), float(scores[idx])) for idx in top_idx if scores[idx] > 0.0] or [(int(idx), float(scores[idx])) for idx in top_idx[:kk]]

        scores_d: dict[int, float] = collections.defaultdict(float)
        for term in _bm25_tokenize(query):
            pl = self.postings.get(term)
            if not pl:
                continue
            idf = self.idf[term]
            for doc_idx, tf in pl:
                dl = self.doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / max(1e-9, self.avgdl))
                scores_d[doc_idx] += idf * (tf * (self.k1 + 1.0)) / max(1e-9, denom)
        if not scores_d:
            return [(i, 0.0) for i in range(min(k, self.n_docs))]
        ranked = sorted(scores_d.items(), key=lambda x: x[1], reverse=True)[:k]
        return ranked


def rrf_fuse(ranked_lists: list[list[str]], k: int = 60, top_n: int = 50) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion (matching Hindsight & Honcho k=60)."""
    scores: dict[str, float] = collections.defaultdict(float)
    for lst in ranked_lists:
        for rank, doc_id in enumerate(lst, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]


# ===========================================================================
# 2. Ranking, Abstention & Hindsight Post-Boost Metrics
# ===========================================================================
def ndcg_at_k(ranked_ids: list[str], rel_map: dict[str, float], k: int = 10) -> float:
    dcg = 0.0
    for rank, did in enumerate(ranked_ids[:k], start=1):
        rel = rel_map.get(did, 0.0)
        if rel > 0:
            dcg += (2.0 ** rel - 1.0) / math.log2(rank + 1)
    ideal = sorted([r for r in rel_map.values() if r > 0], reverse=True)[:k]
    idcg = sum((2.0 ** r - 1.0) / math.log2(rank + 1) for rank, r in enumerate(ideal, start=1))
    return (dcg / idcg) if idcg > 0 else 0.0


def mrr_at_k(ranked_ids: list[str], rel_map: dict[str, float], k: int = 10) -> float:
    for rank, did in enumerate(ranked_ids[:k], start=1):
        if rel_map.get(did, 0.0) > 0:
            return 1.0 / rank
    return 0.0


def recall_at_k(ranked_ids: list[str], rel_map: dict[str, float], k: int = 10, any_hit: bool = False) -> float:
    gold = {d for d, r in rel_map.items() if r > 0}
    if not gold:
        return 0.0
    hits = gold & set(ranked_ids[:k])
    if any_hit:
        return 1.0 if hits else 0.0
    return len(hits) / len(gold)


def compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    """Exact Mann-Whitney U AUROC (stdlib only)."""
    if not pos_scores or not neg_scores:
        return 0.0
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos_scores) * len(neg_scores))


def summarize_quantiles(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {}
    s = sorted(vals)
    n = len(s)

    def _pct(q: float) -> float:
        idx = min(n - 1, max(0, int(round(q * (n - 1)))))
        return round(float(s[idx]), 4)

    return {
        "n": n,
        "mean": round(sum(s) / n, 4),
        "p10": _pct(0.10),
        "p50": _pct(0.50),
        "p90": _pct(0.90),
    }


def apply_hindsight_boost(
    ce_score: float,
    meta: dict[str, Any] | None,
    recency_alpha: float = 0.2,
    temporal_alpha: float = 0.2,
    proof_count_alpha: float = 0.1,
) -> float:
    """Exact replica of vectorize-io/hindsight `apply_combined_scoring` (reranking.py L453-458)."""
    if not meta:
        return ce_score
    recency = float(meta.get("recency", 0.5))
    temporal = float(meta.get("temporal", 0.5))
    proof_count = meta.get("proof_count")
    if proof_count is not None and float(proof_count) >= 1.0:
        proof_norm = min(1.0, max(0.0, 0.5 + math.log(float(proof_count)) / 10.0))
    else:
        proof_norm = 0.5
    rb = 1.0 + recency_alpha * (recency - 0.5)
    tb = 1.0 + temporal_alpha * (temporal - 0.5)
    pb = 1.0 + proof_count_alpha * (proof_norm - 0.5)
    strategy_boost = float(meta.get("strategy_boost", 0.0))
    return ce_score * rb * tb * pb + strategy_boost


def sigmoid_platt(x: float, logit_mean: float = 0.0, logit_sigma: float = 1.0) -> float:
    z = (x - logit_mean) / max(1e-9, logit_sigma)
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


# ===========================================================================
# 3. Unified Reranker Backends
# ===========================================================================
class BaseRerankerBackend:
    name: str = "base"

    def score_batch(self, query: str, documents: list[str]) -> list[float]:
        raise NotImplementedError


class Stage1PassthroughBackend(BaseRerankerBackend):
    """Kill Switch #1: preserves Stage-1 retrieval order (no reranker)."""

    def __init__(self) -> None:
        self.name = "stage1_no_rerank"

    def score_batch(self, query: str, documents: list[str]) -> list[float]:
        n = len(documents)
        if n <= 1:
            return [1.0] * n
        # Mirrors Hindsight RRFPassthroughCrossEncoder rank mapping [0.1, 1.0]
        return [1.0 - (0.9 * i / (n - 1)) for i in range(n)]


class CohereHTTPBackend(BaseRerankerBackend):
    """Calls any Cohere-compatible `/v1/rerank` server (vLLM, Jina FastAPI, Cohere)."""

    def __init__(
        self,
        url: str,
        model_name: str,
        api_key: str = "not-needed",
        timeout: float = 120.0,
        max_doc_chars: int | None = None,
        platt_mean: float | None = None,
        platt_sigma: float | None = None,
        oom_fallback: bool = False,
    ) -> None:
        self.url = url if url.endswith("/rerank") else url.rstrip("/") + "/v1/rerank"
        self.model_name = model_name
        self.api_key = api_key
        self.timeout = timeout
        self.max_doc_chars = max_doc_chars
        self.platt_mean = platt_mean
        self.platt_sigma = platt_sigma
        self.oom_fallback = oom_fallback
        self.oom_fallback_queries = 0
        self.name = f"http:{model_name}"

    def _post_rerank(self, query: str, docs: list[str]) -> list[float]:
        payload = {
            "model": self.model_name,
            "query": query,
            "documents": docs,
            "top_n": len(docs),
            "return_documents": False,
        }
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        scores = [0.0] * len(docs)
        for item in data.get("results", []):
            val = float(item["relevance_score"])
            if self.platt_mean is not None or self.platt_sigma is not None:
                val = sigmoid_platt(
                    val,
                    logit_mean=self.platt_mean if self.platt_mean is not None else 0.0,
                    logit_sigma=self.platt_sigma if self.platt_sigma is not None else 1.0,
                )
            scores[int(item["index"])] = val
        return scores

    def score_batch(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        docs = [d[: self.max_doc_chars] if self.max_doc_chars else d for d in documents]
        try:
            return self._post_rerank(query, docs)
        except urllib.error.HTTPError as exc:
            if not self.oom_fallback or exc.code < 500:
                raise
            self.oom_fallback_queries += 1
            for chunk_sz, char_cap in ((25, None), (10, None), (5, 8000), (2, 4000), (1, 2000)):
                try:
                    out: list[float] = []
                    for i in range(0, len(docs), chunk_sz):
                        sub = docs[i : i + chunk_sz]
                        if char_cap:
                            sub = [d[:char_cap] for d in sub]
                        out.extend(self._post_rerank(query[:2000] if char_cap else query, sub))
                    return out
                except urllib.error.HTTPError as sub_exc:
                    if sub_exc.code < 500:
                        raise
                    continue
            raise


class HFMxbaiRerankerBackend(BaseRerankerBackend):
    """Exact PyTorch `mxbai-rerank-large-v2` scorer ("0"=15, "1"=16) with in-memory WiSE-FT."""

    def __init__(
        self,
        model_dir: str,
        device: str = "cuda:0",
        max_length: int = 8192,
        batch_size: int = 16,
        adapter_dir: str | None = None,
        wise_alpha: float = 1.0,
        platt_mean: float = 6.0,
        platt_sigma: float = 1.0,
        return_raw_logits: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = torch.device(device)
        self.max_length = max_length
        self.batch_size = batch_size
        self.platt_mean = platt_mean
        self.platt_sigma = platt_sigma
        self.return_raw_logits = return_raw_logits
        self.name = f"hf_mxbai:{Path(model_dir).name}"

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, padding_side="left")
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        id_0 = self.tokenizer.encode("0", add_special_tokens=False)
        id_1 = self.tokenizer.encode("1", add_special_tokens=False)
        assert len(id_0) == 1 and len(id_1) == 1, f"Expected single-token '0'/'1', got {id_0}, {id_1}"
        self.no_id = id_0[0]
        self.yes_id = id_1[0]
        if self.no_id != 15 or self.yes_id != 16:
            print(f"[warn] Non-Qwen2.5 token IDs for '0'/'1': {self.no_id}/{self.yes_id}", flush=True)

        base = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).to(self.device)
        if adapter_dir:
            from peft import PeftModel

            model = PeftModel.from_pretrained(base, adapter_dir).eval()
            if abs(wise_alpha - 1.0) >= 1e-9:
                for mod in model.modules():
                    scaling = getattr(mod, "scaling", None)
                    if isinstance(scaling, dict) and scaling:
                        for k in list(scaling.keys()):
                            scaling[k] = float(scaling[k]) * wise_alpha
            self.model = model
            self.name = f"hf_mxbai_lora:{Path(adapter_dir).name}:a{wise_alpha}"
        else:
            self.model = base.eval()

        self.prefix_ids = self.tokenizer.encode(MXBAI_PREFIX, add_special_tokens=False)
        self.task_ids = self.tokenizer.encode("\n" + MXBAI_TASK_PROMPT, add_special_tokens=False)
        self.suffix_ids = self.tokenizer.encode(MXBAI_SUFFIX, add_special_tokens=False)
        self.overhead = len(self.prefix_ids) + len(self.task_ids) + len(self.suffix_ids)

    def _encode_pair(self, query: str, doc: str) -> list[int]:
        full = f"{MXBAI_PREFIX}query: {query}\ndocument: {doc}\n{MXBAI_TASK_PROMPT}{MXBAI_SUFFIX}"
        ids = self.tokenizer.encode(full, add_special_tokens=False)
        if len(ids) <= self.max_length:
            return ids
        q_ids = self.tokenizer.encode(f"query: {query}", add_special_tokens=False, truncation=True, max_length=min(2048, self.max_length // 2))
        doc_budget = max(32, self.max_length - self.overhead - len(q_ids) - 4)
        d_ids = self.tokenizer.encode(f"\ndocument: {doc}", add_special_tokens=False, truncation=True, max_length=doc_budget)
        return self.prefix_ids + q_ids + d_ids + self.task_ids + self.suffix_ids

    def score_batch(self, query: str, documents: list[str]) -> list[float]:
        torch = self.torch
        if not documents:
            return []
        seqs = [self._encode_pair(query, d) for d in documents]
        # Length-sort for minimal padding waste, then unsort
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        scores = [0.0] * len(seqs)
        pad_id = self.tokenizer.pad_token_id
        with torch.inference_mode():
            i = 0
            while i < len(order):
                longest = len(seqs[order[min(len(order) - 1, i + self.batch_size - 1)]])
                bs = 4 if longest > 3000 else (8 if longest > 1200 else self.batch_size)
                idxs = order[i : i + bs]
                batch_seqs = [seqs[k] for k in idxs]
                max_l = max(len(s) for s in batch_seqs)
                input_ids = torch.full((len(batch_seqs), max_l), pad_id, dtype=torch.long, device=self.device)
                attn_mask = torch.zeros((len(batch_seqs), max_l), dtype=torch.long, device=self.device)
                for r, s in enumerate(batch_seqs):
                    input_ids[r, max_l - len(s) :] = torch.tensor(s, dtype=torch.long, device=self.device)
                    attn_mask[r, max_l - len(s) :] = 1
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    # Extract last-token hidden state and project only the 2 target rows (saves VRAM!)
                    out = self.model(input_ids=input_ids, attention_mask=attn_mask, logits_to_keep=1)
                    last_logits = out.logits[:, -1, :]
                margins = (last_logits[:, self.yes_id].float() - last_logits[:, self.no_id].float()).cpu().tolist()
                for k, m in zip(idxs, margins):
                    scores[k] = m if self.return_raw_logits else sigmoid_platt(m, self.platt_mean, self.platt_sigma)
                i += bs
        return scores


class HFQwen3RerankerBackend(BaseRerankerBackend):
    """Exact PyTorch `Qwen/Qwen3-Reranker-4B` scorer ("yes"/"no") for teacher ceiling validation."""

    def __init__(self, model_dir: str, device: str = "cuda:0", max_length: int = 8192, batch_size: int = 8) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = torch.device(device)
        self.max_length = max_length
        self.batch_size = batch_size
        self.name = f"hf_qwen3:{Path(model_dir).name}"
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, padding_side="left")
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.yes_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.no_id = self.tokenizer.convert_tokens_to_ids("no")
        self.model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).to(self.device).eval()
        self.prefix_ids = self.tokenizer.encode(QWEN3_SYS, add_special_tokens=False)
        self.suffix_ids = self.tokenizer.encode(QWEN3_SUFFIX, add_special_tokens=False)

    def score_batch(self, query: str, documents: list[str]) -> list[float]:
        torch = self.torch
        if not documents:
            return []
        overhead = len(self.prefix_ids) + len(self.suffix_ids) + 16
        seqs = []
        for doc in documents:
            body = f"<Instruct>: {QWEN3_INSTRUCT}\n<Query>: {query}\n<Document>: {doc}"
            b_ids = self.tokenizer.encode(body, add_special_tokens=False, truncation=True, max_length=max(64, self.max_length - overhead))
            seqs.append(self.prefix_ids + b_ids + self.suffix_ids)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        scores = [0.0] * len(seqs)
        pad_id = self.tokenizer.pad_token_id
        with torch.inference_mode():
            i = 0
            while i < len(order):
                longest = len(seqs[order[min(len(order) - 1, i + self.batch_size - 1)]])
                bs = 2 if longest > 3000 else (4 if longest > 1200 else self.batch_size)
                idxs = order[i : i + bs]
                batch_seqs = [seqs[k] for k in idxs]
                max_l = max(len(s) for s in batch_seqs)
                input_ids = torch.full((len(batch_seqs), max_l), pad_id, dtype=torch.long, device=self.device)
                attn_mask = torch.zeros((len(batch_seqs), max_l), dtype=torch.long, device=self.device)
                for r, s in enumerate(batch_seqs):
                    input_ids[r, max_l - len(s) :] = torch.tensor(s, dtype=torch.long, device=self.device)
                    attn_mask[r, max_l - len(s) :] = 1
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = self.model(input_ids=input_ids, attention_mask=attn_mask, logits_to_keep=1)
                    last_logits = out.logits[:, -1, :]
                margins = (last_logits[:, self.yes_id].float() - last_logits[:, self.no_id].float()).cpu().tolist()
                for k, m in zip(idxs, margins):
                    scores[k] = sigmoid_platt(m, 0.0, 1.0)
                i += bs
        return scores


class HFCrossEncoderBackend(BaseRerankerBackend):
    """SentenceTransformers CrossEncoder backend (`hs-rerank-1` / `mmBERT-small`) with symmetric Platt."""

    def __init__(
        self,
        model_dir: str,
        device: str = "cuda:0",
        max_length: int = 8192,
        batch_size: int = 32,
        platt_mean: float | None = None,
        platt_sigma: float | None = None,
    ) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        self.torch = torch
        self.batch_size = batch_size
        self.platt_mean = platt_mean
        self.platt_sigma = platt_sigma
        self.name = f"hf_ce:{Path(model_dir).name}"
        self.use_raw_logits = platt_mean is not None or platt_sigma is not None
        self.model = CrossEncoder(
            model_dir,
            device=device,
            max_length=max_length,
            model_kwargs={"dtype": torch.bfloat16},
        )
        self._identity = torch.nn.Identity()

    def score_batch(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        # Length-sort with adaptive batching so 8K-token BRIGHT docs never OOM
        order = sorted(range(len(documents)), key=lambda i: len(documents[i]))
        out = [0.0] * len(documents)
        m = self.platt_mean if self.platt_mean is not None else 0.0
        s = self.platt_sigma if self.platt_sigma is not None else 1.0
        i = 0
        while i < len(order):
            longest = len(documents[order[min(len(order) - 1, i + self.batch_size - 1)]])
            bs = 4 if longest > 8000 else (8 if longest > 3000 else (16 if longest > 1200 else self.batch_size))
            idxs = order[i : i + bs]
            pairs = [(query, documents[k]) for k in idxs]
            if self.use_raw_logits:
                preds = self.model.predict(
                    pairs, batch_size=bs, activation_fn=self._identity, show_progress_bar=False
                )
                vals = [sigmoid_platt(float(x), m, s) for x in preds]
            else:
                preds = self.model.predict(pairs, batch_size=bs, show_progress_bar=False)
                vals = [float(x) for x in preds]
            for k, v in zip(idxs, vals):
                out[k] = v
            i += bs
        return out


class HFJinaRerankerBackend(BaseRerankerBackend):
    """Direct `jinaai/jina-reranker-v3.5` backend with optional [0, 1] clamp or Platt calibration."""

    def __init__(
        self,
        model_dir: str,
        device: str = "cuda:0",
        clamp: bool = True,
        platt_mean: float | None = None,
        platt_sigma: float | None = None,
    ) -> None:
        import torch
        from transformers import AutoModel

        self.torch = torch
        self.clamp = clamp
        self.platt_mean = platt_mean
        self.platt_sigma = platt_sigma
        self.name = f"hf_jina:{Path(model_dir).name}"
        self.model = AutoModel.from_pretrained(model_dir, dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()

    def score_batch(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        with self.torch.inference_mode():
            res = self.model.rerank(query, documents, top_n=len(documents))
        scores = [0.0] * len(documents)
        for item in res:
            val = float(item["relevance_score"])
            if self.platt_mean is not None or self.platt_sigma is not None:
                val = sigmoid_platt(
                    val,
                    logit_mean=self.platt_mean if self.platt_mean is not None else 0.0,
                    logit_sigma=self.platt_sigma if self.platt_sigma is not None else 1.0,
                )
            elif self.clamp:
                val = max(0.0, min(1.0, val))
            scores[int(item["index"])] = val
        return scores


# ===========================================================================
# 4. Benchmark Pool Builders & Evaluators
# ===========================================================================
def evaluate_candidate_pools(
    backend: BaseRerankerBackend,
    suite_name: str,
    task_name: str,
    pool_rows: list[dict[str, Any]],
    apply_boost: bool = False,
    per_query_out: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Score fixed candidate pools and return full ranking + ceiling + quantile metrics.

    Each pool row schema:
      {
        "query_id": str,
        "conv_id": str (optional),
        "query": str,
        "candidates": [{"doc_id": str, "text": str, "meta": {...optional Hindsight boost meta...}}],
        "qrels": {doc_id: float_rel, ...}   # ALL gold docs in full corpus (for pool Recall@N ceiling!)
      }
    """
    t0 = time.time()
    ndcgs, mrrs, r1s, r5s, r10s, r10_any, ceilings = [], [], [], [], [], [], []
    short_ndcgs, long_ndcgs = [], []
    pos_scores, neg_scores, latencies_ms = [], [], []
    by_category: dict[str, dict[str, list[float]]] = collections.defaultdict(
        lambda: {"ndcg_10": [], "r10": [], "ceiling": []}
    )

    for row in pool_rows:
        qid = str(row["query_id"])
        conv_id = str(row.get("conv_id") or qid)
        category = str(row["category"]) if row.get("category") else None
        query = str(row["query"])
        cands = row["candidates"]
        qrels = {str(k): float(v) for k, v in row["qrels"].items() if float(v) > 0}
        if not cands or not qrels:
            continue

        cand_ids = [str(c["doc_id"]) for c in cands]
        cand_texts = [str(c["text"]) for c in cands]
        cand_metas = [c.get("meta") for c in cands]

        # Theoretical ceiling: fraction of all gold docs present in this Stage-1 pool
        pool_recall = len(set(qrels.keys()) & set(cand_ids)) / len(qrels)
        ceilings.append(pool_recall)

        ts = time.perf_counter()
        raw_scores = backend.score_batch(query, cand_texts)
        latencies_ms.append((time.perf_counter() - ts) * 1000.0)

        final_scores = [
            apply_hindsight_boost(sc, meta) if apply_boost else sc
            for sc, meta in zip(raw_scores, cand_metas)
        ]

        order = sorted(range(len(cand_ids)), key=lambda i: final_scores[i], reverse=True)
        ranked_ids = [cand_ids[i] for i in order]

        q_ndcg10 = ndcg_at_k(ranked_ids, qrels, k=10)
        q_mrr10 = mrr_at_k(ranked_ids, qrels, k=10)
        q_r1 = recall_at_k(ranked_ids, qrels, k=1, any_hit=False)
        q_r5 = recall_at_k(ranked_ids, qrels, k=5, any_hit=False)
        q_r10 = recall_at_k(ranked_ids, qrels, k=10, any_hit=False)
        q_r10_any = recall_at_k(ranked_ids, qrels, k=10, any_hit=True)

        ndcgs.append(q_ndcg10)
        mrrs.append(q_mrr10)
        r1s.append(q_r1)
        r5s.append(q_r5)
        r10s.append(q_r10)
        r10_any.append(q_r10_any)

        if category:
            by_category[category]["ndcg_10"].append(q_ndcg10)
            by_category[category]["r10"].append(q_r10)
            by_category[category]["ceiling"].append(pool_recall)

        gold_lens = [len(cand_texts[i]) for i, cid in enumerate(cand_ids) if cid in qrels]
        max_gold_chars = max(gold_lens) if gold_lens else 0
        bucket = "long" if max_gold_chars >= 2048 else "short"
        (long_ndcgs if bucket == "long" else short_ndcgs).append(q_ndcg10)

        for cid, sc in zip(cand_ids, raw_scores):
            if cid in qrels:
                pos_scores.append(sc)
            else:
                neg_scores.append(sc)

        if per_query_out is not None:
            per_query_out.append({
                "suite": suite_name,
                "task": task_name,
                "category": category,
                "query_id": qid,
                "conv_id": conv_id,
                "pool_size": len(cand_ids),
                "pool_recall_ceiling": round(pool_recall, 6),
                "length_bucket": bucket,
                "ndcg_10": round(q_ndcg10, 6),
                "mrr_10": round(q_mrr10, 6),
                "r1": round(q_r1, 6),
                "r5": round(q_r5, 6),
                "r10": round(q_r10, 6),
                "r10_any": round(q_r10_any, 6),
            })

    n = max(1, len(ndcgs))
    lat_sorted = sorted(latencies_ms)
    pool_ceil_pct = round(100.0 * sum(ceilings) / n, 2)
    r10_pct = round(100.0 * sum(r10s) / n, 2)
    cat_summary = {
        cat: {
            "queries": len(vals["ndcg_10"]),
            "pool_recall_ceiling": round(100.0 * sum(vals["ceiling"]) / len(vals["ceiling"]), 2),
            "ndcg_at_10": round(100.0 * sum(vals["ndcg_10"]) / len(vals["ndcg_10"]), 2),
            "recall_at_10": round(100.0 * sum(vals["r10"]) / len(vals["r10"]), 2),
        }
        for cat, vals in sorted(by_category.items())
    }
    res_obj: dict[str, Any] = {
        "suite": suite_name,
        "task": task_name,
        "classification": "unshaped" if suite_name in UNSHAPED_SUITES else "shaped",
        "queries": len(ndcgs),
        "pool_recall_ceiling": pool_ceil_pct,
        "rerankable_headroom_r10": round(pool_ceil_pct - r10_pct, 2),
        "ndcg_at_10": round(100.0 * sum(ndcgs) / n, 2),
        "mrr_at_10": round(100.0 * sum(mrrs) / n, 2),
        "recall_at_1": round(100.0 * sum(r1s) / n, 2),
        "recall_at_5": round(100.0 * sum(r5s) / n, 2),
        "recall_at_10": r10_pct,
        "recall_at_10_any": round(100.0 * sum(r10_any) / n, 2),
        "short_doc_ndcg10": round(100.0 * sum(short_ndcgs) / len(short_ndcgs), 2) if short_ndcgs else None,
        "long_doc_ndcg10": round(100.0 * sum(long_ndcgs) / len(long_ndcgs), 2) if long_ndcgs else None,
        "score_distribution": {
            "positives": summarize_quantiles(pos_scores),
            "negatives": summarize_quantiles(neg_scores),
        },
        "latency_ms": {
            "p50": round(lat_sorted[len(lat_sorted) // 2], 1) if lat_sorted else 0.0,
            "p95": round(lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))], 1) if lat_sorted else 0.0,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    if cat_summary:
        res_obj["by_category"] = cat_summary
    return res_obj


def build_nanobeir_bm25_pools(
    pool_dir: Path,
    top_k: int = 100,
    disjoint6_only: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Build or load cached BM25 top-100 pools for NanoBEIR (Rule 1 hs-rerank-1 card reproduction)."""
    from datasets import load_dataset

    nanobeir_hf_map = {
        "NanoMSMARCORetrieval": "zeta-alpha-ai/NanoMSMARCO",
        "NanoNQRetrieval": "zeta-alpha-ai/NanoNQ",
        "NanoDBPediaRetrieval": "zeta-alpha-ai/NanoDBPedia",
        "NanoQuoraRetrieval": "zeta-alpha-ai/NanoQuoraRetrieval",
        "NanoSciFactRetrieval": "zeta-alpha-ai/NanoSciFact",
        "NanoNFCorpusRetrieval": "zeta-alpha-ai/NanoNFCorpus",
        "NanoArguAnaRetrieval": "zeta-alpha-ai/NanoArguAna",
        "NanoClimateFeverRetrieval": "zeta-alpha-ai/NanoClimateFEVER",
        "NanoFEVERRetrieval": "zeta-alpha-ai/NanoFEVER",
        "NanoFiQA2018Retrieval": "zeta-alpha-ai/NanoFiQA2018",
        "NanoHotpotQARetrieval": "zeta-alpha-ai/NanoHotpotQA",
        "NanoSCIDOCSRetrieval": "zeta-alpha-ai/NanoSCIDOCS",
        "NanoTouche2020Retrieval": "zeta-alpha-ai/NanoTouche2020",
    }
    tasks = {k: v for k, v in nanobeir_hf_map.items() if (not disjoint6_only or k in DISJOINT_NANOBEIR6)}
    out: dict[str, list[dict[str, Any]]] = {}
    pool_dir.mkdir(parents=True, exist_ok=True)

    for task_name, hf_repo in tasks.items():
        cache_fp = pool_dir / f"bm25_top{top_k}_{task_name}.jsonl"
        if cache_fp.exists():
            with open(cache_fp, encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
            out[task_name] = rows
            continue
        print(f"[rerank-suite] Building BM25 top-{top_k} pool for {task_name} ({hf_repo})...", flush=True)
        corpus_ds = load_dataset(hf_repo, "corpus", split="train")
        queries_ds = load_dataset(hf_repo, "queries", split="train")
        qrels_ds = load_dataset(hf_repo, "qrels", split="train")

        c_ids = [str(r["_id"]) for r in corpus_ds]
        c_txts = [((r.get("title") or "") + " " + (r.get("text") or "")).strip() for r in corpus_ds]
        qrels: dict[str, dict[str, float]] = collections.defaultdict(dict)
        for r in qrels_ds:
            qid = str(r.get("query-id", r.get("query_id")))
            cid = str(r.get("corpus-id", r.get("corpus_id")))
            sc = float(r.get("score", 1.0))
            if sc > 0:
                qrels[qid][cid] = sc

        bm25 = SimpleBM25(c_txts)
        rows = []
        for r in queries_ds:
            qid = str(r["_id"])
            if qid not in qrels:
                continue
            qtxt = str(r["text"]).strip()
            hits = bm25.top_k(qtxt, k=top_k)
            rows.append({
                "query_id": f"{task_name}:{qid}",
                "conv_id": f"{task_name}:{qid}",
                "query": qtxt,
                "candidates": [{"doc_id": c_ids[idx], "text": c_txts[idx]} for idx, _ in hits],
                "qrels": qrels[qid],
            })
        with open(cache_fp, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        out[task_name] = rows
    return out


def build_bright_bm25_pools(pool_dir: Path, top_k: int = 100) -> dict[str, list[dict[str, Any]]]:
    """Build or load cached BM25 top-100 pools for xlangai/BRIGHT (Unshaped, hs-rerank-1 card 0.151)."""
    from datasets import load_dataset

    splits = [
        "biology", "earth_science", "economics", "psychology", "robotics",
        "stackoverflow", "sustainable_living", "leetcode", "pony",
        "aops", "theoremqa_theorems", "theoremqa_questions",
    ]
    pool_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, list[dict[str, Any]]] = {}

    for sp in splits:
        cache_fp = pool_dir / f"bright_bm25_top{top_k}_{sp}.jsonl"
        if cache_fp.exists():
            with open(cache_fp, encoding="utf-8") as fh:
                out[sp] = [json.loads(line) for line in fh if line.strip()]
            continue
        print(f"[rerank-suite] Building BRIGHT BM25 top-{top_k} pool for {sp}...", flush=True)
        docs_ds = load_dataset("xlangai/BRIGHT", "documents", split=sp)
        ex_ds = load_dataset("xlangai/BRIGHT", "examples", split=sp)
        c_ids = [str(r["id"]) for r in docs_ds]
        c_txts = [str(r["content"]) for r in docs_ds]
        bm25 = SimpleBM25(c_txts)
        rows = []
        for ex in ex_ds:
            qid = str(ex["id"])
            qtxt = str(ex["query"]).strip()
            golds = [str(g) for g in (ex.get("gold_ids") or [])]
            if not golds:
                continue
            excluded = set(str(x) for x in (ex.get("excluded_ids") or []))
            hits = [(idx, sc) for idx, sc in bm25.top_k(qtxt, k=top_k + len(excluded)) if c_ids[idx] not in excluded][:top_k]
            rows.append({
                "query_id": f"bright:{sp}:{qid}",
                "conv_id": f"bright:{sp}:{qid}",
                "query": qtxt,
                "candidates": [{"doc_id": c_ids[idx], "text": c_txts[idx]} for idx, _ in hits],
                "qrels": {g: 1.0 for g in golds},
            })
        with open(cache_fp, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        out[sp] = rows
    return out


def eval_honcho_heldout(
    backend: BaseRerankerBackend,
    per_query_out: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate held-out Honcho DIALECTIC_RANK (20 cases) & DIALECTIC_SUFFICIENCY abstention AUROC."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eval_honcho_suite import DIALECTIC_RANK_CASES, DIALECTIC_SUFFICIENCY_CASES

    r1_hits = 0
    mrr_sum = 0.0
    for idx, case in enumerate(DIALECTIC_RANK_CASES):
        query = str(case["query"])
        cands = [str(c) for c in case["candidates"]]
        gold_idx = int(case["label"])
        scores = backend.score_batch(query, cands)
        order = sorted(range(len(cands)), key=lambda i: scores[i], reverse=True)
        rank = order.index(gold_idx) + 1
        hit = 1.0 if rank == 1 else 0.0
        rr = 1.0 / rank
        r1_hits += int(hit)
        mrr_sum += rr
        if per_query_out is not None:
            per_query_out.append({
                "suite": "honcho_rank",
                "task": "dialectic_rank",
                "query_id": f"honcho_rank:{idx}",
                "conv_id": str(case.get("peer", idx)),
                "r1": hit,
                "mrr_10": rr,
            })

    lvl0_max: list[float] = []
    lvl2_max: list[float] = []
    for idx, case in enumerate(DIALECTIC_SUFFICIENCY_CASES):
        lbl = int(case["label"])
        if lbl not in (0, 2):
            continue
        docs = [str(x) for x in (case.get("conclusions") or [])] + [str(x) for x in (case.get("observations") or [])]
        if not docs:
            continue
        mx = max(backend.score_batch(str(case["query"]), docs))
        if lbl == 0:
            lvl0_max.append(mx)
        else:
            lvl2_max.append(mx)
        if per_query_out is not None:
            per_query_out.append({
                "suite": "honcho_abstention",
                "task": f"level_{lbl}",
                "query_id": f"honcho_suff:{idx}",
                "conv_id": str(case.get("peer", idx)),
                "max_score": round(mx, 6),
                "is_answerable": 1.0 if lbl == 2 else 0.0,
            })

    n_rank = max(1, len(DIALECTIC_RANK_CASES))
    auroc = compute_auroc(lvl2_max, lvl0_max)
    return {
        "classification": "shaped",
        "dialectic_rank": {
            "cases": len(DIALECTIC_RANK_CASES),
            "r1_hits": r1_hits,
            "recall_at_1": round(100.0 * r1_hits / n_rank, 1),
            "mrr": round(100.0 * mrr_sum / n_rank, 1),
        },
        "dialectic_abstention": {
            "n_level0_unanswerable": len(lvl0_max),
            "n_level2_answerable": len(lvl2_max),
            "auroc": round(auroc, 4),
            "level0_max_score": summarize_quantiles(lvl0_max),
            "level2_max_score": summarize_quantiles(lvl2_max),
        },
    }


# ===========================================================================
# 5. Latency, Concurrency, Bank-Sampled & Over-Length Stress Test (Phase 0A)
# ===========================================================================
def _load_bank_sample_docs(bank_path: str, n_docs: int, seed: int = 42) -> list[str]:
    """Sample real document strings from a Hindsight bank export JSON or JSONL."""
    import random

    p = Path(bank_path)
    texts: list[str] = []
    if p.suffix == ".jsonl":
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if isinstance(obj.get("candidates"), list):
                texts.extend(str(c.get("text", "")) for c in obj["candidates"] if c.get("text"))
            elif obj.get("text"):
                texts.append(str(obj["text"]))
    else:
        raw = json.loads(p.read_text(encoding="utf-8"))
        units = raw.get("memory_units") or raw.get("units") or raw.get("documents") or (raw if isinstance(raw, list) else [])
        for u in units:
            if isinstance(u, dict) and u.get("text"):
                texts.append(str(u["text"]))
            elif isinstance(u, str) and u.strip():
                texts.append(u)
    if not texts:
        raise ValueError(f"No document texts found in {bank_path}")
    rng = random.Random(seed)
    return [texts[rng.randrange(len(texts))] for _ in range(n_docs)]


def run_latency_stress_test(
    url: str,
    model_name: str,
    api_key: str = "not-needed",
    repeats: int = 5,
    concurrency: int = 4,
    sample_bank_path: str | None = None,
) -> dict[str, Any]:
    """Profile p50/p95 latency across realistic & worst-case workloads + concurrency + token-dense truncation."""
    from concurrent.futures import ThreadPoolExecutor

    backend = CohereHTTPBackend(url=url, model_name=model_name, api_key=api_key, timeout=240.0)
    unit_sentence = (
        "On March 14, 2026 the infrastructure squad migrated regional payment webhooks from Stripe "
        "to Adyen with zero dropped events and p99 latency of 38ms across three availability zones. "
    )
    dense_chunk = "uuid=9f8e7d6c-5b4a-3210-fedc-ba9876543210 b64=QWJjZGVmZ2hpamtsbW5vcHFyc3R1dnd4eXowMTIzNDU2Nzg5+/== "

    def _make_doc(target_tokens: int, idx: int, token_dense: bool = False) -> str:
        unit = dense_chunk if token_dense else unit_sentence
        chars = target_tokens * (2 if token_dense else 4)
        reps = max(1, chars // len(unit) + 1)
        return f"[Date: March 14, 2026 (2026-03-14)] Doc #{idx}: " + (unit * reps)[:chars]

    workloads = [
        ("50x60_tok", 50, 60, 200.0),
        ("300x60_tok", 300, 60, 600.0),
        ("50x800_tok", 50, 800, 1000.0),
        ("300x800_tok_worst_chunk", 300, 800, 2000.0),
        ("50x2000_tok_queue_check", 50, 2000, None),
        ("300x2000_tok_extreme_tail", 300, 2000, None),
    ]
    query = "Which payment provider did the infrastructure squad migrate regional webhooks to in March 2026?"
    backend.score_batch(query, [_make_doc(60, 0)])

    report: dict[str, Any] = {"url": backend.url, "model": model_name, "workloads": {}, "concurrent": {}}
    for name, n_docs, tok_len, slo_p95_ms in workloads:
        docs = [_make_doc(tok_len, i) for i in range(n_docs)]
        times_ms: list[float] = []
        status = "ok"
        try:
            for _ in range(repeats):
                ts = time.perf_counter()
                scores = backend.score_batch(query, docs)
                dt = (time.perf_counter() - ts) * 1000.0
                assert len(scores) == n_docs
                times_ms.append(dt)
        except Exception as exc:
            status = f"error: {exc}"
        times_ms.sort()
        p50 = round(times_ms[len(times_ms) // 2], 1) if times_ms else None
        p95 = round(times_ms[min(len(times_ms) - 1, int(0.95 * len(times_ms)))], 1) if times_ms else None
        mx = round(times_ms[-1], 1) if times_ms else None
        slo_ok = (p95 is not None and p95 <= slo_p95_ms) if slo_p95_ms is not None else None
        report["workloads"][name] = {
            "status": status,
            "n_docs": n_docs,
            "approx_tokens_per_doc": tok_len,
            "repeats": len(times_ms),
            "p50_ms": p50,
            "p95_ms": p95,
            "max_ms": mx,
            "slo_p95_ms": slo_p95_ms,
            "slo_pass": slo_ok,
        }
        print(f"  [stress] {name}: status={status} p50={p50}ms, p95={p95}ms, max={mx}ms (SLO={slo_p95_ms} -> {slo_ok})", flush=True)

    # Real bank-sampled workload (if provided)
    if sample_bank_path:
        for n_docs in (50, 300):
            docs = _load_bank_sample_docs(sample_bank_path, n_docs=n_docs)
            lens = [len(d) for d in docs]
            times_ms = []
            for _ in range(repeats):
                ts = time.perf_counter()
                scores = backend.score_batch(query, docs)
                times_ms.append((time.perf_counter() - ts) * 1000.0)
                assert len(scores) == n_docs
            times_ms.sort()
            p50 = round(times_ms[len(times_ms) // 2], 1)
            p95 = round(times_ms[min(len(times_ms) - 1, int(0.95 * len(times_ms)))], 1)
            report["workloads"][f"bank_sampled_{n_docs}"] = {
                "bank": sample_bank_path,
                "n_docs": n_docs,
                "char_len_quantiles": summarize_quantiles([float(x) for x in lens]),
                "p50_ms": p50,
                "p95_ms": p95,
                "max_ms": round(times_ms[-1], 1),
            }
            print(f"  [stress] bank_sampled_{n_docs}: p50={p50}ms, p95={p95}ms", flush=True)

    # Concurrent request stress (concurrency=C simultaneous calls)
    if concurrency > 1:
        for cname, n_docs, tok_len in (("concurrent_50x60", 50, 60), ("concurrent_300x60", 300, 60)):
            docs = [_make_doc(tok_len, i) for i in range(n_docs)]

            def _one_call(_: int) -> float:
                ts = time.perf_counter()
                sc = backend.score_batch(query, docs)
                assert len(sc) == n_docs
                return (time.perf_counter() - ts) * 1000.0

            t_wall = time.perf_counter()
            with ThreadPoolExecutor(max_workers=concurrency) as ex:
                lats = sorted(ex.map(_one_call, range(concurrency * 2)))
            wall_ms = round((time.perf_counter() - t_wall) * 1000.0, 1)
            report["concurrent"][cname] = {
                "concurrency": concurrency,
                "total_requests": len(lats),
                "p50_ms": round(lats[len(lats) // 2], 1),
                "p95_ms": round(lats[min(len(lats) - 1, int(0.95 * len(lats)))], 1),
                "wall_ms": wall_ms,
                "req_per_sec": round(len(lats) / max(1e-6, wall_ms / 1000.0), 2),
            }
            print(f"  [stress] {cname} (c={concurrency}): {report['concurrent'][cname]}", flush=True)

    # Over-length & token-dense truncation stress inside a 300-doc call
    prose_300 = [_make_doc(60, i) for i in range(299)] + [_make_doc(10500, 299, token_dense=False)]
    dense_300 = [_make_doc(60, i) for i in range(299)] + [_make_doc(9000, 299, token_dense=True)]
    overlen: dict[str, Any] = {}
    probes = [
        ("prose_raw_10k", prose_300, None),
        ("prose_cap_24k_chars", prose_300, 24000),
        ("prose_cap_18k_chars", prose_300, 18000),
        ("token_dense_cap_18k_chars", dense_300, 18000),
        ("token_dense_cap_12k_chars", dense_300, 12000),
    ]
    for mode, batch_docs, char_cap in probes:
        b_test = CohereHTTPBackend(url=url, model_name=model_name, api_key=api_key, timeout=180.0, max_doc_chars=char_cap)
        try:
            ts = time.perf_counter()
            sc = b_test.score_batch(query, batch_docs)
            overlen[mode] = {"status": "ok", "n_scores": len(sc), "elapsed_ms": round((time.perf_counter() - ts) * 1000.0, 1)}
        except urllib.error.HTTPError as exc:
            overlen[mode] = {"status": f"http_{exc.code}", "detail": str(exc)}
        except Exception as exc:
            overlen[mode] = {"status": "error", "detail": str(exc)}
    report["overlength_300doc_test"] = overlen
    print(f"  [stress] over-length & token-dense 300-doc test: {overlen}", flush=True)
    return report


# ===========================================================================
# 5B. Query-Blind Shortcut Audit (Document-Only 5-Fold CV Classifier)
# ===========================================================================
def run_query_blind_audit(
    dataset_path: str,
    n_folds: int = 5,
    max_auroc: float = 0.55,
    seed: int = 42,
) -> dict[str, Any]:
    """Check whether a document-only TF-IDF + L2-SGD logistic classifier (NO query!) can
    separate positive from negative documents above chance.

    Splits folds strictly by scenario/group ID (never splitting positives & negatives from
    the same query list across train/val folds) and averages per-fold AUROC.

    Supports both:
      - Retrieval list JSONL: {"task": ..., "positives": [...], "negatives": [...]} (or "positive": str)
      - Flat pair JSONL:      {"task": ..., "group_id": ..., "document": str, "label": 0|1}
    """
    import random

    # Group items by (task, group_id) so docs from the same query/scenario never straddle folds
    by_task_groups: dict[str, dict[str, list[tuple[str, int]]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    with open(dataset_path, encoding="utf-8") as fh:
        for row_idx, line in enumerate(fh):
            if not line.strip():
                continue
            row = json.loads(line)
            task = str(row.get("task") or row.get("category") or "all")
            gid = str(row.get("group_id") or row.get("id") or f"row_{row_idx}")
            if "document" in row and "label" in row:
                doc_s = row["document"]["text"] if isinstance(row["document"], dict) else str(row["document"])
                by_task_groups[task][gid].append((doc_s, 1 if float(row["label"]) > 0.5 else 0))
                continue
            poss = row.get("positives") or ([row["positive"]] if row.get("positive") else [])
            negs = row.get("negatives") or []
            for p_doc in poss:
                p_s = p_doc["text"] if isinstance(p_doc, dict) else str(p_doc)
                by_task_groups[task][gid].append((p_s, 1))
            for n_doc in negs:
                n_s = n_doc["text"] if isinstance(n_doc, dict) else str(n_doc)
                by_task_groups[task][gid].append((n_s, 0))

    def _eval_groups(groups_map: dict[str, list[tuple[str, int]]]) -> dict[str, Any]:
        gids = list(groups_map.keys())
        all_items = [x for g in gids for x in groups_map[g]]
        n_pos = sum(1 for _, y in all_items if y == 1)
        n_neg = len(all_items) - n_pos
        if len(gids) < n_folds or n_pos < n_folds or n_neg < n_folds:
            return {"n_pos": n_pos, "n_neg": n_neg, "n_groups": len(gids), "auroc": None, "status": "INSUFFICIENT_DATA"}

        rng = random.Random(seed)
        rng.shuffle(gids)
        folds: list[list[tuple[str, int]]] = [[] for _ in range(n_folds)]
        for i, gid in enumerate(gids):
            folds[i % n_folds].extend(groups_map[gid])

        fold_aurocs: list[float] = []
        for val_f in range(n_folds):
            train_data = [x for fi, fl in enumerate(folds) if fi != val_f for x in fl]
            val_data = folds[val_f]
            df: collections.Counter[str] = collections.Counter()
            train_toks: list[tuple[collections.Counter[str], int]] = []
            for doc, y in train_data:
                toks = _bm25_tokenize(doc)
                toks.append(f"__len_{min(20, len(doc) // 100)}__")
                tf = collections.Counter(toks)
                for t in tf:
                    df[t] += 1
                train_toks.append((tf, y))
            n_tr = len(train_data)
            idf = {t: math.log((n_tr + 1.0) / (c + 1.0)) + 1.0 for t, c in df.items() if c >= 2}

            def _featurize(tf: collections.Counter[str]) -> dict[str, float]:
                vec = {t: (1.0 + math.log(c)) * idf[t] for t, c in tf.items() if t in idf}
                norm = math.sqrt(sum(v * v for v in vec.values()))
                return {t: v / norm for t, v in vec.items()} if norm > 0 else {}

            tr_vecs = [(_featurize(tf), y) for tf, y in train_toks]
            weights: dict[str, float] = collections.defaultdict(float)
            bias = 0.0
            n_p = sum(1 for _, y in tr_vecs if y == 1)
            n_n = max(1, len(tr_vecs) - n_p)
            w_pos = n_n / max(1, n_p)
            lr = 0.2
            l2 = 1e-3
            for epoch in range(8):
                rng.shuffle(tr_vecs)
                step_lr = lr / (1.0 + 0.3 * epoch)
                for vec, y in tr_vecs:
                    z = bias + sum(weights[t] * v for t, v in vec.items())
                    prob = sigmoid_platt(z, 0.0, 1.0)
                    sw = w_pos if y == 1 else 1.0
                    grad = (prob - y) * sw
                    bias -= step_lr * grad
                    for t, v in vec.items():
                        weights[t] -= step_lr * (grad * v + l2 * weights[t])

            f_pos: list[float] = []
            f_neg: list[float] = []
            for doc, y in val_data:
                toks = _bm25_tokenize(doc)
                toks.append(f"__len_{min(20, len(doc) // 100)}__")
                vec = _featurize(collections.Counter(toks))
                z = bias + sum(weights.get(t, 0.0) * v for t, v in vec.items())
                p_hat = sigmoid_platt(z, 0.0, 1.0)
                (f_pos if y == 1 else f_neg).append(p_hat)
            if f_pos and f_neg:
                fold_aurocs.append(compute_auroc(f_pos, f_neg))

        mean_auc = sum(fold_aurocs) / max(1, len(fold_aurocs))
        std_auc = math.sqrt(sum((a - mean_auc) ** 2 for a in fold_aurocs) / max(1, len(fold_aurocs) - 1)) if len(fold_aurocs) > 1 else 0.0
        auroc = round(mean_auc, 4)
        status = "PASS" if auroc <= max_auroc else f"FAIL — STYLE SHORTCUT (AUROC {auroc:.3f} > {max_auroc:.2f})"
        return {
            "n_pos": n_pos,
            "n_neg": n_neg,
            "n_groups": len(gids),
            "auroc": auroc,
            "fold_std": round(std_auc, 4),
            "max_auroc": max_auroc,
            "status": status,
        }

    overall_groups: dict[str, list[tuple[str, int]]] = {}
    for t, gmap in by_task_groups.items():
        for gid, lst in gmap.items():
            overall_groups[f"{t}:{gid}"] = lst
    return {
        "dataset": dataset_path,
        "n_folds": n_folds,
        "max_auroc_gate": max_auroc,
        "overall": _eval_groups(overall_groups),
        "by_task": {t: _eval_groups(gmap) for t, gmap in sorted(by_task_groups.items())},
    }


# ===========================================================================
# 6. CLI
# ===========================================================================
def build_backend(args: argparse.Namespace) -> BaseRerankerBackend:
    if args.backend == "stage1":
        return Stage1PassthroughBackend()
    if args.backend == "cohere_http":
        if not args.rerank_url:
            raise ValueError("--rerank-url is required for --backend cohere_http")
        return CohereHTTPBackend(
            url=args.rerank_url,
            model_name=args.model or "reranker",
            api_key=args.api_key,
            max_doc_chars=args.max_doc_chars,
            platt_mean=args.platt_mean,
            platt_sigma=args.platt_sigma,
            oom_fallback=args.http_oom_fallback,
        )
    if args.backend == "hf_mxbai":
        return HFMxbaiRerankerBackend(
            model_dir=args.model,
            device=args.device,
            max_length=args.max_length,
            batch_size=args.batch_size,
            adapter_dir=args.adapter_dir,
            wise_alpha=args.wise_alpha,
            platt_mean=args.platt_mean if args.platt_mean is not None else 6.0,
            platt_sigma=args.platt_sigma if args.platt_sigma is not None else 1.0,
        )
    if args.backend == "hf_qwen3":
        return HFQwen3RerankerBackend(args.model, device=args.device, max_length=args.max_length, batch_size=args.batch_size)
    if args.backend == "hf_cross_encoder":
        return HFCrossEncoderBackend(
            args.model,
            device=args.device,
            max_length=args.max_length,
            batch_size=args.batch_size,
            platt_mean=args.platt_mean,
            platt_sigma=args.platt_sigma,
        )
    if args.backend == "hf_jina":
        return HFJinaRerankerBackend(
            args.model,
            device=args.device,
            clamp=not args.no_jina_clamp,
            platt_mean=args.platt_mean,
            platt_sigma=args.platt_sigma,
        )
    raise ValueError(f"Unsupported backend: {args.backend}")


def main() -> None:
    p = argparse.ArgumentParser(description="Phase-0 / Phase-3 Reranker Evaluation & Latency Suite")
    p.add_argument(
        "--backend",
        choices=["stage1", "cohere_http", "hf_mxbai", "hf_qwen3", "hf_cross_encoder", "hf_jina"],
        default="stage1",
    )
    p.add_argument("--model", default=None, help="HF model path/ID or served model name")
    p.add_argument("--adapter-dir", default=None, help="Optional PEFT LoRA adapter dir (hf_mxbai only)")
    p.add_argument("--wise-alpha", type=float, default=1.0, help="In-memory WiSE-FT LoRA scaling (hf_mxbai only)")
    p.add_argument("--rerank-url", default=None, help="HTTP endpoint for cohere_http or --latency-stress")
    p.add_argument("--api-key", default="not-needed")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-length", type=int, default=8192)
    p.add_argument("--max-doc-chars", type=int, default=None, help="Optional client-side char cap for cohere_http")
    p.add_argument("--http-oom-fallback", action="store_true", help="On HTTP 5xx OOM, sub-batch documents and record fallback count")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--platt-mean", type=float, default=None, help="Optional affine Platt logit_mean")
    p.add_argument("--platt-sigma", type=float, default=None, help="Optional affine Platt logit_sigma")
    p.add_argument("--no-jina-clamp", action="store_true", help="Disable [0, 1] clamp on hf_jina")
    p.add_argument(
        "--suites",
        default="honcho",
        help="Comma-separated suites: nanobeir_bm25, nanobeir6_bm25, bright_bm25, honcho, custom_pool",
    )
    p.add_argument("--pool-dir", default="benchmarks/pools", help="Cache directory for Stage-1 BM25/RRF pools")
    p.add_argument("--pool-top-k", type=int, default=100, help="Stage-1 pool depth (100 for hs-rerank-1 card, 50/300 prod)")
    p.add_argument(
        "--custom-pool-jsonl",
        action="append",
        default=[],
        help="Custom pool JSONL spec: SUITE_NAME=path/to/pool.jsonl (repeatable; e.g. knowmebench=..., locomo_hindsight=...)",
    )
    p.add_argument("--apply-hindsight-boost", action="store_true", help="Apply Hindsight apply_combined_scoring() on custom pools")
    p.add_argument("--latency-stress", action="store_true", help="Run Blackwell latency, concurrency & token-dense truncation stress test")
    p.add_argument("--stress-repeats", type=int, default=5)
    p.add_argument("--stress-concurrency", type=int, default=4)
    p.add_argument("--sample-bank-jsonl", default=None, help="Optional real Hindsight bank JSON/JSONL to sample doc lengths during --latency-stress")
    p.add_argument("--query-blind-audit", default=None, help="Run 5-fold CV document-only shortcut audit (gate AUROC <= 0.55) on a training JSONL")
    p.add_argument("--save-per-query", action="store_true", help="Write <out_stem>_per_query.jsonl for paired bootstrap CIs")
    p.add_argument("--out-json", required=True)
    args = p.parse_args()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.query_blind_audit:
        res = run_query_blind_audit(args.query_blind_audit)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
        return

    if args.latency_stress:
        if not args.rerank_url:
            raise ValueError("--rerank-url is required for --latency-stress")
        res = run_latency_stress_test(
            args.rerank_url,
            args.model or "reranker",
            args.api_key,
            repeats=args.stress_repeats,
            concurrency=args.stress_concurrency,
            sample_bank_path=args.sample_bank_jsonl,
        )
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
        return

    backend = build_backend(args)
    pool_dir = Path(args.pool_dir)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    per_query: list[dict[str, Any]] | None = [] if args.save_per_query else None
    pq_path = out_path.with_name(f"{out_path.stem}_per_query.jsonl")

    report: dict[str, Any] = {
        "backend": args.backend,
        "backend_name": backend.name,
        "model": args.model,
        "adapter_dir": args.adapter_dir,
        "wise_alpha": args.wise_alpha if args.adapter_dir else None,
        "platt_mean": args.platt_mean,
        "platt_sigma": args.platt_sigma,
        "unshaped": {},
        "shaped": {},
        "hs_rerank_1_card_check": {},
    }

    def save() -> None:
        if hasattr(backend, "oom_fallback_queries"):
            report["http_oom_fallback_queries"] = int(backend.oom_fallback_queries)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if per_query is not None:
            with open(pq_path, "w", encoding="utf-8") as fh:
                for rec in per_query:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    for suite in suites:
        if suite in ("nanobeir_bm25", "nanobeir6_bm25"):
            disjoint = suite == "nanobeir6_bm25"
            pools = build_nanobeir_bm25_pools(pool_dir, top_k=args.pool_top_k, disjoint6_only=disjoint)
            detail = {}
            for tname, rows in sorted(pools.items()):
                detail[tname] = evaluate_candidate_pools(
                    backend,
                    suite_name="nanobeir_disjoint6" if disjoint else "nanobeir",
                    task_name=tname,
                    pool_rows=rows,
                    per_query_out=per_query,
                )
            avg_ndcg = round(sum(d["ndcg_at_10"] for d in detail.values()) / max(1, len(detail)), 2)
            avg_ceil = round(sum(d["pool_recall_ceiling"] for d in detail.values()) / max(1, len(detail)), 2)
            report["shaped"][suite] = {
                "mean_ndcg_at_10": avg_ndcg,
                "mean_pool_recall_ceiling": avg_ceil,
                "tasks": detail,
            }
            if not disjoint and args.pool_top_k == 100:
                card_v, tol, note = HS_RERANK_CARD_TARGETS["nanobeir_bm25_100"]
                report["hs_rerank_1_card_check"]["nanobeir_bm25_100"] = {
                    "card": card_v,
                    "harness": avg_ndcg,
                    "delta": round(avg_ndcg - card_v, 2),
                    "status": "REPRODUCED" if abs(avg_ndcg - card_v) <= tol else "PROTOCOL DIFFERS",
                    "note": note,
                }
            save()

        elif suite == "bright_bm25":
            pools = build_bright_bm25_pools(pool_dir, top_k=args.pool_top_k)
            detail = {}
            for sp, rows in sorted(pools.items()):
                detail[sp] = evaluate_candidate_pools(
                    backend, suite_name="bright", task_name=sp, pool_rows=rows, per_query_out=per_query
                )
            avg_ndcg = round(sum(d["ndcg_at_10"] for d in detail.values()) / max(1, len(detail)), 2)
            avg_ceil = round(sum(d["pool_recall_ceiling"] for d in detail.values()) / max(1, len(detail)), 2)
            report["unshaped"]["bright_bm25"] = {
                "mean_ndcg_at_10": avg_ndcg,
                "mean_pool_recall_ceiling": avg_ceil,
                "splits": detail,
            }
            if args.pool_top_k == 100:
                card_v, tol, note = HS_RERANK_CARD_TARGETS["bright_bm25_100"]
                report["hs_rerank_1_card_check"]["bright_bm25_100"] = {
                    "card": card_v,
                    "harness": avg_ndcg,
                    "delta": round(avg_ndcg - card_v, 2),
                    "status": "REPRODUCED" if abs(avg_ndcg - card_v) <= tol else "PROTOCOL DIFFERS",
                    "note": note,
                }
            save()

        elif suite == "honcho":
            report["shaped"]["honcho"] = eval_honcho_heldout(backend, per_query_out=per_query)
            save()

        elif suite == "custom_pool":
            for spec in args.custom_pool_jsonl:
                if "=" not in spec:
                    raise ValueError(f"--custom-pool-jsonl must be SUITE_NAME=path.jsonl, got {spec}")
                sname, fpath = spec.split("=", 1)
                with open(fpath, encoding="utf-8") as fh:
                    rows = [json.loads(line) for line in fh if line.strip()]
                res = evaluate_candidate_pools(
                    backend,
                    suite_name=sname,
                    task_name=Path(fpath).stem,
                    pool_rows=rows,
                    apply_boost=args.apply_hindsight_boost,
                    per_query_out=per_query,
                )
                bucket = "unshaped" if sname in UNSHAPED_SUITES else "shaped"
                report[bucket][sname] = res
                card_key = f"{sname}_dense_100"
                if card_key in HS_RERANK_CARD_TARGETS:
                    card_v, tol, note = HS_RERANK_CARD_TARGETS[card_key]
                    report["hs_rerank_1_card_check"][card_key] = {
                        "card": card_v,
                        "harness": res["ndcg_at_10"],
                        "delta": round(res["ndcg_at_10"] - card_v, 2),
                        "status": "REPRODUCED" if abs(res["ndcg_at_10"] - card_v) <= tol else "PROTOCOL DIFFERS",
                        "note": note,
                    }
                save()

    if per_query is not None:
        report["per_query_file"] = str(pq_path)
        save()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
