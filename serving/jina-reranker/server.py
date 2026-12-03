import asyncio
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, List, Optional, Union

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("jina-reranker-server")

MODEL_PATH = os.environ.get("RERANKER_MODEL_PATH", "/model")
MODEL_NAME = os.environ.get("RERANKER_MODEL_NAME", "jinaai/jina-reranker-v3.5")
CUDA_MEM_FRACTION = float(os.environ.get("CUDA_MEMORY_FRACTION", "0.10"))

_model = None
_gpu_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model
    t0 = time.monotonic()
    if torch.cuda.is_available() and 0.0 < CUDA_MEM_FRACTION <= 1.0:
        torch.cuda.set_per_process_memory_fraction(CUDA_MEM_FRACTION, 0)
        log.info("Set CUDA per-process memory fraction to %.2f", CUDA_MEM_FRACTION)
    log.info("Loading %s from %s in bfloat16...", MODEL_NAME, MODEL_PATH)
    _model = AutoModel.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    _model = _model.to("cuda").eval()
    # Warm up tokenizer and kernels once so first real request is fast
    with torch.inference_mode():
        _model.rerank("warmup query", ["warmup document"], top_n=1)
    torch.cuda.synchronize()
    log.info("Loaded & warmed %s in %.2fs", MODEL_NAME, time.monotonic() - t0)
    yield
    _model = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


app = FastAPI(title="Jina Reranker v3.5 Cohere-Compatible API", lifespan=lifespan)


class RerankRequest(BaseModel):
    model: Optional[str] = Field(default=MODEL_NAME)
    query: str
    documents: List[Union[str, dict[str, Any]]]
    top_n: Optional[int] = None
    return_documents: bool = False
    max_chunks_per_doc: Optional[int] = None


def _doc_text(doc: Union[str, dict[str, Any]]) -> str:
    if isinstance(doc, str):
        return doc
    if isinstance(doc, dict):
        return str(doc.get("text", doc.get("content", "")))
    return str(doc)


@app.get("/health")
async def health():
    if _model is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "dtype": "bfloat16",
        "vram_allocated_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0,
    }


@app.post("/v1/rerank")
async def rerank(req: RerankRequest):
    if _model is None:
        raise HTTPException(status_code=503, detail="model not loaded")

    req_id = str(uuid.uuid4())
    if not req.documents:
        return {
            "id": req_id,
            "results": [],
            "meta": {"api_version": {"version": "1"}, "billed_units": {"search_units": 1}},
        }

    docs = [_doc_text(d) for d in req.documents]
    top_n = req.top_n if req.top_n is not None else len(docs)

    def _run():
        with torch.inference_mode():
            return _model.rerank(req.query, docs, top_n=top_n)

    async with _gpu_lock:
        raw_results = await asyncio.to_thread(_run)

    results = []
    for item in raw_results:
        idx = int(item["index"])
        entry: dict[str, Any] = {
            "index": idx,
            # Jina v3.5 returns raw cosine similarity in [-1, 1]. Hindsight applies
            # recency/temporal boosts multiplicatively, so a negative score would invert
            # them; clamp to [0, 1] instead of rescaling (a (s+1)/2 map puts noise at 0.5).
            "relevance_score": max(0.0, min(1.0, float(item["relevance_score"]))),
        }
        if req.return_documents:
            entry["document"] = {"text": docs[idx]}
        results.append(entry)

    return {
        "id": req_id,
        "results": results,
        "meta": {
            "api_version": {"version": "1"},
            "billed_units": {"search_units": 1},
        },
    }
