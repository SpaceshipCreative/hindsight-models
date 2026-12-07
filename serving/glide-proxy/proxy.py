"""Logging proxy in front of GLiDE's /v1/systemone, for benchmark diagnostics.

Forwards every request unchanged to UPSTREAM and appends one JSON line per call to
LOG_PATH with the questions asked and the answers returned, so a failing page refresh
can be attributed to the decision model (skipped/under-weighted) or to the LLM.
"""
import json
import os
import time
import uuid

import httpx
from fastapi import FastAPI, Request, Response

UPSTREAM = os.environ.get("UPSTREAM", "http://ammie-2b-inference-engine:8001")
LOG_PATH = os.environ.get("LOG_PATH", "/logs/decisions.jsonl")
app = FastAPI()
_client = httpx.AsyncClient(timeout=120.0)


@app.get("/health")
async def health():
    r = await _client.get(f"{UPSTREAM}/health")
    return Response(r.content, status_code=r.status_code, media_type="application/json")


@app.post("/v1/systemone")
async def systemone(request: Request):
    body = await request.body()
    t0 = time.perf_counter()
    r = await _client.post(
        f"{UPSTREAM}/v1/systemone",
        content=body,
        headers={"Content-Type": "application/json"},
    )
    wall = (time.perf_counter() - t0) * 1000
    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "call_id": uuid.uuid4().hex[:12],
        "status": r.status_code,
        "wall_ms": round(wall, 1),
    }
    try:
        req = json.loads(body)
        rec["questions"] = {
            k: {"type": v.get("type"), "instructions": (v.get("instructions") or "")[:200]}
            for k, v in (req.get("questions") or {}).items()
        }
    except Exception as exc:
        rec["parse_error_req"] = str(exc)
    if r.status_code == 200:
        try:
            resp = r.json()
            rec["answers"] = {
                k: {kk: vv for kk, vv in v.items() if kk in ("noul", "probabilities", "score")}
                for k, v in (resp.get("answers") or {}).items()
            }
            rec["server_latency_ms"] = resp.get("latency_ms")
            rec["input_tokens"] = (resp.get("usage") or {}).get("input_tokens")
        except Exception as exc:
            rec["parse_error_resp"] = str(exc)
    with open(LOG_PATH, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return Response(
        r.content,
        status_code=r.status_code,
        media_type=r.headers.get("content-type", "application/json"),
    )
