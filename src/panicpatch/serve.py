"""FastAPI serving + Prometheus metrics + structured JSON logging.

Endpoints:
    GET  /health                 status
    GET  /simulate/{scenario}    one synthetic incident with ground truth
    POST /diagnose               features or scenario -> root-cause
                                 probabilities, severity, RAG report
    POST /ask                    runbook retrieval question
    GET  /metrics                Prometheus text format

No external calls. Human-in-the-loop: diagnosis only, no remediation.
"""

from __future__ import annotations

import json
import logging
import pickle
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from .data import CLASSES, FEATURES, simulate_scenario
from .rag import RunbookRetriever, build_report

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "artifacts" / "model.pkl"

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("panicpatch")


def log_event(event: str, **fields: Any) -> None:
    logger.info(json.dumps({"event": event, "ts": round(time.time(), 3),
                            **fields}, default=str))


app = FastAPI(title="PanicPatch AI")
_bundle: dict | None = None
_retriever: RunbookRetriever | None = None
_request_counts: Counter = Counter()
_error_counts: Counter = Counter()
_latency_buckets = Counter()  # cumulative-ish histogram buckets (seconds)
_LATENCY_BOUNDS = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5]
_latency_sum = 0.0
_latency_count = 0


def load_bundle() -> dict:
    global _bundle
    if _bundle is None:
        if not MODEL_PATH.exists():
            raise HTTPException(503, "Model not trained. Run: "
                                     "python -m panicpatch.train")
        with MODEL_PATH.open("rb") as fh:
            _bundle = pickle.load(fh)
    return _bundle


def get_retriever() -> RunbookRetriever | None:
    global _retriever
    if _retriever is None:
        try:
            _retriever = RunbookRetriever()
        except Exception as exc:  # degraded mode: report without RAG
            log_event("rag_unavailable", error=str(exc))
            return None
    return _retriever


class DiagnoseRequest(BaseModel):
    scenario: str | None = None
    seed: int = 7
    features: dict[str, float | None] | None = None


class AskRequest(BaseModel):
    question: str


@app.middleware("http")
async def observe(request, call_next):
    global _latency_sum, _latency_count
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start
    _request_counts[(request.url.path, response.status_code)] += 1
    if response.status_code >= 400:
        _error_counts[request.url.path] += 1
    _latency_sum += elapsed
    _latency_count += 1
    for bound in _LATENCY_BOUNDS:
        if elapsed <= bound:
            _latency_buckets[bound] += 1
    log_event("http_request", path=request.url.path,
              status=response.status_code, latency_s=round(elapsed, 4))
    return response


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "project": "PanicPatch AI",
            "tagline": "Production broke. Let's fix the why.",
            "model_trained": MODEL_PATH.exists(),
            "classes": CLASSES,
            "data_note": "synthetic-data demo; no real production data"}


@app.get("/simulate/{scenario}")
def simulate(scenario: str, seed: int = 7) -> dict:
    try:
        return simulate_scenario(scenario, seed=seed)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/diagnose")
def diagnose(request: DiagnoseRequest) -> dict:
    bundle = load_bundle()
    if request.features:
        missing = [f for f in FEATURES if f not in request.features]
        if missing:
            raise HTTPException(422, f"Missing features: {missing}")
        features = request.features
    elif request.scenario:
        try:
            features = simulate_scenario(request.scenario,
                                         seed=request.seed)["features"]
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    else:
        raise HTTPException(422, "Provide either scenario or features.")

    frame = pd.DataFrame([{f: features[f] for f in FEATURES}])
    proba = bundle["model"].predict_proba(frame)[0]
    probabilities = {cls: 0.0 for cls in CLASSES}
    for cls, p in zip(bundle["model"].classes_, proba):
        probabilities[cls] = float(p)
    severity = int(bundle["severity_model"].predict(frame[FEATURES])[0])
    anomaly_score = float(
        bundle["anomaly_model"].decision_function(frame[FEATURES])[0])
    report = build_report(features, probabilities, severity,
                          retriever=get_retriever(),
                          anomaly_score=anomaly_score)
    log_event("diagnosis", predicted=report["predicted_root_cause"],
              severity=severity)
    return report


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    retriever = get_retriever()
    if retriever is None:
        return {"answer": "Runbook retrieval unavailable (degraded mode).",
                "citations": []}
    hits = retriever.retrieve(request.question, top_k=4)
    if not hits:
        return {"answer": "Insufficient evidence in the runbooks to answer "
                          "that. I will not guess.",
                "citations": [],
                "retrieval": "tf-idf lexical (offline)"}
    return {"answer": "\n".join(
                f"- [{h['chunk_id']}] {' '.join(h['text'].split())[:420]}"
                for h in hits),
            "citations": [h["chunk_id"] for h in hits],
            "retrieval": "tf-idf lexical (offline)"}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    lines = [
        "# HELP panicpatch_http_requests_total HTTP requests by path/status",
        "# TYPE panicpatch_http_requests_total counter",
    ]
    for (path, status), count in sorted(_request_counts.items()):
        lines.append(f'panicpatch_http_requests_total{{path="{path}",'
                     f'status="{status}"}} {count}')
    lines += ["# HELP panicpatch_http_errors_total HTTP errors by path",
              "# TYPE panicpatch_http_errors_total counter"]
    for path, count in sorted(_error_counts.items()):
        lines.append(f'panicpatch_http_errors_total{{path="{path}"}} {count}')
    lines += ["# HELP panicpatch_request_latency_seconds Request latency",
              "# TYPE panicpatch_request_latency_seconds histogram"]
    for bound in _LATENCY_BOUNDS:
        lines.append(f'panicpatch_request_latency_seconds_bucket'
                     f'{{le="{bound}"}} {_latency_buckets[bound]}')
    lines.append(f'panicpatch_request_latency_seconds_bucket'
                 f'{{le="+Inf"}} {_latency_count}')
    lines.append(f"panicpatch_request_latency_seconds_sum {_latency_sum:.6f}")
    lines.append(f"panicpatch_request_latency_seconds_count {_latency_count}")
    return "\n".join(lines) + "\n"
