# 🚨 PanicPatch AI

[![CI](https://github.com/spd-778/panicpatch-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/spd-778/panicpatch-ai/actions/workflows/ci.yml)

**AI-Powered Production Incident Investigation & Reliability Engineering**

**Production broke. Let's fix the why.**

PanicPatch AI helps SRE/DevOps engineers investigate production incidents. It simulates known incident types, predicts the most likely root cause and severity with machine learning, retrieves the relevant runbook with RAG, and writes an evidence-based investigation report that separates **observed facts**, **hypotheses**, **missing evidence**, and **recommended next checks**. A human engineer always decides and acts. There is no autonomous remediation.

> **Honest status:** working local portfolio platform, under active development. Features below are marked implemented only where built and tested. **All incident data is synthetic**, generated in code from documented distributions. No real production logs are used, and the metrics do not estimate real-world diagnosis accuracy. Cost so far: **$0**. No paid APIs, no cloud, no external calls at runtime.

## What is implemented and tested

- **Incident simulator + synthetic dataset**: 8 classes (healthy, DB connection pool exhaustion, bad deploy, dependency timeout, memory leak/OOM, traffic spike, disk full, config error), 22 metric/log-signature features, ambiguous and cross-contaminated incidents so classes genuinely overlap, ~1% missing cells, stratified leakage-safe split, and a drifted slice with shifted baselines.
- **Machine learning**: Logistic Regression, Random Forest, Gradient Boosting, SVM (RBF), soft-voting ensemble for root-cause classification; gradient-boosting severity prediction (0–3); Isolation Forest anomaly detection trained on healthy data.
- **Deep learning**: MLP neural network (scikit-learn) on the same features, compared honestly. It did not beat gradient boosting on the normal test set, but it was the most robust model on the drifted slice. Both facts are reported.
- **RAG runbook assistant**: original runbooks for every root-cause class plus incident process, chunked and retrieved with TF-IDF lexical retrieval (labelled honestly; not semantic embeddings). Reports are extractive/template synthesis grounded in cited runbook chunks, work offline with no API key, and refuse when evidence is insufficient. Optional local Ollama hook is disabled by default and untested.
- **Serving + observability**: FastAPI endpoints (`/health`, `/simulate/{scenario}`, `/diagnose`, `/ask`, `/metrics`), Prometheus text metrics with latency histogram, structured JSON logging, Docker + docker-compose with Prometheus/Grafana config (compose not runtime-tested in the build environment; Docker was unavailable there).
- **Evaluation harness**: known-ground-truth scenarios measuring diagnosis top-1/top-3, RAG retrieval hit rate, and report grounding checks; degraded mode when RAG is unavailable.
- **CI**: GitHub Actions on the free standard Ubuntu runner for public repos: compile check, train, pytest. No deployment, no secrets, no paid services.

## Actual results (synthetic data, seed 42)

9,700 rows (train 5,820 / validation 1,940 / test 1,940) + 3,100 drifted rows. Full tables in [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md).

| Model | Validation macro-F1 | Test accuracy | Test macro-F1 | Drifted macro-F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.9762 | 0.9794 | 0.9792 | 0.8259 |
| Random Forest | 0.9927 | 0.9871 | 0.9863 | 0.8198 |
| Gradient Boosting | 0.9922 | 0.9907 | 0.9900 | 0.7504 |
| SVM (RBF) | 0.9841 | 0.9835 | 0.9829 | 0.8620 |
| MLP neural network (DL) | 0.9845 | 0.9851 | 0.9837 | **0.8974** |
| Voting ensemble | 0.9926 | 0.9897 | 0.9890 | 0.8485 |

- Severity model: test accuracy 0.7603, within-one-level rate 0.9995.
- Anomaly detector: flags 89.81% of test incidents and 3.75% of healthy rows; under drift it flags 53.69% of healthy rows, which shows exactly why drift monitoring matters.
- Scenario harness (24 known scenarios): top-1 1.00, top-3 1.00, RAG retrieval hit rate 1.00, grounding checks 1.00. Small synthetic suite, so treat as a smoke test, not proof.
- Repeated-seed variance: gradient boosting and random forest overlap within noise; no single clear winner is claimed.

## Architecture

```mermaid
flowchart LR
    A[Incident simulator<br/>synthetic metrics + log signatures] --> B[FastAPI service]
    B --> C[ML root-cause ensemble<br/>+ severity + anomaly]
    B --> D[RAG runbook retrieval<br/>TF-IDF over runbooks]
    C --> E[Investigation report<br/>facts / hypotheses / missing evidence / next checks]
    D --> E
    E --> F[Human engineer decides]
    B --> G[Prometheus /metrics<br/>structured JSON logs]
    G --> H[Grafana]
```

## Quickstart (free, local)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
PYTHONPATH=src .venv/bin/python -m panicpatch.train      # data + train + evaluate + results
PYTHONPATH=src .venv/bin/python -m pytest -q             # tests
PYTHONPATH=src .venv/bin/python -m panicpatch.cli diagnose db_connection_pool_exhaustion
PYTHONPATH=src .venv/bin/uvicorn panicpatch.serve:app --port 8000
```

Then open `http://localhost:8000/docs`, or:

```bash
curl -X POST localhost:8000/diagnose -H 'content-type: application/json' \
  -d '{"scenario": "memory_leak_oom", "seed": 7}'
curl localhost:8000/metrics
```

Docker (optional, untested in build environment): `docker compose up --build` starts the app on 8000, Prometheus on 9090, Grafana on 3000.

## Repository layout

- `src/panicpatch/data.py` synthetic incidents + simulator
- `src/panicpatch/models.py` ML, ensemble, MLP, anomaly models
- `src/panicpatch/rag.py` runbook retrieval + grounded report
- `src/panicpatch/train.py` one-command train/evaluate/results
- `src/panicpatch/serve.py` FastAPI + metrics + logging
- `runbooks/` original runbooks per root cause
- `tests/` pytest suite
- `LEARNING_GUIDE.md`, `INTERVIEW_PREP.md`, `MODEL_CARD.md`, `PROGRESS.md`

## Limitations

Synthetic distributions are invented, so high scores mainly prove the pipeline works end to end. Real incidents have messier logs, unknown root causes outside these 8 classes, and changing baselines; the drifted-slice drop shows that risk. TF-IDF retrieval matches words, not meaning. The report is template synthesis, not an LLM. Nothing here should be connected to production or allowed to remediate automatically.

## Roadmap

Real log/metric ingestion (OpenTelemetry), embedding retrieval with a small local model, calibration and abstention when confidence is low, historical incident search, Grafana dashboard provisioning, Terraform/AWS deployment design (only with explicit cost approval), and evaluation on public incident datasets.

## License

MIT, Sai Prathyusha Danthuluri.
