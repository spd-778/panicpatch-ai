# Progress

## Implemented and tested
- Synthetic incident generator + simulator (8 classes, ambiguous/cross-contaminated rows, missing cells, drifted slice)
- Leakage-safe stratified split; pipelines fit preprocessing on train only
- Root-cause ML comparison: Logistic Regression, Random Forest, Gradient Boosting, SVM, soft-voting ensemble
- Severity prediction model; Isolation Forest anomaly detection
- MLP deep-learning comparison, reported honestly (not best on test, most robust under drift)
- Repeated-seed variance; validation comparison, test reported once, drifted slice separate
- Original runbooks (9), TF-IDF lexical RAG retrieval, grounded report with citations, facts/hypotheses/missing-evidence separation, refusal on no evidence, degraded mode without RAG
- Scenario evaluation harness: top-1/top-3, retrieval hit rate, grounding checks
- FastAPI: health, simulate, diagnose, ask, Prometheus /metrics, structured JSON logging
- GitHub Actions CI (free standard runner): compile, train, pytest; no deployment/secrets
- Docs: README, MODEL_CARD, EXPERIMENT_RESULTS, LEARNING_GUIDE, INTERVIEW_PREP
- One-command train/evaluate; deterministic seed; $0 cost; no external runtime calls

## Partial / untested
- Docker + docker-compose + Prometheus/Grafana configs are included but were not runtime-tested in the build environment (Docker unavailable there).
- Optional local Ollama hook: disabled by default, untested. Supported path is extractive reporting.
- CI workflow file is committed locally; whether the push can include it depends on GitHub App workflows permission (parent to verify on push).

## Planned
- Embedding retrieval with a small local model; historical incident search
- Confidence calibration + abstention for unknown root causes
- Real telemetry ingestion (OpenTelemetry), public incident dataset evaluation
- Grafana dashboard provisioning; Terraform/AWS design only with explicit cost approval
- Repo rename decision (trailing dash in PanicPatch-) is Sai's separate decision; not changed here
