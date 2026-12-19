# Interview prep: PanicPatch AI

## 60-second pitch
"PanicPatch AI is my incident-investigation platform. Production broke, let's fix the why. It simulates eight incident types like DB pool exhaustion, bad deploy and memory leak, predicts root cause and severity with machine learning, retrieves the matching runbook using RAG, and generates a report that separates facts, hypotheses, missing evidence and next checks. I compared logistic regression, random forest, gradient boosting, SVM, a voting ensemble and an MLP neural network. The ensemble reached 0.989 macro-F1 on synthetic test data, and I also tested a drifted slice where scores drop, which taught me why drift monitoring matters. Everything is free, local, tested, and human-in-the-loop. No autonomous remediation."

## 3-minute walkthrough
1. Problem: engineers correlate logs, metrics, deploys and runbooks manually during incidents.
2. Data: synthetic generator, 22 features, 8 root causes, ambiguous and cross-contaminated rows, missing cells, leakage-safe split, drifted slice.
3. Models: four classical models plus soft-voting ensemble, severity model, Isolation Forest anomaly detector, MLP for deep learning comparison.
4. Results: gradient boosting test macro-F1 0.9900, ensemble 0.9890, MLP 0.9837; under drift MLP was most robust at 0.8974 while gradient boosting fell to 0.7504. Repeated seeds overlap, so no fake winner claim.
5. RAG: original runbooks, TF-IDF lexical retrieval, extractive grounded report with citations, refusal without evidence, degraded mode tested.
6. Serving: FastAPI, Prometheus metrics, JSON logs, Docker/compose config, GitHub Actions CI, pytest suite.
7. Safety and honesty: synthetic data, human decides, limitations and roadmap in README and model card.

## Likely follow-up questions

**Why synthetic data?** No access to real production incidents, and synthetic data with known labels lets me evaluate honestly. I state clearly that scores do not estimate real-world accuracy.

**Is your RAG using embeddings or an LLM?** No. It is TF-IDF lexical retrieval plus extractive template synthesis, offline and free. I label it honestly. Embedding retrieval with a small local model is on the roadmap. An optional Ollama hook exists but is disabled and untested.

**Did deep learning help?** Not on the normal test set; gradient boosting was better, which is common for tabular data. The MLP was most robust under drift, which was an interesting and honest result.

**How do you prevent leakage?** Stratified split, and preprocessing lives inside sklearn pipelines fitted on train only. Model comparison uses validation; test is reported once.

**What happens with an unknown root cause?** Today it would be forced into a known class. That is a stated limitation; calibration and abstention below a confidence threshold are planned.

**How do you evaluate RAG?** Known scenarios: expected runbook must be cited (hit rate), report must separate facts/hypotheses/missing evidence with citations, and no-evidence questions must refuse.

**What would you do next with real data?** Ingest OpenTelemetry logs/metrics, label historical incidents with postmortems, add embedding retrieval, calibrate confidence, monitor drift with PSI, and evaluate with on-call engineers before any production use.

**Cost?** Zero. Local CPU, open-source libraries, GitHub Actions standard runner free for public repos, no paid APIs or cloud.
