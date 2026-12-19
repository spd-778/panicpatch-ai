# Learning guide: PanicPatch AI, module by module

Read one module, say it aloud in your own words, then move on. Simple English first, technical words after.

## Module 1: The problem
When production breaks, an engineer checks logs, dashboards, deploys and runbooks under time pressure. PanicPatch simulates incidents, predicts the likely root cause, retrieves the right runbook, and writes a report. Say: "It helps the engineer fix the why, not only see the alert. A human always decides."

## Module 2: Synthetic incident data
Synthetic means made-up data created by code. Each row is one incident snapshot: error rate, latency, CPU, memory, DB pool, dependency timeouts, minutes since deploy, traffic change, disk, and log-signature counts. The label is the root cause. We add ambiguous incidents and misleading signals so the task is not too easy. Honest line: "Scores prove the pipeline works; they do not prove real-world accuracy."

## Module 3: Train, validation, test, leakage
Train teaches the model. Validation compares models. Test is the final exam, used once. Leakage means exam information sneaks into training; we prevent it by fitting imputation and scaling inside pipelines on train only. Stratified split keeps class ratios similar in every split.

## Module 4: Classical ML models
Logistic Regression draws straight decision boundaries; it is the honest baseline. Random Forest averages many decision trees. Gradient Boosting builds trees one by one, each fixing previous errors. SVM finds a separating boundary with a kernel for curved patterns. Voting ensemble averages probabilities from four models. On our test set gradient boosting and the ensemble were best and overlapped within noise, so we do not claim one clear winner.

## Module 5: Metrics
Accuracy can hide rare-class failure, so we use macro-F1: F1 per class, averaged equally. Top-3 accuracy matters in incidents because showing three likely causes is useful. Per-class precision/recall and the confusion matrix show which causes get confused, for example bad deploy vs config error.

## Module 6: Deep learning (MLP) and anomaly detection
An MLP is a small neural network: layers of units learn non-linear patterns. Ours did not beat gradient boosting on the normal test set (macro-F1 0.9837 vs 0.9900), which is common on small tabular data. But under drift it was most robust (0.8974). Isolation Forest is classical ML, not deep learning: trained only on healthy data, it flags snapshots that look abnormal.

## Module 7: Drift
Drift means live data stops looking like training data: baselines move, traffic grows, thresholds shift. Our drifted slice drops every model's score. That is the lesson: monitor inputs, retrain, and never trust a model blindly after the world changes.

## Module 8: RAG
RAG means Retrieval-Augmented Generation. First retrieve relevant runbook chunks, then write the answer grounded in them with citations. Our retrieval is TF-IDF: words weighted by rarity, matched by overlap. It is lexical, not semantic embeddings, and we say so. Grounding reduces hallucination because claims must cite a record; with no evidence, the system refuses instead of guessing.

## Module 9: Report structure and safety
Facts are numbers we observed. Hypotheses are model guesses with probabilities. Missing evidence says what we do not know. Next checks come from cited runbooks. Human-in-the-loop means AI suggests, engineer decides. No autonomous rollback or restart, ever, in this project.

## Module 10: Serving and observability
FastAPI exposes /diagnose, /simulate, /ask, /health and /metrics. Prometheus scrapes /metrics; Grafana graphs it. Structured JSON logs make each request searchable. CI on GitHub Actions runs compile, train and tests on every push, free on the standard runner for public repos.

## Module 11: Evaluation harness
Known scenarios test the whole system: diagnosis top-1/top-3, whether the expected runbook was retrieved, and whether the report keeps facts and hypotheses separate with citations. Degraded mode is tested too: without RAG, the report says so instead of pretending.
