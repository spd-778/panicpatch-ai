"""One-command training + evaluation.

    PYTHONPATH=src python -m panicpatch.train

Trains root-cause models (classical ML + MLP deep learning + voting
ensemble), a severity model, and an anomaly detector. Chooses nothing on
test data: model comparison uses validation, test is reported once, and a
drifted slice is evaluated separately. Also runs the scenario/RAG
evaluation harness. Writes results/results.json, results/eda_report.md,
EXPERIMENT_RESULTS.md, and artifacts/model.pkl (gitignored).
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, log_loss)
from sklearn.model_selection import StratifiedShuffleSplit

from .data import CLASSES, FEATURES, generate_dataset, simulate_scenario, split_dataset
from .models import (SEED, build_anomaly_detector, build_root_cause_models,
                     build_severity_model)
from .rag import RunbookRetriever, build_report

ROOT = Path(__file__).resolve().parents[2]


def _metrics(y_true, proba, classes) -> dict:
    pred = [classes[i] for i in np.argmax(proba, axis=1)]
    report = classification_report(y_true, pred, labels=classes,
                                   output_dict=True, zero_division=0)
    top3 = np.argsort(proba, axis=1)[:, -3:]
    top3_acc = float(np.mean([
        classes.index(y) in row for y, row in zip(y_true, top3)]))
    return {
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "macro_f1": round(float(f1_score(y_true, pred, average="macro",
                                         zero_division=0)), 4),
        "top3_accuracy": round(top3_acc, 4),
        "log_loss": round(float(log_loss(y_true, proba, labels=classes)), 4),
        "per_class": {c: {"precision": round(report[c]["precision"], 4),
                          "recall": round(report[c]["recall"], 4),
                          "f1": round(report[c]["f1-score"], 4),
                          "support": int(report[c]["support"])}
                      for c in classes},
        "confusion_matrix": confusion_matrix(
            y_true, pred, labels=classes).tolist(),
        "classes": classes,
    }


def _proba(model, frame):
    proba = model.predict_proba(frame[FEATURES])
    # Align columns to CLASSES order regardless of model internal order.
    aligned = np.zeros((len(frame), len(CLASSES)))
    for j, cls in enumerate(model.classes_):
        aligned[:, CLASSES.index(cls)] = proba[:, j]
    return aligned


def repeated_seed_variance(frame, seeds=(1, 2, 3)) -> dict:
    scores: dict[str, list[dict]] = {}
    splitter = StratifiedShuffleSplit(n_splits=len(seeds), test_size=0.25,
                                      random_state=SEED)
    for seed, (tr, va) in zip(seeds, splitter.split(frame, frame.root_cause)):
        train, val = frame.iloc[tr], frame.iloc[va]
        for name, model in build_root_cause_models(seed=seed).items():
            if name == "voting_ensemble":
                continue
            model.fit(train[FEATURES], train.root_cause)
            m = _metrics(val.root_cause, _proba(model, val), CLASSES)
            scores.setdefault(name, []).append(m)
    return {name: {metric: {
                "mean": round(float(np.mean([r[metric] for r in rows])), 4),
                "std": round(float(np.std([r[metric] for r in rows])), 4)}
            for metric in ["accuracy", "macro_f1", "top3_accuracy"]}
            for name, rows in scores.items()}


def scenario_evaluation(model, severity_model, anomaly, retriever) -> dict:
    """Known-ground-truth scenarios: diagnosis + retrieval + grounding."""
    rows, retrieval_hits = [], 0
    for cause in CLASSES:
        for seed in (11, 22, 33):
            scenario = simulate_scenario(cause, seed=seed)
            frame = pd.DataFrame([scenario["features"]])
            proba = _proba(model, frame)[0]
            probabilities = {c: float(p) for c, p in zip(CLASSES, proba)}
            ranked = sorted(probabilities, key=probabilities.get, reverse=True)
            severity = int(severity_model.predict(frame[FEATURES])[0])
            report = build_report(scenario["features"], probabilities,
                                  severity, retriever=retriever)
            hit = any(c.startswith(f"{cause}:") for c in report["citations"])
            retrieval_hits += int(hit)
            rows.append({
                "true": cause, "predicted": ranked[0],
                "top1_correct": ranked[0] == cause,
                "top3_correct": cause in ranked[:3],
                "retrieval_hit": hit,
                "citations_present": len(report["citations"]) > 0,
                "facts_hypotheses_separated": bool(
                    report["observed_facts"] and report["hypotheses"]
                    and report["missing_evidence"]),
            })
    n = len(rows)
    return {
        "scenarios": n,
        "top1_accuracy": round(np.mean([r["top1_correct"] for r in rows]), 4),
        "top3_accuracy": round(np.mean([r["top3_correct"] for r in rows]), 4),
        "rag_retrieval_hit_rate": round(retrieval_hits / n, 4),
        "grounding_checks_pass_rate": round(float(np.mean([
            r["citations_present"] and r["facts_hypotheses_separated"]
            for r in rows])), 4),
        "rows": rows,
    }


def main() -> dict:
    frame = generate_dataset(seed=SEED)
    train, validation, test = split_dataset(frame, seed=SEED)
    drifted = generate_dataset(n_per_class=350, seed=SEED + 100, drifted=True,
                               healthy_share_extra=300)

    models = build_root_cause_models(seed=SEED)
    results_by_split = {"validation": {}, "test": {}, "drifted": {}}
    for name, model in models.items():
        model.fit(train[FEATURES], train.root_cause)
        for split_name, split in [("validation", validation),
                                  ("test", test), ("drifted", drifted)]:
            results_by_split[split_name][name] = _metrics(
                split.root_cause, _proba(model, split), CLASSES)

    severity_model = build_severity_model(seed=SEED)
    severity_model.fit(train[FEATURES], train.severity)
    severity = {}
    for split_name, split in [("validation", validation), ("test", test),
                              ("drifted", drifted)]:
        pred = severity_model.predict(split[FEATURES])
        severity[split_name] = {
            "accuracy": round(float(accuracy_score(split.severity, pred)), 4),
            "macro_f1": round(float(f1_score(split.severity, pred,
                                             average="macro",
                                             zero_division=0)), 4),
            "within_one_level_rate": round(float(
                np.mean(np.abs(pred - split.severity) <= 1)), 4),
        }

    anomaly = build_anomaly_detector(seed=SEED)
    anomaly.fit(train.loc[train.root_cause == "healthy", FEATURES])
    anomaly_eval = {}
    for split_name, split in [("test", test), ("drifted", drifted)]:
        pred = anomaly.predict(split[FEATURES])  # -1 anomaly, 1 normal
        is_incident = (split.root_cause != "healthy").to_numpy()
        anomaly_eval[split_name] = {
            "incident_flagged_rate": round(float(
                np.mean(pred[is_incident] == -1)), 4),
            "healthy_flagged_rate": round(float(
                np.mean(pred[~is_incident] == -1)), 4),
        }

    retriever = RunbookRetriever()
    scenario_eval = scenario_evaluation(models["voting_ensemble"],
                                        severity_model, anomaly, retriever)
    variance = repeated_seed_variance(frame)

    results = {
        "seed": SEED, "synthetic": True,
        "data": {"rows": len(frame), "train": len(train),
                 "validation": len(validation), "test": len(test),
                 "drifted": len(drifted),
                 "class_counts": frame.root_cause.value_counts().to_dict()},
        "root_cause": results_by_split,
        "severity": severity,
        "anomaly_isolation_forest": anomaly_eval,
        "scenario_evaluation": scenario_eval,
        "repeated_seed_variance": variance,
    }

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "results" / "results.json").write_text(json.dumps(results, indent=2))
    (ROOT / "results" / "eda_report.md").write_text(_eda(frame, train, validation, test, drifted))
    with open(ROOT / "artifacts" / "model.pkl", "wb") as fh:
        pickle.dump({"model": models["voting_ensemble"],
                     "severity_model": severity_model,
                     "anomaly_model": anomaly,
                     "features": FEATURES, "classes": CLASSES}, fh)
    _write_experiment_results(results)
    print(json.dumps({
        "validation_macro_f1": {k: v["macro_f1"] for k, v in
                                results_by_split["validation"].items()},
        "test_voting": {k: results_by_split["test"]["voting_ensemble"][k]
                        for k in ["accuracy", "macro_f1", "top3_accuracy"]},
        "test_mlp": {k: results_by_split["test"]["mlp_neural_network"][k]
                     for k in ["accuracy", "macro_f1", "top3_accuracy"]},
        "drifted_voting_macro_f1": results_by_split["drifted"]["voting_ensemble"]["macro_f1"],
        "scenario_evaluation": {k: scenario_eval[k] for k in
                                ["scenarios", "top1_accuracy", "top3_accuracy",
                                 "rag_retrieval_hit_rate"]},
    }, indent=2))
    return results


def _eda(frame, train, validation, test, drifted) -> str:
    counts = frame.root_cause.value_counts()
    lines = ["# EDA and data-quality report (synthetic data)", "",
             "All incident data is synthetic, generated by `panicpatch.data`.",
             "No real production logs or metrics are used.", "",
             f"- Rows: {len(frame)} (train {len(train)}, validation "
             f"{len(validation)}, test {len(test)}, drifted {len(drifted)})",
             f"- Features: {len(FEATURES)} numeric metrics/log-signature counts",
             f"- Missing feature cells: {int(frame[FEATURES].isna().sum().sum())} "
             f"({frame[FEATURES].isna().mean().mean():.2%}), imputed with "
             "training medians inside pipelines.",
             f"- Duplicate rows: {int(frame.duplicated().sum())}", "",
             "## Class balance", "", "| Root cause | Rows | Share |",
             "|---|---:|---:|"]
    for cause in CLASSES:
        lines.append(f"| {cause} | {counts[cause]} | {counts[cause]/len(frame):.3f} |")
    lines += ["", "## Feature means by class (selected)", "",
              "| Root cause | Error % | p95 ms | CPU % | Memory % | DB pool % | Disk % |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    grouped = frame.groupby("root_cause")[FEATURES].mean()
    for cause in CLASSES:
        g = grouped.loc[cause]
        lines.append(f"| {cause} | {g.error_rate_pct:.1f} | {g.p95_latency_ms:.0f} | "
                     f"{g.cpu_pct:.0f} | {g.memory_pct:.0f} | "
                     f"{g.db_pool_used_pct:.0f} | {g.disk_used_pct:.0f} |")
    lines += ["", "Distributions overlap on purpose: several root causes raise "
              "errors and latency together, so the model must use the full "
              "pattern, not one threshold.", ""]
    return "\n".join(lines)


def _table(metrics_by_model) -> list[str]:
    lines = ["| Model | Accuracy | Macro-F1 | Top-3 accuracy | Log loss |",
             "|---|---:|---:|---:|---:|"]
    for name, m in metrics_by_model.items():
        lines.append(f"| {name} | {m['accuracy']} | {m['macro_f1']} | "
                     f"{m['top3_accuracy']} | {m['log_loss']} |")
    return lines


def _write_experiment_results(r: dict) -> None:
    voting_test = r["root_cause"]["test"]["voting_ensemble"]
    lines = ["# Experiment results (actual run, synthetic data)", "",
             "Generated by `python -m panicpatch.train`. Every number comes "
             "from that run. Synthetic data only: these numbers do not "
             "estimate real production diagnosis accuracy.", "",
             f"- Seed {r['seed']}; rows {r['data']['rows']} "
             f"(train {r['data']['train']}, validation {r['data']['validation']}, "
             f"test {r['data']['test']}, drifted {r['data']['drifted']})", "",
             "## Root-cause classification, validation", "",
             *_table(r["root_cause"]["validation"]), "",
             "## Root-cause classification, test (reported once)", "",
             *_table(r["root_cause"]["test"]), "",
             "## Root-cause classification, drifted slice", "",
             *_table(r["root_cause"]["drifted"]), "",
             "## Voting ensemble per-class results (test)", "",
             "| Root cause | Precision | Recall | F1 | Support |",
             "|---|---:|---:|---:|---:|"]
    for cause in CLASSES:
        p = voting_test["per_class"][cause]
        lines.append(f"| {cause} | {p['precision']} | {p['recall']} | "
                     f"{p['f1']} | {p['support']} |")
    lines += ["", f"Confusion matrix (rows=true, cols=predicted, order "
              f"{CLASSES}):", "", f"`{voting_test['confusion_matrix']}`", "",
              "## Severity prediction", "",
              "| Split | Accuracy | Macro-F1 | Within one level |",
              "|---|---:|---:|---:|"]
    for split, m in r["severity"].items():
        lines.append(f"| {split} | {m['accuracy']} | {m['macro_f1']} | "
                     f"{m['within_one_level_rate']} |")
    lines += ["", "## Anomaly detection (Isolation Forest, classical ML)", "",
              "| Split | Incidents flagged | Healthy flagged |",
              "|---|---:|---:|"]
    for split, m in r["anomaly_isolation_forest"].items():
        lines.append(f"| {split} | {m['incident_flagged_rate']} | "
                     f"{m['healthy_flagged_rate']} |")
    s = r["scenario_evaluation"]
    lines += ["", "## Scenario + RAG evaluation harness", "",
              f"- Scenarios with known ground truth: {s['scenarios']}",
              f"- Diagnosis top-1 accuracy: {s['top1_accuracy']}",
              f"- Diagnosis top-3 accuracy: {s['top3_accuracy']}",
              f"- RAG retrieval hit rate (expected runbook cited): "
              f"{s['rag_retrieval_hit_rate']}",
              f"- Grounding checks pass rate (citations + facts/hypotheses/"
              f"missing-evidence separated): {s['grounding_checks_pass_rate']}",
              "", "## Repeated-seed variance (3 splits, validation)", "",
              "| Model | Accuracy mean +/- std | Macro-F1 mean +/- std |",
              "|---|---|---|"]
    for name, v in r["repeated_seed_variance"].items():
        lines.append(f"| {name} | {v['accuracy']['mean']} +/- "
                     f"{v['accuracy']['std']} | {v['macro_f1']['mean']} +/- "
                     f"{v['macro_f1']['std']} |")
    lines += ["", "Honest reading: check whether the +/- ranges overlap "
              "before claiming a winner. Deep learning (MLP) is compared on "
              "the same features; if it does not beat gradient boosting or "
              "the ensemble, that is the reported result, not a failure to "
              "hide. Drifted-slice scores show robustness when baselines "
              "shift.", ""]
    (ROOT / "EXPERIMENT_RESULTS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
