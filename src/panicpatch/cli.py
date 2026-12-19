"""CLI: simulate + diagnose a scenario, or ask the runbooks.

    PYTHONPATH=src python -m panicpatch.cli diagnose db_connection_pool_exhaustion
    PYTHONPATH=src python -m panicpatch.cli ask "pool exhausted waiting threads"
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import pandas as pd

from .data import CLASSES, FEATURES, simulate_scenario
from .rag import RunbookRetriever, build_report

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description="PanicPatch AI CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    diag = sub.add_parser("diagnose")
    diag.add_argument("scenario", choices=CLASSES)
    diag.add_argument("--seed", type=int, default=7)
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    args = parser.parse_args()

    if args.command == "ask":
        retriever = RunbookRetriever()
        hits = retriever.retrieve(args.question)
        print(json.dumps(
            {"citations": [h["chunk_id"] for h in hits],
             "answer": "\n".join(f"- [{h['chunk_id']}] "
                                 f"{' '.join(h['text'].split())[:420]}"
                                 for h in hits)
             or "Insufficient evidence in the runbooks."}, indent=2))
        return

    with (ROOT / "artifacts" / "model.pkl").open("rb") as fh:
        bundle = pickle.load(fh)
    scenario = simulate_scenario(args.scenario, seed=args.seed)
    frame = pd.DataFrame([scenario["features"]])
    proba = bundle["model"].predict_proba(frame)[0]
    probabilities = {cls: 0.0 for cls in CLASSES}
    for cls, p in zip(bundle["model"].classes_, proba):
        probabilities[cls] = float(p)
    severity = int(bundle["severity_model"].predict(frame[FEATURES])[0])
    anomaly = float(bundle["anomaly_model"].decision_function(frame[FEATURES])[0])
    report = build_report(scenario["features"], probabilities, severity,
                          retriever=RunbookRetriever(), anomaly_score=anomaly)
    report["true_scenario"] = args.scenario
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
