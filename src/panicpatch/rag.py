"""RAG runbook retrieval + grounded investigation report.

RAG = Retrieval-Augmented Generation. First retrieve relevant runbook
chunks, then write the report grounded in those chunks plus the incident
evidence, with citations.

Honest labelling: retrieval is TF-IDF lexical retrieval (word overlap
weighted by rarity) using scikit-learn. It is not semantic embedding
search. Report generation is extractive/template synthesis, so it works
offline with no API key and cannot invent runbook steps. An optional
local Ollama hook is disabled by default and untested in this build.

Safety: the report separates Observed facts / Hypotheses / Missing
evidence / Recommended next checks, and every action needs a human.
There is no autonomous remediation anywhere in this project.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[2]
MIN_SIMILARITY = 0.05


@dataclass
class Chunk:
    chunk_id: str
    title: str
    root_cause: str
    text: str
    source: str


def load_runbook_chunks(runbook_dir: Path | None = None) -> list[Chunk]:
    runbook_dir = runbook_dir or (ROOT / "runbooks")
    chunks: list[Chunk] = []
    for path in sorted(runbook_dir.glob("*.md")):
        text = path.read_text()
        root_cause = path.stem
        for i, part in enumerate(re.split(r"\n(?=#{1,3} )", text)):
            part = part.strip()
            if len(part) < 40:
                continue
            title = part.splitlines()[0].lstrip("# ").strip()
            slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:36]
            chunks.append(Chunk(
                chunk_id=f"{root_cause}:{slug or i}", title=title,
                root_cause=root_cause, text=part, source=path.name))
    return chunks


class RunbookRetriever:
    def __init__(self, chunks: list[Chunk] | None = None):
        self.chunks = chunks or load_runbook_chunks()
        if not self.chunks:
            raise ValueError("No runbook chunks found.")
        self.vectorizer = TfidfVectorizer(stop_words="english",
                                          ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(
            [c.text for c in self.chunks])

    def retrieve(self, query: str, top_k: int = 4) -> list[dict]:
        scores = cosine_similarity(
            self.vectorizer.transform([query]), self.matrix).ravel()
        order = np.argsort(scores)[::-1][:top_k]
        return [{"chunk_id": self.chunks[i].chunk_id,
                 "title": self.chunks[i].title,
                 "root_cause": self.chunks[i].root_cause,
                 "source": self.chunks[i].source,
                 "similarity": round(float(scores[i]), 4),
                 "text": self.chunks[i].text}
                for i in order if scores[i] >= MIN_SIMILARITY]


def evidence_query(features: dict, top_root_cause: str) -> str:
    """Turn incident features into a retrieval query in runbook language."""
    hints = [top_root_cause.replace("_", " ")]
    checks = [
        ("db_pool_used_pct", 90, "database connection pool waiting threads db timeout"),
        ("minutes_since_deploy", None, "deploy regression stack trace version"),
        ("dependency_timeout_per_min", 10, "dependency timeout latency circuit breaker"),
        ("memory_pct", 90, "memory leak oom gc pause restart"),
        ("traffic_change_pct", 80, "traffic spike cpu queue scale rate limit"),
        ("disk_used_pct", 95, "disk full log rotation volume"),
        ("log_config_error_count", 20, "config error invalid settings revert"),
        ("error_rate_pct", 5, "http 500 error rate incident"),
    ]
    for feature, threshold, words in checks:
        value = features.get(feature)
        if value is None:
            continue
        if feature == "minutes_since_deploy":
            if value < 120:
                hints.append(words)
        elif value >= threshold:
            hints.append(words)
    return " ".join(hints)


def observed_facts(features: dict) -> list[str]:
    """Plain-English facts directly from the numbers. No interpretation."""
    facts = []
    def add(feature, template):
        value = features.get(feature)
        if value is not None:
            facts.append(template.format(v=value))
    add("error_rate_pct", "Error rate is {v:.1f}%.")
    add("p95_latency_ms", "p95 latency is {v:.0f} ms.")
    add("http_5xx_per_min", "HTTP 5xx responses: {v:.0f} per minute.")
    add("cpu_pct", "CPU is {v:.0f}%.")
    add("memory_pct", "Memory is {v:.0f}%.")
    add("db_pool_used_pct", "DB connection pool used: {v:.0f}%.")
    add("dependency_timeout_per_min", "Dependency timeouts: {v:.0f} per minute.")
    add("minutes_since_deploy", "Last deploy was {v:.0f} minutes ago.")
    add("traffic_change_pct", "Traffic change: {v:+.0f}%.")
    add("disk_used_pct", "Disk used: {v:.0f}%.")
    return facts


def build_report(features: dict, probabilities: dict, severity: int,
                 retriever: RunbookRetriever | None = None,
                 anomaly_score: float | None = None) -> dict:
    """Grounded investigation report. Degrades honestly without RAG."""
    ranked = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    top_cause, top_prob = ranked[0]
    facts = observed_facts(features)
    hypotheses = [
        f"{cause} (model probability {prob:.2f})"
        for cause, prob in ranked[:3] if prob >= 0.05
    ]
    missing = []
    for feature in ["error_rate_pct", "p95_latency_ms", "minutes_since_deploy"]:
        if features.get(feature) is None:
            missing.append(f"{feature} was not provided.")
    missing += [
        "No real logs, traces, or deploy diff were provided to this demo.",
        "No information about affected region, version, or customer impact "
        "beyond these synthetic metrics.",
    ]

    citations, next_checks = [], []
    retrieval_note = "tf-idf lexical retrieval over local runbooks (offline)"
    if retriever is None:
        retrieval_note = "RAG unavailable: degraded mode, model evidence only"
        next_checks = ["Restore runbook retrieval, then re-run diagnosis.",
                       "Follow the general incident process manually."]
    else:
        hits = retriever.retrieve(evidence_query(features, top_cause), top_k=4)
        if not hits:
            retrieval_note = "No runbook chunk passed the similarity threshold"
            next_checks = ["Insufficient runbook evidence. Escalate to the "
                           "on-call engineer with the observed facts above."]
        for hit in hits:
            citations.append(hit["chunk_id"])
            # Extract the checks/actions sentences from the cited chunk.
            for line in hit["text"].splitlines():
                if line.startswith(("Check", "Compare", "Identify", "Graph",
                                    "Confirm", "Diff", "Find", "Build",
                                    "Human decision")):
                    next_checks.append(f"[{hit['chunk_id']}] {line.strip()}")
    if anomaly_score is not None:
        facts.append(f"Anomaly detector score: {anomaly_score:.3f} "
                     "(lower means more abnormal vs healthy baseline).")

    report = {
        "predicted_root_cause": top_cause,
        "root_cause_probabilities": {k: round(float(v), 4)
                                     for k, v in ranked},
        "predicted_severity": int(severity),
        "observed_facts": facts,
        "hypotheses": hypotheses,
        "missing_evidence": missing,
        "recommended_next_checks": next_checks[:8],
        "citations": citations,
        "retrieval": retrieval_note,
        "human_in_the_loop": ("Human in the loop: AI suggests checks only. "
                              "An engineer decides and acts. No autonomous "
                              "remediation."),
    }
    if os.environ.get("PANICPATCH_OLLAMA") == "1":
        report["ollama_note"] = ("Ollama hook requested but not run in this "
                                 "build; extractive report returned.")
    return report
