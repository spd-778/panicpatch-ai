"""Synthetic incident data generation and scenario simulation.

Each row is one incident snapshot: numeric metrics plus log-signature counts
that an SRE might see on a dashboard during an incident. The label is the
known root cause, which lets us train and honestly evaluate a classifier.

Classes (8):
    healthy, db_connection_pool_exhaustion, bad_deploy, dependency_timeout,
    memory_leak_oom, traffic_spike, disk_full, config_error

Distributions overlap on purpose. A bad deploy and a config error can both
raise HTTP 500s; a traffic spike and a dependency timeout can both raise
latency. Perfect separation would teach us nothing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CLASSES = [
    "healthy",
    "db_connection_pool_exhaustion",
    "bad_deploy",
    "dependency_timeout",
    "memory_leak_oom",
    "traffic_spike",
    "disk_full",
    "config_error",
]

FEATURES = [
    "error_rate_pct", "http_5xx_per_min", "p95_latency_ms", "p99_latency_ms",
    "cpu_pct", "memory_pct", "db_pool_used_pct", "db_waiting_threads",
    "dependency_timeout_per_min", "dependency_latency_ms",
    "minutes_since_deploy", "traffic_change_pct", "disk_used_pct",
    "gc_pause_ms", "restart_count_1h", "queue_depth",
    "log_db_timeout_count", "log_oom_count", "log_config_error_count",
    "log_disk_full_count", "log_dependency_error_count",
    "log_stacktrace_count",
]

# Per-class (mean, std) for the main signal features. Features not listed
# for a class use the healthy baseline with noise.
BASE = {
    "error_rate_pct": (0.4, 0.3), "http_5xx_per_min": (4, 3),
    "p95_latency_ms": (220, 60), "p99_latency_ms": (480, 140),
    "cpu_pct": (42, 10), "memory_pct": (55, 8),
    "db_pool_used_pct": (45, 12), "db_waiting_threads": (1, 1.5),
    "dependency_timeout_per_min": (0.5, 0.7),
    "dependency_latency_ms": (180, 60),
    "minutes_since_deploy": (900, 500), "traffic_change_pct": (2, 8),
    "disk_used_pct": (58, 9), "gc_pause_ms": (35, 15),
    "restart_count_1h": (0.1, 0.3), "queue_depth": (25, 15),
    "log_db_timeout_count": (1, 1.5), "log_oom_count": (0.05, 0.2),
    "log_config_error_count": (0.2, 0.5), "log_disk_full_count": (0.05, 0.2),
    "log_dependency_error_count": (1, 1.5), "log_stacktrace_count": (3, 2.5),
}

SIGNALS = {
    "healthy": {},
    "db_connection_pool_exhaustion": {
        "error_rate_pct": (14, 5), "http_5xx_per_min": (180, 70),
        "p95_latency_ms": (2400, 700), "p99_latency_ms": (5200, 1500),
        "db_pool_used_pct": (97, 3), "db_waiting_threads": (46, 16),
        "log_db_timeout_count": (85, 30), "queue_depth": (320, 120),
        "cpu_pct": (58, 12),
    },
    "bad_deploy": {
        "error_rate_pct": (18, 7), "http_5xx_per_min": (260, 110),
        "p95_latency_ms": (900, 350), "minutes_since_deploy": (22, 16),
        "log_stacktrace_count": (140, 55), "restart_count_1h": (2.5, 1.4),
        "cpu_pct": (66, 14),
    },
    "dependency_timeout": {
        "error_rate_pct": (9, 4), "http_5xx_per_min": (110, 50),
        "p95_latency_ms": (3100, 900), "p99_latency_ms": (6800, 1800),
        "dependency_timeout_per_min": (42, 16),
        "dependency_latency_ms": (2900, 900),
        "log_dependency_error_count": (95, 35), "queue_depth": (240, 100),
    },
    "memory_leak_oom": {
        "error_rate_pct": (7, 3.5), "http_5xx_per_min": (80, 40),
        "p95_latency_ms": (1300, 500), "memory_pct": (94, 4),
        "gc_pause_ms": (420, 160), "log_oom_count": (9, 4),
        "restart_count_1h": (4.5, 2), "cpu_pct": (72, 13),
    },
    "traffic_spike": {
        "error_rate_pct": (5, 2.5), "http_5xx_per_min": (90, 45),
        "p95_latency_ms": (1500, 550), "cpu_pct": (88, 8),
        "memory_pct": (76, 9), "traffic_change_pct": (185, 65),
        "queue_depth": (520, 200), "db_pool_used_pct": (78, 12),
    },
    "disk_full": {
        "error_rate_pct": (11, 5), "http_5xx_per_min": (130, 60),
        "p95_latency_ms": (1100, 450), "disk_used_pct": (98.5, 1.2),
        "log_disk_full_count": (60, 25), "log_stacktrace_count": (55, 25),
        "queue_depth": (180, 80),
    },
    "config_error": {
        "error_rate_pct": (16, 6), "http_5xx_per_min": (220, 90),
        "p95_latency_ms": (650, 300), "minutes_since_deploy": (65, 45),
        "log_config_error_count": (110, 40), "log_stacktrace_count": (70, 30),
        "restart_count_1h": (1.6, 1.0),
    },
}

BOUNDS = {
    "error_rate_pct": (0, 100), "http_5xx_per_min": (0, 5000),
    "p95_latency_ms": (30, 30000), "p99_latency_ms": (50, 60000),
    "cpu_pct": (0, 100), "memory_pct": (0, 100), "db_pool_used_pct": (0, 100),
    "db_waiting_threads": (0, 500), "dependency_timeout_per_min": (0, 500),
    "dependency_latency_ms": (10, 30000), "minutes_since_deploy": (0, 100000),
    "traffic_change_pct": (-90, 2000), "disk_used_pct": (0, 100),
    "gc_pause_ms": (0, 5000), "restart_count_1h": (0, 60),
    "queue_depth": (0, 20000),
}
for _f in FEATURES:
    BOUNDS.setdefault(_f, (0, 2000))


def _severity(row: pd.Series, rng: np.random.Generator) -> int:
    """Severity 0 (none) to 3 (critical), from user impact + noise.

    Severity is about impact, not root cause: error rate and latency drive
    it. The noise means severity cannot be read off one feature perfectly.
    """
    impact = (row["error_rate_pct"] * 2.2
              + max(0.0, row["p95_latency_ms"] - 300) / 220.0
              + row["http_5xx_per_min"] / 55.0
              + rng.normal(0, 4))
    if impact < 4:
        return 0
    if impact < 14:
        return 1
    if impact < 30:
        return 2
    return 3


def _sample_class(rng, label: str, n: int, drifted: bool) -> pd.DataFrame:
    params = dict(BASE)
    params.update(SIGNALS[label])
    data = {}
    for feature in FEATURES:
        mean, std = params[feature]
        values = rng.normal(mean, std, n)
        if drifted:
            # Changed world: higher baseline traffic/latency, thresholds move.
            if feature in ("p95_latency_ms", "p99_latency_ms",
                           "dependency_latency_ms"):
                values = values * rng.normal(1.35, 0.08, n)
            elif feature == "traffic_change_pct":
                values = values + rng.normal(45, 15, n)
            elif feature in ("cpu_pct", "memory_pct", "db_pool_used_pct"):
                values = values + rng.normal(9, 3, n)
            elif feature == "error_rate_pct":
                values = values + rng.normal(1.6, 0.6, n)
        lo, hi = BOUNDS[feature]
        data[feature] = np.clip(values, lo, hi)
    frame = pd.DataFrame(data)
    if label != "healthy":
        # Ambiguous incidents: about 35% of incidents show only part of the
        # textbook signal pattern (early stage, partial outage, noisy
        # metrics). Their features are pulled back toward the healthy
        # baseline, so classes genuinely overlap and no model gets a free
        # 100%. Without this, synthetic scores would be meaningless.
        weak = rng.random(n) < 0.55
        strength = np.where(weak, rng.uniform(0.1, 0.65, n), 1.0)
        for feature in FEATURES:
            base_mean = BASE[feature][0]
            frame[feature] = base_mean + strength * (frame[feature] - base_mean)
            lo, hi = BOUNDS[feature]
            frame[feature] = frame[feature].clip(lo, hi)
    # Cross-contamination: real incidents show misleading signals too.
    # Random rows get a burst of an unrelated log signature or metric spike,
    # so single-feature rules fail and models must weigh the whole pattern.
    for feature in [f for f in FEATURES if f.startswith("log_")]:
        burst = rng.random(n) < 0.08
        frame.loc[burst, feature] += rng.normal(35, 18, burst.sum())
        frame[feature] = frame[feature].clip(*BOUNDS[feature])
    spike = rng.random(n) < 0.10
    frame.loc[spike, "cpu_pct"] = np.clip(
        frame.loc[spike, "cpu_pct"] + rng.normal(28, 9, spike.sum()), 0, 100)
    # ~1% missing cells, like dropped metric scrapes. Imputed in pipelines.
    frame = frame.mask(rng.random(frame.shape) < 0.01)
    frame["root_cause"] = label
    filled = frame[FEATURES].fillna(frame[FEATURES].median())
    frame["severity"] = [_severity(row, rng) for _, row in filled.iterrows()]
    return frame


def generate_dataset(n_per_class: int = 1100, seed: int = 42,
                     drifted: bool = False,
                     healthy_share_extra: int = 900) -> pd.DataFrame:
    """Balanced-ish synthetic incidents; healthy is the most common class."""
    rng = np.random.default_rng(seed)
    parts = []
    for label in CLASSES:
        n = n_per_class + (healthy_share_extra if label == "healthy" else 0)
        parts.append(_sample_class(rng, label, n, drifted))
    frame = pd.concat(parts, ignore_index=True)
    return frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def split_dataset(frame: pd.DataFrame, seed: int = 42):
    """Stratified 60/20/20 split. Preprocessing fits on train only, inside
    sklearn pipelines, so validation/test cannot leak into training."""
    train, rest = train_test_split(frame, test_size=0.40, random_state=seed,
                                   stratify=frame["root_cause"])
    validation, test = train_test_split(rest, test_size=0.50,
                                        random_state=seed,
                                        stratify=rest["root_cause"])
    return (train.reset_index(drop=True), validation.reset_index(drop=True),
            test.reset_index(drop=True))


def simulate_scenario(root_cause: str, seed: int = 7) -> dict:
    """One named incident scenario with known ground truth (for the API)."""
    if root_cause not in CLASSES:
        raise ValueError(f"Unknown scenario {root_cause}. Choose from {CLASSES}")
    rng = np.random.default_rng(seed)
    frame = _sample_class(rng, root_cause, 1, drifted=False)
    row = frame.iloc[0]
    features = {f: (None if pd.isna(row[f]) else round(float(row[f]), 3))
                for f in FEATURES}
    return {"scenario": root_cause, "features": features,
            "true_severity": int(row["severity"])}
