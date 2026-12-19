"""PanicPatch test suite. Run: PYTHONPATH=src pytest -q"""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from panicpatch.data import (CLASSES, FEATURES, generate_dataset,
                             simulate_scenario, split_dataset)
from panicpatch.models import build_root_cause_models
from panicpatch.rag import RunbookRetriever, build_report


@pytest.fixture(scope="module")
def small_frame():
    return generate_dataset(n_per_class=160, seed=3, healthy_share_extra=120)


def test_dataset_shape_and_classes(small_frame):
    assert set(small_frame.root_cause) == set(CLASSES)
    assert all(f in small_frame.columns for f in FEATURES)
    assert small_frame.root_cause.value_counts()["healthy"] > \
        small_frame.root_cause.value_counts()["disk_full"]


def test_dataset_deterministic():
    a = generate_dataset(n_per_class=40, seed=5, healthy_share_extra=10)
    b = generate_dataset(n_per_class=40, seed=5, healthy_share_extra=10)
    pd.testing.assert_frame_equal(a, b)


def test_split_stratified_no_overlap(small_frame):
    train, validation, test = split_dataset(small_frame, seed=3)
    assert len(train) + len(validation) + len(test) == len(small_frame)
    for split in (train, validation, test):
        assert set(split.root_cause) == set(CLASSES)


def test_simulate_scenario_known_and_unknown():
    scenario = simulate_scenario("memory_leak_oom", seed=1)
    assert scenario["scenario"] == "memory_leak_oom"
    assert set(scenario["features"]) == set(FEATURES)
    with pytest.raises(ValueError):
        simulate_scenario("alien_invasion")


def test_model_probabilities_sum_to_one(small_frame):
    train, validation, _ = split_dataset(small_frame, seed=3)
    model = build_root_cause_models(seed=3)["logistic_regression"]
    model.fit(train[FEATURES], train.root_cause)
    proba = model.predict_proba(validation[FEATURES])
    assert proba.shape == (len(validation), len(CLASSES))
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_rag_retrieves_expected_runbook():
    retriever = RunbookRetriever()
    hits = retriever.retrieve(
        "database connection pool exhausted waiting threads db timeout")
    assert hits
    assert any(h["root_cause"] == "db_connection_pool_exhaustion"
               for h in hits)


def test_rag_refuses_without_evidence():
    retriever = RunbookRetriever()
    hits = retriever.retrieve("quantum banana spaceship recipe zzzqqq")
    assert hits == []


def test_report_structure_and_citations():
    scenario = simulate_scenario("disk_full", seed=2)
    probabilities = {c: 0.02 for c in CLASSES}
    probabilities["disk_full"] = 0.86
    report = build_report(scenario["features"], probabilities, severity=2,
                          retriever=RunbookRetriever())
    assert report["predicted_root_cause"] == "disk_full"
    assert report["observed_facts"] and report["hypotheses"]
    assert report["missing_evidence"] and report["citations"]
    assert "human" in report["human_in_the_loop"].lower()


def test_report_degraded_without_rag():
    scenario = simulate_scenario("bad_deploy", seed=2)
    probabilities = {c: 0.02 for c in CLASSES}
    probabilities["bad_deploy"] = 0.86
    report = build_report(scenario["features"], probabilities, severity=3,
                          retriever=None)
    assert report["citations"] == []
    assert "degraded" in report["retrieval"]


@pytest.fixture(scope="module")
def client():
    from panicpatch.serve import app
    return TestClient(app)


def test_api_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_api_simulate_and_diagnose(client):
    sim = client.get("/simulate/dependency_timeout", params={"seed": 4})
    assert sim.status_code == 200
    diag = client.post("/diagnose", json={"scenario": "dependency_timeout",
                                          "seed": 4})
    assert diag.status_code == 200
    body = diag.json()
    assert body["predicted_root_cause"] in CLASSES
    assert abs(sum(body["root_cause_probabilities"].values()) - 1.0) < 0.01
    assert body["citations"]


def test_api_diagnose_rejects_bad_input(client):
    assert client.post("/diagnose", json={}).status_code == 422
    assert client.post("/diagnose",
                       json={"scenario": "nope"}).status_code == 422


def test_api_ask_grounded_and_refusal(client):
    ok = client.post("/ask", json={
        "question": "memory leak oom gc pause restart what to check"})
    assert ok.status_code == 200
    assert ok.json()["citations"]
    refusal = client.post("/ask", json={
        "question": "quantum banana spaceship recipe zzzqqq"})
    assert refusal.json()["citations"] == []


def test_metrics_prometheus_format(client):
    client.get("/health")
    response = client.get("/metrics")
    assert response.status_code == 200
    text = response.text
    assert "panicpatch_http_requests_total" in text
    assert "panicpatch_request_latency_seconds_bucket" in text
    assert 'le="+Inf"' in text
