"""Automated verification tests for Week 2 Improved FastAPI Summarization API."""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.main import app  # noqa: E402

client = TestClient(app)


def test_health_and_swagger():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["version"] == "2.0.0"
    assert client.get("/docs").status_code == 200
    assert "/articles/{article_id}/summarize" in client.get("/openapi.json").json()["paths"]


def test_official_p99_benchmark_list():
    r = client.get("/articles/benchmark")
    assert r.status_code == 200
    b = r.json()
    assert b["total_articles"] == 20
    assert b["languages"] == {"en": 10, "hi": 10}


def test_all_20_official_p99_articles_pass_latency_and_rouge():
    with open(BASE_DIR / "data" / "p99_test_articles.csv", "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    scores = []
    for row in rows:
        t0 = time.perf_counter()
        r = client.post(f"/articles/{row['article_id']}/summarize", params={"min_sentences": 3, "max_sentences": 5})
        assert (time.perf_counter() - t0) * 1000.0 < 2000.0
        assert r.status_code == 200
        body = r.json()
        assert 3 <= body["summary_result"]["sentence_count"] <= 5
        scores.append(body["rouge"]["rouge1"]["f1"])
    mean_r1 = sum(scores) / len(scores)
    assert mean_r1 >= 0.35, f"Expected p99 mean ROUGE-1 >= 0.35, got {mean_r1:.4f}"


def test_missing_article_returns_404():
    assert client.post("/articles/A99/summarize").status_code == 404


def test_tech_tests_endpoints():
    assert client.get("/tech-tests/summary").json()["total_candidates"] == 20
    assert client.post("/tech-tests/C001/summary").json()["under_2s_sla"] is True
