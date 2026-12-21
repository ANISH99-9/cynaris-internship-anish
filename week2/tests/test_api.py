"""Automated verification tests for Sarvam AI Startup FastAPI Summarization API."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.main import app  # noqa: E402

client = TestClient(app)


def _load_corpus():
    with open(BASE_DIR / "data" / "summarization_articles_20.json", "r", encoding="utf-8") as f:
        return json.load(f)


def test_health_and_swagger_docs():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "en" in body["supported_languages"]
    assert "hi" in body["supported_languages"]

    docs = client.get("/docs")
    assert docs.status_code == 200
    schema = client.get("/openapi.json")
    assert schema.status_code == 200
    assert "/summarize" in schema.json()["paths"]


def test_summarize_english_under_2s_and_3_to_5_sentences():
    corpus = _load_corpus()
    art = corpus["english_articles"][0]
    t0 = time.perf_counter()
    r = client.post("/summarize", json={"text": art["article"], "language": "en"})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert r.status_code == 200
    body = r.json()
    assert 3 <= body["sentence_count"] <= 5
    assert body["under_2s_sla"] is True
    assert elapsed_ms < 2000.0
    assert body["summary_words"] < body["input_words"]


def test_summarize_hindi_regional_support():
    corpus = _load_corpus()
    art = corpus["hindi_articles"][0]
    r = client.post("/summarize", json={"text": art["article"], "language": "hi"})
    assert r.status_code == 200
    body = r.json()
    assert body["language"] == "hi"
    assert 3 <= body["sentence_count"] <= 5
    assert body["under_2s_sla"] is True


def test_english_20_articles_meet_rouge1_and_latency_criteria():
    corpus = _load_corpus()
    r1_scores = []
    for art in corpus["english_articles"]:
        t0 = time.perf_counter()
        resp = client.post("/summarize", json={"text": art["article"], "language": "en"})
        assert resp.status_code == 200
        assert (time.perf_counter() - t0) * 1000.0 < 2000.0
        summary = resp.json()["summary"]
        r_resp = client.post(
            "/evaluate/rouge",
            json={"candidate_summary": summary, "reference_summary": art["reference_summary"]},
        )
        assert r_resp.status_code == 200
        r1_scores.append(r_resp.json()["rouge1"]["f1"])
    mean_r1 = sum(r1_scores) / len(r1_scores)
    assert mean_r1 >= 0.35, f"Expected mean ROUGE-1 >= 0.35, got {mean_r1:.4f}"


def test_tech_tests_endpoints():
    s = client.get("/tech-tests/summary")
    assert s.status_code == 200
    assert s.json()["total_candidates"] == 20

    c = client.post("/tech-tests/C001/summary")
    assert c.status_code == 200
    assert c.json()["sentence_count"] == 3
    assert c.json()["under_2s_sla"] is True

    missing = client.post("/tech-tests/C999/summary")
    assert missing.status_code == 404


def test_validation_rejects_invalid_sentence_range():
    r = client.post(
        "/summarize",
        json={
            "text": "This is a sample article sentence with enough length to satisfy validation checks.",
            "language": "en",
            "min_sentences": 5,
            "max_sentences": 2,
        },
    )
    assert r.status_code == 422
