"""
Sample Language Labs — Text Summarization REST API (Week 2 Improved v2)

Upgrades vs v1:
  - Integrates the newly published official `p99_test_articles.csv` (A01–A20, EN+HI)
    directly via `/articles/benchmark` and `/articles/{article_id}/summarize`!
  - Preserves `/health`, `/summarize`, `/summarize/batch`, `/evaluate/rouge`,
    `/tech-tests/summary`, and `/tech-tests/{candidate_id}/summary`.
  - Full interactive Swagger UI (`/docs`) and ReDoc (`/redoc`).
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .hf_backend import HF_ENABLED, try_hf_summarize
from .metrics import compute_rouge, tokenize
from .summarizer import split_sentences, summarize_text

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
P99_PATH = DATA_DIR / "p99_test_articles.csv"
TECH_TESTS_PATH = DATA_DIR / "aiml_tech_tests.json"

app = FastAPI(
    title="Sample Language Labs — Text Summarization API (v2 Improved)",
    description=(
        "REST API condensing long **English (`en`)** and **Hindi (`hi`)** articles into **3–5 sentence summaries** "
        "under a **2-second latency SLA**, with interactive Swagger docs, live ROUGE evaluation, and built-in endpoints "
        "for the official **`p99_test_articles.csv` (20 EN+HI articles)** and **`aiml_tech_tests.json`** packs."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)


class SummarizeRequest(BaseModel):
    text: str = Field(..., min_length=40, description="Source article text.")
    language: Literal["en", "hi"] = Field(default="en", description="'en' (English) or 'hi' (Hindi).")
    min_sentences: int = Field(default=3, ge=1, le=5)
    max_sentences: int = Field(default=5, ge=1, le=7)
    method: Literal["tfidf_textrank", "lead_n", "huggingface"] = Field(default="tfidf_textrank")


class SummarizeResponse(BaseModel):
    summary: str
    sentence_count: int
    language: str
    method_used: str
    latency_ms: float
    under_2s_sla: bool
    input_words: int
    summary_words: int
    compression_ratio: float


class BatchSummarizeRequest(BaseModel):
    items: List[SummarizeRequest] = Field(..., min_length=1, max_length=50)


class BatchSummarizeResponse(BaseModel):
    count: int
    total_latency_ms: float
    mean_latency_ms: float
    all_under_2s_sla: bool
    results: List[SummarizeResponse]


class RougeRequest(BaseModel):
    candidate_summary: str = Field(..., min_length=1)
    reference_summary: str = Field(..., min_length=1)


class RougeScores(BaseModel):
    precision: float
    recall: float
    f1: float


class RougeResponse(BaseModel):
    rouge1: RougeScores
    rouge2: RougeScores
    rougeL: RougeScores
    meets_rouge1_target: bool


def _load_p99() -> List[Dict]:
    if not P99_PATH.exists():
        raise HTTPException(status_code=404, detail="p99_test_articles.csv not found.")
    with open(P99_PATH, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_tech_tests() -> List[Dict]:
    if not TECH_TESTS_PATH.exists():
        raise HTTPException(status_code=404, detail="aiml_tech_tests.json not found.")
    return json.loads(TECH_TESTS_PATH.read_text(encoding="utf-8"))


def _run_summarize(req: SummarizeRequest) -> SummarizeResponse:
    if req.min_sentences > req.max_sentences:
        raise HTTPException(status_code=422, detail="min_sentences cannot exceed max_sentences.")
    t0 = time.perf_counter()
    if req.method == "huggingface":
        hf_out = try_hf_summarize(req.text, language=req.language)
        if hf_out:
            summary, sent_count, method_used = hf_out, max(1, len(split_sentences(hf_out))), "huggingface"
        else:
            summary, sent_count, _ = summarize_text(
                req.text, req.language, req.min_sentences, req.max_sentences, "tfidf_textrank"
            )
            method_used = "tfidf_textrank_fallback"
    else:
        summary, sent_count, method_used = summarize_text(
            req.text, req.language, req.min_sentences, req.max_sentences, req.method
        )
    ms = (time.perf_counter() - t0) * 1000.0
    in_w, out_w = len(tokenize(req.text)), len(tokenize(summary))
    return SummarizeResponse(
        summary=summary,
        sentence_count=sent_count,
        language=req.language,
        method_used=method_used,
        latency_ms=round(ms, 3),
        under_2s_sla=ms < 2000.0,
        input_words=in_w,
        summary_words=out_w,
        compression_ratio=round(out_w / in_w, 4) if in_w else 0.0,
    )


@app.get("/health", tags=["System"])
def health_check() -> Dict:
    return {
        "status": "ok",
        "service": "sample-language-labs-summarization-api",
        "version": "2.0.0",
        "supported_languages": ["en", "hi"],
        "default_method": "tfidf_textrank",
        "hf_backend_enabled": HF_ENABLED,
        "latency_sla_ms": 2000,
        "rouge1_target": 0.35,
        "official_benchmark": "p99_test_articles.csv (20 articles: 10 EN + 10 HI)",
    }


@app.post("/summarize", response_model=SummarizeResponse, tags=["Summarization"])
def summarize(req: SummarizeRequest) -> SummarizeResponse:
    return _run_summarize(req)


@app.post("/summarize/batch", response_model=BatchSummarizeResponse, tags=["Summarization"])
def summarize_batch(req: BatchSummarizeRequest) -> BatchSummarizeResponse:
    t0 = time.perf_counter()
    results = [_run_summarize(item) for item in req.items]
    total_ms = (time.perf_counter() - t0) * 1000.0
    return BatchSummarizeResponse(
        count=len(results),
        total_latency_ms=round(total_ms, 3),
        mean_latency_ms=round(total_ms / len(results), 3),
        all_under_2s_sla=all(r.under_2s_sla for r in results),
        results=results,
    )


@app.post("/evaluate/rouge", response_model=RougeResponse, tags=["Evaluation"])
def evaluate_rouge(req: RougeRequest) -> RougeResponse:
    scores = compute_rouge(req.candidate_summary, req.reference_summary)
    return RougeResponse(
        rouge1=RougeScores(**scores["rouge1"]),
        rouge2=RougeScores(**scores["rouge2"]),
        rougeL=RougeScores(**scores["rougeL"]),
        meets_rouge1_target=scores["rouge1"]["f1"] >= 0.35,
    )


@app.get("/articles/benchmark", tags=["Official p99 Benchmark"])
def list_benchmark_articles() -> Dict:
    rows = _load_p99()
    langs: Dict[str, int] = {}
    for r in rows:
        langs[r["language"]] = langs.get(r["language"], 0) + 1
    return {
        "source_file": "p99_test_articles.csv",
        "total_articles": len(rows),
        "languages": langs,
        "article_ids": [r["article_id"] for r in rows],
    }


@app.post("/articles/{article_id}/summarize", tags=["Official p99 Benchmark"])
def summarize_benchmark_article(
    article_id: str,
    min_sentences: int = 3,
    max_sentences: int = 5,
    method: Literal["tfidf_textrank", "lead_n"] = "tfidf_textrank",
) -> Dict:
    rows = _load_p99()
    match: Optional[Dict] = next((r for r in rows if r["article_id"].upper() == article_id.upper()), None)
    if match is None:
        raise HTTPException(status_code=404, detail=f"Article '{article_id}' not found in p99_test_articles.csv.")
    res = _run_summarize(
        SummarizeRequest(
            text=match["article"],
            language=match["language"],
            min_sentences=min_sentences,
            max_sentences=max_sentences,
            method=method,
        )
    )
    rouge = compute_rouge(res.summary, match["reference_summary"])
    return {
        "article_id": match["article_id"],
        "language": match["language"],
        "summary_result": res.model_dump(),
        "reference_summary": match["reference_summary"],
        "rouge": rouge,
        "meets_rouge1_target": rouge["rouge1"]["f1"] >= 0.35,
    }


@app.get("/tech-tests/summary", tags=["Provided Data Pack"])
def tech_tests_summary() -> Dict:
    records = _load_tech_tests()
    skills = ["python_score", "sql_score", "ml_fundamentals", "data_wrangling", "model_evaluation"]
    passed = [r for r in records if r["pass"]]
    tracks: Dict[str, int] = {}
    for r in records:
        k = r["recommended_track"] or "not_assigned"
        tracks[k] = tracks.get(k, 0) + 1
    return {
        "source_file": "aiml_tech_tests.json",
        "total_candidates": len(records),
        "passed": len(passed),
        "pass_rate": round(len(passed) / len(records), 4),
        "track_distribution": tracks,
        "skill_means": {s: round(sum(r[s] for r in records) / len(records), 2) for s in skills},
    }


@app.post("/tech-tests/{candidate_id}/summary", response_model=SummarizeResponse, tags=["Provided Data Pack"])
def tech_test_candidate_summary(candidate_id: str) -> SummarizeResponse:
    records = _load_tech_tests()
    match: Optional[Dict] = next((r for r in records if r["candidate_id"].upper() == candidate_id.upper()), None)
    if match is None:
        raise HTTPException(status_code=404, detail=f"Candidate '{candidate_id}' not found.")
    pairs = [
        ("Python", match["python_score"]), ("SQL", match["sql_score"]),
        ("ML fundamentals", match["ml_fundamentals"]), ("data wrangling", match["data_wrangling"]),
        ("model evaluation", match["model_evaluation"]),
    ]
    strongest, weakest = max(pairs, key=lambda kv: kv[1]), min(pairs, key=lambda kv: kv[1])
    status = "passed" if match["pass"] else "did not pass"
    track = f"recommended for {match['recommended_track'].replace('_', ' ')}" if match["recommended_track"] else "not yet assigned to a track"
    dossier = (
        f"Candidate {match['name']} ({match['candidate_id']}) completed the AI/ML test on {match['date']}. "
        f"Scores were Python {match['python_score']}, SQL {match['sql_score']}, ML {match['ml_fundamentals']}, "
        f"data wrangling {match['data_wrangling']}, and model evaluation {match['model_evaluation']}. "
        f"At percentile {match['overall_percentile']}, the candidate {status} the screening bar. "
        f"Strongest skill is {strongest[0]} ({strongest[1]}/100) while {weakest[0]} ({weakest[1]}/100) needs improvement. "
        f"They are {track}."
    )
    return _run_summarize(SummarizeRequest(text=dossier, language="en", min_sentences=3, max_sentences=3))
