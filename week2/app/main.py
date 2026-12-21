"""
Sarvam AI Startup — Text Summarization REST API (FastAPI + Swagger UI)

Endpoints:
  GET  /health                          Service status, supported languages & SLA
  POST /summarize                       Summarize an English or Hindi article (3-5 sents)
  POST /summarize/batch                 Batch summarize multiple articles
  POST /evaluate/rouge                  Compute ROUGE-1 / ROUGE-2 / ROUGE-L scores
  GET  /tech-tests/summary              Summary stats for provided aiml_tech_tests.json (n=20)
  POST /tech-tests/{candidate_id}/summary  3-sentence narrative summary for a candidate
"""

from __future__ import annotations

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
TECH_TESTS_PATH = DATA_DIR / "aiml_tech_tests.json"

app = FastAPI(
    title="Sarvam AI Startup — Text Summarization API",
    description=(
        "REST API that condenses long articles into concise **3–5 sentence summaries** "
        "in **English (`en`)** and **Hindi (`hi`)**, with interactive Swagger documentation, "
        "sub-2-second CPU latency, live ROUGE evaluation, and integration with the provided "
        "`aiml_tech_tests.json` candidate assessment pack."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------
class SummarizeRequest(BaseModel):
    text: str = Field(..., min_length=40, description="Source article text to summarize.")
    language: Literal["en", "hi"] = Field(
        default="en", description="Article language: 'en' (English) or 'hi' (Hindi)."
    )
    min_sentences: int = Field(default=3, ge=1, le=5)
    max_sentences: int = Field(default=5, ge=1, le=7)
    method: Literal["tfidf_textrank", "lead_n", "huggingface"] = Field(
        default="tfidf_textrank",
        description="Summarization engine ('tfidf_textrank' recommended for <2s CPU SLA).",
    )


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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _load_tech_tests() -> List[Dict]:
    if not TECH_TESTS_PATH.exists():
        raise HTTPException(status_code=404, detail="aiml_tech_tests.json not found.")
    with open(TECH_TESTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _run_summarize(req: SummarizeRequest) -> SummarizeResponse:
    if req.min_sentences > req.max_sentences:
        raise HTTPException(
            status_code=422, detail="min_sentences cannot exceed max_sentences."
        )
    start = time.perf_counter()

    summary = ""
    sent_count = 0
    method_used = req.method

    if req.method == "huggingface":
        hf_out = try_hf_summarize(req.text, language=req.language)
        if hf_out:
            summary = hf_out
            sent_count = max(1, len(split_sentences(summary)))
            method_used = "huggingface"
        else:
            # Explicit graceful fallback when HF weights/env are disabled
            summary, sent_count, method_used = summarize_text(
                req.text,
                language=req.language,
                min_sentences=req.min_sentences,
                max_sentences=req.max_sentences,
                method="tfidf_textrank",
            )
            method_used = "tfidf_textrank_fallback"
    else:
        summary, sent_count, method_used = summarize_text(
            req.text,
            language=req.language,
            min_sentences=req.min_sentences,
            max_sentences=req.max_sentences,
            method=req.method,
        )

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    in_words = len(tokenize(req.text))
    out_words = len(tokenize(summary))
    ratio = round(out_words / in_words, 4) if in_words else 0.0

    return SummarizeResponse(
        summary=summary,
        sentence_count=sent_count,
        language=req.language,
        method_used=method_used,
        latency_ms=round(elapsed_ms, 3),
        under_2s_sla=elapsed_ms < 2000.0,
        input_words=in_words,
        summary_words=out_words,
        compression_ratio=ratio,
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health", tags=["System"])
def health_check() -> Dict:
    return {
        "status": "ok",
        "service": "sarvam-ai-summarization-api",
        "version": "1.0.0",
        "supported_languages": ["en", "hi"],
        "default_method": "tfidf_textrank",
        "hf_backend_enabled": HF_ENABLED,
        "latency_sla_ms": 2000,
        "rouge1_target": 0.35,
    }


@app.post("/summarize", response_model=SummarizeResponse, tags=["Summarization"])
def summarize(req: SummarizeRequest) -> SummarizeResponse:
    """Condense an English or Hindi article into a 3–5 sentence summary."""
    return _run_summarize(req)


@app.post(
    "/summarize/batch", response_model=BatchSummarizeResponse, tags=["Summarization"]
)
def summarize_batch(req: BatchSummarizeRequest) -> BatchSummarizeResponse:
    """Summarize up to 50 articles in a single request and report SLA latency."""
    start = time.perf_counter()
    results = [_run_summarize(item) for item in req.items]
    total_ms = (time.perf_counter() - start) * 1000.0
    return BatchSummarizeResponse(
        count=len(results),
        total_latency_ms=round(total_ms, 3),
        mean_latency_ms=round(total_ms / len(results), 3),
        all_under_2s_sla=all(r.under_2s_sla for r in results),
        results=results,
    )


@app.post("/evaluate/rouge", response_model=RougeResponse, tags=["Evaluation"])
def evaluate_rouge(req: RougeRequest) -> RougeResponse:
    """Compute ROUGE-1, ROUGE-2, and ROUGE-L between candidate and reference summaries."""
    scores = compute_rouge(req.candidate_summary, req.reference_summary)
    return RougeResponse(
        rouge1=RougeScores(**scores["rouge1"]),
        rouge2=RougeScores(**scores["rouge2"]),
        rougeL=RougeScores(**scores["rougeL"]),
        meets_rouge1_target=scores["rouge1"]["f1"] >= 0.35,
    )


@app.get("/tech-tests/summary", tags=["Provided Data Pack"])
def tech_tests_summary() -> Dict:
    """Aggregate summary of the provided aiml_tech_tests.json (20 candidates)."""
    records = _load_tech_tests()
    skills = [
        "python_score",
        "sql_score",
        "ml_fundamentals",
        "data_wrangling",
        "model_evaluation",
    ]
    passed = [r for r in records if r["pass"]]
    tracks: Dict[str, int] = {}
    for r in records:
        t = r["recommended_track"] or "not_assigned"
        tracks[t] = tracks.get(t, 0) + 1

    return {
        "source_file": "aiml_tech_tests.json",
        "total_candidates": len(records),
        "passed": len(passed),
        "failed": len(records) - len(passed),
        "pass_rate": round(len(passed) / len(records), 4),
        "track_distribution": tracks,
        "skill_means": {
            s: round(sum(r[s] for r in records) / len(records), 2) for s in skills
        },
        "mean_overall_percentile": round(
            sum(r["overall_percentile"] for r in records) / len(records), 2
        ),
    }


@app.post("/tech-tests/{candidate_id}/summary", response_model=SummarizeResponse, tags=["Provided Data Pack"])
def tech_test_candidate_summary(candidate_id: str) -> SummarizeResponse:
    """Generate a concise 3-sentence assessment summary for a candidate from aiml_tech_tests.json."""
    records = _load_tech_tests()
    match: Optional[Dict] = next(
        (r for r in records if r["candidate_id"].upper() == candidate_id.upper()), None
    )
    if match is None:
        raise HTTPException(
            status_code=404, detail=f"Candidate '{candidate_id}' not found."
        )

    skill_pairs = [
        ("Python", match["python_score"]),
        ("SQL", match["sql_score"]),
        ("ML fundamentals", match["ml_fundamentals"]),
        ("data wrangling", match["data_wrangling"]),
        ("model evaluation", match["model_evaluation"]),
    ]
    strongest = max(skill_pairs, key=lambda kv: kv[1])
    weakest = min(skill_pairs, key=lambda kv: kv[1])
    status = "passed" if match["pass"] else "did not pass"
    track_txt = (
        f"recommended for the {match['recommended_track'].replace('_', ' ')} track"
        if match["recommended_track"]
        else "not yet assigned to a track pending upskilling"
    )

    dossier = (
        f"Candidate {match['name']} ({match['candidate_id']}) completed the AI/ML technical test on {match['date']}. "
        f"Their scores were Python {match['python_score']}, SQL {match['sql_score']}, ML fundamentals {match['ml_fundamentals']}, "
        f"data wrangling {match['data_wrangling']}, and model evaluation {match['model_evaluation']}. "
        f"With an overall percentile of {match['overall_percentile']}, the candidate {status} the screening bar. "
        f"Their strongest competency is {strongest[0]} ({strongest[1]}/100), while {weakest[0]} ({weakest[1]}/100) is the primary growth area. "
        f"Based on this performance profile, they are {track_txt}."
    )
    req = SummarizeRequest(
        text=dossier, language="en", min_sentences=3, max_sentences=3, method="tfidf_textrank"
    )
    return _run_summarize(req)
