# Week 2 — FastAPI Text Summarization API & Evaluation (Sarvam AI Startup)

**Internship:** AI / ML Intern (1-Month Program) — Sarvam AI Startup  
**Milestone:** API returns summaries under 2 seconds + ROUGE-1 >= 0.35 on 20 test articles  
**Skill Applied:** FastAPI (with interactive Swagger UI at `/docs` & ReDoc at `/redoc`)  
**Languages Supported:** English (`en`) + Hindi (`hi`, Devanagari regional language)

## Quick Start
```bash
pip install -r requirements.txt

# 1. Start FastAPI server with live Swagger UI
uvicorn app.main:app --reload
# Open http://127.0.0.1:8000/docs

# 2. Reproduce evaluation, metric tables, latency evidence log & charts
python evaluate.py

# 3. Run automated verification suite
pytest -v
```

## Example Request (`POST /summarize`)
```json
{
  "text": "Long English or Hindi article text (40+ chars)...",
  "language": "en",
  "min_sentences": 3,
  "max_sentences": 5,
  "method": "tfidf_textrank"
}
```

## Endpoints
| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Service status, supported languages (`en`, `hi`), SLA & ROUGE target |
| `POST` | `/summarize` | Summarize an article into 3–5 sentences with latency & compression ratio |
| `POST` | `/summarize/batch` | Batch summarize up to 50 articles with SLA checks |
| `POST` | `/evaluate/rouge` | Unicode-aware ROUGE-1 / ROUGE-2 / ROUGE-L evaluation |
| `GET` | `/tech-tests/summary` | Summary stats from provided `aiml_tech_tests.json` (20 candidates) |
| `POST` | `/tech-tests/{candidate_id}/summary` | 3-sentence narrative summary for a candidate in `aiml_tech_tests.json` |

## Deliverables Included
| File | Purpose |
|---|---|
| `app/` | FastAPI app (`main.py`), `tfidf_textrank` + MMR summarizer (`summarizer.py`), Unicode ROUGE evaluator (`metrics.py`), optional HuggingFace backend hook (`hf_backend.py`) |
| `Week2_Report_and_Metrics.pdf` | 2-page PDF report with KPIs, metric tables, charts, `aiml_tech_tests.json` integration, and limits |
| `week2_summarization_api_eval.ipynb` | Executed Jupyter notebook reproducing evaluation & sample outputs |
| `results/metric_table.csv` & `.md` | Aggregate & per-article ROUGE + latency tables (20 EN + 5 HI) |
| `results/latency_evidence.log` & `.json` | Timestamped working evidence log for the `< 2s` SLA (Task 2) |
| `results/week2_rouge_and_latency.png` | Baseline vs Week 2 ROUGE & per-article latency chart |
| `results/tech_tests_api_summary.png` | `aiml_tech_tests.json` cohort summary chart |
| `docs/openapi.json` | Exported Swagger/OpenAPI specification |
| `tests/test_api.py` | Automated `pytest` checks for latency, ROUGE-1 >= 0.35, Hindi support, Swagger & validation |

## Methodology, Results & Limits
See `results/metric_table.md` for exact executed metrics and `Week2_Report_and_Metrics.pdf` Section 6 for full analysis.

- **Why `tfidf_textrank` by default?** Combines language-specific TF-IDF, TextRank centrality, positional weighting, and MMR redundancy suppression to deliver zero-hallucination 3–5 sentence summaries in milliseconds on CPU — beating the Week 1 Lead-3 baseline and staying comfortably under the 2-second SLA.
- **Optional HuggingFace Backend:** Set `ENABLE_HF_BACKEND=1` (with cached weights/GPU) to switch to `sshleifer/distilbart-cnn-12-6` (EN) or `ai4bharat/IndicBART` (HI); falls back gracefully if unavailable.
- **Honest Limits:** Extractive summaries can have slightly abrupt transitions compared with abstractive models; provided `aiml_tech_tests.json` is tabular candidate scores so a curated 20-article EN + 5-article HI corpus is paired for NLP ROUGE benchmarking; local `TestClient` latency does not measure multi-user network concurrency (planned for Week 3 load testing).
