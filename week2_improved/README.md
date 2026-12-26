# Week 2 Improved (v2) — FastAPI Summarization API (`p99_test_articles.csv`)

**Client:** Sample Language Labs *(formerly Sarvam AI Startup)*  
**Milestone:** API returns summaries under 2 seconds + ROUGE-1 >= 0.35 on 20 test articles  
**Skill:** FastAPI (Swagger UI `/docs` + ReDoc `/redoc`) · **Languages:** English (`en`) + Hindi (`hi`)

## What Improved vs Week 2 v1
1. **Benchmarked directly on the newly published official `p99_test_articles.csv` (20 articles: 10 EN `A01`–`A10` + 10 HI `A11`–`A20`).**
2. **Added live verification endpoints** (`GET /articles/benchmark`, `POST /articles/{article_id}/summarize`) so mentors can test any official article `A01`–`A20` with live ROUGE scores directly inside Swagger UI (`/docs`).
3. **Added dual-benchmark evaluation** — pairing official templated `p99_test_articles.csv` with our 20 diverse non-templated English articles (`summarization_articles_20.json`) as a realistic generalization stress test.
4. **Added factual-density numeric bonus** inside `app/summarizer.py` (prioritizing facts like budgets, resident counts & dates) while staying strictly extractive, zero-hallucination, and sub-20ms on CPU.
5. **Clear metric table & README** directly addressing Week 2 review feedback (*"Include a clear metric table and README in the repo to simplify verification"*).

## Quick Start
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload       # Swagger UI -> http://127.0.0.1:8000/docs
python evaluate.py                  # Reproduce metric tables, logs & charts
pytest -v                           # Run automated verification checks
```

## Key Deliverables
- `Week2_Improved_Report_and_Metrics.pdf` — 2-page PDF report with KPIs, tables, chart & limitations
- `week2_improved_api_eval.ipynb` — Executed Jupyter notebook
- `results/metric_table.md` & `.csv` — Clear aggregate & per-article verification table
- `results/experiment_log.md` & `.csv` — SHA-256 dataset versions, hyperparameters & run scores (Task 2)
- `results/latency_evidence.log` — Timestamped `< 2s` working evidence log
- `ACCEPTANCE_CHECK.md` — Criterion check matrix + remaining pre-final items (Task 3)
- `docs/openapi.json` — Exported Swagger/OpenAPI spec
- `tests/test_api.py` — Automated `pytest` checks
