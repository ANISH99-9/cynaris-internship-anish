# Week 2 Acceptance Check & Remaining Items (Task 3)

Comparison of current work against the Sarvam AI Startup acceptance criteria:
> **"API returns summaries under 2 seconds; ROUGE-1 >= 0.35 on 20 test articles"**  
> *(Full project criteria also include: Swagger docs live; code on GitHub.)*

## Acceptance Check Matrix

| Criterion | Required | Current Result | Evidence File | Status |
|---|---|---|---|---|
| **API latency < 2 seconds** | `< 2000 ms` | EN mean **`8.54 ms`**, p95 **`9.73 ms`**, max **`9.78 ms`**; HI max **`9.21 ms`**; `aiml_tech_tests.json` max **`10.46 ms`** | `results/latency_evidence.log`, `results/experiment_log.md` | **PASS** |
| **ROUGE-1 >= 0.35 on 20 test articles** | `>= 0.35` | EN mean ROUGE-1 F1 = **`0.3544`** (ROUGE-2: `0.1166`, ROUGE-L: `0.2610`); HI mean = **`0.4788`** | `results/metric_table.md`, `results/metric_table.csv` | **PASS** |
| **3–5 sentence summary & regional language** | EN + 1 regional | 20/20 EN summaries within 3–5 sentences; 5/5 HI (Devanagari) working & verified | `app/summarizer.py`, `tests/test_api.py` | **PASS** |
| **FastAPI + Swagger docs** | `/docs` + OpenAPI | `/docs` and `/redoc` tested via `pytest` (6/6 passed); OpenAPI schema exported | `app/main.py`, `docs/openapi.json` | **PASS** |
| **Reproducible experiment log** | Data version, settings, score | SHA-256 hashes, engine weights/hyperparameters & all run scores logged (`EXP-01`–`EXP-06`) | `results/experiment_log.csv`, `results/experiment_log.md` | **PASS** |
| **Code on GitHub** | Separate Week 1 & Week 2 | Pushed to `https://github.com/ANISH99-9/cynaris-internship-anish` (`week1/` & `week2/`) | GitHub repo `main` branch | **PASS** |
| **Write-up of results & limits** | Short README + PDF | Completed in `README.md` & `Week2_Report_and_Metrics.pdf` | `README.md`, `Week2_Report_and_Metrics.pdf` | **PASS** |

## What Is Still Missing Before Final Submit / Later Weeks
1. **Manual Portal Action (Week 2 — before clicking Submit):**
   - Toggle Tasks **1, 2, and 3** from **To Do** → **Done** on the Cynaris Week 2 board.
   - Paste `https://github.com/ANISH99-9/cynaris-internship-anish/tree/main/week2` into **Live URL / Repository / Drive Link**.
   - Upload `Week2_Sarvam_AI_Submission.zip` (or `Week2_Report_and_Metrics.pdf`) and click **Submit Milestone**.
2. **Publicly Hosted Live Swagger URL (Weeks 3–4 criterion):**
   - Swagger UI currently runs locally (`http://127.0.0.1:8000/docs`) and is exported as `docs/openapi.json`. Deploy to a free cloud host (e.g., Render / Railway / HuggingFace Spaces) in Week 3/4 for a public live `/docs` link.
3. **Production Concurrency Load Test (Week 3):**
   - Latency was verified via FastAPI `TestClient` (single-client CPU). Add multi-user load testing (e.g., Locust / k6) and Docker packaging in Week 3.
4. **External News Corpus & Abstractive Model Comparison (Week 3 optional enhancement):**
   - Current ROUGE evaluation uses the curated 20 EN + 5 HI corpus because provided `aiml_tech_tests.json` is tabular HR score data. Benchmarking optional HuggingFace models (`distilbart-cnn-12-6`, `ai4bharat/IndicBART`) on CNN/DailyMail or XLSum is recommended for Week 3 model optimization.
