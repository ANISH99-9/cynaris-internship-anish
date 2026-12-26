# Cynaris Internship — Sarvam AI Startup (AI / ML Intern)

1-month AI / ML internship deliverables for **Sarvam AI Startup** (Bengaluru — regional language NLP), organized by week.

## Project Brief
Build a REST **text summarization API** using **FastAPI** that condenses long articles into **3–5 sentence summaries**, supports **English (`en`) and one regional language (`hi` — Hindi)**, and includes interactive **Swagger docs (`/docs`)**.

## Repository Structure

| Folder | Milestone | Key Files & Highlights |
|---|---|---|
| [`week1/`](./week1) | **Week 1 (v1): Dataset Prep + Baseline** | Original 3 portal packs + curated 20 EN / 5 HI corpus |
| [`week1_improved/`](./week1_improved) | **Week 1 Improved (v2): All 5 Official Packs** | Adds `p99_test_articles.csv` (10 EN + 10 HI) & `p99_data_dictionary.md`, template audit, Lead-2/3/4 baselines, SHA-256 hashes, `Week1_Improved_1Page_Summary.pdf` |
| [`week2/`](./week2) | **Week 2 (v1): FastAPI API + Evaluation** | FastAPI + Swagger `/docs` evaluated on curated 20 EN / 5 HI + `aiml_tech_tests.json` |
| [`week2_improved/`](./week2_improved) | **Week 2 Improved (v2): Official p99 Benchmark** | Adds `/articles/benchmark` & `/articles/{id}/summarize`, evaluates official `p99_test_articles.csv` (`R1=0.5278` TR / `0.6142` Lead-3, max `11.09ms`) + diverse EN stress test (`R1=0.3544`), `Week2_Improved_Report_and_Metrics.pdf` |

## Key Verified Results

### Week 1 — Data Prep & Baselines (`seed=42`)
- **User Churn (`aiml_user_churn.csv`, n=50):** LogReg CV5 Acc `0.94` | Decision Tree CV5 Acc `0.96`
- **Support Tickets (`aiml_support_tickets.csv`, n=30):** 4 literal `NULL` satisfaction scores audited & handled (all unresolved); 30/30 tickets linked to churned users
- **Tech Tests (`aiml_tech_tests.json`, n=20):** Skill-only LogReg CV5 Acc `0.95`
- **Summarization Lead-3 Baseline:** English ROUGE-1 **`0.3347`** | Hindi ROUGE-1 **`0.4197`**

### Week 2 — FastAPI Summarization API & Held-Out Evaluation
- **English (20 test articles):** ROUGE-1 F1 **`0.3544`** (target `>= 0.35` ✅), ROUGE-2 **`0.1166`**, ROUGE-L **`0.2610`**
- **English HTTP Round-Trip Latency:** Mean **`8.54 ms`**, Max **`9.78 ms`** (SLA `< 2000 ms` ✅)
- **Hindi (5 regional-language articles):** ROUGE-1 F1 **`0.4788`**, Max Latency **`9.21 ms`** ✅
- **`aiml_tech_tests.json` Endpoints:** Mean **`9.25 ms`**, Max **`10.46 ms`** ✅
- **Automated Tests:** `pytest -v` → **6/6 passed**

## Run Week 2 Locally (Live Swagger UI)
```bash
cd week2
pip install -r requirements.txt
uvicorn app.main:app --reload
# Open http://127.0.0.1:8000/docs
```

## Direct Links for Portal Submission
- **Week 1 Folder:** `https://github.com/ANISH99-9/cynaris-internship-anish/tree/main/week1`
- **Week 2 Folder:** `https://github.com/ANISH99-9/cynaris-internship-anish/tree/main/week2`
- **Week 2 Notebook:** `https://github.com/ANISH99-9/cynaris-internship-anish/blob/main/week2/week2_summarization_api_eval.ipynb`
- **Week 2 Metrics Table:** `https://github.com/ANISH99-9/cynaris-internship-anish/blob/main/week2/results/metric_table.md`
