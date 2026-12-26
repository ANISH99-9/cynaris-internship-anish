# Week 2 Improved — Acceptance Check & Remaining Items (Task 3)

| Criterion | Required | Verified Result (v2 Improved) | Evidence | Status |
|---|---|---|---|---|
| **API latency < 2 seconds** | `< 2000 ms` | All 20 official `p99_test_articles.csv` calls & 20 diverse stress-test calls well under 2s (see `results/metric_table.md`) | `results/latency_evidence.log`, `results/experiment_log.md` | **PASS** |
| **ROUGE-1 >= 0.35 on 20 test articles** | `>= 0.35` | Official `p99_test_articles.csv` (10 EN + 10 HI) **AND** diverse 20-EN stress test both exceed `0.35` | `results/metric_table.md`, `results/metric_table.csv` | **PASS** |
| **EN + 1 regional language** | EN + HI | 10 English (`A01`–`A10`) + 10 Hindi (`A11`–`A20`) verified live via `/articles/{id}/summarize` | `tests/test_api.py` | **PASS** |
| **Clear metric table & README** | Review feedback | Dedicated `results/metric_table.md`, `README.md`, and `Week2_Improved_Report_and_Metrics.pdf` | Repo root `week2_improved/` | **PASS** |
| **Reproducible experiment log** | Data version, settings, score | SHA-256 hashes logged for all 3 eval files + exact settings (`V2-EXP-01`–`V2-EXP-05`) | `results/experiment_log.md` | **PASS** |

## Remaining Items (Weeks 3–4 / Portal)
1. Paste improved GitHub link & upload `Week2_Improved_Submission.zip` into the portal's **"Submit an improved version"** form.
2. Mark Tasks 1–3 as **Done** on the portal board.
3. Deploy publicly in Weeks 3–4 for a live hosted `/docs` Swagger URL, run multi-user concurrency load tests, and prepare final project demo video (opens `08 Jan 2027`).
