# Week 2 Improved — Experiment Log (Task 2 Reproducible Evidence)

- **Timestamp (UTC):** `2026-12-26T05:59:30.960471+00:00` | **Python:** `3.12.10`
- **Official Benchmark:** `p99_test_articles.csv` (`sha256:0093852490f8`)
- **Stress Test Corpus:** `summarization_articles_20.json` (`sha256:f448dfd37daa`)
- **Tech Tests Pack:** `aiml_tech_tests.json` (`sha256:0728426481d7`)

| Run ID | Dataset | Version | Engine | Settings | R1-F1 | R2-F1 | RL-F1 | Mean ms | Max ms | Status |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| V2-EXP-01 | p99_test_articles.csv (20 EN+HI) | `sha256:0093852490f8` | `lead_3` | `min=3,max=3,damping=N/A` | 0.6142 | 0.4428 | 0.4828 | 8.234 | 13.174 | BASELINE |
| V2-EXP-02 | p99_test_articles.csv (20 EN+HI) | `sha256:0093852490f8` | `tfidf_textrank (3-5)` | `tr=0.35,cent=0.45,pos=0.20,num_bonus=1.08,mmr=0.88` | 0.5278 | 0.4025 | 0.5113 | 9.18 | 11.089 | FINAL PASS |
| V2-EXP-03 | p99_test_articles.csv (20 EN+HI) | `sha256:0093852490f8` | `tfidf_textrank (2)` | `min=2,max=2,num_bonus=1.08,mmr=0.88` | 0.5708 | 0.4172 | 0.5499 | 8.869 | 10.186 | ABLATION PASS |
| V2-EXP-04 | summarization_articles_20.json (20 EN) | `sha256:f448dfd37daa` | `tfidf_textrank (3-5)` | `non-templated stress test,min=3,max=5,num_bonus=1.08` | 0.3544 | 0.1166 | 0.261 | 8.446 | 19.909 | STRESS TEST PASS |
| V2-EXP-05 | aiml_tech_tests.json (20 candidates) | `sha256:0728426481d7` | `tfidf_textrank (3)` | `POST /tech-tests/{id}/summary` | N/A | N/A | N/A | 7.29 | 8.809 | SLA PASS |
