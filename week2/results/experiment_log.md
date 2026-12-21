# Week 2 Experiment Log (Task 2 — Reproducible Working Evidence)

- **Environment:** Python `3.12.10`, FastAPI `TestClient`, local CPU benchmark
- **Timestamp (UTC):** `2026-12-21T09:27:13.248860+00:00`
- **`summarization_articles_20.json` hash:** `sha256:f448dfd37daa`
- **`aiml_tech_tests.json` hash:** `sha256:0728426481d7`

| Run ID | Dataset | Data Version | Engine | Settings | ROUGE-1 | ROUGE-2 | ROUGE-L | Mean ms | Max ms | Status |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| EXP-01 | summarization_articles_20.json (EN n=20) | `v1.0.0 (sha256:f448dfd37daa)` | `lead_n` | `min_sents=3, max_sents=5, seed=42, method=lead_3` | 0.3347 | 0.1108 | 0.2353 | 5.931 | 10.946 | BASELINE (R1 < 0.35) |
| EXP-02 | summarization_articles_20.json (EN n=20) | `v1.0.0 (sha256:f448dfd37daa)` | `tfidf_textrank (v1)` | `tr=0.40, centroid=0.35, pos=0.25, mmr_lambda=0.78, damping=0.85, iters=40` | 0.3572 | 0.1159 | 0.259 | see_v1_run | 10.04 | SUPERSEDED (v1 initial) |
| EXP-03 | summarization_articles_20.json (EN n=20) | `v1.0.0 (sha256:f448dfd37daa)` | `tfidf_textrank (v2 final)` | `tr=0.35, centroid=0.45, pos=0.20, mmr_lambda=0.88, damping=0.85, iters=40` | 0.3544 | 0.1166 | 0.261 | 8.54 | 9.783 | FINAL PASS (SLA + R1>=0.35) |
| EXP-04 | summarization_articles_20.json (HI n=5) | `v1.0.0 (sha256:f448dfd37daa)` | `lead_n` | `min_sents=3, max_sents=5, language=hi, unicode_devanagari` | 0.4197 | 0.1859 | 0.2642 | 5.338 | 5.97 | BASELINE (HI) |
| EXP-05 | summarization_articles_20.json (HI n=5) | `v1.0.0 (sha256:f448dfd37daa)` | `tfidf_textrank (v2 final)` | `tr=0.35, centroid=0.45, pos=0.20, mmr_lambda=0.88, damping=0.85, language=hi` | 0.4788 | 0.2311 | 0.3546 | 8.214 | 9.207 | FINAL PASS (HI SLA) |
| EXP-06 | aiml_tech_tests.json (n=20 candidates) | `portal-v1 (sha256:0728426481d7)` | `tfidf_textrank (dossier API)` | `POST /tech-tests/{id}/summary, min_sents=3, max_sents=3, language=en` | N/A (tabular) | N/A | N/A | 9.253 | 10.465 | FINAL PASS (SLA <2s) |

## Reproduction Steps
1. `pip install -r requirements.txt`
2. `python evaluate.py`
3. `python generate_experiment_log.py`
4. `pytest -v` (verifies 6/6 acceptance & API tests pass)
