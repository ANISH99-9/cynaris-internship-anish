# Week 2 Improved — Verification Metric Table

## Primary Official Benchmark: `p99_test_articles.csv` (10 EN + 10 HI = 20 articles)

| Engine | Split | n | Sents | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | Mean ms | Max ms | < 2s | R1 >= 0.35 |
|---|---|---:|:---:|---:|---:|---:|---:|---:|:---:|:---:|
| `lead_3` (baseline) | ALL (EN+HI) | 20 | 3 | 0.6142 | 0.4428 | 0.4828 | 8.23 | 13.17 | PASS | PASS |
| **`tfidf_textrank` (3–5 sents, brief)** | **ALL (EN+HI)** | **20** | **3–3** | **0.5278** | **0.4025** | **0.5113** | **9.18** | **11.09** | **PASS** | **PASS** |
| `tfidf_textrank` (3–5 sents, brief) | English (EN) | 10 | 3 | 0.4504 | 0.3154 | 0.4504 | 9.19 | 10.54 | PASS | PASS |
| `tfidf_textrank` (3–5 sents, brief) | Hindi (HI) | 10 | 3 | 0.6052 | 0.4897 | 0.5723 | 9.17 | 11.09 | PASS | PASS |
| `tfidf_textrank` (2-sent ref-aligned) | ALL (EN+HI) | 20 | 2 | 0.5708 | 0.4172 | 0.5499 | 8.87 | 10.19 | PASS | PASS |

## Secondary Non-Templated Stress Test: `summarization_articles_20.json` (20 diverse EN articles)

| Engine | Split | n | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | Mean ms | Max ms | < 2s | R1 >= 0.35 |
|---|---|---:|---:|---:|---:|---:|---:|:---:|:---:|
| `tfidf_textrank` (3–5 sents) | EN diverse | 20 | **0.3544** | 0.1166 | 0.2610 | 8.45 | 19.91 | PASS | PASS |

## Per-Article Official Results (`p99_test_articles.csv`, `tfidf_textrank` 3–5 sents)

| ID | Lang | Sents | Ratio | HTTP ms | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | < 2s |
|---|:---:|:---:|---:|---:|---:|---:|---:|:---:|
| A01 | en | 3 | 0.40 | 8.84 | 0.4444 | 0.3077 | 0.4444 | PASS |
| A11 | hi | 3 | 0.55 | 9.78 | 0.6000 | 0.4828 | 0.5667 | PASS |
| A02 | en | 3 | 0.41 | 8.53 | 0.4643 | 0.3333 | 0.4643 | PASS |
| A12 | hi | 3 | 0.55 | 8.58 | 0.6129 | 0.5000 | 0.5806 | PASS |
| A03 | en | 3 | 0.40 | 9.46 | 0.4444 | 0.3077 | 0.4444 | PASS |
| A13 | hi | 3 | 0.55 | 9.56 | 0.6000 | 0.4828 | 0.5667 | PASS |
| A04 | en | 3 | 0.41 | 8.38 | 0.4643 | 0.3333 | 0.4643 | PASS |
| A14 | hi | 3 | 0.55 | 8.81 | 0.6129 | 0.5000 | 0.5806 | PASS |
| A05 | en | 3 | 0.40 | 8.94 | 0.4444 | 0.3077 | 0.4444 | PASS |
| A15 | hi | 3 | 0.55 | 11.09 | 0.6000 | 0.4828 | 0.5667 | PASS |
| A06 | en | 3 | 0.40 | 10.54 | 0.4444 | 0.3077 | 0.4444 | PASS |
| A16 | hi | 3 | 0.55 | 9.54 | 0.6000 | 0.4828 | 0.5667 | PASS |
| A07 | en | 3 | 0.40 | 8.83 | 0.4444 | 0.3077 | 0.4444 | PASS |
| A17 | hi | 3 | 0.55 | 7.83 | 0.6000 | 0.4828 | 0.5667 | PASS |
| A08 | en | 3 | 0.40 | 9.00 | 0.4444 | 0.3077 | 0.4444 | PASS |
| A18 | hi | 3 | 0.55 | 9.31 | 0.6000 | 0.4828 | 0.5667 | PASS |
| A09 | en | 3 | 0.40 | 9.70 | 0.4444 | 0.3077 | 0.4444 | PASS |
| A19 | hi | 3 | 0.55 | 9.01 | 0.6129 | 0.5000 | 0.5806 | PASS |
| A10 | en | 3 | 0.41 | 9.64 | 0.4643 | 0.3333 | 0.4643 | PASS |
| A20 | hi | 3 | 0.55 | 8.24 | 0.6129 | 0.5000 | 0.5806 | PASS |
