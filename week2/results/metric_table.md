# Week 2 Evaluation Metric Table

## Aggregate Comparison (Week 1 Baseline vs Week 2 FastAPI Engine)

| Language | Engine | Articles | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | Mean HTTP Latency (ms) | p95 Latency (ms) | Max Latency (ms) | < 2s SLA | Target (>= 0.35) |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| English (EN) | `lead_n` (W1 baseline) | 20 | 0.3347 | 0.1108 | 0.2353 | 5.93 | 7.07 | 10.95 | PASS | BELOW |
| English (EN) | **`tfidf_textrank` (W2)** | **20** | **0.3544** | **0.1166** | **0.2610** | **8.54** | **9.73** | **9.78** | **PASS** | **PASS** |
| Hindi (HI) | `lead_n` (W1 baseline) | 5 | 0.4197 | 0.1859 | 0.2642 | 5.34 | 5.92 | 5.97 | PASS | PASS |
| Hindi (HI) | **`tfidf_textrank` (W2)** | **5** | **0.4788** | **0.2311** | **0.3546** | **8.21** | **8.99** | **9.21** | **PASS** | **PASS** |

## Per-Article Results (`tfidf_textrank` — 20 English + 5 Hindi)

| ID | Lang | Category | Sents | Compression | HTTP ms | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | < 2s |
|---|:---:|---|:---:|---:|---:|---:|---:|---:|:---:|
| EN01 | en | Regional AI | 4 | 0.43 | 9.00 | 0.3575 | 0.1130 | 0.2235 | PASS |
| EN02 | en | Space Tech | 4 | 0.45 | 9.78 | 0.3842 | 0.1600 | 0.3277 | PASS |
| EN03 | en | Renewable Energy | 4 | 0.45 | 9.34 | 0.4578 | 0.2073 | 0.3012 | PASS |
| EN04 | en | Healthcare AI | 4 | 0.41 | 8.96 | 0.4277 | 0.1911 | 0.3648 | PASS |
| EN05 | en | FinTech | 4 | 0.40 | 9.72 | 0.3185 | 0.0774 | 0.2166 | PASS |
| EN06 | en | Urban Mobility | 4 | 0.47 | 9.33 | 0.3721 | 0.1412 | 0.2326 | PASS |
| EN07 | en | EdTech | 4 | 0.44 | 9.29 | 0.2716 | 0.0500 | 0.1852 | PASS |
| EN08 | en | Cybersecurity | 4 | 0.39 | 8.77 | 0.3506 | 0.0789 | 0.2597 | PASS |
| EN09 | en | Climate Tech | 4 | 0.45 | 7.39 | 0.4151 | 0.0764 | 0.2516 | PASS |
| EN10 | en | Manufacturing | 4 | 0.47 | 7.73 | 0.3882 | 0.2024 | 0.3294 | PASS |
| EN11 | en | NLP Research | 4 | 0.42 | 7.70 | 0.4121 | 0.2209 | 0.3758 | PASS |
| EN12 | en | Digital Public Infrastructure | 4 | 0.40 | 7.82 | 0.3401 | 0.0414 | 0.2313 | PASS |
| EN13 | en | Cloud Engineering | 4 | 0.41 | 8.32 | 0.2368 | 0.0400 | 0.1579 | PASS |
| EN14 | en | Biotech | 4 | 0.48 | 7.92 | 0.3787 | 0.1078 | 0.2840 | PASS |
| EN15 | en | AgriTech | 4 | 0.38 | 8.65 | 0.3333 | 0.1127 | 0.2639 | PASS |
| EN16 | en | Software Testing | 4 | 0.46 | 8.20 | 0.4459 | 0.1507 | 0.2838 | PASS |
| EN17 | en | Clean Water | 4 | 0.44 | 8.26 | 0.3007 | 0.1325 | 0.2745 | PASS |
| EN18 | en | Open Source AI | 4 | 0.45 | 7.98 | 0.3205 | 0.1039 | 0.2179 | PASS |
| EN19 | en | Supply Chain | 4 | 0.40 | 8.40 | 0.3401 | 0.0690 | 0.2721 | PASS |
| EN20 | en | MLOps | 4 | 0.43 | 8.23 | 0.2361 | 0.0563 | 0.1667 | PASS |
| HI01 | hi | Regional AI | 3 | 0.39 | 8.04 | 0.4925 | 0.2424 | 0.4030 | PASS |
| HI02 | hi | Renewable Energy | 3 | 0.45 | 8.13 | 0.5588 | 0.4179 | 0.4412 | PASS |
| HI03 | hi | Healthcare AI | 3 | 0.44 | 9.21 | 0.5143 | 0.2174 | 0.3714 | PASS |
| HI04 | hi | EdTech | 3 | 0.40 | 7.74 | 0.4341 | 0.1890 | 0.2946 | PASS |
| HI05 | hi | FinTech | 3 | 0.37 | 7.95 | 0.3942 | 0.0889 | 0.2628 | PASS |
