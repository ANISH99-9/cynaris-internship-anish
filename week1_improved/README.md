# Week 1 Improved (v2) — Sample Language Labs (All 5 Official Datasets)

**Internship:** AI / ML Intern (1-Month Program) — **Sample Language Labs** *(formerly Sarvam AI Startup)*  
**Milestone:** Dataset prep + baseline (Improved v2 submission)  
**Random Seed:** `42` (fully reproducible)

## What Improved vs Week 1 v1
1. **Added both newly published official portal datasets:** `p99_test_articles.csv` (20 articles: 10 EN `A01`–`A10` + 10 HI `A11`–`A20`) and `p99_data_dictionary.md`.
2. **Template & data-quality audit** on `p99_test_articles.csv` (detects cities, sentence lengths, budget/resident ranges, and flags synthetic boilerplate limits honestly).
3. **Lead-2, Lead-3, and Lead-4 extractive ROUGE baselines** separated by English, Hindi, and Combined (20 articles) — transparently showing how the brief's 3–5 sentence requirement compares with the 2-sentence reference summaries.
4. **SHA-256 dataset version hashes** logged for all 5 official files inside `week1_improved_metrics.json` and `Week1_Improved_1Page_Summary.pdf`.

## Files Included
- `Week1_Improved_1Page_Summary.pdf` — Concise 1-page executive summary addressing mentor feedback
- `week1_improved_eda_and_baseline.py` — End-to-end reproducible pipeline
- `week1_improved_eda_and_baseline.ipynb` — Executed Jupyter notebook with outputs
- `data/` — Exact 5 official portal datasets + `data/cleaned/` processed CSVs
- `plots/` — `p99_test_articles_eda.png`, `churn_eda_and_confusion.png`
- `week1_improved_metrics.json` — Exact machine-readable stats & SHA-256 hashes
- `requirements.txt` — Python dependencies

## Reproduce
```bash
pip install -r requirements.txt
python week1_improved_eda_and_baseline.py
python generate_week1_improved_pdf.py
```
