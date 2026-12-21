"""
End-to-end Week 2 Evaluation Script
Sarvam AI Startup — FastAPI Text Summarization API

Evaluates:
  1. Real HTTP round-trip latency & ROUGE-1 / ROUGE-2 / ROUGE-L via FastAPI TestClient
     on all 20 held-out English test articles + 5 Hindi regional-language articles.
  2. Ablation comparison: Week 1 baseline (`lead_n`) vs Week 2 engine (`tfidf_textrank`).
  3. Integration test & candidate summary generation on provided `aiml_tech_tests.json` (n=20).
  4. Exports:
       - docs/openapi.json               (Swagger/OpenAPI schema snapshot)
       - results/metric_table.csv        (per-article & summary metric table)
       - results/metric_table.md         (markdown metric table for README/submission)
       - results/latency_evidence.json   (structured latency SLA verification)
       - results/latency_evidence.log    (timestamped Task 2 working evidence log)
       - results/evaluation_report.json  (complete machine-readable report)
       - results/week2_rouge_and_latency.png
       - results/tech_tests_api_summary.png
"""

from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from app.main import app  # noqa: E402

DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
DOCS_DIR = BASE_DIR / "docs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")
plt.rcParams.update({"font.size": 10, "figure.dpi": 150})

SLA_MS = 2000.0
ROUGE1_TARGET = 0.35


def evaluate_corpus(client: TestClient) -> Dict:
    with open(DATA_DIR / "summarization_articles_20.json", "r", encoding="utf-8") as f:
        corpus = json.load(f)

    # Export Swagger/OpenAPI spec directly from FastAPI app
    openapi_spec = app.openapi()
    with open(DOCS_DIR / "openapi.json", "w", encoding="utf-8") as f:
        json.dump(openapi_spec, f, indent=2)

    # Warm-up request (excluded from cold note, logged transparently)
    t_warm = time.perf_counter()
    client.get("/health")
    warmup_ms = round((time.perf_counter() - t_warm) * 1000.0, 3)

    rows: List[Dict] = []
    evidence_lines: List[str] = [
        f"Sarvam AI Startup — Week 2 Working Evidence Log",
        f"Timestamp (UTC): {datetime.now(timezone.utc).isoformat()}",
        f"Acceptance Criteria: API latency < {SLA_MS:.0f} ms | ROUGE-1 >= {ROUGE1_TARGET:.2f} on 20 test articles",
        f"Health endpoint warm-up: {warmup_ms:.3f} ms",
        "-" * 92,
        f"{'ID':<6} {'Lang':<4} {'Method':<15} {'Sents':<5} {'HTTP ms':<9} {'API ms':<9} {'R1-F1':<7} {'R2-F1':<7} {'RL-F1':<7} {'SLA':<5}",
        "-" * 92,
    ]

    # Compare both engines on the 20 English + 5 Hindi articles
    for method in ("lead_n", "tfidf_textrank"):
        for lang_key, lang_code in (("english_articles", "en"), ("hindi_articles", "hi")):
            for art in corpus[lang_key]:
                t0 = time.perf_counter()
                resp = client.post(
                    "/summarize",
                    json={
                        "text": art["article"],
                        "language": lang_code,
                        "min_sentences": 3,
                        "max_sentences": 5,
                        "method": method,
                    },
                )
                http_ms = (time.perf_counter() - t0) * 1000.0
                assert resp.status_code == 200, f"Failed on {art['id']}: {resp.text}"
                payload = resp.json()

                r_resp = client.post(
                    "/evaluate/rouge",
                    json={
                        "candidate_summary": payload["summary"],
                        "reference_summary": art["reference_summary"],
                    },
                )
                assert r_resp.status_code == 200
                r_data = r_resp.json()

                row = {
                    "id": art["id"],
                    "category": art["category"],
                    "language": lang_code,
                    "method": method,
                    "input_words": payload["input_words"],
                    "summary_words": payload["summary_words"],
                    "sentence_count": payload["sentence_count"],
                    "compression_ratio": payload["compression_ratio"],
                    "http_roundtrip_ms": round(http_ms, 3),
                    "api_internal_ms": payload["latency_ms"],
                    "under_2s_sla": http_ms < SLA_MS,
                    "rouge1_p": r_data["rouge1"]["precision"],
                    "rouge1_r": r_data["rouge1"]["recall"],
                    "rouge1_f1": r_data["rouge1"]["f1"],
                    "rouge2_f1": r_data["rouge2"]["f1"],
                    "rougeL_f1": r_data["rougeL"]["f1"],
                    "meets_rouge1_target": r_data["rouge1"]["f1"] >= ROUGE1_TARGET,
                }
                rows.append(row)

                if method == "tfidf_textrank":
                    evidence_lines.append(
                        f"{row['id']:<6} {row['language']:<4} {row['method']:<15} {row['sentence_count']:<5} "
                        f"{row['http_roundtrip_ms']:<9.3f} {row['api_internal_ms']:<9.3f} "
                        f"{row['rouge1_f1']:<7.4f} {row['rouge2_f1']:<7.4f} {row['rougeL_f1']:<7.4f} "
                        f"{'PASS' if row['under_2s_sla'] else 'FAIL':<5}"
                    )

    def summarize_group(subset: List[Dict]) -> Dict:
        http_lats = [r["http_roundtrip_ms"] for r in subset]
        api_lats = [r["api_internal_ms"] for r in subset]
        return {
            "count": len(subset),
            "rouge1_p_mean": round(float(np.mean([r["rouge1_p"] for r in subset])), 4),
            "rouge1_r_mean": round(float(np.mean([r["rouge1_r"] for r in subset])), 4),
            "rouge1_f1_mean": round(float(np.mean([r["rouge1_f1"] for r in subset])), 4),
            "rouge1_f1_min": round(float(np.min([r["rouge1_f1"] for r in subset])), 4),
            "rouge1_f1_max": round(float(np.max([r["rouge1_f1"] for r in subset])), 4),
            "rouge2_f1_mean": round(float(np.mean([r["rouge2_f1"] for r in subset])), 4),
            "rougeL_f1_mean": round(float(np.mean([r["rougeL_f1"] for r in subset])), 4),
            "http_latency_mean_ms": round(float(np.mean(http_lats)), 3),
            "http_latency_median_ms": round(float(np.median(http_lats)), 3),
            "http_latency_p95_ms": round(float(np.percentile(http_lats, 95)), 3),
            "http_latency_max_ms": round(float(np.max(http_lats)), 3),
            "api_latency_mean_ms": round(float(np.mean(api_lats)), 3),
            "all_under_2s": all(r["under_2s_sla"] for r in subset),
            "all_sentences_3_to_5": all(3 <= r["sentence_count"] <= 5 for r in subset),
            "articles_meeting_035": sum(1 for r in subset if r["rouge1_f1"] >= ROUGE1_TARGET),
        }

    en_lead = summarize_group([r for r in rows if r["method"] == "lead_n" and r["language"] == "en"])
    en_tr = summarize_group([r for r in rows if r["method"] == "tfidf_textrank" and r["language"] == "en"])
    hi_lead = summarize_group([r for r in rows if r["method"] == "lead_n" and r["language"] == "hi"])
    hi_tr = summarize_group([r for r in rows if r["method"] == "tfidf_textrank" and r["language"] == "hi"])

    # Evaluate provided aiml_tech_tests.json through FastAPI endpoints
    tt_summary = client.get("/tech-tests/summary").json()
    with open(DATA_DIR / "aiml_tech_tests.json", "r", encoding="utf-8") as f:
        candidates = json.load(f)

    tt_api_lats = []
    tt_samples = []
    for cand in candidates:
        t0 = time.perf_counter()
        resp = client.post(f"/tech-tests/{cand['candidate_id']}/summary")
        ms = (time.perf_counter() - t0) * 1000.0
        assert resp.status_code == 200
        tt_api_lats.append(ms)
        if len(tt_samples) < 3:
            tt_samples.append({
                "candidate_id": cand["candidate_id"],
                "name": cand["name"],
                "pass": cand["pass"],
                "latency_ms": round(ms, 3),
                "summary": resp.json()["summary"],
            })

    # Write metric_table.csv (default tfidf_textrank rows + lead_n rows)
    csv_path = RESULTS_DIR / "metric_table.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Write metric_table.md
    md_lines = [
        "# Week 2 Evaluation Metric Table",
        "",
        "## Aggregate Comparison (Week 1 Baseline vs Week 2 FastAPI Engine)",
        "",
        "| Language | Engine | Articles | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | Mean HTTP Latency (ms) | p95 Latency (ms) | Max Latency (ms) | < 2s SLA | Target (>= 0.35) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|",
        f"| English (EN) | `lead_n` (W1 baseline) | {en_lead['count']} | {en_lead['rouge1_f1_mean']:.4f} | {en_lead['rouge2_f1_mean']:.4f} | {en_lead['rougeL_f1_mean']:.4f} | {en_lead['http_latency_mean_ms']:.2f} | {en_lead['http_latency_p95_ms']:.2f} | {en_lead['http_latency_max_ms']:.2f} | {'PASS' if en_lead['all_under_2s'] else 'FAIL'} | {'PASS' if en_lead['rouge1_f1_mean'] >= ROUGE1_TARGET else 'BELOW'} |",
        f"| English (EN) | **`tfidf_textrank` (W2)** | **{en_tr['count']}** | **{en_tr['rouge1_f1_mean']:.4f}** | **{en_tr['rouge2_f1_mean']:.4f}** | **{en_tr['rougeL_f1_mean']:.4f}** | **{en_tr['http_latency_mean_ms']:.2f}** | **{en_tr['http_latency_p95_ms']:.2f}** | **{en_tr['http_latency_max_ms']:.2f}** | **{'PASS' if en_tr['all_under_2s'] else 'FAIL'}** | **{'PASS' if en_tr['rouge1_f1_mean'] >= ROUGE1_TARGET else 'BELOW'}** |",
        f"| Hindi (HI) | `lead_n` (W1 baseline) | {hi_lead['count']} | {hi_lead['rouge1_f1_mean']:.4f} | {hi_lead['rouge2_f1_mean']:.4f} | {hi_lead['rougeL_f1_mean']:.4f} | {hi_lead['http_latency_mean_ms']:.2f} | {hi_lead['http_latency_p95_ms']:.2f} | {hi_lead['http_latency_max_ms']:.2f} | {'PASS' if hi_lead['all_under_2s'] else 'FAIL'} | {'PASS' if hi_lead['rouge1_f1_mean'] >= ROUGE1_TARGET else 'BELOW'} |",
        f"| Hindi (HI) | **`tfidf_textrank` (W2)** | **{hi_tr['count']}** | **{hi_tr['rouge1_f1_mean']:.4f}** | **{hi_tr['rouge2_f1_mean']:.4f}** | **{hi_tr['rougeL_f1_mean']:.4f}** | **{hi_tr['http_latency_mean_ms']:.2f}** | **{hi_tr['http_latency_p95_ms']:.2f}** | **{hi_tr['http_latency_max_ms']:.2f}** | **{'PASS' if hi_tr['all_under_2s'] else 'FAIL'}** | **{'PASS' if hi_tr['rouge1_f1_mean'] >= ROUGE1_TARGET else 'BELOW'}** |",
        "",
        "## Per-Article Results (`tfidf_textrank` — 20 English + 5 Hindi)",
        "",
        "| ID | Lang | Category | Sents | Compression | HTTP ms | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | < 2s |",
        "|---|:---:|---|:---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in [x for x in rows if x["method"] == "tfidf_textrank"]:
        md_lines.append(
            f"| {r['id']} | {r['language']} | {r['category']} | {r['sentence_count']} | {r['compression_ratio']:.2f} | {r['http_roundtrip_ms']:.2f} | {r['rouge1_f1']:.4f} | {r['rouge2_f1']:.4f} | {r['rougeL_f1']:.4f} | {'PASS' if r['under_2s_sla'] else 'FAIL'} |"
        )
    (RESULTS_DIR / "metric_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Finish working evidence log
    evidence_lines.extend([
        "-" * 92,
        f"ENGLISH (n=20) MEAN ROUGE-1 F1: {en_tr['rouge1_f1_mean']:.4f}  (target >= 0.35 -> {'PASS' if en_tr['rouge1_f1_mean'] >= 0.35 else 'FAIL'})",
        f"ENGLISH (n=20) MEAN / P95 / MAX HTTP LATENCY: {en_tr['http_latency_mean_ms']:.2f} ms / {en_tr['http_latency_p95_ms']:.2f} ms / {en_tr['http_latency_max_ms']:.2f} ms  (SLA < 2000 ms -> {'PASS' if en_tr['all_under_2s'] else 'FAIL'})",
        f"HINDI   (n=5)  MEAN ROUGE-1 F1: {hi_tr['rouge1_f1_mean']:.4f}  | MAX HTTP LATENCY: {hi_tr['http_latency_max_ms']:.2f} ms  (SLA -> {'PASS' if hi_tr['all_under_2s'] else 'FAIL'})",
        f"AIML_TECH_TESTS.JSON (n=20 candidates) MEAN / MAX API LATENCY: {np.mean(tt_api_lats):.2f} ms / {np.max(tt_api_lats):.2f} ms  (SLA -> {'PASS' if max(tt_api_lats) < 2000 else 'FAIL'})",
    ])
    (RESULTS_DIR / "latency_evidence.log").write_text("\n".join(evidence_lines) + "\n", encoding="utf-8")

    # Plot 1: ROUGE comparison & latency distribution
    en_tr_rows = [r for r in rows if r["method"] == "tfidf_textrank" and r["language"] == "en"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    metrics_labels = ["ROUGE-1", "ROUGE-2", "ROUGE-L"]
    lead_vals = [en_lead["rouge1_f1_mean"], en_lead["rouge2_f1_mean"], en_lead["rougeL_f1_mean"]]
    tr_vals = [en_tr["rouge1_f1_mean"], en_tr["rouge2_f1_mean"], en_tr["rougeL_f1_mean"]]
    x = np.arange(len(metrics_labels))
    w = 0.35
    axes[0].bar(x - w / 2, lead_vals, width=w, label="Lead-3 (W1)", color="#94a3b8")
    axes[0].bar(x + w / 2, tr_vals, width=w, label="TF-IDF+TextRank (W2)", color="#0f766e")
    axes[0].axhline(0.35, color="#e11d48", linestyle="--", linewidth=1.2, label="Target (0.35)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics_labels)
    axes[0].set_ylim(0, 0.65)
    axes[0].set_title("English ROUGE F1 (n=20)")
    axes[0].legend(fontsize=8)

    ids = [r["id"] for r in en_tr_rows]
    r1_vals = [r["rouge1_f1"] for r in en_tr_rows]
    bar_colors = ["#0f766e" if v >= 0.35 else "#f59e0b" for v in r1_vals]
    axes[1].bar(ids, r1_vals, color=bar_colors)
    axes[1].axhline(0.35, color="#e11d48", linestyle="--", linewidth=1.2)
    axes[1].set_title("Per-Article English ROUGE-1 F1")
    axes[1].tick_params(axis="x", rotation=75, labelsize=7)
    axes[1].set_ylim(0, 0.75)

    lats = [r["http_roundtrip_ms"] for r in en_tr_rows]
    axes[2].bar(ids, lats, color="#0284c7")
    axes[2].set_title(f"HTTP Round-Trip Latency (ms)\nMax={max(lats):.1f}ms vs 2000ms SLA")
    axes[2].tick_params(axis="x", rotation=75, labelsize=7)
    axes[2].set_ylabel("Latency (ms)")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "week2_rouge_and_latency.png", bbox_inches="tight")
    plt.close()

    # Plot 2: aiml_tech_tests.json API summary
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    skills = list(tt_summary["skill_means"].keys())
    vals = list(tt_summary["skill_means"].values())
    short_skills = [s.replace("_score", "").replace("_", "\n") for s in skills]
    axes[0].bar(short_skills, vals, color="#0f766e")
    axes[0].set_ylim(0, 100)
    axes[0].set_title("aiml_tech_tests.json Mean Skill Scores (n=20)")
    for i, v in enumerate(vals):
        axes[0].text(i, v + 1.5, f"{v:.1f}", ha="center", fontsize=8)

    tracks = tt_summary["track_distribution"]
    axes[1].bar(list(tracks.keys()), list(tracks.values()), color=["#0f766e", "#0284c7", "#94a3b8"])
    axes[1].set_title("Candidate Track Distribution (API /tech-tests/summary)")
    axes[1].set_ylabel("Candidates")
    for i, v in enumerate(tracks.values()):
        axes[1].text(i, v + 0.15, str(v), ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "tech_tests_api_summary.png", bbox_inches="tight")
    plt.close()

    report = {
        "project": "Sarvam AI Startup — Week 2: FastAPI Summarization API & Evaluation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "acceptance_criteria": {
            "latency_under_2s_en": en_tr["all_under_2s"],
            "latency_under_2s_hi": hi_tr["all_under_2s"],
            "rouge1_ge_035_en_20": en_tr["rouge1_f1_mean"] >= ROUGE1_TARGET,
            "sentences_3_to_5_en": en_tr["all_sentences_3_to_5"],
            "swagger_openapi_exported": (DOCS_DIR / "openapi.json").exists(),
        },
        "english_lead_n": en_lead,
        "english_tfidf_textrank": en_tr,
        "hindi_lead_n": hi_lead,
        "hindi_tfidf_textrank": hi_tr,
        "tech_tests_integration": {
            "summary_endpoint": tt_summary,
            "candidate_summary_latency_mean_ms": round(float(np.mean(tt_api_lats)), 3),
            "candidate_summary_latency_max_ms": round(float(np.max(tt_api_lats)), 3),
            "all_under_2s": max(tt_api_lats) < SLA_MS,
            "sample_summaries": tt_samples,
        },
        "sample_article_summary": {
            "id": "EN01",
            "title": corpus["english_articles"][0]["title"],
            "summary": client.post(
                "/summarize",
                json={"text": corpus["english_articles"][0]["article"], "language": "en"},
            ).json()["summary"],
        },
    }

    with open(RESULTS_DIR / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    with open(RESULTS_DIR / "latency_evidence.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "sla_ms": SLA_MS,
                "english_20_http_latency_ms": {
                    "mean": en_tr["http_latency_mean_ms"],
                    "median": en_tr["http_latency_median_ms"],
                    "p95": en_tr["http_latency_p95_ms"],
                    "max": en_tr["http_latency_max_ms"],
                    "all_passed": en_tr["all_under_2s"],
                },
                "hindi_5_http_latency_ms": {
                    "mean": hi_tr["http_latency_mean_ms"],
                    "max": hi_tr["http_latency_max_ms"],
                    "all_passed": hi_tr["all_under_2s"],
                },
                "tech_tests_20_latency_ms": {
                    "mean": report["tech_tests_integration"]["candidate_summary_latency_mean_ms"],
                    "max": report["tech_tests_integration"]["candidate_summary_latency_max_ms"],
                    "all_passed": report["tech_tests_integration"]["all_under_2s"],
                },
            },
            f,
            indent=2,
        )

    print("=== WEEK 2 EVALUATION COMPLETE ===")
    print(f"EN Lead-3 (W1 baseline)  -> ROUGE-1={en_lead['rouge1_f1_mean']:.4f} | ROUGE-2={en_lead['rouge2_f1_mean']:.4f} | ROUGE-L={en_lead['rougeL_f1_mean']:.4f}")
    print(f"EN TF-IDF+TextRank (W2)  -> ROUGE-1={en_tr['rouge1_f1_mean']:.4f} | ROUGE-2={en_tr['rouge2_f1_mean']:.4f} | ROUGE-L={en_tr['rougeL_f1_mean']:.4f} | Max HTTP={en_tr['http_latency_max_ms']:.2f}ms")
    print(f"EN Articles >= 0.35      -> {en_tr['articles_meeting_035']}/{en_tr['count']}")
    print(f"HI TF-IDF+TextRank (W2)  -> ROUGE-1={hi_tr['rouge1_f1_mean']:.4f} | Max HTTP={hi_tr['http_latency_max_ms']:.2f}ms")
    print(f"Tech Tests (20) API      -> Mean={report['tech_tests_integration']['candidate_summary_latency_mean_ms']:.2f}ms | Max={report['tech_tests_integration']['candidate_summary_latency_max_ms']:.2f}ms")
    print(f"Acceptance Criteria      -> {report['acceptance_criteria']}")


if __name__ == "__main__":
    with TestClient(app) as client:
        evaluate_corpus(client)
