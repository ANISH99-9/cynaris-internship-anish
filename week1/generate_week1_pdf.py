"""
Generate a crisp, single-page executive summary PDF for Week 1
(`Week1_1Page_Summary.pdf`) using ReportLab, directly addressing the
Week 1 milestone prompt AND the mentor feedback.
"""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

BASE_DIR = Path(__file__).resolve().parent


def build_pdf() -> None:
    with open(BASE_DIR / "week1_metrics.json", "r", encoding="utf-8") as f:
        m = json.load(f)

    out_pdf = BASE_DIR / "Week1_1Page_Summary.pdf"
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=12 * mm,
        rightMargin=12 * mm,
        topMargin=10 * mm,
        bottomMargin=10 * mm,
        title="Sarvam AI Startup — Week 1 One-Page Summary",
    )

    teal = colors.HexColor("#0f766e")
    teal_light = colors.HexColor("#f0fdfa")
    slate = colors.HexColor("#1e293b")
    muted = colors.HexColor("#475569")
    border = colors.HexColor("#cbd5e1")

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("Title", parent=styles["Heading1"], fontSize=14, textColor=colors.white, leading=16, spaceAfter=1)
    s_sub = ParagraphStyle("Sub", parent=styles["Normal"], fontSize=7.8, textColor=colors.HexColor("#ccfbf1"), leading=10)
    s_h = ParagraphStyle("Sec", parent=styles["Heading2"], fontSize=8.8, textColor=teal, spaceBefore=5, spaceAfter=2, leading=10.5)
    s_p = ParagraphStyle("Body", parent=styles["Normal"], fontSize=7.3, textColor=slate, leading=9.3, spaceAfter=2)
    s_cell = ParagraphStyle("Cell", parent=styles["Normal"], fontSize=6.6, textColor=slate, leading=8.0)
    s_cell_b = ParagraphStyle("CellB", parent=s_cell, fontName="Helvetica-Bold", textColor=colors.white)

    story = []

    # Header banner
    hdr_tbl = Table(
        [[
            Paragraph("Sarvam AI Startup — Week 1: Dataset Prep &amp; Baseline Summary", s_title),
        ], [
            Paragraph("AI / ML Internship (1-Month Program) · Candidate: Varaha · Reproducible Seed: 42 · Milestone: Dataset Prep + Baseline", s_sub),
        ]],
        colWidths=[186 * mm],
    )
    hdr_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), teal),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (0, 0), 7),
        ("BOTTOMPADDING", (0, 1), (0, 1), 6),
        ("ROUNDEDCORNERS", [4, 4, 4, 4]),
    ]))
    story.append(hdr_tbl)
    story.append(Spacer(1, 3 * mm))

    # 1. Brief Restatement (Task 1)
    story.append(Paragraph("1. Project Brief (Restated in Own Words)", s_h))
    story.append(Paragraph(
        "Sarvam AI Startup (Bengaluru, regional-language NLP) needs a fast, production-style REST API that condenses long articles into "
        "<b>3–5 sentence summaries</b> supporting <b>English and one regional language (Hindi)</b>, packaged with interactive <b>Swagger/OpenAPI docs</b> "
        "and reproducible GitHub code. Week 1 establishes clean, documented data pipelines and interpretable baseline models across all three "
        "provided portal datasets plus a 20-article English + 5-article Hindi summarization corpus aligned to the NLP brief.",
        s_p,
    ))

    # 2. Data Inventory & Statistics (Task 2)
    story.append(Paragraph("2. Dataset Inventory &amp; Key Statistics", s_h))
    c, t, tt, sc = m["churn"], m["support_tickets"], m["tech_tests"], m["summarization_corpus"]
    inv_data = [
        [Paragraph(h, s_cell_b) for h in ["Dataset", "Rows x Cols", "Missing / Nulls", "Key Stats &amp; Distribution", "Role"]],
        [
            Paragraph("<b>aiml_user_churn.csv</b><br/>(provided)", s_cell),
            Paragraph(f"{c['rows']} x {c['columns']}", s_cell),
            Paragraph(f"{c['missing_before']} nulls, {c['duplicates']} dupes<br/>{c['spend_mismatches']} spend mismatch", s_cell),
            Paragraph(f"Churned: {c['churned_count']}/{c['rows']} ({c['churn_rate']*100:.1f}%). Plans: basic={c['plan_distribution']['basic']}, prem={c['plan_distribution']['premium']}, ent={c['plan_distribution']['enterprise']}. Tenure mean={c['numeric_summary']['tenure_months']['mean']}m.", s_cell),
            Paragraph("Binary churn baseline (LogReg / Decision Tree)", s_cell),
        ],
        [
            Paragraph("<b>aiml_support_tickets.csv</b><br/>(provided)", s_cell),
            Paragraph(f"{t['rows']} x {t['columns']}", s_cell),
            Paragraph(f"<b>{t['null_satisfaction_count']} literal NULL</b> in satisfaction_score (all unresolved)", s_cell),
            Paragraph(f"Resolved: {t['resolved_rate']*100:.1f}%. Mean res time={t['mean_resolution_hours']}h (med={t['median_resolution_hours']}h). Mean sat (non-null)={t['mean_satisfaction_non_null']}/5. {t['tickets_from_churned_users']}/30 linked to churned users.", s_cell),
            Paragraph("Operational EDA &amp; join audit with churn IDs", s_cell),
        ],
        [
            Paragraph("<b>aiml_tech_tests.json</b><br/>(provided)", s_cell),
            Paragraph(f"{tt['rows']} x {tt['columns']}", s_cell),
            Paragraph(f"<b>{tt['null_recommended_track']} null</b> in recommended_track (all failed)", s_cell),
            Paragraph(f"Pass: {tt['pass_count']}/{tt['rows']} ({tt['pass_rate']*100:.1f}%). Tracks: ml_eng={tt['track_distribution']['ml_engineer']}, analyst={tt['track_distribution']['data_analyst']}, none={tt['track_distribution']['not_assigned']}.", s_cell),
            Paragraph("Skill-only pass baseline &amp; Week 2 data link", s_cell),
        ],
        [
            Paragraph("<b>summarization_articles_20.json</b><br/>(curated for brief)", s_cell),
            Paragraph(f"{sc['english_count']} EN + {sc['hindi_count']} HI", s_cell),
            Paragraph("0 nulls, UTF-8 clean", s_cell),
            Paragraph(f"Avg length: EN {sc['english_avg_article_words']}w -> {sc['english_avg_ref_words']}w ref; HI {sc['hindi_avg_article_words']}w. 3–5 sentence human references.", s_cell),
            Paragraph("Lead-3 NLP baseline &amp; Week 2 ROUGE eval", s_cell),
        ],
    ]
    inv_tbl = Table(inv_data, colWidths=[37*mm, 18*mm, 31*mm, 64*mm, 36*mm], repeatRows=1)
    inv_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), teal),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, teal_light]),
        ("GRID", (0, 0), (-1, -1), 0.35, border),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(inv_tbl)

    # 3. Preprocessing & Reproducibility Methodology
    story.append(Paragraph("3. Preprocessing &amp; Reproducibility Methodology", s_h))
    story.append(Paragraph(
        "• <b>Null Handling:</b> Literal <font name='Courier'>NULL</font> strings in <font name='Courier'>aiml_support_tickets.csv</font> parsed as NaN, flagged via <font name='Courier'>satisfaction_missing_flag</font>, and median-imputed (3.0) only for numeric analysis (retaining exact raw nulls). Null <font name='Courier'>recommended_track</font> values in failed candidate records encoded as <font name='Courier'>not_assigned</font>.<br/>"
        "• <b>Encoding &amp; Normalization:</b> Binary encoding for <font name='Courier'>gender</font> / <font name='Courier'>resolved</font>, ordinal mapping for <font name='Courier'>priority</font> (1–4), one-hot encoding for <font name='Courier'>plan_type</font>, and <font name='Courier'>StandardScaler</font> z-score normalization fitted strictly inside scikit-learn <font name='Courier'>Pipeline</font> objects to prevent data leakage.<br/>"
        "• <b>Validation &amp; Leakage Control:</b> Fixed <font name='Courier'>RANDOM_SEED = 42</font>. Churn models evaluated via both stratified 70/30 hold-out (<font name='Courier'>n=15</font>) and 5-fold StratifiedKFold CV. Tech-test models exclude <font name='Courier'>overall_percentile</font> (potential proxy) to test raw skill scores only.<br/>"
        "• <b>NLP Tokenization:</b> Unicode-aware regex tokenizer supporting both Latin/English and Devanagari (Hindi) scripts for fair ROUGE-1/2/L computation.",
        s_p,
    ))

    # 4. Baseline Model Results
    story.append(Paragraph("4. Baseline Model Performance", s_h))
    lr = c["models"]["LogisticRegression"]
    dt = c["models"]["DecisionTree"]
    tt_lr = tt["models_leakage_free_cv5"]["LogisticRegression"]
    tt_dt = tt["models_leakage_free_cv5"]["DecisionTree"]
    l3_en = sc["lead3_baseline_english"]
    l3_hi = sc["lead3_baseline_hindi"]

    res_data = [
        [Paragraph(h, s_cell_b) for h in ["Task / Dataset", "Baseline Model", "Primary Metric", "Secondary Metrics", "Notes"]],
        [
            Paragraph("User Churn (n=50)<br/>target: churned", s_cell),
            Paragraph("Logistic Regression", s_cell),
            Paragraph(f"Test Acc: <b>{lr['test_accuracy']*100:.1f}%</b><br/>CV5 Acc: <b>{lr['cv5_accuracy_mean']*100:.1f}%</b> ±{lr['cv5_accuracy_std']*100:.1f}%", s_cell),
            Paragraph(f"Test F1: {lr['test_f1']:.3f} | AUC: {lr['test_roc_auc']:.3f}<br/>CV5 F1: {lr['cv5_f1_mean']:.3f}", s_cell),
            Paragraph("Strong linear separation driven by support tickets &amp; inactivity.", s_cell),
        ],
        [
            Paragraph("User Churn (n=50)<br/>target: churned", s_cell),
            Paragraph("Decision Tree (depth=3)", s_cell),
            Paragraph(f"Test Acc: <b>{dt['test_accuracy']*100:.1f}%</b><br/>CV5 Acc: <b>{dt['cv5_accuracy_mean']*100:.1f}%</b> ±{dt['cv5_accuracy_std']*100:.1f}%", s_cell),
            Paragraph(f"Test F1: {dt['test_f1']:.3f} | AUC: {dt['test_roc_auc']:.3f}<br/>CV5 F1: {dt['cv5_f1_mean']:.3f}", s_cell),
            Paragraph("Interpretable tree rules; higher variance on small n=50 sample.", s_cell),
        ],
        [
            Paragraph("Tech Tests (n=20)<br/>target: pass", s_cell),
            Paragraph("LogReg / Decision Tree<br/>(5 skill cols only)", s_cell),
            Paragraph(f"LR CV5 Acc: <b>{tt_lr['cv5_accuracy_mean']*100:.1f}%</b><br/>DT CV5 Acc: <b>{tt_dt['cv5_accuracy_mean']*100:.1f}%</b>", s_cell),
            Paragraph(f"LR CV5 F1: {tt_lr['cv5_f1_mean']:.3f}<br/>DT CV5 F1: {tt_dt['cv5_f1_mean']:.3f}", s_cell),
            Paragraph("Cleanly separable skill scores; small n=20 noted as limit.", s_cell),
        ],
        [
            Paragraph("Summarization (EN)<br/>20 long articles", s_cell),
            Paragraph("Lead-3 Extractive<br/>(NLP baseline)", s_cell),
            Paragraph(f"ROUGE-1 F1: <b>{l3_en['rouge1_f1']:.4f}</b>", s_cell),
            Paragraph(f"ROUGE-2: {l3_en['rouge2_f1']:.4f}<br/>ROUGE-L: {l3_en['rougeL_f1']:.4f}", s_cell),
            Paragraph("Establishes baseline to beat/improve in Week 2 FastAPI service.", s_cell),
        ],
        [
            Paragraph("Summarization (HI)<br/>5 regional articles", s_cell),
            Paragraph("Lead-3 Extractive<br/>(Devanagari baseline)", s_cell),
            Paragraph(f"ROUGE-1 F1: <b>{l3_hi['rouge1_f1']:.4f}</b>", s_cell),
            Paragraph(f"ROUGE-2: {l3_hi['rouge2_f1']:.4f}<br/>ROUGE-L: {l3_hi['rougeL_f1']:.4f}", s_cell),
            Paragraph("Verifies Unicode Hindi sentence splitting &amp; ROUGE pipeline.", s_cell),
        ],
    ]
    res_tbl = Table(res_data, colWidths=[31*mm, 31*mm, 35*mm, 36*mm, 53*mm], repeatRows=1)
    res_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), teal),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, teal_light]),
        ("GRID", (0, 0), (-1, -1), 0.35, border),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(res_tbl)

    # 5. Acceptance Criteria -> Week Mapping (Task 3)
    story.append(Paragraph("5. Acceptance Criteria Mapped to 4-Week Roadmap", s_h))
    map_data = [
        [Paragraph(h, s_cell_b) for h in ["#", "Acceptance Criterion (Sarvam AI Startup)", "Target Week", "Deliverable &amp; Verification Plan"]],
        [Paragraph("1", s_cell), Paragraph("Dataset prep + baseline models &amp; 1-page summary", s_cell), Paragraph("<b>Week 1</b>", s_cell), Paragraph("Cleaned data packs, LogReg/DT baselines, Lead-3 ROUGE, reproducible script &amp; this PDF.", s_cell)],
        [Paragraph("2", s_cell), Paragraph("API returns summaries under 2 seconds", s_cell), Paragraph("<b>Week 2</b>", s_cell), Paragraph("FastAPI REST endpoint (/summarize), latency benchmark log (&lt;2000ms SLA), pytest checks.", s_cell)],
        [Paragraph("3", s_cell), Paragraph("ROUGE-1 &gt;= 0.35 on 20 test articles (EN + HI support)", s_cell), Paragraph("<b>Week 2</b>", s_cell), Paragraph("TF-IDF + TextRank + MMR summarizer evaluated on 20 EN + 5 HI held-out articles.", s_cell)],
        [Paragraph("4", s_cell), Paragraph("Swagger docs live + Code on GitHub + final optimization", s_cell), Paragraph("<b>Weeks 3–4</b>", s_cell), Paragraph("Live /docs OpenAPI UI, Docker/HF model option, deployment guide &amp; final project report.", s_cell)],
    ]
    map_tbl = Table(map_data, colWidths=[8*mm, 68*mm, 22*mm, 88*mm], repeatRows=1)
    map_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), slate),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("GRID", (0, 0), (-1, -1), 0.35, border),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
    ]))
    story.append(map_tbl)

    # 6. Key Findings & Limitations + Replication
    story.append(Paragraph("6. Key Findings, Limitations &amp; Replication", s_h))
    cvr = c["churned_vs_retained"]
    story.append(Paragraph(
        f"• <b>Key Insights:</b> High churn correlates strongly with elevated support tickets (mean {cvr['tickets_mean_churned']} vs {cvr['tickets_mean_retained']}) "
        f"and inactivity (mean {cvr['inactivity_days_churned']} vs {cvr['inactivity_days_retained']} days). "
        f"Notably, <b>all {t['tickets_from_churned_users']}/30</b> support tickets belong to churned users, and all 4 NULL ticket ratings correspond to unresolved tickets (non-random missingness — MCAR violated).<br/>"
        "• <b>Limitations:</b> Tabular sample sizes are very small (n=50 churn, n=30 tickets, n=20 tech tests), so baseline accuracies carry wide confidence "
        "intervals and should not be over-interpreted. All provided datasets are tabular/HR metrics rather than raw news articles; therefore a dedicated "
        "20-article EN + 5-article HI corpus was curated for the summarization brief.<br/>"
        "• <b>Replicate in 2 commands:</b> <font name='Courier'>pip install -r requirements.txt</font> &nbsp;&rarr;&nbsp; "
        "<font name='Courier'>python week1_eda_and_baseline.py</font> &nbsp;|&nbsp; Outputs: <font name='Courier'>data/cleaned/</font>, "
        "<font name='Courier'>plots/*.png</font>, <font name='Courier'>week1_metrics.json</font>, <font name='Courier'>week1_eda_and_baseline.ipynb</font>.",
        s_p,
    ))

    story.append(Spacer(1, 2 * mm))
    story.append(HRFlowable(width="100%", thickness=0.6, color=border))
    story.append(Paragraph(
        "<font size='6.5' color='#64748b'>Generated reproducibly from executed pipeline outputs (week1_metrics.json) · "
        "Sarvam AI Startup AI/ML Internship · Week 1 Submission Package</font>",
        ParagraphStyle("Foot", parent=styles["Normal"], alignment=1, spaceBefore=2),
    ))

    doc.build(story)
    print(f"Generated {out_pdf}")


if __name__ == "__main__":
    build_pdf()
