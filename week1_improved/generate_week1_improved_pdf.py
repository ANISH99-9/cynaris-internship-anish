"""Generate exact 1-page executive summary PDF for Week 1 Improved."""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

BASE_DIR = Path(__file__).resolve().parent


def build_pdf() -> None:
    m = json.loads((BASE_DIR / "week1_improved_metrics.json").read_text(encoding="utf-8"))
    p, c, t, tt = m["p99_articles"], m["churn"], m["support_tickets"], m["tech_tests"]

    out_pdf = BASE_DIR / "Week1_Improved_1Page_Summary.pdf"
    doc = SimpleDocTemplate(
        str(out_pdf), pagesize=A4,
        leftMargin=11*mm, rightMargin=11*mm, topMargin=9*mm, bottomMargin=9*mm,
        title="Sample Language Labs — Week 1 Improved Summary",
    )

    teal = colors.HexColor("#0f766e")
    teal_l = colors.HexColor("#f0fdfa")
    slate = colors.HexColor("#1e293b")
    border = colors.HexColor("#cbd5e1")
    styles = getSampleStyleSheet()
    s_t = ParagraphStyle("T", parent=styles["Heading1"], fontSize=13.5, textColor=colors.white, leading=15.5)
    s_sub = ParagraphStyle("Sub", parent=styles["Normal"], fontSize=7.4, textColor=colors.HexColor("#ccfbf1"), leading=9.5)
    s_h = ParagraphStyle("H", parent=styles["Heading2"], fontSize=8.6, textColor=teal, spaceBefore=4.5, spaceAfter=1.8, leading=10)
    s_p = ParagraphStyle("P", parent=styles["Normal"], fontSize=7.1, textColor=slate, leading=9.0, spaceAfter=1.8)
    s_c = ParagraphStyle("C", parent=styles["Normal"], fontSize=6.4, textColor=slate, leading=7.7)
    s_cb = ParagraphStyle("CB", parent=s_c, fontName="Helvetica-Bold", textColor=colors.white)

    story = []
    hdr = Table(
        [[Paragraph("Sample Language Labs — Week 1 (Improved v2): Dataset Prep &amp; Baselines", s_t)],
         [Paragraph("AI / ML Internship · Candidate: Varaha · Updated for ALL 5 Official Portal Datasets · Seed: 42", s_sub)]],
        colWidths=[188*mm],
    )
    hdr.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), teal),
        ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (0, 0), 6), ("BOTTOMPADDING", (0, 1), (0, 1), 5),
        ("ROUNDEDCORNERS", [4, 4, 4, 4]),
    ]))
    story.append(hdr)
    story.append(Spacer(1, 2.5*mm))

    # 1. Brief + What Improved
    story.append(Paragraph("1. Project Brief &amp; What Improved in v2", s_h))
    story.append(Paragraph(
        "<b>Brief (restated):</b> Sample Language Labs (Bengaluru, regional-language NLP) needs a REST text summarization API "
        "condensing long articles into <b>3–5 sentence summaries</b> supporting <b>English and Hindi</b>, packaged with Swagger docs and GitHub code. "
        "<b>What changed in v2:</b> Added the 2 newly published official files — <font name='Courier'>p99_test_articles.csv</font> (20 EN+HI articles, A01–A20) "
        "and <font name='Courier'>p99_data_dictionary.md</font> — performed template &amp; data-quality audits, added Lead-2/3/4 ROUGE baselines, "
        "and logged SHA-256 dataset hashes for strict reproducibility.",
        s_p,
    ))

    # 2. Complete 5-File Inventory
    story.append(Paragraph("2. Complete Inventory of All 5 Official Data Packs", s_h))
    inv = [
        [Paragraph(h, s_cb) for h in ["Dataset (SHA-256)", "Size", "Nulls / Quality", "Key Statistics", "Role"]],
        [
            Paragraph(f"<b>p99_test_articles.csv</b> (NEW)<br/><font size='5.6'>sha256:{p['sha256']}</font>", s_c),
            Paragraph(f"{p['rows']}x{p['columns']}", s_c),
            Paragraph(f"{p['missing']} nulls, {p['duplicate_ids']} dup IDs", s_c),
            Paragraph(f"10 EN (8 sents) + 10 HI (7 sents); refs=2 sents. EN {p['en_avg_article_words']}w->{p['en_avg_ref_words']}w; HI {p['hi_avg_article_words']}w->{p['hi_avg_ref_words']}w. Costs Rs {int(p['cost_crore_range'][0])}–{int(p['cost_crore_range'][1])} Cr.", s_c),
            Paragraph("Official Week 2 ROUGE eval &amp; Lead-k baseline", s_c),
        ],
        [
            Paragraph(f"<b>p99_data_dictionary.md</b> (NEW)<br/><font size='5.6'>sha256:{m['p99_data_dictionary_sha256']}</font>", s_c),
            Paragraph("1 file", s_c),
            Paragraph("UTF-8 valid", s_c),
            Paragraph("Documents synthetic seeded municipal corpus mapping to brief question.", s_c),
            Paragraph("Schema &amp; provenance reference", s_c),
        ],
        [
            Paragraph(f"<b>aiml_user_churn.csv</b><br/><font size='5.6'>sha256:{c['sha256']}</font>", s_c),
            Paragraph(f"{c['rows']}x{c['columns']}", s_c),
            Paragraph(f"{c['missing']} nulls, {c['duplicates']} dupes", s_c),
            Paragraph(f"Churned: {c['churned_count']}/50 ({c['churn_rate']*100:.1f}%). Support tickets mean: {c['tickets_mean_churned']} (churn) vs {c['tickets_mean_retained']} (retained).", s_c),
            Paragraph("LogReg &amp; Decision Tree churn baselines", s_c),
        ],
        [
            Paragraph(f"<b>aiml_support_tickets.csv</b><br/><font size='5.6'>sha256:{t['sha256']}</font>", s_c),
            Paragraph(f"{t['rows']}x{t['columns']}", s_c),
            Paragraph(f"<b>{t['null_satisfaction_count']} literal NULL</b> (all unresolved)", s_c),
            Paragraph(f"Resolved: {t['resolved_rate']*100:.1f}%, mean {t['mean_resolution_hours']}h. <b>{t['tickets_from_churned_users']}/30</b> tickets belong to churned users.", s_c),
            Paragraph("Null-audit (MNAR) &amp; cross-table join EDA", s_c),
        ],
        [
            Paragraph(f"<b>aiml_tech_tests.json</b><br/><font size='5.6'>sha256:{tt['sha256']}</font>", s_c),
            Paragraph(f"{tt['rows']}x{tt['columns']}", s_c),
            Paragraph(f"<b>{tt['null_recommended_track']} null</b> tracks (all failed)", s_c),
            Paragraph(f"Pass: {tt['pass_count']}/20 ({tt['pass_rate']*100:.1f}%). Tracks: ml_eng={tt['track_distribution']['ml_engineer']}, analyst={tt['track_distribution']['data_analyst']}, none={tt['track_distribution']['not_assigned']}.", s_c),
            Paragraph("Leakage-free skill-only pass baseline", s_c),
        ],
    ]
    inv_t = Table(inv, colWidths=[41*mm, 13*mm, 29*mm, 69*mm, 36*mm], repeatRows=1)
    inv_t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), teal),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, teal_l]),
        ("GRID", (0, 0), (-1, -1), 0.35, border),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5), ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
        ("TOPPADDING", (0, 0), (-1, -1), 3.0), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
    ]))
    story.append(inv_t)

    # 3. Preprocessing & Reproducibility
    story.append(Paragraph("3. Preprocessing &amp; Reproducibility Methodology", s_h))
    story.append(Paragraph(
        "• <b>Null Handling &amp; Encoding:</b> Literal <font name='Courier'>NULL</font> strings in <font name='Courier'>aiml_support_tickets.csv</font> parsed as NaN, flagged with <font name='Courier'>satisfaction_missing_flag</font>, and median-imputed (3.0) for numeric summaries. Null <font name='Courier'>recommended_track</font> mapped to <font name='Courier'>not_assigned</font>. Categoricals encoded via binary, ordinal (<font name='Courier'>priority</font> 1–4), and <font name='Courier'>OneHotEncoder</font>; numerics normalized with <font name='Courier'>StandardScaler</font> strictly inside scikit-learn <font name='Courier'>Pipeline</font>s.<br/>"
        "• <b>Text Normalization:</b> Whitespace cleanup on <font name='Courier'>p99_test_articles.csv</font>, Unicode-aware regex tokenizer handling both English &amp; Devanagari Hindi (<font name='Courier'>U+0900–U+097F</font>), and sentence splitter supporting <font name='Courier'>.</font>, <font name='Courier'>!</font>, <font name='Courier'>?</font>, and Hindi danda <font name='Courier'>।</font>.<br/>"
        "• <b>Validation &amp; Leakage Control:</b> Fixed <font name='Courier'>RANDOM_SEED = 42</font>, stratified 70/30 hold-out (<font name='Courier'>n=15</font>) + 5-fold StratifiedKFold CV; tech-test models exclude <font name='Courier'>overall_percentile</font> proxy.",
        s_p,
    ))

    # 4. Baseline Results Table
    story.append(Paragraph("4. Baseline Model Results (Tabular + Official p99_test_articles.csv)", s_h))
    lb = p["lead_baselines"]
    lr, dt = c["models"]["LogisticRegression"], c["models"]["DecisionTree"]
    res = [
        [Paragraph(h, s_cb) for h in ["Dataset / Task", "Baseline", "EN / Primary Metric", "HI / Secondary", "Combined / Notes"]],
        [Paragraph("p99_test_articles (n=20)", s_c), Paragraph("Lead-2 (2 sents)", s_c), Paragraph(f"EN R1: <b>{lb['lead_2']['en']['rouge1_f1']:.4f}</b> (R2 {lb['lead_2']['en']['rouge2_f1']:.4f})", s_c), Paragraph(f"HI R1: <b>{lb['lead_2']['hi']['rouge1_f1']:.4f}</b>", s_c), Paragraph(f"ALL R1: <b>{lb['lead_2']['all']['rouge1_f1']:.4f}</b> (matches 2-sent ref)", s_c)],
        [Paragraph("p99_test_articles (n=20)", s_c), Paragraph("Lead-3 (3 sents)", s_c), Paragraph(f"EN R1: <b>{lb['lead_3']['en']['rouge1_f1']:.4f}</b> (R2 {lb['lead_3']['en']['rouge2_f1']:.4f})", s_c), Paragraph(f"HI R1: <b>{lb['lead_3']['hi']['rouge1_f1']:.4f}</b>", s_c), Paragraph(f"ALL R1: <b>{lb['lead_3']['all']['rouge1_f1']:.4f}</b> (brief min=3 sents)", s_c)],
        [Paragraph("p99_test_articles (n=20)", s_c), Paragraph("Lead-4 (4 sents)", s_c), Paragraph(f"EN R1: <b>{lb['lead_4']['en']['rouge1_f1']:.4f}</b> (R2 {lb['lead_4']['en']['rouge2_f1']:.4f})", s_c), Paragraph(f"HI R1: <b>{lb['lead_4']['hi']['rouge1_f1']:.4f}</b>", s_c), Paragraph(f"ALL R1: <b>{lb['lead_4']['all']['rouge1_f1']:.4f}</b> (3–5 sent range)", s_c)],
        [Paragraph("aiml_user_churn (n=50)", s_c), Paragraph("LogReg / Decision Tree", s_c), Paragraph(f"LR Test: <b>{lr['test_accuracy']*100:.1f}%</b> | CV5: <b>{lr['cv5_accuracy_mean']*100:.1f}%</b>", s_c), Paragraph(f"DT Test: <b>{dt['test_accuracy']*100:.1f}%</b> | CV5: <b>{dt['cv5_accuracy_mean']*100:.1f}%</b>", s_c), Paragraph(f"LR AUC={lr['test_roc_auc']:.2f}; small n=50", s_c)],
        [Paragraph("aiml_tech_tests (n=20)", s_c), Paragraph("LogReg / DT (skills only)", s_c), Paragraph(f"LR CV5: <b>{tt['models_cv5']['LogisticRegression']['cv5_accuracy_mean']*100:.1f}%</b>", s_c), Paragraph(f"DT CV5: <b>{tt['models_cv5']['DecisionTree']['cv5_accuracy_mean']*100:.1f}%</b>", s_c), Paragraph("Zero-leakage raw skill baseline", s_c)],
    ]
    res_t = Table(res, colWidths=[34*mm, 31*mm, 41*mm, 38*mm, 44*mm], repeatRows=1)
    res_t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), teal),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, teal_l]),
        ("GRID", (0, 0), (-1, -1), 0.35, border),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5), ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
        ("TOPPADDING", (0, 0), (-1, -1), 2.8), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
    ]))
    story.append(res_t)

    # 5. Acceptance Criteria Mapping
    story.append(Paragraph("5. Acceptance Criteria Mapped to 4-Week Roadmap (Task 3)", s_h))
    mp = [
        [Paragraph(h, s_cb) for h in ["#", "Criterion", "Week", "Deliverable &amp; Verification"]],
        [Paragraph("1", s_c), Paragraph("Dataset prep + baseline &amp; 1-page summary", s_c), Paragraph("<b>Week 1</b>", s_c), Paragraph("All 5 official packs audited, cleaned, baselined &amp; documented here.", s_c)],
        [Paragraph("2", s_c), Paragraph("API returns summaries under 2 seconds", s_c), Paragraph("<b>Week 2</b>", s_c), Paragraph("FastAPI /summarize benchmarked on A01–A20 (&lt;2000ms SLA) + log.", s_c)],
        [Paragraph("3", s_c), Paragraph("ROUGE-1 &gt;= 0.35 on 20 test articles", s_c), Paragraph("<b>Week 2</b>", s_c), Paragraph("Evaluated on official p99_test_articles.csv (10 EN + 10 HI) + stress test.", s_c)],
        [Paragraph("4", s_c), Paragraph("Swagger docs live + code on GitHub", s_c), Paragraph("<b>Wks 3–4</b>", s_c), Paragraph("Local /docs + OpenAPI exported now; cloud deploy &amp; final report in W3–4.", s_c)],
    ]
    mp_t = Table(mp, colWidths=[8*mm, 64*mm, 18*mm, 98*mm], repeatRows=1)
    mp_t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), slate),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("GRID", (0, 0), (-1, -1), 0.35, border),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5), ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    story.append(mp_t)

    # 6. Key Data Caveats & Replication
    story.append(Paragraph("6. Important Data-Quality Findings, Limits &amp; Replication", s_h))
    story.append(Paragraph(
        "• <b>Template Structure in p99_test_articles.csv:</b> All 20 official articles follow a single municipal-council template (3 cities: Nandpur, Kesarganj, Devnagar; EN=8 sents, HI=7 sents; refs=2 sents). High ROUGE on this pack alone can overestimate real-world generalization — so Week 2 Improved also stress-tests on 20 diverse non-templated articles.<br/>"
        "• <b>Reference vs Brief Length:</b> Official reference summaries are 2 sentences while the brief asks for 3–5 sentence outputs; Lead-2/3/4 comparison documents this precision-recall trade-off transparently.<br/>"
        "• <b>Replicate in 2 commands:</b> <font name='Courier'>pip install -r requirements.txt</font> &nbsp;&rarr;&nbsp; <font name='Courier'>python week1_improved_eda_and_baseline.py</font> &nbsp;|&nbsp; Outputs: <font name='Courier'>data/cleaned/</font>, <font name='Courier'>plots/*.png</font>, <font name='Courier'>week1_improved_metrics.json</font>.",
        s_p,
    ))

    story.append(Spacer(1, 2*mm))
    story.append(HRFlowable(width="100%", thickness=0.6, color=border))
    story.append(Paragraph(
        "<font size='6.2' color='#64748b'>Generated reproducibly from week1_improved_metrics.json · Sample Language Labs AI/ML Internship · Week 1 Improved (v2)</font>",
        ParagraphStyle("Ft", parent=styles["Normal"], alignment=1, spaceBefore=2),
    ))
    doc.build(story)
    print(f"Generated {out_pdf}")


if __name__ == "__main__":
    build_pdf()
