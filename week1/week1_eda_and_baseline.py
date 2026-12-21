"""
Week 1: Dataset Preparation, Cleaning, EDA & Baseline Models
Sarvam AI Startup — AI/ML Internship (1-Month Program)

Reproducible end-to-end script (RANDOM_SEED = 42) covering:
  1. Inventory & data-quality audit of all 3 provided portal datasets:
       - aiml_user_churn.csv      (50 rows, 11 cols)
       - aiml_support_tickets.csv (30 rows, 10 cols, 4 literal 'NULL' ratings)
       - aiml_tech_tests.json     (20 rows, 11 cols, 6 null recommended_track)
  2. Cleaning, null imputation, categorical encoding & StandardScaler normalization
  3. Baseline classifiers (Logistic Regression & Decision Tree) on:
       - aiml_user_churn.csv (target: churned)
       - aiml_tech_tests.json (target: pass; leakage-free skill scores only)
  4. Curated summarization corpus audit & Lead-3 baseline ROUGE evaluation on:
       - 20 English long-form articles + 5 Hindi regional-language articles
  5. Export of cleaned datasets, plots, and machine-readable metrics JSON.

Usage:
    python week1_eda_and_baseline.py
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CLEAN_DIR = DATA_DIR / "cleaned"
PLOTS_DIR = BASE_DIR / "plots"
CLEAN_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"font.size": 10, "figure.dpi": 150})


# ---------------------------------------------------------------------------
# Minimal Unicode-aware ROUGE helper (supports English + Devanagari Hindi)
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[\u0900-\u097F]+|[A-Za-z0-9]+", re.UNICODE)
_SENT_RE = re.compile(r"(?<=[.!?।])\s+")


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENT_RE.split(text.strip()) if s.strip()]


def _ngram_counts(tokens: List[str], n: int) -> Dict[Tuple[str, ...], int]:
    counts: Dict[Tuple[str, ...], int] = {}
    for i in range(len(tokens) - n + 1):
        ng = tuple(tokens[i : i + n])
        counts[ng] = counts.get(ng, 0) + 1
    return counts


def _lcs_len(a: List[str], b: List[str]) -> int:
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return 0
    prev = [0] * (n + 1)
    for tok_a in a:
        curr = [0] * (n + 1)
        for j, tok_b in enumerate(b, 1):
            if tok_a == tok_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    return prev[n]


def rouge_scores(candidate: str, reference: str) -> Dict[str, float]:
    cand_toks = tokenize(candidate)
    ref_toks = tokenize(reference)
    out: Dict[str, float] = {}
    for n in (1, 2):
        c_ng = _ngram_counts(cand_toks, n)
        r_ng = _ngram_counts(ref_toks, n)
        overlap = sum(min(c_ng.get(k, 0), v) for k, v in r_ng.items())
        c_total = sum(c_ng.values())
        r_total = sum(r_ng.values())
        prec = overlap / c_total if c_total else 0.0
        rec = overlap / r_total if r_total else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        out[f"rouge{n}_f1"] = round(f1, 4)
    lcs = _lcs_len(cand_toks, ref_toks)
    lp = lcs / len(cand_toks) if cand_toks else 0.0
    lr = lcs / len(ref_toks) if ref_toks else 0.0
    out["rougeL_f1"] = round((2 * lp * lr / (lp + lr)) if (lp + lr) else 0.0, 4)
    return out


# ---------------------------------------------------------------------------
# 1. Process aiml_user_churn.csv
# ---------------------------------------------------------------------------
def process_churn() -> Dict:
    raw_path = DATA_DIR / "aiml_user_churn.csv"
    df = pd.read_csv(raw_path)
    missing_before = int(df.isna().sum().sum())
    duplicates = int(df.duplicated().sum())

    raw_cols = int(df.shape[1])
    # Validate spend consistency (total_spend == tenure_months * monthly_charge)
    df["spend_mismatch"] = (
        df["total_spend"] != (df["tenure_months"] * df["monthly_charge"])
    ).astype(int)
    mismatch_count = int(df["spend_mismatch"].sum())

    # Clean, encode categoricals, and normalize numeric columns for modeling artifact
    df_clean = df.drop(columns=["spend_mismatch"]).copy()
    df_clean["gender_encoded"] = df_clean["gender"].map({"F": 0, "M": 1})
    df_clean = pd.get_dummies(
        df_clean, columns=["plan_type"], prefix="plan", dtype=int
    )
    numeric_cols = [
        "age",
        "tenure_months",
        "monthly_charge",
        "total_spend",
        "login_frequency_monthly",
        "support_tickets_raised",
        "last_login_days_ago",
    ]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df_clean[numeric_cols])
    for idx, col in enumerate(numeric_cols):
        df_clean[f"{col}_z"] = np.round(scaled[:, idx], 4)

    df_clean.to_csv(CLEAN_DIR / "aiml_user_churn_cleaned.csv", index=False)

    # Train/test split + 5-fold stratified CV baselines (inside Pipeline to avoid leakage)
    feature_cols = numeric_cols + ["gender", "plan_type"]
    X = df[feature_cols]
    y = df["churned"].astype(int)

    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), ["gender", "plan_type"]),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_SEED
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    models = {
        "LogisticRegression": LogisticRegression(random_state=RANDOM_SEED, max_iter=1000),
        "DecisionTree": DecisionTreeClassifier(max_depth=3, random_state=RANDOM_SEED),
    }

    model_results = {}
    cms = {}
    for name, clf in models.items():
        pipe = Pipeline([("prep", pre), ("clf", clf)])
        cv_acc = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
        cv_f1 = cross_val_score(pipe, X, y, cv=cv, scoring="f1")
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred)
        cms[name] = cm
        model_results[name] = {
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "test_recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "test_f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "cv5_accuracy_mean": round(float(cv_acc.mean()), 4),
            "cv5_accuracy_std": round(float(cv_acc.std()), 4),
            "cv5_f1_mean": round(float(cv_f1.mean()), 4),
            "confusion_matrix": cm.tolist(),
        }

    # Plot: EDA + confusion matrix
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    sns.boxplot(data=df, x="churned", y="support_tickets_raised", ax=axes[0], palette=["#0d9488", "#e11d48"], hue="churned", legend=False)
    axes[0].set_title("Support Tickets vs Churned")
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["Retained (0)", "Churned (1)"])

    sns.boxplot(data=df, x="churned", y="last_login_days_ago", ax=axes[1], palette=["#0d9488", "#e11d48"], hue="churned", legend=False)
    axes[1].set_title("Days Since Last Login vs Churned")
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Retained (0)", "Churned (1)"])

    sns.heatmap(
        cms["LogisticRegression"],
        annot=True,
        fmt="d",
        cmap="Teal" if "Teal" in plt.colormaps() else "YlGnBu",
        cbar=False,
        xticklabels=["Pred 0", "Pred 1"],
        yticklabels=["True 0", "True 1"],
        ax=axes[2],
    )
    axes[2].set_title("LogReg Test Confusion Matrix (n=15)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "churn_eda_and_confusion.png", bbox_inches="tight")
    plt.close()

    return {
        "file": "aiml_user_churn.csv",
        "rows": int(len(df)),
        "columns": raw_cols,
        "missing_before": missing_before,
        "missing_after": 0,
        "duplicates": duplicates,
        "spend_mismatches": mismatch_count,
        "churn_rate": round(float(df["churned"].mean()), 4),
        "churned_count": int(df["churned"].sum()),
        "retained_count": int((df["churned"] == 0).sum()),
        "churned_vs_retained": {
            "tickets_mean_churned": round(float(df.loc[df["churned"] == 1, "support_tickets_raised"].mean()), 2),
            "tickets_mean_retained": round(float(df.loc[df["churned"] == 0, "support_tickets_raised"].mean()), 2),
            "inactivity_days_churned": round(float(df.loc[df["churned"] == 1, "last_login_days_ago"].mean()), 2),
            "inactivity_days_retained": round(float(df.loc[df["churned"] == 0, "last_login_days_ago"].mean()), 2),
        },
        "plan_distribution": df["plan_type"].value_counts().to_dict(),
        "gender_distribution": df["gender"].value_counts().to_dict(),
        "numeric_summary": {
            c: {
                "mean": round(float(df[c].mean()), 2),
                "std": round(float(df[c].std()), 2),
                "min": round(float(df[c].min()), 2),
                "max": round(float(df[c].max()), 2),
            }
            for c in numeric_cols
        },
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "models": model_results,
    }


# ---------------------------------------------------------------------------
# 2. Process aiml_support_tickets.csv
# ---------------------------------------------------------------------------
def process_tickets() -> Dict:
    raw_path = DATA_DIR / "aiml_support_tickets.csv"
    df = pd.read_csv(raw_path, keep_default_na=True, na_values=["NULL", "null", ""])
    nulls_before = int(df["satisfaction_score"].isna().sum())
    duplicates = int(df.duplicated().sum())

    df["created_date"] = pd.to_datetime(df["created_date"])
    df["satisfaction_missing_flag"] = df["satisfaction_score"].isna().astype(int)
    df["resolved_binary"] = df["resolved"].map({"yes": 1, "no": 0}).astype(int)

    # Median imputation strictly for numeric downstream analysis while retaining flag
    median_sat = float(df["satisfaction_score"].median())
    df["satisfaction_score_imputed"] = df["satisfaction_score"].fillna(median_sat)
    priority_map = {"low": 1, "medium": 2, "high": 3, "urgent": 4}
    df["priority_ordinal"] = df["priority"].map(priority_map)

    df.to_csv(CLEAN_DIR / "aiml_support_tickets_cleaned.csv", index=False)

    # Cross-dataset join check with churn users
    churn_df = pd.read_csv(DATA_DIR / "aiml_user_churn.csv")
    merged = df.merge(churn_df[["user_id", "churned", "plan_type"]], on="user_id", how="left")
    tickets_from_churned = int((merged["churned"] == 1).sum())

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    sns.barplot(
        data=df, x="category", y="resolution_time_hours",
        estimator=np.mean, errorbar=None, hue="category", palette="viridis", legend=False, ax=axes[0]
    )
    axes[0].set_title("Mean Resolution Hours by Category")
    axes[0].tick_params(axis="x", rotation=20)

    resolved_counts = df.groupby(["resolved", "satisfaction_missing_flag"]).size().unstack(fill_value=0)
    resolved_counts.plot(kind="bar", stacked=True, color=["#0d9488", "#f59e0b"], ax=axes[1])
    axes[1].set_title("Missing Satisfaction vs Resolved")
    axes[1].legend(["Score Present", "NULL Score"], loc="upper left", fontsize=8)
    axes[1].tick_params(axis="x", rotation=0)

    sns.countplot(data=merged, x="category", hue="churned", palette={0: "#0d9488", 1: "#e11d48"}, ax=axes[2])
    axes[2].set_title("Tickets by Category & User Churn")
    axes[2].tick_params(axis="x", rotation=20)
    axes[2].legend(title="Churned", fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "tickets_nulls_and_resolution.png", bbox_inches="tight")
    plt.close()

    return {
        "file": "aiml_support_tickets.csv",
        "rows": int(len(df)),
        "columns": 10,
        "missing_before_total": nulls_before,
        "null_satisfaction_count": nulls_before,
        "all_nulls_on_unresolved": bool((df.loc[df["satisfaction_score"].isna(), "resolved"] == "no").all()),
        "duplicates": duplicates,
        "median_satisfaction_used_for_impute": median_sat,
        "resolved_rate": round(float(df["resolved_binary"].mean()), 4),
        "mean_resolution_hours": round(float(df["resolution_time_hours"].mean()), 2),
        "median_resolution_hours": round(float(df["resolution_time_hours"].median()), 2),
        "mean_satisfaction_non_null": round(float(df["satisfaction_score"].dropna().mean()), 2),
        "category_counts": df["category"].value_counts().to_dict(),
        "channel_counts": df["channel"].value_counts().to_dict(),
        "tickets_from_churned_users": tickets_from_churned,
        "date_range": [
            df["created_date"].min().strftime("%Y-%m-%d"),
            df["created_date"].max().strftime("%Y-%m-%d"),
        ],
    }


# ---------------------------------------------------------------------------
# 3. Process aiml_tech_tests.json
# ---------------------------------------------------------------------------
def process_tech_tests() -> Dict:
    raw_path = DATA_DIR / "aiml_tech_tests.json"
    df = pd.read_json(raw_path)
    null_tracks = int(df["recommended_track"].isna().sum())
    df["pass_int"] = df["pass"].astype(int)
    df["recommended_track_clean"] = df["recommended_track"].fillna("not_assigned")

    skill_cols = [
        "python_score",
        "sql_score",
        "ml_fundamentals",
        "data_wrangling",
        "model_evaluation",
    ]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[skill_cols])
    for i, c in enumerate(skill_cols):
        df[f"{c}_z"] = np.round(scaled[:, i], 4)

    df["mean_skill_score"] = df[skill_cols].mean(axis=1).round(2)
    df.to_csv(CLEAN_DIR / "aiml_tech_tests_cleaned.csv", index=False)

    # Leakage-free baseline predicting `pass` using ONLY raw skill scores
    X = df[skill_cols]
    y = df["pass_int"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    models = {}
    for name, clf in {
        "LogisticRegression": LogisticRegression(random_state=RANDOM_SEED, max_iter=1000),
        "DecisionTree": DecisionTreeClassifier(max_depth=2, random_state=RANDOM_SEED),
    }.items():
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        cv_acc = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
        cv_f1 = cross_val_score(pipe, X, y, cv=cv, scoring="f1")
        models[name] = {
            "cv5_accuracy_mean": round(float(cv_acc.mean()), 4),
            "cv5_accuracy_std": round(float(cv_acc.std()), 4),
            "cv5_f1_mean": round(float(cv_f1.mean()), 4),
        }

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    melted = df.melt(id_vars=["pass"], value_vars=skill_cols, var_name="skill", value_name="score")
    melted["skill"] = melted["skill"].str.replace("_score", "", regex=False).str.replace("_", "\n")
    sns.boxplot(data=melted, x="skill", y="score", hue="pass", palette={True: "#0d9488", False: "#e11d48"}, ax=axes[0])
    axes[0].set_title("Skill Scores by Pass Status (n=20)")
    axes[0].set_xlabel("")
    axes[0].legend(title="Pass", fontsize=8)

    track_counts = df["recommended_track_clean"].value_counts()
    axes[1].bar(track_counts.index, track_counts.values, color=["#0d9488", "#0284c7", "#94a3b8"])
    axes[1].set_title("Recommended Track Distribution")
    axes[1].set_ylabel("Candidates")
    for idx, val in enumerate(track_counts.values):
        axes[1].text(idx, val + 0.15, str(val), ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "tech_tests_scores_and_tracks.png", bbox_inches="tight")
    plt.close()

    return {
        "file": "aiml_tech_tests.json",
        "rows": int(len(df)),
        "columns": 11,
        "null_recommended_track": null_tracks,
        "all_null_tracks_failed": bool((df.loc[df["recommended_track"].isna(), "pass"] == False).all()),
        "pass_count": int(df["pass_int"].sum()),
        "fail_count": int((df["pass_int"] == 0).sum()),
        "pass_rate": round(float(df["pass_int"].mean()), 4),
        "track_distribution": df["recommended_track_clean"].value_counts().to_dict(),
        "mean_overall_percentile": round(float(df["overall_percentile"].mean()), 2),
        "skill_means": {c: round(float(df[c].mean()), 2) for c in skill_cols},
        "models_leakage_free_cv5": models,
    }


# ---------------------------------------------------------------------------
# 4. Summarization corpus audit + Lead-3 baseline (NLP brief!)
# ---------------------------------------------------------------------------
def process_summarization_baseline() -> Dict:
    corpus_path = DATA_DIR / "summarization_articles_20.json"
    with open(corpus_path, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    en_articles = corpus["english_articles"]
    hi_articles = corpus["hindi_articles"]

    en_scores = []
    for art in en_articles:
        sents = split_sentences(art["article"])
        lead3 = " ".join(sents[:3])
        en_scores.append(rouge_scores(lead3, art["reference_summary"]))

    hi_scores = []
    for art in hi_articles:
        sents = split_sentences(art["article"])
        lead3 = " ".join(sents[:3])
        hi_scores.append(rouge_scores(lead3, art["reference_summary"]))

    def avg(rows: List[Dict[str, float]], key: str) -> float:
        return round(float(np.mean([r[key] for r in rows])), 4)

    return {
        "file": "summarization_articles_20.json",
        "english_count": len(en_articles),
        "hindi_count": len(hi_articles),
        "english_avg_article_words": round(float(np.mean([len(tokenize(a["article"])) for a in en_articles])), 1),
        "english_avg_ref_words": round(float(np.mean([len(tokenize(a["reference_summary"])) for a in en_articles])), 1),
        "hindi_avg_article_words": round(float(np.mean([len(tokenize(a["article"])) for a in hi_articles])), 1),
        "lead3_baseline_english": {
            "rouge1_f1": avg(en_scores, "rouge1_f1"),
            "rouge2_f1": avg(en_scores, "rouge2_f1"),
            "rougeL_f1": avg(en_scores, "rougeL_f1"),
        },
        "lead3_baseline_hindi": {
            "rouge1_f1": avg(hi_scores, "rouge1_f1"),
            "rouge2_f1": avg(hi_scores, "rouge2_f1"),
            "rougeL_f1": avg(hi_scores, "rougeL_f1"),
        },
    }


def main() -> None:
    metrics = {
        "project": "Sarvam AI Startup — Week 1: Dataset Prep & Baseline",
        "random_seed": RANDOM_SEED,
        "churn": process_churn(),
        "support_tickets": process_tickets(),
        "tech_tests": process_tech_tests(),
        "summarization_corpus": process_summarization_baseline(),
    }
    out_path = BASE_DIR / "week1_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("=== WEEK 1 COMPLETE ===")
    print(f"Saved metrics -> {out_path}")
    print(f"Churn LogReg Test Acc: {metrics['churn']['models']['LogisticRegression']['test_accuracy']} | CV5 Acc: {metrics['churn']['models']['LogisticRegression']['cv5_accuracy_mean']}")
    print(f"Churn DecisionTree Test Acc: {metrics['churn']['models']['DecisionTree']['test_accuracy']} | CV5 Acc: {metrics['churn']['models']['DecisionTree']['cv5_accuracy_mean']}")
    print(f"Tickets NULL satisfaction scores found & handled: {metrics['support_tickets']['null_satisfaction_count']} (all unresolved={metrics['support_tickets']['all_nulls_on_unresolved']})")
    print(f"Tech Tests LogReg CV5 Acc: {metrics['tech_tests']['models_leakage_free_cv5']['LogisticRegression']['cv5_accuracy_mean']}")
    print(f"Summarization Lead-3 English ROUGE-1: {metrics['summarization_corpus']['lead3_baseline_english']['rouge1_f1']}")
    print(f"Summarization Lead-3 Hindi   ROUGE-1: {metrics['summarization_corpus']['lead3_baseline_hindi']['rouge1_f1']}")


if __name__ == "__main__":
    main()
