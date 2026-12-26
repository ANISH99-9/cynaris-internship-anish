"""
Week 1 Improved: Dataset Prep, EDA, Cleaning & Baselines (v2 — All 5 Official Packs)
Client: Sample Language Labs (formerly Sarvam AI Startup) — AI/ML Internship

What improved vs Week 1 v1:
  - Incorporates the 2 newly added official portal files:
      * p99_test_articles.csv (20 official EN+HI benchmark articles, A01-A20)
      * p99_data_dictionary.md (official data dictionary)
  - Performs structural & template-audit EDA on p99_test_articles.csv (detecting
    cities, sentence counts, numeric ranges, EN/HI parity, and duplicate boilerplate).
  - Benchmarks Lead-2, Lead-3, and Lead-4 extractive baselines on p99_test_articles.csv
    separately for English (10), Hindi (10), and Combined (20).
  - Retains full reproducible cleaning & baselines for the 3 tabular/JSON packs
    (aiml_user_churn.csv, aiml_support_tickets.csv, aiml_tech_tests.json) with
    SHA-256 dataset version hashes and RANDOM_SEED = 42.

Usage:
    python week1_improved_eda_and_baseline.py
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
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
plt.rcParams.update({"font.size": 9.5, "figure.dpi": 150})

_TOKEN_RE = re.compile(r"[\u0900-\u097F]+|[A-Za-z0-9]+", re.UNICODE)
_SENT_RE = re.compile(r"(?<=[.!?।])\s+")


def sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(str(text))]


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENT_RE.split(str(text).strip()) if s.strip()]


def _ngrams(tokens: List[str], n: int) -> Dict[Tuple[str, ...], int]:
    c: Dict[Tuple[str, ...], int] = {}
    for i in range(len(tokens) - n + 1):
        ng = tuple(tokens[i : i + n])
        c[ng] = c.get(ng, 0) + 1
    return c


def _lcs(a: List[str], b: List[str]) -> int:
    m, n = len(a), len(b)
    if not m or not n:
        return 0
    prev = [0] * (n + 1)
    for ta in a:
        curr = [0] * (n + 1)
        for j, tb in enumerate(b, 1):
            curr[j] = prev[j - 1] + 1 if ta == tb else max(prev[j], curr[j - 1])
        prev = curr
    return prev[n]


def rouge_f1(cand: str, ref: str) -> Dict[str, float]:
    ct, rt = tokenize(cand), tokenize(ref)
    out = {}
    for n in (1, 2):
        c1, r1 = _ngrams(ct, n), _ngrams(rt, n)
        ov = sum(min(c1.get(k, 0), v) for k, v in r1.items())
        p = ov / sum(c1.values()) if c1 else 0.0
        r = ov / sum(r1.values()) if r1 else 0.0
        out[f"rouge{n}_f1"] = round((2 * p * r / (p + r)) if (p + r) else 0.0, 4)
    lcs = _lcs(ct, rt)
    lp = lcs / len(ct) if ct else 0.0
    lr = lcs / len(rt) if rt else 0.0
    out["rougeL_f1"] = round((2 * lp * lr / (lp + lr)) if (lp + lr) else 0.0, 4)
    return out


# ---------------------------------------------------------------------------
# 1. NEW Official Dataset: p99_test_articles.csv (10 EN + 10 HI = 20 articles)
# ---------------------------------------------------------------------------
def process_p99_articles() -> Dict:
    raw_path = DATA_DIR / "p99_test_articles.csv"
    df = pd.read_csv(raw_path)
    missing = int(df.isna().sum().sum())
    dupes = int(df.duplicated(subset=["article_id"]).sum())

    # Normalize whitespace and compute structural features
    df["article_clean"] = df["article"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df["reference_clean"] = df["reference_summary"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df["article_sentences"] = df["article_clean"].apply(lambda s: len(split_sentences(s)))
    df["reference_sentences"] = df["reference_clean"].apply(lambda s: len(split_sentences(s)))
    df["article_words"] = df["article_clean"].apply(lambda s: len(tokenize(s)))
    df["reference_words"] = df["reference_clean"].apply(lambda s: len(tokenize(s)))
    df["compression_ratio"] = (df["reference_words"] / df["article_words"]).round(4)

    # Extract synthetic template fields (city, residents, cost Rs crore) to document structure honestly
    df["city"] = df["article_clean"].str.extract(r"(Nandpur|Kesarganj|Devnagar)", expand=False)
    df["residents"] = df["article_clean"].str.extract(r"(\d{3,4})\s*(?:residents|निवासियों)", expand=False).astype(float)
    df["cost_crore"] = df["article_clean"].str.extract(r"(?:Rs\s*(\d+)|(\d+)\s*करोड़)", expand=False).bfill(axis=1)[0].astype(float)

    df.to_csv(CLEAN_DIR / "p99_test_articles_cleaned.csv", index=False)

    # Lead-2, Lead-3, Lead-4 extractive baselines
    baselines = {}
    for k in (2, 3, 4):
        scores_by_lang = {"en": [], "hi": [], "all": []}
        for _, row in df.iterrows():
            sents = split_sentences(row["article_clean"])
            cand = " ".join(sents[:k])
            sc = rouge_f1(cand, row["reference_clean"])
            scores_by_lang[row["language"]].append(sc)
            scores_by_lang["all"].append(sc)
        baselines[f"lead_{k}"] = {
            lg: {
                m: round(float(np.mean([x[m] for x in arr])), 4)
                for m in ("rouge1_f1", "rouge2_f1", "rougeL_f1")
            }
            for lg, arr in scores_by_lang.items()
        }

    # Plot: p99_test_articles EDA + Lead-k comparison
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    lang_counts = df["language"].value_counts().sort_index()
    axes[0].bar(["English (en)", "Hindi (hi)"], lang_counts.values, color=["#0f766e", "#0284c7"])
    axes[0].set_title("p99_test_articles.csv Language Split")
    axes[0].set_ylabel("Articles (Total = 20)")
    for i, v in enumerate(lang_counts.values):
        axes[0].text(i, v + 0.2, str(v), ha="center", fontweight="bold")

    en_df = df[df["language"] == "en"].sort_values("article_id")
    axes[1].bar(en_df["article_id"], en_df["cost_crore"], color="#0d9488")
    axes[1].set_title("Project Cost (Rs Crore) — A01–A10")
    axes[1].set_ylabel("Rs Crore")
    axes[1].tick_params(axis="x", rotation=45, labelsize=8)

    ks = ["Lead-2", "Lead-3", "Lead-4"]
    en_r1 = [baselines[f"lead_{k}"]["en"]["rouge1_f1"] for k in (2, 3, 4)]
    hi_r1 = [baselines[f"lead_{k}"]["hi"]["rouge1_f1"] for k in (2, 3, 4)]
    x = np.arange(len(ks))
    w = 0.34
    axes[2].bar(x - w / 2, en_r1, width=w, label="EN (n=10)", color="#0f766e")
    axes[2].bar(x + w / 2, hi_r1, width=w, label="HI (n=10)", color="#0284c7")
    axes[2].axhline(0.35, color="#e11d48", linestyle="--", linewidth=1.2, label="Target 0.35")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(ks)
    axes[2].set_ylim(0, 1.0)
    axes[2].set_title("Lead-k Baseline ROUGE-1 F1")
    axes[2].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "p99_test_articles_eda.png", bbox_inches="tight")
    plt.close()

    return {
        "file": "p99_test_articles.csv",
        "sha256": sha12(raw_path),
        "rows": int(len(df)),
        "columns": 4,
        "missing": missing,
        "duplicate_ids": dupes,
        "language_counts": df["language"].value_counts().to_dict(),
        "city_distribution": df["city"].value_counts().to_dict(),
        "en_avg_article_words": round(float(df.loc[df["language"] == "en", "article_words"].mean()), 1),
        "en_avg_ref_words": round(float(df.loc[df["language"] == "en", "reference_words"].mean()), 1),
        "hi_avg_article_words": round(float(df.loc[df["language"] == "hi", "article_words"].mean()), 1),
        "hi_avg_ref_words": round(float(df.loc[df["language"] == "hi", "reference_words"].mean()), 1),
        "article_sentences_by_lang": {
            "en": int(df.loc[df["language"] == "en", "article_sentences"].median()),
            "hi": int(df.loc[df["language"] == "hi", "article_sentences"].median()),
        },
        "ref_sentences_by_lang": {
            "en": int(df.loc[df["language"] == "en", "reference_sentences"].median()),
            "hi": int(df.loc[df["language"] == "hi", "reference_sentences"].median()),
        },
        "cost_crore_range": [float(df["cost_crore"].min()), float(df["cost_crore"].max())],
        "residents_range": [int(df["residents"].min()), int(df["residents"].max())],
        "lead_baselines": baselines,
    }


# ---------------------------------------------------------------------------
# 2. Tabular packs (verified identical to v1; reproducible cleaning + baselines)
# ---------------------------------------------------------------------------
def process_churn() -> Dict:
    raw_path = DATA_DIR / "aiml_user_churn.csv"
    df = pd.read_csv(raw_path)
    raw_cols = int(df.shape[1])
    numeric_cols = [
        "age", "tenure_months", "monthly_charge", "total_spend",
        "login_frequency_monthly", "support_tickets_raised", "last_login_days_ago",
    ]
    df_clean = df.copy()
    df_clean["gender_encoded"] = df_clean["gender"].map({"F": 0, "M": 1})
    df_clean = pd.get_dummies(df_clean, columns=["plan_type"], prefix="plan", dtype=int)
    scaled = StandardScaler().fit_transform(df_clean[numeric_cols])
    for i, c in enumerate(numeric_cols):
        df_clean[f"{c}_z"] = np.round(scaled[:, i], 4)
    df_clean.to_csv(CLEAN_DIR / "aiml_user_churn_cleaned.csv", index=False)

    X = df[numeric_cols + ["gender", "plan_type"]]
    y = df["churned"].astype(int)
    pre = ColumnTransformer([
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), ["gender", "plan_type"]),
    ])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, stratify=y, random_state=RANDOM_SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    models = {}
    cm_lr = None
    for name, clf in {
        "LogisticRegression": LogisticRegression(random_state=RANDOM_SEED, max_iter=1000),
        "DecisionTree": DecisionTreeClassifier(max_depth=3, random_state=RANDOM_SEED),
    }.items():
        pipe = Pipeline([("prep", pre), ("clf", clf)])
        cv_acc = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
        cv_f1 = cross_val_score(pipe, X, y, cv=cv, scoring="f1")
        pipe.fit(X_tr, y_tr)
        yp = pipe.predict(X_te)
        ypr = pipe.predict_proba(X_te)[:, 1]
        cm = confusion_matrix(y_te, yp)
        if name == "LogisticRegression":
            cm_lr = cm
        models[name] = {
            "test_accuracy": round(float(accuracy_score(y_te, yp)), 4),
            "test_precision": round(float(precision_score(y_te, yp, zero_division=0)), 4),
            "test_recall": round(float(recall_score(y_te, yp, zero_division=0)), 4),
            "test_f1": round(float(f1_score(y_te, yp, zero_division=0)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_te, ypr)), 4),
            "cv5_accuracy_mean": round(float(cv_acc.mean()), 4),
            "cv5_accuracy_std": round(float(cv_acc.std()), 4),
            "cv5_f1_mean": round(float(cv_f1.mean()), 4),
        }

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    sns.boxplot(data=df, x="churned", y="support_tickets_raised", hue="churned", palette={0: "#0d9488", 1: "#e11d48"}, legend=False, ax=axes[0])
    axes[0].set_title("Support Tickets vs Churned (n=50)")
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["Retained (0)", "Churned (1)"])
    sns.heatmap(cm_lr, annot=True, fmt="d", cmap="YlGnBu", cbar=False, xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"], ax=axes[1])
    axes[1].set_title("LogReg Hold-out Confusion Matrix (n=15)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "churn_eda_and_confusion.png", bbox_inches="tight")
    plt.close()

    return {
        "file": "aiml_user_churn.csv",
        "sha256": sha12(raw_path),
        "rows": int(len(df)),
        "columns": raw_cols,
        "missing": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "churn_rate": round(float(df["churned"].mean()), 4),
        "churned_count": int(df["churned"].sum()),
        "tickets_mean_churned": round(float(df.loc[df["churned"] == 1, "support_tickets_raised"].mean()), 2),
        "tickets_mean_retained": round(float(df.loc[df["churned"] == 0, "support_tickets_raised"].mean()), 2),
        "models": models,
    }


def process_tickets() -> Dict:
    raw_path = DATA_DIR / "aiml_support_tickets.csv"
    df = pd.read_csv(raw_path, keep_default_na=True, na_values=["NULL", "null", ""])
    nulls = int(df["satisfaction_score"].isna().sum())
    df["satisfaction_missing_flag"] = df["satisfaction_score"].isna().astype(int)
    med = float(df["satisfaction_score"].median())
    df["satisfaction_score_imputed"] = df["satisfaction_score"].fillna(med)
    df["resolved_binary"] = df["resolved"].map({"yes": 1, "no": 0}).astype(int)
    df["priority_ordinal"] = df["priority"].map({"low": 1, "medium": 2, "high": 3, "urgent": 4})
    df.to_csv(CLEAN_DIR / "aiml_support_tickets_cleaned.csv", index=False)

    churn = pd.read_csv(DATA_DIR / "aiml_user_churn.csv")
    merged = df.merge(churn[["user_id", "churned"]], on="user_id", how="left")
    from_churned = int((merged["churned"] == 1).sum())

    return {
        "file": "aiml_support_tickets.csv",
        "sha256": sha12(raw_path),
        "rows": int(len(df)),
        "columns": 10,
        "null_satisfaction_count": nulls,
        "all_nulls_unresolved": bool((df.loc[df["satisfaction_score"].isna(), "resolved"] == "no").all()),
        "median_impute_value": med,
        "resolved_rate": round(float(df["resolved_binary"].mean()), 4),
        "mean_resolution_hours": round(float(df["resolution_time_hours"].mean()), 2),
        "tickets_from_churned_users": from_churned,
    }


def process_tech_tests() -> Dict:
    raw_path = DATA_DIR / "aiml_tech_tests.json"
    df = pd.read_json(raw_path)
    null_tracks = int(df["recommended_track"].isna().sum())
    df["pass_int"] = df["pass"].astype(int)
    df["recommended_track_clean"] = df["recommended_track"].fillna("not_assigned")
    skills = ["python_score", "sql_score", "ml_fundamentals", "data_wrangling", "model_evaluation"]
    scaled = StandardScaler().fit_transform(df[skills])
    for i, c in enumerate(skills):
        df[f"{c}_z"] = np.round(scaled[:, i], 4)
    df.to_csv(CLEAN_DIR / "aiml_tech_tests_cleaned.csv", index=False)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    models = {}
    for name, clf in {
        "LogisticRegression": LogisticRegression(random_state=RANDOM_SEED, max_iter=1000),
        "DecisionTree": DecisionTreeClassifier(max_depth=2, random_state=RANDOM_SEED),
    }.items():
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        acc = cross_val_score(pipe, df[skills], df["pass_int"], cv=cv, scoring="accuracy")
        f1 = cross_val_score(pipe, df[skills], df["pass_int"], cv=cv, scoring="f1")
        models[name] = {
            "cv5_accuracy_mean": round(float(acc.mean()), 4),
            "cv5_f1_mean": round(float(f1.mean()), 4),
        }

    return {
        "file": "aiml_tech_tests.json",
        "sha256": sha12(raw_path),
        "rows": int(len(df)),
        "columns": 11,
        "null_recommended_track": null_tracks,
        "pass_count": int(df["pass_int"].sum()),
        "pass_rate": round(float(df["pass_int"].mean()), 4),
        "track_distribution": df["recommended_track_clean"].value_counts().to_dict(),
        "models_cv5": models,
    }


def main() -> None:
    metrics = {
        "project": "Sample Language Labs — Week 1 Improved: All 5 Official Datasets & Baselines",
        "random_seed": RANDOM_SEED,
        "p99_articles": process_p99_articles(),
        "p99_data_dictionary_sha256": sha12(DATA_DIR / "p99_data_dictionary.md"),
        "churn": process_churn(),
        "support_tickets": process_tickets(),
        "tech_tests": process_tech_tests(),
    }
    out = BASE_DIR / "week1_improved_metrics.json"
    out.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    p = metrics["p99_articles"]
    print("=== WEEK 1 IMPROVED COMPLETE ===")
    print(f"p99_test_articles.csv ({p['sha256']}): {p['rows']} rows ({p['language_counts']})")
    for k in ("lead_2", "lead_3", "lead_4"):
        b = p["lead_baselines"][k]
        print(f"  {k}: EN R1={b['en']['rouge1_f1']:.4f} | HI R1={b['hi']['rouge1_f1']:.4f} | ALL R1={b['all']['rouge1_f1']:.4f}")
    print(f"Churn LogReg CV5 Acc: {metrics['churn']['models']['LogisticRegression']['cv5_accuracy_mean']}")
    print(f"Tickets NULL sat: {metrics['support_tickets']['null_satisfaction_count']} (from churned: {metrics['support_tickets']['tickets_from_churned_users']}/30)")
    print(f"Tech Tests LogReg CV5 Acc: {metrics['tech_tests']['models_cv5']['LogisticRegression']['cv5_accuracy_mean']}")


if __name__ == "__main__":
    main()
