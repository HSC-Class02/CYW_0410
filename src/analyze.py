"""
KLoSA older-adult depression-risk analysis pipeline.

IMPORTANT:
- Obtain the dataset through the official KLoSA portal and follow its terms.
- Map variables using the matching wave's official codebook before running.
- The target is a survey depression indicator, NOT a clinical diagnosis.
- Do not commit raw survey files or config.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        cfg = json.load(f)
    target = cfg.get("target", {})
    if not target.get("column") or "REPLACE_WITH" in target["column"]:
        raise ValueError("config.json의 target.column을 공식 코드북의 우울 변수명으로 지정하세요.")
    if target.get("cutoff") is None:
        raise ValueError("config.json의 target.cutoff를 공식 척도·코딩 지침 확인 후 지정하세요.")
    for key, value in cfg.get("columns", {}).items():
        if not value or "REPLACE_WITH" in value:
            raise ValueError(f"config.json의 columns.{key}를 공식 코드북의 변수명으로 지정하세요.")
    return cfg


def read_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"자료 파일이 없습니다: {path}\n공식 KLoSA 원자료를 내려받아 data/raw/에 저장하세요."
        )
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".sav":
        import pyreadstat
        return pyreadstat.read_sav(path)[0]
    if suffix == ".dta":
        return pd.read_stata(path)
    raise ValueError("지원 형식: CSV, XLSX, SAV, DTA")


def clean_special_codes(df: pd.DataFrame, codes: list) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        df[col] = df[col].replace(codes, np.nan)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    output_dir = Path(cfg.get("output_dir", "outputs"))
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = read_data(Path(cfg["data_path"]))
    raw = clean_special_codes(raw, cfg.get("drop_codes", []))

    target_col = cfg["target"]["column"]
    mapped = {friendly: actual for friendly, actual in cfg["columns"].items()}
    required = [target_col, *mapped.values()]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise KeyError(
            "다음 변수명이 원자료에 없습니다: " + ", ".join(missing)
            + "\n선택한 차수의 코드북과 실제 파일의 변수명을 확인하세요."
        )

    df = raw[required].copy()
    df = df.rename(columns={actual: friendly for friendly, actual in mapped.items()})
    df["depression_score"] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.drop(columns=[target_col]) if target_col in df.columns and target_col != "depression_score" else df

    age_min = int(cfg.get("age_min", 65))
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df = df[df["age"] >= age_min].copy()

    cutoff = float(cfg["target"]["cutoff"])
    comparison = cfg["target"].get("positive_if", "greater_equal")
    if comparison == "greater_equal":
        df["depression_risk"] = (df["depression_score"] >= cutoff).astype(int)
    elif comparison == "greater":
        df["depression_risk"] = (df["depression_score"] > cutoff).astype(int)
    else:
        raise ValueError("target.positive_if는 greater_equal 또는 greater만 지원합니다.")

    df = df.dropna(subset=["depression_score"])
    df.to_csv(output_dir / "analysis_dataset.csv", index=False, encoding="utf-8-sig")

    summary = {
        "n_eligible": int(len(df)),
        "age_min": age_min,
        "depression_score_mean": float(df["depression_score"].mean()),
        "depression_score_median": float(df["depression_score"].median()),
        "screen_positive_n": int(df["depression_risk"].sum()),
        "screen_positive_pct": float(df["depression_risk"].mean() * 100),
        "missing_pct": df.isna().mean().mul(100).round(2).to_dict(),
        "target_cutoff": cutoff,
        "interpretation": "Survey screening indicator only; not a clinical diagnosis."
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    sns.set_theme()
    plt.figure(figsize=(8, 5))
    sns.histplot(df["depression_score"], kde=True)
    plt.title("Distribution of depression scale score (older adults)")
    plt.xlabel("Depression scale score")
    plt.tight_layout()
    plt.savefig(output_dir / "depression_score_distribution.png", dpi=160)
    plt.close()

    plt.figure(figsize=(9, 6))
    missing_pct = df.isna().mean().mul(100).sort_values(ascending=False)
    sns.barplot(x=missing_pct.values, y=missing_pct.index)
    plt.title("Missing values by variable")
    plt.xlabel("Missing (%)")
    plt.tight_layout()
    plt.savefig(output_dir / "missing_values.png", dpi=160)
    plt.close()

    feature_cols = [c for c in mapped.keys() if c in df.columns]
    X = df[feature_cols].copy()
    y = df["depression_risk"]
    if y.nunique() < 2 or y.value_counts().min() < 2:
        raise ValueError("양 클래스 표본이 부족해 분류 모델을 학습할 수 없습니다. 기준과 표본을 확인하세요.")

    categorical = [c for c in cfg.get("categorical_columns", []) if c in feature_cols]
    numeric = [c for c in feature_cols if c not in categorical]
    transformers = []
    if numeric:
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(("num", numeric_pipe, numeric))
    if categorical:
        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers.append(("cat", categorical_pipe, categorical))

    preprocess = ColumnTransformer(transformers=transformers)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=float(cfg.get("test_size", 0.2)),
        random_state=int(cfg.get("random_state", 42)), stratify=y
    )

    models = {
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=3, class_weight="balanced",
            random_state=int(cfg.get("random_state", 42)), n_jobs=-1
        )
    }
    metrics = {}
    predictions = {}
    for name, estimator in models.items():
        pipe = Pipeline([("preprocess", preprocess), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        metrics[name] = {
            "roc_auc": float(roc_auc_score(y_test, prob)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "classification_report": classification_report(
                y_test, pred, output_dict=True, zero_division=0
            )
        }
        predictions[name] = (pred, prob)

        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Screen negative", "Screen positive"],
                    yticklabels=["Screen negative", "Screen positive"])
        plt.title(f"Confusion matrix: {name}")
        plt.xlabel("Predicted")
        plt.ylabel("Observed")
        plt.tight_layout()
        plt.savefig(output_dir / f"confusion_matrix_{name}.png", dpi=160)
        plt.close()

    plt.figure(figsize=(7, 5))
    for name, (pred, prob) in predictions.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC={metrics[name]['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curves.png", dpi=160)
    plt.close()

    (output_dir / "model_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"분석 결과 저장 위치: {output_dir.resolve()}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()
