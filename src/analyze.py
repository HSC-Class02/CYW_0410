"""Exploratory depression-risk analysis for KLoSA 10th-wave data.

The target is a research screening indicator derived from CES-D10, not a diagnosis.
Raw KLoSA files are not distributed with this repository. Install requirements,
copy config.example.json to config.json, and keep the licensed .sav file locally.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, f1_score, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_config(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"설정 파일이 없습니다: {path}\n"
            "config.example.json을 config.json으로 복사해 사용하세요."
        )
    cfg = json.loads(path.read_text(encoding="utf-8"))
    required = [
        "data_path", "age_column", "sex_column", "cesd10_columns",
        "cesd10_reverse_columns", "social_group_columns",
        "no_social_group_column", "child_meeting_columns",
        "child_contact_columns", "depression_risk_cutoff",
    ]
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError("설정 항목이 누락되었습니다: " + ", ".join(missing))
    if len(cfg["cesd10_columns"]) != 10:
        raise ValueError("CES-D10 문항은 정확히 10개를 지정해야 합니다.")
    return cfg


def read_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"자료 파일이 없습니다: {path}\n"
            "KLoSA 공식 자료실에서 제10차 원자료를 내려받아 data/raw/에 두세요."
        )
    suffix = path.suffix.lower()
    if suffix == ".sav":
        try:
            import pyreadstat
        except ImportError as exc:
            raise ImportError("SPSS .sav 파일을 읽으려면 pyreadstat 설치가 필요합니다.") from exc
        data, _metadata = pyreadstat.read_sav(path, apply_value_formats=False)
        return data
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".dta":
        return pd.read_stata(path)
    raise ValueError("지원 형식: SAV, CSV, XLSX, DTA")


def score_cesd10(
    df: pd.DataFrame,
    item_columns: list[str],
    reverse_columns: list[str],
) -> pd.Series:
    """Score CES-D10: 3/4=1, 1/2=0; reverse the two positive items.

    A total is returned only when all 10 items have valid responses (1-4).
    """
    missing = [c for c in item_columns if c not in df.columns]
    if missing:
        raise KeyError("CES-D10 변수가 없습니다: " + ", ".join(missing))

    scored = pd.DataFrame(index=df.index)
    for col in item_columns:
        values = pd.to_numeric(df[col], errors="coerce")
        valid = values.where(values.isin([1, 2, 3, 4]))
        item_score = valid.map({1: 0, 2: 0, 3: 1, 4: 1})
        if col in reverse_columns:
            item_score = 1 - item_score
        scored[col] = item_score

    complete = scored.notna().sum(axis=1).eq(10)
    total = scored.sum(axis=1, min_count=10)
    return total.where(complete)


def weekly_contact_count(df: pd.DataFrame, columns: list[str], weekly_codes: list[int]) -> pd.Series:
    """Count non-co-resident children contacted at least weekly (codes 1-3)."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError("자녀 교류 변수가 없습니다: " + ", ".join(missing))
    values = df[columns].apply(pd.to_numeric, errors="coerce")
    valid = values.where(values.isin(range(1, 11)))
    return valid.isin(weekly_codes).sum(axis=1).where(valid.notna().any(axis=1))


def build_analysis_frame(raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    required = [
        cfg["age_column"], cfg["sex_column"], *cfg["cesd10_columns"],
        *cfg["social_group_columns"], cfg["no_social_group_column"],
        *cfg["child_meeting_columns"], *cfg["child_contact_columns"],
    ]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise KeyError(
            "원자료에 필요한 변수가 없습니다: " + ", ".join(missing)
            + "\n제10차 원자료(w10) 파일인지 확인하세요."
        )

    df = pd.DataFrame(index=raw.index)
    df["age"] = pd.to_numeric(raw[cfg["age_column"]], errors="coerce")
    df["sex"] = pd.to_numeric(raw[cfg["sex_column"]], errors="coerce")
    df["cesd10_score"] = score_cesd10(
        raw, cfg["cesd10_columns"], cfg["cesd10_reverse_columns"]
    )

    group_values = raw[cfg["social_group_columns"]].apply(pd.to_numeric, errors="coerce")
    group_values = group_values.where(group_values.isin([0, 1]))
    df["social_group_count"] = group_values.sum(axis=1, min_count=1)
    none_group = pd.to_numeric(raw[cfg["no_social_group_column"]], errors="coerce").eq(1)
    df.loc[none_group, "social_group_count"] = 0

    weekly_codes = cfg.get("weekly_contact_codes", [1, 2, 3])
    df["weekly_child_meet_count"] = weekly_contact_count(
        raw, cfg["child_meeting_columns"], weekly_codes
    )
    df["weekly_child_contact_count"] = weekly_contact_count(
        raw, cfg["child_contact_columns"], weekly_codes
    )

    age_min = int(cfg.get("age_min", 65))
    df = df[df["age"].between(age_min, 110, inclusive="both")].copy()
    df = df.dropna(subset=["cesd10_score"])
    cutoff = float(cfg["depression_risk_cutoff"])
    df["depression_risk"] = (df["cesd10_score"] >= cutoff).astype(int)
    return df.reset_index(drop=True)


def evaluate_models(df: pd.DataFrame, cfg: dict, output_dir: Path) -> dict:
    feature_cols = [
        "age", "sex", "social_group_count",
        "weekly_child_meet_count", "weekly_child_contact_count",
    ]
    X = df[feature_cols].copy()
    y = df["depression_risk"]
    if y.nunique() < 2 or y.value_counts().min() < 2:
        raise ValueError("우울 위험 양쪽 범주의 표본이 부족해 모델을 학습할 수 없습니다.")

    numeric = ["age", "social_group_count", "weekly_child_meet_count", "weekly_child_contact_count"]
    categorical = ["sex"]
    preprocess = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=float(cfg.get("test_size", 0.2)),
        random_state=int(cfg.get("random_state", 42)), stratify=y,
    )
    estimators = {
        "logistic_regression": LogisticRegression(
            max_iter=2000, class_weight="balanced"
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=3, class_weight="balanced",
            random_state=int(cfg.get("random_state", 42)), n_jobs=-1,
        ),
    }

    metrics = {}
    roc_data = {}
    for name, estimator in estimators.items():
        model = Pipeline([("preprocess", preprocess), ("model", estimator)])
        model.fit(X_train, y_train)
        prediction = model.predict(X_test)
        probability = model.predict_proba(X_test)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_test, prediction, labels=[0, 1]).ravel()
        metrics[name] = {
            "roc_auc": float(roc_auc_score(y_test, probability)),
            "f1": float(f1_score(y_test, prediction, zero_division=0)),
            "precision": float(precision_score(y_test, prediction, zero_division=0)),
            "sensitivity_recall": float(recall_score(y_test, prediction, zero_division=0)),
            "specificity": float(tn / (tn + fp)) if (tn + fp) else None,
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }
        roc_data[name] = roc_curve(y_test, probability)

        plt.figure(figsize=(5, 4))
        sns.heatmap(
            [[tn, fp], [fn, tp]], annot=True, fmt="d", cmap="Blues",
            xticklabels=["예측 음성", "예측 양성"],
            yticklabels=["실제 음성", "실제 양성"],
        )
        plt.title(f"Confusion matrix: {name}")
        plt.xlabel("예측")
        plt.ylabel("실제")
        plt.tight_layout()
        plt.savefig(output_dir / f"confusion_matrix_{name}.png", dpi=160)
        plt.close()

    plt.figure(figsize=(7, 5))
    for name, (fpr, tpr, _thresholds) in roc_data.items():
        plt.plot(fpr, tpr, label=f"{name} (AUC={metrics[name]['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="grey")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curves.png", dpi=160)
    plt.close()
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="KLoSA 10차 노인 우울 위험 탐색 분석")
    parser.add_argument("--config", default="config.json")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    output_dir = Path(cfg.get("output_dir", "outputs"))
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = read_data(Path(cfg["data_path"]))
    analysis = build_analysis_frame(raw, cfg)
    if analysis.empty:
        raise ValueError("분석 대상 자료가 없습니다. 연령 및 결측 기준을 확인하세요.")

    analysis.to_csv(output_dir / "analysis_dataset.csv", index=False, encoding="utf-8-sig")
    summary = {
        "wave": 10,
        "source_file": Path(cfg["data_path"]).name,
        "raw_n": int(len(raw)),
        "eligible_complete_cesd_n": int(len(analysis)),
        "age_min": int(cfg.get("age_min", 65)),
        "age_mean": round(float(analysis["age"].mean()), 2),
        "cesd10_mean": round(float(analysis["cesd10_score"].mean()), 3),
        "cesd10_median": float(analysis["cesd10_score"].median()),
        "screen_positive_cutoff": float(cfg["depression_risk_cutoff"]),
        "screen_positive_n": int(analysis["depression_risk"].sum()),
        "screen_positive_pct": round(float(analysis["depression_risk"].mean() * 100), 2),
        "feature_missing_pct": analysis[
            ["sex", "social_group_count", "weekly_child_meet_count", "weekly_child_contact_count"]
        ].isna().mean().mul(100).round(2).to_dict(),
        "interpretation": (
            "Exploratory CES-D10 screening indicator only; not a clinical diagnosis. "
            "The cutoff is provisional and must be justified with validation literature."
        ),
        "survey_design_note": (
            "This exploratory prediction pipeline does not apply survey weights or "
            "complex-sample variance estimation; do not interpret prevalence as a "
            "design-weighted population estimate."
        ),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    metrics = evaluate_models(analysis, cfg, output_dir)
    (output_dir / "model_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    plt.figure(figsize=(7, 5))
    sns.histplot(analysis["cesd10_score"], discrete=True)
    plt.title("KLoSA 10th wave: CES-D10 score distribution (age 65+)")
    plt.xlabel("CES-D10 score (0-10)")
    plt.ylabel("응답자 수")
    plt.tight_layout()
    plt.savefig(output_dir / "cesd10_distribution.png", dpi=160)
    plt.close()

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n모델 성능")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"결과 저장 위치: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
