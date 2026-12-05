from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import Pipeline

from train_baseline_models import (
    DATA_DIR,
    build_folds,
    build_models,
    build_preprocessor,
    clip_probabilities,
    load_training_base,
    prepare_model_frame,
    safe_auc,
)


SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = DATA_DIR / "model_outputs" / "v2"


SCENARIOS = {
    "full_v2": [],
    "minus_bullpen": ["bullpen_", "last1d_"],
    "minus_recent_days": ["last7d", "last14d"],
    "minus_handedness": ["bat_code", "sp_throw_code"],
    "minus_lineup_all": ["lineup_all"],
    "minus_recent_handedness_lineup_all": ["last7d", "last14d", "bat_code", "sp_throw_code", "lineup_all"],
    "v1_like_corrected": [
        "last7d",
        "last14d",
        "bat_code",
        "sp_throw_code",
        "lineup_all",
        "last5_hr_rate",
        "last10_hr_rate",
    ],
    "v1_like_corrected_minus_bullpen": [
        "last7d",
        "last14d",
        "bat_code",
        "sp_throw_code",
        "lineup_all",
        "last5_hr_rate",
        "last10_hr_rate",
        "bullpen_",
        "last1d_",
    ],
}

MODEL_NAMES = ["lightgbm", "random_forest"]


def scenario_columns(columns: list[str], banned_patterns: list[str]) -> list[str]:
    if not banned_patterns:
        return columns
    kept = []
    for col in columns:
        if any(pattern in col for pattern in banned_patterns):
            continue
        kept.append(col)
    return kept


def evaluate_scenarios() -> pd.DataFrame:
    full_df = load_training_base(DATA_DIR)
    X, y, numeric_columns, categorical_columns = prepare_model_frame(full_df)
    folds = build_folds(full_df)
    models = build_models()
    selected_models = {name: models[name] for name in MODEL_NAMES}

    rows: list[dict] = []
    for scenario_name, banned_patterns in SCENARIOS.items():
        feature_columns = scenario_columns(list(X.columns), banned_patterns)
        scenario_X = X[feature_columns].copy()
        scenario_numeric = [col for col in numeric_columns if col in feature_columns]
        scenario_categorical = [col for col in categorical_columns if col in feature_columns]

        for model_name, estimator in selected_models.items():
            for val_year, train_indices, valid_indices in folds:
                pipeline = Pipeline(
                    steps=[
                        ("preprocessor", build_preprocessor(scenario_numeric, scenario_categorical)),
                        ("model", estimator),
                    ]
                )
                X_train = scenario_X.loc[train_indices]
                y_train = y.loc[train_indices]
                X_valid = scenario_X.loc[valid_indices]
                y_valid = y.loc[valid_indices]

                pipeline.fit(X_train, y_train)
                y_prob = clip_probabilities(pipeline.predict_proba(X_valid)[:, 1])
                y_pred = (y_prob >= 0.5).astype(int)
                rows.append(
                    {
                        "scenario": scenario_name,
                        "model": model_name,
                        "validation_year": val_year,
                        "feature_count": len(feature_columns),
                        "accuracy": float(accuracy_score(y_valid, y_pred)),
                        "logloss": float(log_loss(y_valid, y_prob)),
                        "brier": float(brier_score_loss(y_valid, y_prob)),
                        "roc_auc": safe_auc(y_valid, y_prob),
                    }
                )

    return pd.DataFrame(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics = evaluate_scenarios()
    metrics.to_csv(OUTPUT_DIR / "ablation_metrics_by_fold.csv", index=False, encoding="utf-8-sig")

    summary = (
        metrics.groupby(["scenario", "model"], as_index=False)
        .agg(
            folds=("validation_year", "count"),
            feature_count=("feature_count", "max"),
            mean_accuracy=("accuracy", "mean"),
            mean_logloss=("logloss", "mean"),
            mean_brier=("brier", "mean"),
            mean_roc_auc=("roc_auc", "mean"),
        )
        .sort_values(
            by=["mean_accuracy", "mean_logloss", "mean_brier", "mean_roc_auc"],
            ascending=[False, True, True, False],
        )
        .reset_index(drop=True)
    )
    summary.to_csv(OUTPUT_DIR / "ablation_metrics_summary.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
