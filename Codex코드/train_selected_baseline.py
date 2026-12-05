from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from train_baseline_models import (
    DATA_DIR,
    evaluate_models,
    fit_and_save_final_models,
    load_training_base,
    prepare_model_frame,
    save_feature_importances,
    summarize_metrics,
)


SCENARIOS = {
    "minus_recent_days": [
        "last7d",
        "last14d",
    ],
    "v1_like_corrected": [
        "last7d",
        "last14d",
        "bat_code",
        "sp_throw_code",
        "lineup_all",
        "last5_hr_rate",
        "last10_hr_rate",
    ],
}

SCENARIO_NAME = "minus_recent_days"
OUTPUT_DIR = DATA_DIR / "model_outputs" / SCENARIO_NAME


def filter_columns(columns: list[str], banned_patterns: list[str]) -> list[str]:
    kept: list[str] = []
    for col in columns:
        if any(pattern in col for pattern in banned_patterns):
            continue
        kept.append(col)
    return kept


def main() -> None:
    full_df = load_training_base(DATA_DIR)
    X, y, numeric_columns, categorical_columns = prepare_model_frame(full_df)
    banned_patterns = SCENARIOS[SCENARIO_NAME]
    feature_columns = filter_columns(list(X.columns), banned_patterns)
    X = X[feature_columns].copy()
    numeric_columns = [col for col in numeric_columns if col in feature_columns]
    categorical_columns = [col for col in categorical_columns if col in feature_columns]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics, predictions = evaluate_models(
        full_df=full_df,
        X=X,
        y=y,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )
    summary = summarize_metrics(metrics)
    metrics.to_csv(OUTPUT_DIR / "baseline_metrics_by_fold.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(OUTPUT_DIR / "baseline_validation_predictions.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(OUTPUT_DIR / "baseline_metrics_summary.csv", index=False, encoding="utf-8-sig")

    model_paths = fit_and_save_final_models(
        X=X,
        y=y,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        output_dir=OUTPUT_DIR,
    )
    save_feature_importances(
        X=X,
        y=y,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        output_dir=OUTPUT_DIR,
    )

    manifest = {
        "scenario": SCENARIO_NAME,
        "training_rows": int(len(X)),
        "training_columns_before_encoding": int(len(X.columns)),
        "numeric_columns": len(numeric_columns),
        "categorical_columns": len(categorical_columns),
        "categorical_feature_names": categorical_columns,
        "best_model": summary.iloc[0]["model"] if not summary.empty else None,
        "output_dir": str(OUTPUT_DIR),
        "model_paths": {name: str(path) for name, path in model_paths.items()},
    }
    (OUTPUT_DIR / "baseline_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(summary.to_string(index=False))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
