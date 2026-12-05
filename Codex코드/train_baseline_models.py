from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
OUTPUT_ROOT = DATA_DIR / "model_outputs"


def clip_probabilities(prob: np.ndarray) -> np.ndarray:
    return np.clip(prob, 1e-6, 1 - 1e-6)


def load_training_base(data_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(data_dir / "training_base.csv", encoding="utf-8-sig")
    df["game_date"] = pd.to_datetime(df["game_date"], errors="coerce")
    return df


def resolve_output_dir(df: pd.DataFrame) -> Path:
    if "feature_version" not in df.columns:
        return OUTPUT_ROOT / "unknown"
    versions = df["feature_version"].dropna().astype(str)
    version = versions.mode().iat[0] if not versions.empty else "unknown"
    return OUTPUT_ROOT / version


def prepare_model_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    working = df[df["home_win"].notna()].copy()
    working["home_win"] = working["home_win"].astype(int)
    working["start_hour"] = pd.to_datetime(working["hm"], format="%H:%M:%S", errors="coerce").dt.hour

    excluded_columns = {
        "s_no",
        "state",
        "leagueType",
        "year",
        "halfYear",
        "hm",
        "gameDate",
        "gameDateResume",
        "awaySPName",
        "homeSPName",
        "awayScore",
        "homeScore",
        "query_date",
        "fetched_at",
        "game_date",
        "start_datetime",
        "home_win",
        "feature_version",
    }

    categorical_columns = [
        col
        for col in [
            "homeTeam",
            "awayTeam",
            "homeSP",
            "awaySP",
            "s_code",
            "weather",
            "windDirection",
            "month",
            "week",
            "home_sp_throw_code",
            "away_sp_throw_code",
        ]
        if col in working.columns and col not in excluded_columns
    ]
    for col in categorical_columns:
        working[col] = working[col].astype("Int64").astype(str)

    feature_columns = [col for col in working.columns if col not in excluded_columns]
    all_null_columns = [col for col in feature_columns if working[col].isna().all()]
    feature_columns = [col for col in feature_columns if col not in all_null_columns]

    constant_columns = []
    for col in feature_columns:
        nunique = working[col].nunique(dropna=False)
        if nunique <= 1:
            constant_columns.append(col)
    feature_columns = [col for col in feature_columns if col not in constant_columns]
    categorical_columns = [col for col in categorical_columns if col in feature_columns]
    numeric_columns = [col for col in feature_columns if col not in categorical_columns]

    X = working[feature_columns].copy()
    y = working["home_win"].copy()
    return X, y, numeric_columns, categorical_columns


def build_preprocessor(numeric_columns: list[str], categorical_columns: list[str]) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_columns),
            ("cat", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )


def build_models() -> dict[str, object]:
    return {
        "lightgbm": LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            min_child_samples=20,
            random_state=42,
            objective="binary",
            verbose=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=4,
            min_child_weight=2,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_alpha=0.0,
            reg_lambda=1.0,
            random_state=42,
            objective="binary:logistic",
            eval_metric="logloss",
            n_jobs=0,
            tree_method="hist",
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=4,
            min_samples_split=8,
            random_state=42,
            n_jobs=-1,
        ),
    }


def build_folds(frame: pd.DataFrame) -> list[tuple[int, np.ndarray, np.ndarray]]:
    folds: list[tuple[int, np.ndarray, np.ndarray]] = []
    labeled = frame[frame["home_win"].notna()].copy()
    years = sorted(labeled["year"].dropna().astype(int).unique())
    for val_year in years[1:]:
        train_mask = labeled["year"] < val_year
        valid_mask = labeled["year"] == val_year
        if train_mask.sum() == 0 or valid_mask.sum() == 0:
            continue
        folds.append((val_year, labeled.index[train_mask].to_numpy(), labeled.index[valid_mask].to_numpy()))
    return folds


def safe_auc(y_true: pd.Series, y_prob: np.ndarray) -> float:
    if pd.Series(y_true).nunique() < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def evaluate_models(
    full_df: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    folds = build_folds(full_df)
    models = build_models()
    metric_rows: list[dict] = []
    prediction_rows: list[dict] = []

    for model_name, estimator in models.items():
        for val_year, train_indices, valid_indices in folds:
            X_train = X.loc[train_indices]
            y_train = y.loc[train_indices]
            X_valid = X.loc[valid_indices]
            y_valid = y.loc[valid_indices]

            pipeline = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(numeric_columns, categorical_columns)),
                    ("model", estimator),
                ]
            )
            pipeline.fit(X_train, y_train)
            y_prob = clip_probabilities(pipeline.predict_proba(X_valid)[:, 1])
            y_pred = (y_prob >= 0.5).astype(int)

            metric_rows.append(
                {
                    "model": model_name,
                    "validation_year": val_year,
                    "train_rows": int(len(X_train)),
                    "valid_rows": int(len(X_valid)),
                    "accuracy": float(accuracy_score(y_valid, y_pred)),
                    "logloss": float(log_loss(y_valid, y_prob)),
                    "brier": float(brier_score_loss(y_valid, y_prob)),
                    "roc_auc": safe_auc(y_valid, y_prob),
                }
            )

            fold_meta = full_df.loc[valid_indices, ["s_no", "year", "game_date", "home_win"]].copy()
            fold_meta["model"] = model_name
            fold_meta["validation_year"] = val_year
            fold_meta["pred_home_win_prob"] = y_prob
            fold_meta["pred_home_win"] = y_pred
            prediction_rows.extend(fold_meta.to_dict("records"))

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.DataFrame(prediction_rows)
    return metrics, predictions


def summarize_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    summary = (
        metrics.groupby("model", as_index=False)
        .agg(
            folds=("validation_year", "count"),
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
    return summary


def fit_and_save_final_models(
    X: pd.DataFrame,
    y: pd.Series,
    numeric_columns: list[str],
    categorical_columns: list[str],
    output_dir: Path,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    model_paths: dict[str, Path] = {}
    for model_name, estimator in build_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(numeric_columns, categorical_columns)),
                ("model", estimator),
            ]
        )
        pipeline.fit(X, y)
        model_path = output_dir / f"{model_name}_pipeline.joblib"
        dump(pipeline, model_path)
        model_paths[model_name] = model_path
    return model_paths


def save_feature_importances(
    X: pd.DataFrame,
    y: pd.Series,
    numeric_columns: list[str],
    categorical_columns: list[str],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for model_name, estimator in build_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(numeric_columns, categorical_columns)),
                ("model", estimator),
            ]
        )
        pipeline.fit(X, y)
        model = pipeline.named_steps["model"]
        preprocessor = pipeline.named_steps["preprocessor"]
        feature_names = preprocessor.get_feature_names_out()

        if not hasattr(model, "feature_importances_"):
            continue

        importance = pd.DataFrame(
            {
                "feature": feature_names,
                "importance": model.feature_importances_,
            }
        ).sort_values("importance", ascending=False)
        importance.to_csv(
            output_dir / f"{model_name}_feature_importance.csv",
            index=False,
            encoding="utf-8-sig",
        )


def main() -> None:
    full_df = load_training_base(DATA_DIR)
    output_dir = resolve_output_dir(full_df)
    output_dir.mkdir(parents=True, exist_ok=True)
    X, y, numeric_columns, categorical_columns = prepare_model_frame(full_df)

    metrics, predictions = evaluate_models(
        full_df=full_df,
        X=X,
        y=y,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )
    summary = summarize_metrics(metrics)
    metrics.to_csv(output_dir / "baseline_metrics_by_fold.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(output_dir / "baseline_validation_predictions.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "baseline_metrics_summary.csv", index=False, encoding="utf-8-sig")

    model_paths = fit_and_save_final_models(
        X=X,
        y=y,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        output_dir=output_dir,
    )
    save_feature_importances(
        X=X,
        y=y,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        output_dir=output_dir,
    )

    best_model = summary.iloc[0]["model"] if not summary.empty else None
    manifest = {
        "training_rows": int(len(X)),
        "training_columns_before_encoding": int(len(X.columns)),
        "numeric_columns": len(numeric_columns),
        "categorical_columns": len(categorical_columns),
        "categorical_feature_names": categorical_columns,
        "best_model": best_model,
        "feature_version": str(full_df.get("feature_version", pd.Series(["unknown"])).dropna().astype(str).mode().iat[0]),
        "output_dir": str(output_dir),
        "model_paths": {name: str(path) for name, path in model_paths.items()},
    }
    (output_dir / "baseline_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(summary.to_string(index=False))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
