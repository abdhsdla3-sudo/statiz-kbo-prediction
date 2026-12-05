from __future__ import annotations

import time
from dataclasses import dataclass, replace
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from statiz_api_client import StatizAPIClient
from statiz_live_feature_pipeline import FEATURE_COLUMNS, FeatureBuilderConfig, StatizFeatureBuilder


try:
    from lightgbm import LGBMClassifier
except ImportError:  # pragma: no cover - optional dependency
    LGBMClassifier = None

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - optional dependency
    XGBClassifier = None


BASE_NUMERIC_FEATURES = [
    "sp_fip_adv",
    "sp_whip_adv",
    "sp_kbb_adv",
    "sp_hr9_adv",
    "sp_qs_rate_adv",
    "sp_recent3_era_adv",
    "sp_recent3_whip_adv",
    "sp_rest_days_adv",
    "lineup_avg_wrcplus_adv",
    "lineup_avg_obp_adv",
    "lineup_avg_slg_adv",
    "lineup_avg_bbk_adv",
    "lineup_sum_waroff_adv",
    "lineup_vs_spHand_ops_adv",
    "lineup_recent7_ops_adv",
    "lineup_recent5_ops_adv",
    "lineup_recent5_pa_adv",
    "lineup_recent5_minus_season_ops_adv",
    "team_batting_ops_d30_adv",
    "team_pitching_era_d30_adv",
    "team_pitching_whip_d30_adv",
    "bullpen_fresh_adv",
    "bullpen_recent7_era_adv",
    "temperature",
    "humidity",
    "wind_speed",
    "rain_probability",
]


BASE_CATEGORICAL_FEATURES = [
    "away_team_code",
    "home_team_code",
    "stadium_code",
    "weather_code",
    "lineup_source",
]


DERIVED_NUMERIC_FEATURES = [
    "target_month",
    "target_dayofweek",
    "is_weekend",
    "game_time_hour",
]


TARGET_COLUMN = "home_win_label"


TEAM_CODE_TO_NAME = {
    "1001": "삼성",
    "2002": "KIA",
    "3001": "롯데",
    "5002": "LG",
    "6002": "두산",
    "7002": "한화",
    "9002": "SSG",
    "10001": "키움",
    "11001": "NC",
    "12001": "KT",
}


def _normalize_team_code(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except TypeError:
        pass
    if isinstance(value, (int, np.integer)):
        return str(value)
    if isinstance(value, (float, np.floating)) and value.is_integer():
        return str(int(value))
    text = str(value).strip()
    if text.endswith(".0"):
        try:
            return str(int(float(text)))
        except ValueError:
            return text
    return text


def team_code_to_name(value: Any) -> str:
    return TEAM_CODE_TO_NAME.get(_normalize_team_code(value), "")


def add_team_name_columns(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    for side in ("away", "home"):
        code_column = f"{side}_team_code"
        name_column = f"{side}_team_name"
        if code_column in output.columns:
            output[name_column] = output[code_column].map(team_code_to_name)
    return output


@dataclass
class ModelConfig:
    random_state: int = 42
    n_splits: int = 5
    min_training_rows: int = 40
    sleep_seconds: float = 0.0
    ignore_build_errors: bool = True
    training_window_days: int | None = None
    sample_weight_half_life_days: int | None = None


@dataclass
class TrainingBundle:
    best_model_name: str
    best_estimator: Any
    metrics_df: pd.DataFrame
    feature_columns: list[str]
    categorical_features: list[str]
    numeric_features: list[str]
    training_frame: pd.DataFrame


@dataclass
class StrategyResult:
    strategy_name: str
    training_window_days: int | None
    sample_weight_half_life_days: int | None
    best_model_name: str | None
    mean_log_loss: float | None
    mean_roc_auc: float | None
    mean_accuracy: float | None
    train_rows: int
    status: str
    note: str = ""


def _to_timestamp(value: str | date | datetime) -> pd.Timestamp:
    return pd.Timestamp(value)


def _date_range(start_date: str | date | datetime, end_date: str | date | datetime) -> list[pd.Timestamp]:
    dates = pd.date_range(_to_timestamp(start_date), _to_timestamp(end_date), freq="D")
    return [pd.Timestamp(item) for item in dates]


def _safe_log_loss(y_true: pd.Series, y_prob: np.ndarray) -> float:
    y_true = pd.Series(y_true).astype(int)
    if y_true.nunique() < 2:
        return float("nan")
    return float(log_loss(y_true, y_prob, labels=[0, 1]))


def _safe_auc(y_true: pd.Series, y_prob: np.ndarray) -> float:
    y_true = pd.Series(y_true).astype(int)
    if y_true.nunique() < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def _json_safe_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        if np.isnan(value):
            return None
        return round(float(value), 6)
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    return value


def apply_training_window(
    prepared_df: pd.DataFrame,
    training_window_days: int | None,
) -> pd.DataFrame:
    if prepared_df.empty or training_window_days is None or training_window_days <= 0:
        return prepared_df.copy()

    latest_date = prepared_df["target_date"].max()
    min_date = latest_date - pd.Timedelta(days=training_window_days)
    filtered = prepared_df[prepared_df["target_date"] >= min_date].copy()
    return filtered.reset_index(drop=True)


def build_recency_sample_weights(
    target_dates: pd.Series,
    half_life_days: int | None,
) -> np.ndarray | None:
    if half_life_days is None or half_life_days <= 0:
        return None
    if len(target_dates) == 0:
        return None

    dates = pd.to_datetime(target_dates, errors="coerce")
    latest_date = dates.max()
    days_ago = (latest_date - dates).dt.days.fillna(0).astype(float)
    weights = np.power(0.5, days_ago / float(half_life_days))
    return weights.to_numpy(dtype=float)


def fit_with_optional_sample_weight(
    estimator: Pipeline | VotingClassifier,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    sample_weight: np.ndarray | None,
) -> Pipeline | VotingClassifier:
    if sample_weight is None:
        estimator.fit(X_train, y_train)
        return estimator

    try:
        estimator.fit(X_train, y_train, model__sample_weight=sample_weight)
        return estimator
    except TypeError:
        estimator.fit(X_train, y_train)
        return estimator
    except ValueError:
        estimator.fit(X_train, y_train)
        return estimator


def build_feature_history(
    client: StatizAPIClient,
    start_date: str | date | datetime,
    end_date: str | date | datetime,
    builder: StatizFeatureBuilder | None = None,
    feature_config: FeatureBuilderConfig | None = None,
    model_config: ModelConfig | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    feature_builder = builder or StatizFeatureBuilder(client=client, config=feature_config)
    run_config = model_config or ModelConfig()

    frames: list[pd.DataFrame] = []
    errors: list[dict[str, str]] = []

    for current_date in _date_range(start_date, end_date):
        if verbose:
            print(f"[feature-build] {current_date.date().isoformat()}")
        try:
            daily_df = feature_builder.build_feature_table(current_date)
            if not daily_df.empty:
                frames.append(daily_df.reindex(columns=FEATURE_COLUMNS))
        except Exception as exc:
            if not run_config.ignore_build_errors:
                raise
            errors.append({"target_date": current_date.date().isoformat(), "error": str(exc)})
            if verbose:
                print(f"  skipped: {exc}")

        if run_config.sleep_seconds > 0:
            time.sleep(run_config.sleep_seconds)

    if verbose and errors:
        print(f"[feature-build] skipped {len(errors)} dates due to errors")

    if not frames:
        return pd.DataFrame(columns=FEATURE_COLUMNS)

    history_df = pd.concat(frames, ignore_index=True)
    history_df = history_df.drop_duplicates(subset=["target_date", "game_id"], keep="last")
    history_df = history_df.sort_values(["target_date", "game_id"]).reset_index(drop=True)
    return history_df.reindex(columns=FEATURE_COLUMNS)


def prepare_model_frame(feature_df: pd.DataFrame) -> pd.DataFrame:
    if feature_df.empty:
        return pd.DataFrame()

    df = feature_df.copy().reindex(columns=FEATURE_COLUMNS)
    df["target_date"] = pd.to_datetime(df["target_date"], errors="coerce")
    df = df[df["target_date"].notna()].copy()

    df["game_time"] = df["game_time"].astype(str)
    extracted_hour = df["game_time"].str.extract(r"(?P<hour>\d{1,2})")
    df["game_time_hour"] = pd.to_numeric(extracted_hour["hour"], errors="coerce")
    df["target_month"] = df["target_date"].dt.month
    df["target_dayofweek"] = df["target_date"].dt.dayofweek
    df["is_weekend"] = (df["target_dayofweek"] >= 5).astype(int)

    for column in BASE_CATEGORICAL_FEATURES:
        df[column] = df[column].astype("string")

    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    df = df[df[TARGET_COLUMN].isin([0, 1])].copy()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)
    df = df.sort_values(["target_date", "game_id"]).reset_index(drop=True)

    ordered_columns = (
        ["target_date", "game_id"]
        + BASE_NUMERIC_FEATURES
        + DERIVED_NUMERIC_FEATURES
        + BASE_CATEGORICAL_FEATURES
        + [TARGET_COLUMN]
    )
    return df.reindex(columns=ordered_columns)


def make_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def build_estimators(
    numeric_features: list[str],
    categorical_features: list[str],
    random_state: int = 42,
) -> dict[str, Pipeline]:
    estimators: dict[str, Pipeline] = {}

    def make_pipeline(estimator: Any) -> Pipeline:
        return Pipeline(
            steps=[
                ("preprocessor", make_preprocessor(numeric_features, categorical_features)),
                ("model", estimator),
            ]
        )

    estimators["logreg"] = make_pipeline(
        LogisticRegression(max_iter=2000, solver="lbfgs", random_state=random_state)
    )

    estimators["rf"] = make_pipeline(
        RandomForestClassifier(
            n_estimators=400,
            max_depth=8,
            min_samples_leaf=4,
            min_samples_split=8,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        )
    )

    estimators["hgb"] = make_pipeline(
        HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_depth=6,
            max_iter=300,
            random_state=random_state,
        )
    )

    if LGBMClassifier is not None:
        estimators["lightgbm"] = make_pipeline(
            LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=6,
                num_leaves=31,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=random_state,
                verbose=-1,
            )
        )

    if XGBClassifier is not None:
        estimators["xgboost"] = make_pipeline(
            XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=random_state,
            )
        )

    ensemble_names = [name for name in ["lightgbm", "xgboost", "hgb", "rf", "logreg"] if name in estimators]
    ensemble_weights = []
    weight_map = {
        "lightgbm": 0.40,
        "xgboost": 0.30,
        "hgb": 0.35,
        "rf": 0.15,
        "logreg": 0.15,
    }
    for name in ensemble_names:
        ensemble_weights.append(weight_map.get(name, 0.20))

    ensemble_estimators = [(name, clone(estimators[name])) for name in ensemble_names]
    estimators["ensemble"] = VotingClassifier(
        estimators=ensemble_estimators,
        voting="soft",
        weights=ensemble_weights,
        flatten_transform=False,
        n_jobs=-1,
    )

    return estimators


def evaluate_estimators(
    prepared_df: pd.DataFrame,
    estimators: dict[str, Pipeline | VotingClassifier],
    numeric_features: list[str],
    categorical_features: list[str],
    model_config: ModelConfig | None = None,
) -> pd.DataFrame:
    run_config = model_config or ModelConfig()
    if prepared_df.empty:
        raise ValueError("Prepared training frame is empty.")
    if len(prepared_df) < run_config.min_training_rows:
        raise ValueError(f"Need at least {run_config.min_training_rows} labeled rows to train a model.")

    unique_dates = prepared_df["target_date"].nunique()
    max_splits = min(run_config.n_splits, max(unique_dates - 1, 1), max(len(prepared_df) - 1, 1))
    if max_splits < 2:
        raise ValueError("Need at least 3 chronological training dates for TimeSeriesSplit evaluation.")

    X = prepared_df[numeric_features + categorical_features]
    y = prepared_df[TARGET_COLUMN].astype(int)
    recency_weights = build_recency_sample_weights(
        prepared_df["target_date"],
        run_config.sample_weight_half_life_days,
    )
    splitter = TimeSeriesSplit(n_splits=max_splits)

    metrics_rows: list[dict[str, Any]] = []
    for model_name, estimator in estimators.items():
        fold_rows: list[dict[str, Any]] = []
        for fold_idx, (train_idx, valid_idx) in enumerate(splitter.split(X), start=1):
            X_train = X.iloc[train_idx]
            y_train = y.iloc[train_idx]
            X_valid = X.iloc[valid_idx]
            y_valid = y.iloc[valid_idx]
            train_sample_weight = None if recency_weights is None else recency_weights[train_idx]

            model = clone(estimator)
            fit_with_optional_sample_weight(model, X_train, y_train, train_sample_weight)
            y_prob = model.predict_proba(X_valid)[:, 1]
            y_pred = (y_prob >= 0.5).astype(int)

            fold_rows.append(
                {
                    "model": model_name,
                    "fold": fold_idx,
                    "train_rows": len(train_idx),
                    "valid_rows": len(valid_idx),
                    "log_loss": _safe_log_loss(y_valid, y_prob),
                    "roc_auc": _safe_auc(y_valid, y_prob),
                    "accuracy": float(accuracy_score(y_valid, y_pred)),
                }
            )

        fold_df = pd.DataFrame(fold_rows)
        metrics_rows.append(
            {
                "model": model_name,
                "cv_folds": len(fold_df),
                "mean_log_loss": float(fold_df["log_loss"].mean(skipna=True)),
                "mean_roc_auc": float(fold_df["roc_auc"].mean(skipna=True)),
                "mean_accuracy": float(fold_df["accuracy"].mean(skipna=True)),
            }
        )

    metrics_df = pd.DataFrame(metrics_rows).sort_values(
        by=["mean_log_loss", "mean_roc_auc", "mean_accuracy"],
        ascending=[True, False, False],
    ).reset_index(drop=True)
    return metrics_df


def train_matchup_model(
    feature_df: pd.DataFrame,
    model_config: ModelConfig | None = None,
) -> TrainingBundle:
    run_config = model_config or ModelConfig()
    prepared_df = prepare_model_frame(feature_df)
    prepared_df = apply_training_window(prepared_df, run_config.training_window_days)

    numeric_features = BASE_NUMERIC_FEATURES + DERIVED_NUMERIC_FEATURES
    categorical_features = BASE_CATEGORICAL_FEATURES

    estimators = build_estimators(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        random_state=run_config.random_state,
    )
    metrics_df = evaluate_estimators(
        prepared_df=prepared_df,
        estimators=estimators,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        model_config=run_config,
    )

    best_model_name = str(metrics_df.iloc[0]["model"])
    best_estimator = clone(estimators[best_model_name])
    X = prepared_df[numeric_features + categorical_features]
    y = prepared_df[TARGET_COLUMN].astype(int)
    recency_weights = build_recency_sample_weights(
        prepared_df["target_date"],
        run_config.sample_weight_half_life_days,
    )
    fit_with_optional_sample_weight(best_estimator, X, y, recency_weights)

    return TrainingBundle(
        best_model_name=best_model_name,
        best_estimator=best_estimator,
        metrics_df=metrics_df,
        feature_columns=numeric_features + categorical_features,
        categorical_features=categorical_features,
        numeric_features=numeric_features,
        training_frame=prepared_df,
    )


def compare_training_strategies(
    feature_df: pd.DataFrame,
    strategies: list[dict[str, Any]],
    base_model_config: ModelConfig | None = None,
) -> pd.DataFrame:
    prepared_df = prepare_model_frame(feature_df)
    base_config = base_model_config or ModelConfig()
    numeric_features = BASE_NUMERIC_FEATURES + DERIVED_NUMERIC_FEATURES
    categorical_features = BASE_CATEGORICAL_FEATURES

    results: list[StrategyResult] = []
    for strategy in strategies:
        strategy_name = str(strategy.get("name", f"strategy_{len(results) + 1}"))
        config = replace(base_config)
        for field_name in ["training_window_days", "sample_weight_half_life_days", "n_splits", "min_training_rows"]:
            if field_name in strategy:
                setattr(config, field_name, strategy[field_name])

        candidate_df = apply_training_window(prepared_df, config.training_window_days)
        if candidate_df.empty:
            results.append(
                StrategyResult(
                    strategy_name=strategy_name,
                    training_window_days=config.training_window_days,
                    sample_weight_half_life_days=config.sample_weight_half_life_days,
                    best_model_name=None,
                    mean_log_loss=None,
                    mean_roc_auc=None,
                    mean_accuracy=None,
                    train_rows=0,
                    status="skipped",
                    note="No rows after applying training window.",
                )
            )
            continue

        try:
            estimators = build_estimators(
                numeric_features=numeric_features,
                categorical_features=categorical_features,
                random_state=config.random_state,
            )
            metrics_df = evaluate_estimators(
                prepared_df=candidate_df,
                estimators=estimators,
                numeric_features=numeric_features,
                categorical_features=categorical_features,
                model_config=config,
            )
            best_row = metrics_df.iloc[0]
            results.append(
                StrategyResult(
                    strategy_name=strategy_name,
                    training_window_days=config.training_window_days,
                    sample_weight_half_life_days=config.sample_weight_half_life_days,
                    best_model_name=str(best_row["model"]),
                    mean_log_loss=float(best_row["mean_log_loss"]),
                    mean_roc_auc=float(best_row["mean_roc_auc"]),
                    mean_accuracy=float(best_row["mean_accuracy"]),
                    train_rows=int(len(candidate_df)),
                    status="ok",
                )
            )
        except Exception as exc:
            results.append(
                StrategyResult(
                    strategy_name=strategy_name,
                    training_window_days=config.training_window_days,
                    sample_weight_half_life_days=config.sample_weight_half_life_days,
                    best_model_name=None,
                    mean_log_loss=None,
                    mean_roc_auc=None,
                    mean_accuracy=None,
                    train_rows=int(len(candidate_df)),
                    status="error",
                    note=str(exc),
                )
            )

    return pd.DataFrame([result.__dict__ for result in results]).sort_values(
        by=["status", "mean_log_loss", "mean_roc_auc", "mean_accuracy"],
        ascending=[True, True, False, False],
        na_position="last",
    ).reset_index(drop=True)


def predict_with_bundle(bundle: TrainingBundle, feature_df: pd.DataFrame) -> pd.DataFrame:
    prepared = prepare_model_frame(feature_df)
    if prepared.empty:
        prepared = feature_df.copy()
        prepared["target_date"] = pd.to_datetime(prepared["target_date"], errors="coerce")
        prepared["game_time"] = prepared["game_time"].astype(str)
        extracted_hour = prepared["game_time"].str.extract(r"(?P<hour>\d{1,2})")
        prepared["game_time_hour"] = pd.to_numeric(extracted_hour["hour"], errors="coerce")
        prepared["target_month"] = prepared["target_date"].dt.month
        prepared["target_dayofweek"] = prepared["target_date"].dt.dayofweek
        prepared["is_weekend"] = (prepared["target_dayofweek"] >= 5).astype(int)
        for column in BASE_CATEGORICAL_FEATURES:
            prepared[column] = prepared[column].astype("string")

    model_input = prepared.reindex(columns=bundle.feature_columns)
    probabilities = bundle.best_estimator.predict_proba(model_input)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    output = add_team_name_columns(feature_df)
    output["pred_home_win_probability"] = probabilities
    output["pred_home_win"] = predictions
    output["pred_model_name"] = bundle.best_model_name
    return output


def build_prediction_json_payload(
    bundle: TrainingBundle,
    prediction_df: pd.DataFrame,
    history_start_date: str | date | datetime | None = None,
    history_end_date: str | date | datetime | None = None,
    predict_date: str | date | datetime | None = None,
    generated_at: str | date | datetime | None = None,
) -> dict[str, Any]:
    metrics_row: dict[str, Any] = {}
    if not bundle.metrics_df.empty:
        matched = bundle.metrics_df[bundle.metrics_df["model"] == bundle.best_model_name]
        if matched.empty:
            matched = bundle.metrics_df.iloc[[0]]
        metrics_row = {
            key: _json_safe_value(value)
            for key, value in matched.iloc[0].to_dict().items()
        }

    resolved_predict_date = predict_date
    if resolved_predict_date is None and not prediction_df.empty and "target_date" in prediction_df.columns:
        first_date = prediction_df.iloc[0].get("target_date")
        if first_date is not None:
            resolved_predict_date = first_date

    predictions: list[dict[str, Any]] = []
    for row in prediction_df.to_dict(orient="records"):
        home_team_code = _json_safe_value(row.get("home_team_code"))
        away_team_code = _json_safe_value(row.get("away_team_code"))
        home_team_name = _json_safe_value(row.get("home_team_name")) or team_code_to_name(home_team_code)
        away_team_name = _json_safe_value(row.get("away_team_name")) or team_code_to_name(away_team_code)
        home_probability = _json_safe_value(row.get("pred_home_win_probability"))
        if home_probability is None:
            away_probability = None
        else:
            away_probability = round(1.0 - float(home_probability), 6)

        pred_home_win = _json_safe_value(row.get("pred_home_win"))
        predicted_winner_team_code = home_team_code if pred_home_win == 1 else away_team_code
        predicted_winner_team_name = home_team_name if pred_home_win == 1 else away_team_name

        predictions.append(
            {
                "target_date": _json_safe_value(row.get("target_date")),
                "game_id": _json_safe_value(row.get("game_id")),
                "away_team_code": away_team_code,
                "away_team_name": away_team_name,
                "home_team_code": home_team_code,
                "home_team_name": home_team_name,
                "stadium_code": _json_safe_value(row.get("stadium_code")),
                "game_time": _json_safe_value(row.get("game_time")),
                "lineup_source": _json_safe_value(row.get("lineup_source")),
                "pred_home_win_probability": home_probability,
                "pred_away_win_probability": away_probability,
                "pred_home_win": pred_home_win,
                "predicted_winner_team_code": predicted_winner_team_code,
                "predicted_winner_team_name": predicted_winner_team_name,
                "pred_model_name": _json_safe_value(row.get("pred_model_name")),
            }
        )

    return {
        "generated_at": _json_safe_value(generated_at or datetime.now()),
        "predict_date": _json_safe_value(resolved_predict_date),
        "history_window": {
            "start_date": _json_safe_value(history_start_date),
            "end_date": _json_safe_value(history_end_date),
        },
        "model_summary": {
            "best_model_name": bundle.best_model_name,
            "cv_metrics": metrics_row,
            "training_rows": int(len(bundle.training_frame)),
            "feature_count": int(len(bundle.feature_columns)),
        },
        "prediction_count": int(len(predictions)),
        "predictions": predictions,
    }
