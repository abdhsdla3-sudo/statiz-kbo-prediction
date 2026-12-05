from __future__ import annotations

"""Training and inference pipeline for the Statiz game-level classifier.

This module converts raw matchup feature rows into a model-ready frame, compares several
time-aware classifiers, fits the best one, and applies the trained bundle to future games.
"""

import time
from dataclasses import dataclass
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


# Numeric matchup features are expressed as home-vs-away advantages so each row stays
# team-order invariant. Weather intensity and starter-vs-opponent summaries also live here.
BASE_NUMERIC_FEATURES = [
    "team_stadium_games_adv",
    "team_stadium_win_rate_adv",
    "team_stadium_run_diff_adv",
    "sp_fip_adv",
    "sp_whip_adv",
    "sp_kbb_adv",
    "sp_hr9_adv",
    "sp_qs_rate_adv",
    "sp_recent3_era_adv",
    "sp_recent3_whip_adv",
    "sp_rest_days_adv",
    "sp_vs_opp_starts_adv",
    "sp_vs_opp_ip_adv",
    "sp_vs_opp_era_adv",
    "sp_vs_opp_whip_adv",
    "sp_vs_opp_ops_adv",
    "lineup_avg_wrcplus_adv",
    "lineup_avg_obp_adv",
    "lineup_avg_slg_adv",
    "lineup_avg_bbk_adv",
    "lineup_sum_waroff_adv",
    "lineup_vs_spHand_ops_adv",
    "lineup_recent7_ops_adv",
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


# Code-like weather/stadium fields are treated as categories because their raw numeric values
# are identifiers, not ordered measurements.
BASE_CATEGORICAL_FEATURES = [
    "away_team_code",
    "home_team_code",
    "stadium_code",
    "weather_code",
    "wind_direction",
    "lineup_source",
]


DERIVED_NUMERIC_FEATURES = [
    "target_month",
    "target_dayofweek",
    "is_weekend",
    "game_time_hour",
]


TARGET_COLUMN = "home_win_label"


@dataclass
class ModelConfig:
    """Runtime controls for feature building, cross-validation, and training robustness."""
    random_state: int = 42
    n_splits: int = 5
    min_training_rows: int = 40
    sleep_seconds: float = 0.0
    ignore_build_errors: bool = True


@dataclass
class TrainingBundle:
    """Everything needed to reuse the fitted model for later predictions."""
    best_model_name: str
    best_estimator: Any
    metrics_df: pd.DataFrame
    feature_columns: list[str]
    categorical_features: list[str]
    numeric_features: list[str]
    training_frame: pd.DataFrame
    reference_feature_frame: pd.DataFrame


def _to_timestamp(value: str | date | datetime) -> pd.Timestamp:
    """Normalize a date-like input to pandas Timestamp."""
    return pd.Timestamp(value)


def _date_range(start_date: str | date | datetime, end_date: str | date | datetime) -> list[pd.Timestamp]:
    """Create an inclusive day-by-day date list."""
    dates = pd.date_range(_to_timestamp(start_date), _to_timestamp(end_date), freq="D")
    return [pd.Timestamp(item) for item in dates]


def _safe_log_loss(y_true: pd.Series, y_prob: np.ndarray) -> float:
    """Compute log loss only when both classes are present in the validation fold."""
    y_true = pd.Series(y_true).astype(int)
    if y_true.nunique() < 2:
        return float("nan")
    return float(log_loss(y_true, y_prob, labels=[0, 1]))


def _safe_auc(y_true: pd.Series, y_prob: np.ndarray) -> float:
    """Compute ROC-AUC only when both classes are present in the validation fold."""
    y_true = pd.Series(y_true).astype(int)
    if y_true.nunique() < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def _json_safe_value(value: Any) -> Any:
    """Convert pandas / numpy values into JSON-friendly built-in Python types."""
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


def _available_feature_columns(prepared_df: pd.DataFrame, columns: list[str]) -> list[str]:
    """Keep only features that contain at least one observed value in the current history window."""
    return [column for column in columns if column in prepared_df.columns and prepared_df[column].notna().any()]


def _model_frame_columns() -> list[str]:
    """Return the canonical column order for the prepared training / prediction frame."""
    return (
        ["target_date", "game_id"]
        + BASE_NUMERIC_FEATURES
        + DERIVED_NUMERIC_FEATURES
        + BASE_CATEGORICAL_FEATURES
        + [TARGET_COLUMN]
    )


def _augment_team_stadium_history(
    feature_df: pd.DataFrame,
    reference_df: pd.DataFrame | None = None,
    stabilization_games: float = 6.0,
) -> pd.DataFrame:
    """Add no-leak team-by-stadium performance priors.

    For each row we look at how the home team and away team performed at the current stadium
    before this game. When `reference_df` is provided, it seeds the history so future prediction
    rows can inherit priors from the trained historical dataset.
    """
    if feature_df.empty:
        return feature_df.copy()

    def prepare_source(df: pd.DataFrame) -> pd.DataFrame:
        prepared = df.copy().reindex(columns=FEATURE_COLUMNS)
        prepared["target_date"] = pd.to_datetime(prepared["target_date"], errors="coerce")
        prepared["game_id"] = pd.to_numeric(prepared["game_id"], errors="coerce")
        return prepared[prepared["target_date"].notna()].copy()

    def key(team_code: Any, stadium_code: Any) -> tuple[str, str] | None:
        if pd.isna(team_code) or pd.isna(stadium_code):
            return None
        return (str(team_code), str(stadium_code))

    def snapshot(state: dict[str, float] | None) -> tuple[float, float, float]:
        if not state:
            return 0.0, 0.5, 0.0
        games = float(state["games"])
        wins = float(state["wins"])
        run_diff = float(state["run_diff"])
        win_rate = (wins + (0.5 * stabilization_games)) / (games + stabilization_games)
        avg_run_diff = run_diff / (games + stabilization_games)
        return games, win_rate, avg_run_diff

    def update_state(
        states: dict[tuple[str, str], dict[str, float]],
        team_code: Any,
        stadium_code: Any,
        runs_scored: Any,
        runs_allowed: Any,
    ) -> None:
        state_key = key(team_code, stadium_code)
        scored = pd.to_numeric(runs_scored, errors="coerce")
        allowed = pd.to_numeric(runs_allowed, errors="coerce")
        if state_key is None or pd.isna(scored) or pd.isna(allowed):
            return
        state = states.setdefault(state_key, {"games": 0.0, "wins": 0.0, "run_diff": 0.0})
        state["games"] += 1.0
        state["wins"] += float(scored > allowed)
        state["run_diff"] += float(scored - allowed)

    states: dict[tuple[str, str], dict[str, float]] = {}

    if reference_df is not None and not reference_df.empty:
        reference = prepare_source(reference_df).sort_values(["target_date", "game_id"])
        for _, row in reference.iterrows():
            update_state(states, row.get("home_team_code"), row.get("stadium_code"), row.get("home_score"), row.get("away_score"))
            update_state(states, row.get("away_team_code"), row.get("stadium_code"), row.get("away_score"), row.get("home_score"))

    working = prepare_source(feature_df).sort_values(["target_date", "game_id"]).copy()
    games_adv: list[float] = []
    win_rate_adv: list[float] = []
    run_diff_adv: list[float] = []

    for _, row in working.iterrows():
        home_games, home_win_rate, home_run_diff = snapshot(states.get(key(row.get("home_team_code"), row.get("stadium_code"))))
        away_games, away_win_rate, away_run_diff = snapshot(states.get(key(row.get("away_team_code"), row.get("stadium_code"))))

        games_adv.append(home_games - away_games)
        win_rate_adv.append(home_win_rate - away_win_rate)
        run_diff_adv.append(home_run_diff - away_run_diff)

        update_state(states, row.get("home_team_code"), row.get("stadium_code"), row.get("home_score"), row.get("away_score"))
        update_state(states, row.get("away_team_code"), row.get("stadium_code"), row.get("away_score"), row.get("home_score"))

    working["team_stadium_games_adv"] = games_adv
    working["team_stadium_win_rate_adv"] = win_rate_adv
    working["team_stadium_run_diff_adv"] = run_diff_adv
    return working


def build_feature_history(
    client: StatizAPIClient,
    start_date: str | date | datetime,
    end_date: str | date | datetime,
    builder: StatizFeatureBuilder | None = None,
    feature_config: FeatureBuilderConfig | None = None,
    model_config: ModelConfig | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Build the full historical feature table by walking through the requested date range."""
    feature_builder = builder or StatizFeatureBuilder(client=client, config=feature_config)
    run_config = model_config or ModelConfig()

    frames: list[pd.DataFrame] = []
    errors: list[dict[str, str]] = []
    empty_dates: list[str] = []

    for current_date in _date_range(start_date, end_date):
        if verbose:
            print(f"[feature-build] {current_date.date().isoformat()}")
        try:
            daily_df = feature_builder.build_feature_table(current_date)
            build_errors = list(getattr(feature_builder, "_last_build_errors", []))
            schedule_count = int(getattr(feature_builder, "_last_schedule_count", 0))
            if build_errors:
                errors.extend(build_errors)
                if verbose:
                    for item in build_errors[:3]:
                        game_id = item.get("game_id") or "unknown"
                        print(f"  skipped game {game_id}: {item.get('error', '')}")
                    if len(build_errors) > 3:
                        print(f"  skipped {len(build_errors) - 3} more games on {current_date.date().isoformat()}")
            if not daily_df.empty:
                frames.append(daily_df.reindex(columns=FEATURE_COLUMNS))
            else:
                empty_dates.append(current_date.date().isoformat())
                if verbose:
                    if schedule_count == 0:
                        print("  no scheduled games")
                    elif build_errors:
                        print(f"  all {schedule_count} scheduled games were skipped due to build errors")
                    else:
                        print("  no usable feature rows were built for this date")
        except Exception as exc:
            if not run_config.ignore_build_errors:
                raise
            errors.append({"target_date": current_date.date().isoformat(), "error": str(exc)})
            if verbose:
                print(f"  skipped: {exc}")

        if run_config.sleep_seconds > 0:
            time.sleep(run_config.sleep_seconds)

    if verbose and errors:
        print(f"[feature-build] skipped {len(errors)} games due to errors")

    if not frames:
        if errors:
            sample_errors = "; ".join(
                f"{item.get('target_date', '')} game {item.get('game_id', 'n/a')}: {item.get('error', '')}"
                for item in errors[:3]
            )
            raise RuntimeError(
                "Feature history is empty because all requested dates failed during feature building. "
                f"Examples: {sample_errors}"
            )
        if verbose and empty_dates:
            print("[feature-build] no scheduled games or no usable feature rows were found in the requested date range")
        return pd.DataFrame(columns=FEATURE_COLUMNS)

    history_df = pd.concat(frames, ignore_index=True)
    history_df = history_df.drop_duplicates(subset=["target_date", "game_id"], keep="last")
    history_df = history_df.sort_values(["target_date", "game_id"]).reset_index(drop=True)
    return history_df.reindex(columns=FEATURE_COLUMNS)


def prepare_model_frame(
    feature_df: pd.DataFrame,
    reference_df: pd.DataFrame | None = None,
    require_target: bool = True,
) -> pd.DataFrame:
    """Convert raw feature rows into the exact schema expected by the classifiers."""
    if feature_df.empty:
        return pd.DataFrame(columns=_model_frame_columns())

    df = _augment_team_stadium_history(feature_df, reference_df=reference_df)
    df = df.reindex(columns=list(dict.fromkeys(FEATURE_COLUMNS + BASE_NUMERIC_FEATURES)))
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

    if TARGET_COLUMN not in df.columns:
        df[TARGET_COLUMN] = pd.NA
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    if require_target:
        df = df[df[TARGET_COLUMN].isin([0, 1])].copy()
        df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)
    df = df.sort_values(["target_date", "game_id"]).reset_index(drop=True)

    return df.reindex(columns=_model_frame_columns())


def make_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """Create the shared preprocessing stack for numeric and categorical inputs."""
    numeric_transformer = Pipeline(
        steps=[
            # Some time-aware folds can temporarily see an all-missing numeric column
            # (for example, historical 30-day team-record splits that only appear later
            # in the sample). Keeping empty features avoids fold-time warnings and
            # preserves column alignment for later predictions.
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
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
    """Construct the candidate model set compared during time-series cross-validation."""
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
            n_jobs=1,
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
        n_jobs=1,
    )

    return estimators


def evaluate_estimators(
    prepared_df: pd.DataFrame,
    estimators: dict[str, Pipeline | VotingClassifier],
    numeric_features: list[str],
    categorical_features: list[str],
    model_config: ModelConfig | None = None,
) -> pd.DataFrame:
    """Score every estimator with chronological folds and return a comparison table."""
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
    splitter = TimeSeriesSplit(n_splits=max_splits)

    metrics_rows: list[dict[str, Any]] = []
    for model_name, estimator in estimators.items():
        fold_rows: list[dict[str, Any]] = []
        for fold_idx, (train_idx, valid_idx) in enumerate(splitter.split(X), start=1):
            X_train = X.iloc[train_idx]
            y_train = y.iloc[train_idx]
            X_valid = X.iloc[valid_idx]
            y_valid = y.iloc[valid_idx]

            model = clone(estimator)
            model.fit(X_train, y_train)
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
    """Prepare the training frame, choose the best model, and fit it on full history."""
    run_config = model_config or ModelConfig()
    prepared_df = prepare_model_frame(feature_df)

    numeric_features = _available_feature_columns(prepared_df, BASE_NUMERIC_FEATURES + DERIVED_NUMERIC_FEATURES)
    categorical_features = _available_feature_columns(prepared_df, BASE_CATEGORICAL_FEATURES)
    if not numeric_features and not categorical_features:
        raise ValueError("No usable feature columns were found in the prepared training frame.")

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
    best_estimator.fit(X, y)

    return TrainingBundle(
        best_model_name=best_model_name,
        best_estimator=best_estimator,
        metrics_df=metrics_df,
        feature_columns=numeric_features + categorical_features,
        categorical_features=categorical_features,
        numeric_features=numeric_features,
        training_frame=prepared_df,
        reference_feature_frame=feature_df.copy().reindex(columns=FEATURE_COLUMNS),
    )


def predict_with_bundle(bundle: TrainingBundle, feature_df: pd.DataFrame) -> pd.DataFrame:
    """Apply a previously trained bundle to new feature rows."""
    if feature_df.empty:
        output = feature_df.copy()
        output["pred_home_win_probability"] = pd.Series(dtype=float)
        output["pred_home_win"] = pd.Series(dtype="Int64")
        output["pred_model_name"] = pd.Series(dtype="string")
        return output

    prepared = prepare_model_frame(
        feature_df,
        reference_df=bundle.reference_feature_frame,
        require_target=False,
    )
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

    if prepared.empty:
        output = feature_df.copy()
        output["pred_home_win_probability"] = np.nan
        output["pred_home_win"] = pd.Series([pd.NA] * len(output), dtype="Int64")
        output["pred_model_name"] = pd.Series([pd.NA] * len(output), dtype="string")
        return output

    model_input = prepared.reindex(columns=bundle.feature_columns)
    probabilities = bundle.best_estimator.predict_proba(model_input)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    prediction_rows = pd.DataFrame(
        {
            "__target_date_key": pd.to_datetime(prepared["target_date"], errors="coerce"),
            "__game_id_key": prepared["game_id"],
            "pred_home_win_probability": probabilities,
            "pred_home_win": predictions,
        }
    )

    output = feature_df.copy().reset_index(drop=True)
    output["__target_date_key"] = pd.to_datetime(output["target_date"], errors="coerce")
    output["__game_id_key"] = output["game_id"]
    output = output.merge(
        prediction_rows,
        on=["__target_date_key", "__game_id_key"],
        how="left",
    )
    output["pred_home_win"] = pd.Series(output["pred_home_win"], dtype="Int64")
    output["pred_model_name"] = pd.Series(
        np.where(output["pred_home_win_probability"].notna(), bundle.best_model_name, pd.NA),
        dtype="string",
    )
    output = output.drop(columns=["__target_date_key", "__game_id_key"])
    return output


def build_prediction_json_payload(
    bundle: TrainingBundle,
    prediction_df: pd.DataFrame,
    history_start_date: str | date | datetime | None = None,
    history_end_date: str | date | datetime | None = None,
    predict_date: str | date | datetime | None = None,
    generated_at: str | date | datetime | None = None,
) -> dict[str, Any]:
    """Serialize model metadata plus per-game predictions into a notebook-friendly payload."""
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
        home_probability = _json_safe_value(row.get("pred_home_win_probability"))
        if home_probability is None:
            away_probability = None
        else:
            away_probability = round(1.0 - float(home_probability), 6)

        pred_home_win = _json_safe_value(row.get("pred_home_win"))
        predicted_winner_team_code = home_team_code if pred_home_win == 1 else away_team_code

        predictions.append(
            {
                "target_date": _json_safe_value(row.get("target_date")),
                "game_id": _json_safe_value(row.get("game_id")),
                "away_team_code": away_team_code,
                "home_team_code": home_team_code,
                "stadium_code": _json_safe_value(row.get("stadium_code")),
                "game_time": _json_safe_value(row.get("game_time")),
                "lineup_source": _json_safe_value(row.get("lineup_source")),
                "pred_home_win_probability": home_probability,
                "pred_away_win_probability": away_probability,
                "pred_home_win": pred_home_win,
                "predicted_winner_team_code": predicted_winner_team_code,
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
