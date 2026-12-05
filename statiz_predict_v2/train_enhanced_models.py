from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import dump
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier


try:
    from catboost import CatBoostClassifier
except ImportError:  # pragma: no cover - optional dependency
    CatBoostClassifier = None


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
OUTPUT_ROOT = DATA_DIR / "model_outputs"
RANDOM_STATE = 42
LINEUP_SEGMENT_TOKENS = ("lineup_123", "lineup_456", "lineup_789")
FLOW_FORCE_FEATURES = [
    "home_current_win_streak_before",
    "away_current_win_streak_before",
    "diff__current_win_streak_before",
    "home_current_loss_streak_before",
    "away_current_loss_streak_before",
    "diff__current_loss_streak_before",
    "home_win_count_last14d",
    "away_win_count_last14d",
    "diff__win_count_last14d",
    "home_loss_count_last14d",
    "away_loss_count_last14d",
    "diff__loss_count_last14d",
    "home_win_pct_last14d",
    "away_win_pct_last14d",
    "diff__win_pct_last14d",
    "home_max_loss_streak_last14d",
    "away_max_loss_streak_last14d",
    "diff__max_loss_streak_last14d",
    "home_loss_pressure_last14d",
    "away_loss_pressure_last14d",
    "diff__loss_pressure_last14d",
    "home_run_diff_avg_last14d",
    "away_run_diff_avg_last14d",
    "diff__run_diff_avg_last14d",
]
LINEUP_FORCE_FEATURES = [
    "home_lineup_all_season_ops",
    "away_lineup_all_season_ops",
    "diff__lineup_all_season_ops",
    "ratio__lineup_all_season_ops",
    "home_lineup_all_last5_ops",
    "away_lineup_all_last5_ops",
    "diff__lineup_all_last5_ops",
    "ratio__lineup_all_last5_ops",
    "home_lineup_all_last25pa_ops",
    "away_lineup_all_last25pa_ops",
    "diff__lineup_all_last25pa_ops",
    "ratio__lineup_all_last25pa_ops",
    "home_lineup_all_weighted_short_ops",
    "away_lineup_all_weighted_short_ops",
    "diff__lineup_all_weighted_short_ops",
    "home_lineup_all_weighted_short_obp",
    "away_lineup_all_weighted_short_obp",
    "diff__lineup_all_weighted_short_obp",
    "home_lineup_all_weighted_short_slg",
    "away_lineup_all_weighted_short_slg",
    "diff__lineup_all_weighted_short_slg",
    "home_lineup_all_weighted_short_bb_rate",
    "away_lineup_all_weighted_short_bb_rate",
    "diff__lineup_all_weighted_short_bb_rate",
    "home_lineup_all_weighted_short_so_rate",
    "away_lineup_all_weighted_short_so_rate",
    "diff__lineup_all_weighted_short_so_rate",
    "home_lineup_all_weighted_short_hr_rate",
    "away_lineup_all_weighted_short_hr_rate",
    "diff__lineup_all_weighted_short_hr_rate",
    "home_offense_vs_away_sp",
    "away_offense_vs_home_sp",
    "diff__offense_vs_sp_interaction",
    "home_recent_offense_vs_away_sp_recent",
    "away_recent_offense_vs_home_sp_recent",
    "home_last25pa_offense_vs_away_sp_recent",
    "away_last25pa_offense_vs_home_sp_recent",
]
ALWAYS_FORCE_FEATURES = FLOW_FORCE_FEATURES + LINEUP_FORCE_FEATURES

warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
warnings.filterwarnings("ignore", message="Skipping features without any observed values.*")
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


@dataclass(frozen=True)
class ModelCandidate:
    model_name: str
    candidate_name: str
    estimator: Any
    params: dict[str, Any]


def clip_probabilities(prob: np.ndarray) -> np.ndarray:
    return np.clip(prob, 1e-6, 1 - 1e-6)


def load_training_base(data_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(data_dir / "training_base.csv", encoding="utf-8-sig")
    df["game_date"] = pd.to_datetime(df["game_date"], errors="coerce")
    return df


def load_manifest_features(manifest_path: Path | None) -> list[str]:
    if manifest_path is None:
        return []
    if not manifest_path.exists():
        raise FileNotFoundError(f"Feature manifest was not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    features = manifest.get("model_input_columns", [])
    if not isinstance(features, list):
        raise ValueError(f"Manifest does not contain a valid model_input_columns list: {manifest_path}")
    return [str(feature) for feature in features]


def resolve_output_dir(df: pd.DataFrame, scenario_name: str, output_root: Path) -> Path:
    if scenario_name:
        return output_root / scenario_name
    if "feature_version" not in df.columns:
        return output_root / "enhanced"
    versions = df["feature_version"].dropna().astype(str)
    version = versions.mode().iat[0] if not versions.empty else "unknown"
    return output_root / f"{version}_enhanced"


def weighted_existing_columns(frame: pd.DataFrame, weighted_cols: list[tuple[str, float]]) -> pd.Series:
    numerator = pd.Series(0.0, index=frame.index)
    denominator = pd.Series(0.0, index=frame.index)
    for col, weight in weighted_cols:
        if col not in frame.columns:
            continue
        values = pd.to_numeric(frame[col], errors="coerce")
        mask = values.notna()
        numerator = numerator.add(values.fillna(0.0) * weight, fill_value=0.0)
        denominator = denominator.add(mask.astype(float) * weight, fill_value=0.0)
    return numerator / denominator.replace(0, np.nan)


def is_lineup_segment_feature(column: str) -> bool:
    return any(token in column for token in LINEUP_SEGMENT_TOKENS)


def add_enhanced_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add compact tabular features that help tree models without leaking labels."""
    output = frame.copy()

    if "hm" in output.columns:
        start_hour = pd.to_datetime(output["hm"], format="%H:%M:%S", errors="coerce").dt.hour
        output["start_hour"] = start_hour
        output["is_night_game"] = (start_hour >= 18).astype("float64")

    if "game_date" in output.columns:
        dates = pd.to_datetime(output["game_date"], errors="coerce")
        month_angle = 2 * np.pi * dates.dt.month.fillna(1).astype(float) / 12.0
        dow_angle = 2 * np.pi * dates.dt.dayofweek.fillna(0).astype(float) / 7.0
        output["month_sin"] = np.sin(month_angle)
        output["month_cos"] = np.cos(month_angle)
        output["dayofweek_sin"] = np.sin(dow_angle)
        output["dayofweek_cos"] = np.cos(dow_angle)
        output["is_weekend"] = dates.dt.dayofweek.isin([5, 6]).astype("float64")

    ratio_pairs = [
        ("home_season_win_pct_before", "away_season_win_pct_before", "ratio__season_win_pct"),
        ("home_win_last5", "away_win_last5", "ratio__win_last5"),
        ("home_win_last10", "away_win_last10", "ratio__win_last10"),
        ("home_lineup_all_season_ops", "away_lineup_all_season_ops", "ratio__lineup_all_season_ops"),
        ("home_lineup_all_last5_ops", "away_lineup_all_last5_ops", "ratio__lineup_all_last5_ops"),
        ("home_lineup_all_last25pa_ops", "away_lineup_all_last25pa_ops", "ratio__lineup_all_last25pa_ops"),
        ("home_sp_season_ops", "away_sp_season_ops", "ratio__sp_allowed_ops"),
        ("home_bullpen_last7d_whip", "away_bullpen_last7d_whip", "ratio__bullpen_last7d_whip"),
    ]
    for left, right, name in ratio_pairs:
        if left in output.columns and right in output.columns:
            numerator = pd.to_numeric(output[left], errors="coerce")
            denominator = pd.to_numeric(output[right], errors="coerce").replace(0, np.nan)
            output[name] = numerator / denominator

    interaction_pairs = [
        ("home_lineup_all_season_ops", "away_sp_season_ops", "home_offense_vs_away_sp"),
        ("away_lineup_all_season_ops", "home_sp_season_ops", "away_offense_vs_home_sp"),
        ("home_lineup_all_last5_ops", "away_sp_last5_ops", "home_recent_offense_vs_away_sp_recent"),
        ("away_lineup_all_last5_ops", "home_sp_last5_ops", "away_recent_offense_vs_home_sp_recent"),
        ("home_lineup_all_last25pa_ops", "away_sp_last5_ops", "home_last25pa_offense_vs_away_sp_recent"),
        ("away_lineup_all_last25pa_ops", "home_sp_last5_ops", "away_last25pa_offense_vs_home_sp_recent"),
        ("home_last3d_np", "home_bullpen_last7d_whip", "home_bullpen_load_x_quality"),
        ("away_last3d_np", "away_bullpen_last7d_whip", "away_bullpen_load_x_quality"),
    ]
    for left, right, name in interaction_pairs:
        if left in output.columns and right in output.columns:
            output[name] = pd.to_numeric(output[left], errors="coerce") * pd.to_numeric(output[right], errors="coerce")

    if "home_offense_vs_away_sp" in output.columns and "away_offense_vs_home_sp" in output.columns:
        output["diff__offense_vs_sp_interaction"] = (
            output["home_offense_vs_away_sp"] - output["away_offense_vs_home_sp"]
        )
    if "home_bullpen_load_x_quality" in output.columns and "away_bullpen_load_x_quality" in output.columns:
        output["diff__bullpen_load_x_quality"] = (
            output["home_bullpen_load_x_quality"] - output["away_bullpen_load_x_quality"]
        )

    if "diff__sp_rest_days" in output.columns:
        rest = pd.to_numeric(output["diff__sp_rest_days"], errors="coerce")
        output["diff__sp_rest_days_clipped"] = rest.clip(-7, 7)
        output["home_sp_rest_advantage"] = (rest > 0).astype("float64")

    for side in ["home", "away"]:
        for group in ["all", "123", "456", "789"]:
            prefix = f"{side}_lineup_{group}"
            for metric in ["ops", "obp", "slg", "bb_rate", "so_rate", "hr_rate"]:
                output[f"{prefix}_weighted_short_{metric}"] = weighted_existing_columns(
                    output,
                    [
                        (f"{prefix}_last25pa_{metric}", 0.80),
                        (f"{prefix}_season_{metric}", 0.20),
                    ],
                )

        sp_prefix = f"{side}_sp"
        for metric in ["era", "whip", "k9", "bb9", "hr9", "ops"]:
            output[f"{sp_prefix}_weighted_rotation_{metric}"] = weighted_existing_columns(
                output,
                [
                    (f"{sp_prefix}_last1_{metric}", 0.45),
                    (f"{sp_prefix}_last3_{metric}", 0.30),
                    (f"{sp_prefix}_last5_{metric}", 0.15),
                    (f"{sp_prefix}_season_{metric}", 0.10),
                ],
            )

    for group in ["all", "123", "456", "789"]:
        for metric in ["ops", "obp", "slg", "bb_rate", "so_rate", "hr_rate"]:
            home_col = f"home_lineup_{group}_weighted_short_{metric}"
            away_col = f"away_lineup_{group}_weighted_short_{metric}"
            if home_col in output.columns and away_col in output.columns:
                output[f"diff__lineup_{group}_weighted_short_{metric}"] = output[home_col] - output[away_col]

    for metric in ["era", "whip", "k9", "bb9", "hr9", "ops"]:
        home_col = f"home_sp_weighted_rotation_{metric}"
        away_col = f"away_sp_weighted_rotation_{metric}"
        if home_col in output.columns and away_col in output.columns:
            output[f"diff__sp_weighted_rotation_{metric}"] = output[home_col] - output[away_col]

    return output


def prepare_model_frame(
    df: pd.DataFrame,
    exclude_lineup_segments: bool = False,
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    working = df[df["home_win"].notna()].copy()
    working["home_win"] = working["home_win"].astype(int)
    working = add_enhanced_features(working)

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
        "box_start_time",
        "box_end_time",
        "game_duration_minutes",
        "is_extra_innings",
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

    segment_columns = [
        col
        for col in working.columns
        if col not in excluded_columns and is_lineup_segment_feature(col)
    ]
    dropped_segment_columns = segment_columns if exclude_lineup_segments else []
    if dropped_segment_columns:
        working.attrs["dropped_lineup_segment_features"] = dropped_segment_columns

    feature_columns = [
        col
        for col in working.columns
        if col not in excluded_columns and not (exclude_lineup_segments and is_lineup_segment_feature(col))
    ]
    all_null_columns = [col for col in feature_columns if working[col].isna().all()]
    feature_columns = [col for col in feature_columns if col not in all_null_columns]

    constant_columns = []
    for col in feature_columns:
        if working[col].nunique(dropna=False) <= 1:
            constant_columns.append(col)
    feature_columns = [col for col in feature_columns if col not in constant_columns]
    categorical_columns = [col for col in categorical_columns if col in feature_columns]
    numeric_columns = [col for col in feature_columns if col not in categorical_columns]

    X = working[feature_columns].copy()
    X.attrs["dropped_lineup_segment_features"] = dropped_segment_columns
    X.attrs["exclude_lineup_segments"] = exclude_lineup_segments
    y = working["home_win"].copy()
    return X, y, numeric_columns, categorical_columns


def encode_for_feature_scoring(
    X: pd.DataFrame,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> tuple[pd.DataFrame, list[bool]]:
    encoded = pd.DataFrame(index=X.index)
    discrete_flags: list[bool] = []

    for col in numeric_columns:
        if col not in X.columns:
            continue
        values = pd.to_numeric(X[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        median = values.median()
        if pd.isna(median):
            median = 0.0
        encoded[col] = values.fillna(median)
        discrete_flags.append(False)

    for col in categorical_columns:
        if col not in X.columns:
            continue
        values = X[col].astype("string").fillna("__missing__")
        encoded[col] = pd.factorize(values, sort=True)[0]
        discrete_flags.append(True)

    return encoded, discrete_flags


def apply_feature_selection(
    X: pd.DataFrame,
    y: pd.Series,
    numeric_columns: list[str],
    categorical_columns: list[str],
    method: str,
    max_missing_rate: float,
    max_features: int | None,
    force_features: list[str] | None = None,
    extra_lineup_segment_features: int = 0,
) -> tuple[pd.DataFrame, list[str], list[str], dict[str, Any], pd.DataFrame]:
    selected_columns = list(X.columns)
    force_features = force_features or []
    report: dict[str, Any] = {
        "method": method,
        "initial_columns": len(selected_columns),
        "max_missing_rate": max_missing_rate,
        "max_features": max_features,
        "forced_features_requested": len(force_features),
        "excluded_lineup_segments": list(LINEUP_SEGMENT_TOKENS),
        "exclude_lineup_segments": bool(X.attrs.get("exclude_lineup_segments", False)),
        "extra_lineup_segment_features": extra_lineup_segment_features,
        "dropped_lineup_segment_columns": len(X.attrs.get("dropped_lineup_segment_features", [])),
        "dropped_lineup_segment_feature_names": X.attrs.get("dropped_lineup_segment_features", [])[:100],
    }

    dropped_high_missing: list[str] = []
    if method in {"filter", "mutual-info"}:
        missing_rate = X[selected_columns].isna().mean()
        dropped_high_missing = missing_rate[missing_rate > max_missing_rate].index.tolist()
        selected_columns = [col for col in selected_columns if col not in set(dropped_high_missing)]

    score_frame = pd.DataFrame(columns=["feature", "score", "missing_rate", "selected"])
    if method == "mutual-info" and selected_columns:
        forced_available = [
            col
            for col in force_features
            if col in selected_columns
        ]
        selected_numeric = [col for col in numeric_columns if col in selected_columns]
        selected_categorical = [col for col in categorical_columns if col in selected_columns]
        encoded, discrete_flags = encode_for_feature_scoring(X[selected_columns], selected_numeric, selected_categorical)
        if not encoded.empty:
            scores = mutual_info_classif(
                encoded,
                y,
                discrete_features=discrete_flags,
                random_state=RANDOM_STATE,
            )
            score_frame = pd.DataFrame(
                {
                    "feature": encoded.columns,
                    "score": scores,
                    "missing_rate": X[encoded.columns].isna().mean().reindex(encoded.columns).to_numpy(),
                }
            ).sort_values(["score", "missing_rate"], ascending=[False, True])
            if max_features is not None and max_features > 0 and len(score_frame) > max_features:
                forced_set = set(forced_available)
                selected_columns = list(dict.fromkeys(forced_available))
                remaining_slots = max(max_features - len(selected_columns), 0)
                if remaining_slots:
                    ranked_base = [
                        feature
                        for feature in score_frame["feature"].tolist()
                        if feature not in forced_set and not is_lineup_segment_feature(feature)
                    ]
                    selected_columns.extend(ranked_base[:remaining_slots])
            else:
                selected_columns = [
                    feature
                    for feature in score_frame["feature"].tolist()
                    if not is_lineup_segment_feature(feature)
                ]

            if extra_lineup_segment_features > 0:
                selected_set = set(selected_columns)
                ranked_lineup_segments = [
                    feature
                    for feature in score_frame["feature"].tolist()
                    if is_lineup_segment_feature(feature) and feature not in selected_set
                ]
                selected_columns.extend(ranked_lineup_segments[:extra_lineup_segment_features])

            score_frame["selected"] = score_frame["feature"].isin(selected_columns)
            report["forced_features_available"] = len(forced_available)
            report["selected_lineup_segment_columns"] = sum(
                1 for col in selected_columns if is_lineup_segment_feature(col)
            )

    if method == "filter":
        score_frame = pd.DataFrame(
            {
                "feature": selected_columns,
                "score": np.nan,
                "missing_rate": X[selected_columns].isna().mean().reindex(selected_columns).to_numpy(),
                "selected": True,
            }
        )

    if method == "none":
        score_frame = pd.DataFrame(
            {
                "feature": selected_columns,
                "score": np.nan,
                "missing_rate": X[selected_columns].isna().mean().reindex(selected_columns).to_numpy(),
                "selected": True,
            }
        )

    selected_set = set(selected_columns)
    selected_numeric_columns = [col for col in numeric_columns if col in selected_set]
    selected_categorical_columns = [col for col in categorical_columns if col in selected_set]
    dropped_columns = [col for col in X.columns if col not in selected_set]

    report.update(
        {
            "selected_columns": len(selected_columns),
            "dropped_columns": len(dropped_columns),
            "dropped_high_missing_columns": len(dropped_high_missing),
            "numeric_columns": len(selected_numeric_columns),
            "categorical_columns": len(selected_categorical_columns),
            "dropped_high_missing_feature_names": dropped_high_missing[:100],
        }
    )

    return (
        X[selected_columns].copy(),
        selected_numeric_columns,
        selected_categorical_columns,
        report,
        score_frame,
    )


def build_removed_feature_report(
    original_X: pd.DataFrame,
    selected_columns: list[str],
    high_missing_columns: list[str],
) -> pd.DataFrame:
    def infer_side(feature: str) -> str:
        if feature.startswith("home_"):
            return "home"
        if feature.startswith("away_"):
            return "away"
        if feature.startswith("diff__"):
            return "diff"
        if feature.startswith("ratio__"):
            return "ratio"
        return "other"

    def infer_group(feature: str) -> str:
        lowered = feature.lower()
        if feature in {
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
        }:
            return "category/id"
        if "rain" in lowered or "weather" in lowered or "temperature" in lowered or "wind" in lowered:
            return "weather"
        if "weekday" in lowered or "dayofweek" in lowered or "month" in lowered or "week" in lowered:
            return "date/day"
        if any(token in lowered for token in ["duration", "extra_innings", "start_bucket", "start_hour", "night"]):
            return "game-time"
        if any(token in lowered for token in ["series", "homeaway", "season_win", "win_last", "runs_scored", "runs_allowed", "venue"]):
            return "team/context"
        if "bullpen" in lowered or any(token in lowered for token in ["pitchers_used", "appearances", "_outs", "_np"]):
            return "bullpen/load"
        if "_sp_" in lowered or lowered.endswith("sp") or "sp_" in lowered:
            return "starting-pitcher"
        if "lineup" in lowered or "batter" in lowered or "bat_code" in lowered:
            return "lineup/batter"
        return "other"

    selected_set = set(selected_columns)
    high_missing_set = set(high_missing_columns)
    removed_columns = [col for col in original_X.columns if col not in selected_set]
    if not removed_columns:
        return pd.DataFrame(columns=["feature", "group", "side", "missing_rate", "reason"])

    missing_rates = original_X[removed_columns].isna().mean()
    return (
        pd.DataFrame(
            {
                "feature": removed_columns,
                "group": [infer_group(col) for col in removed_columns],
                "side": [infer_side(col) for col in removed_columns],
                "missing_rate": missing_rates.reindex(removed_columns).to_numpy(),
                "reason": [
                    "missing_rate_gt_threshold" if col in high_missing_set else "not_in_top_mutual_info_features"
                    for col in removed_columns
                ],
            }
        )
        .sort_values(["reason", "group", "side", "missing_rate", "feature"], ascending=[True, True, True, False, True])
        .reset_index(drop=True)
    )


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


def build_model_candidates(include_catboost: bool = True) -> list[ModelCandidate]:
    candidates: list[ModelCandidate] = []

    rf_base = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    for params in [
        {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 4, "min_samples_split": 8, "max_features": "sqrt"},
        {"n_estimators": 800, "max_depth": 8, "min_samples_leaf": 6, "min_samples_split": 12, "max_features": 0.45},
        {"n_estimators": 800, "max_depth": 12, "min_samples_leaf": 3, "min_samples_split": 8, "max_features": 0.55},
    ]:
        candidates.append(ModelCandidate("random_forest", f"random_forest_{len(candidates)}", rf_base, params))

    lgbm_base = LGBMClassifier(random_state=RANDOM_STATE, objective="binary", verbose=-1, n_jobs=-1)
    for idx, params in enumerate(
        [
            {"n_estimators": 350, "learning_rate": 0.035, "num_leaves": 15, "min_child_samples": 25, "subsample": 0.85, "colsample_bytree": 0.85, "reg_alpha": 0.1, "reg_lambda": 1.0},
            {"n_estimators": 500, "learning_rate": 0.025, "num_leaves": 23, "min_child_samples": 35, "subsample": 0.75, "colsample_bytree": 0.75, "reg_alpha": 0.3, "reg_lambda": 2.0},
            {"n_estimators": 250, "learning_rate": 0.05, "num_leaves": 11, "min_child_samples": 45, "subsample": 0.9, "colsample_bytree": 0.7, "reg_alpha": 0.2, "reg_lambda": 3.0},
        ]
    ):
        candidates.append(ModelCandidate("lightgbm", f"lightgbm_{idx}", lgbm_base, params))

    xgb_base = XGBClassifier(
        random_state=RANDOM_STATE,
        objective="binary:logistic",
        eval_metric="logloss",
        n_jobs=0,
        tree_method="hist",
    )
    for idx, params in enumerate(
        [
            {"n_estimators": 350, "learning_rate": 0.035, "max_depth": 3, "min_child_weight": 3, "subsample": 0.85, "colsample_bytree": 0.85, "reg_alpha": 0.1, "reg_lambda": 1.5},
            {"n_estimators": 500, "learning_rate": 0.025, "max_depth": 2, "min_child_weight": 5, "subsample": 0.75, "colsample_bytree": 0.75, "reg_alpha": 0.3, "reg_lambda": 2.5},
            {"n_estimators": 250, "learning_rate": 0.05, "max_depth": 4, "min_child_weight": 4, "subsample": 0.9, "colsample_bytree": 0.7, "reg_alpha": 0.2, "reg_lambda": 3.0},
        ]
    ):
        candidates.append(ModelCandidate("xgboost", f"xgboost_{idx}", xgb_base, params))

    if include_catboost and CatBoostClassifier is not None:
        cat_base = CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="Logloss",
            random_seed=RANDOM_STATE,
            verbose=False,
            allow_writing_files=False,
        )
        for idx, params in enumerate(
            [
                {"iterations": 350, "learning_rate": 0.035, "depth": 3, "l2_leaf_reg": 5.0, "random_strength": 0.8},
                {"iterations": 500, "learning_rate": 0.025, "depth": 4, "l2_leaf_reg": 8.0, "random_strength": 1.2},
                {"iterations": 250, "learning_rate": 0.05, "depth": 2, "l2_leaf_reg": 10.0, "random_strength": 1.0},
            ]
        ):
            candidates.append(ModelCandidate("catboost", f"catboost_{idx}", cat_base, params))

    return candidates


def build_pipeline(candidate: ModelCandidate, numeric_columns: list[str], categorical_columns: list[str]) -> Pipeline:
    estimator = clone(candidate.estimator).set_params(**candidate.params)
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_columns, categorical_columns)),
            ("model", estimator),
        ]
    )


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
    if folds:
        return folds

    ordered = labeled.sort_values(["game_date", "s_no"]).index.to_numpy()
    if len(ordered) < 80:
        return []
    split = int(len(ordered) * 0.8)
    folds.append((int(labeled["year"].max()), ordered[:split], ordered[split:]))
    return folds


def safe_auc(y_true: pd.Series, y_prob: np.ndarray) -> float:
    if pd.Series(y_true).nunique() < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def fit_with_optional_calibration(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    calibration_method: str,
) -> Any:
    if calibration_method == "none" or len(X_train) < 80 or y_train.nunique() < 2:
        return pipeline.fit(X_train, y_train)

    split = int(len(X_train) * 0.8)
    if split <= 0 or split >= len(X_train):
        return pipeline.fit(X_train, y_train)

    X_fit = X_train.iloc[:split]
    y_fit = y_train.iloc[:split]
    X_cal = X_train.iloc[split:]
    y_cal = y_train.iloc[split:]
    if y_fit.nunique() < 2 or y_cal.nunique() < 2:
        return pipeline.fit(X_train, y_train)

    fitted = pipeline.fit(X_fit, y_fit)
    calibrated = CalibratedClassifierCV(
        estimator=FrozenEstimator(fitted),
        method=calibration_method,
    )
    return calibrated.fit(X_cal, y_cal)


def evaluate_candidates(
    full_df: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    numeric_columns: list[str],
    categorical_columns: list[str],
    calibration_method: str,
    include_catboost: bool,
    best_metric: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    folds = build_folds(full_df)
    if not folds:
        raise RuntimeError("Not enough labeled rows to build a validation fold.")

    metric_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []

    candidates = build_model_candidates(include_catboost=include_catboost)
    total_steps = len(candidates) * len(folds)
    completed_steps = 0
    print(
        f"validation started: candidates={len(candidates)} folds={len(folds)} total_steps={total_steps}",
        flush=True,
    )

    for candidate in candidates:
        print(f"[candidate] {candidate.candidate_name} ({candidate.model_name})", flush=True)
        for val_year, train_indices, valid_indices in folds:
            completed_steps += 1
            train_years = sorted(full_df.loc[train_indices, "year"].dropna().astype(int).unique().tolist())
            print(
                f"[{completed_steps}/{total_steps}] train candidate={candidate.candidate_name} "
                f"train_years={train_years} valid_year={val_year} "
                f"train_rows={len(train_indices)} valid_rows={len(valid_indices)}",
                flush=True,
            )
            X_train = X.loc[train_indices]
            y_train = y.loc[train_indices]
            X_valid = X.loc[valid_indices]
            y_valid = y.loc[valid_indices]

            pipeline = build_pipeline(candidate, numeric_columns, categorical_columns)
            fitted = fit_with_optional_calibration(pipeline, X_train, y_train, calibration_method)
            y_prob = clip_probabilities(fitted.predict_proba(X_valid)[:, 1])
            y_pred = (y_prob >= 0.5).astype(int)

            metric_rows.append(
                {
                    "model": candidate.model_name,
                    "candidate": candidate.candidate_name,
                    "validation_year": val_year,
                    "train_rows": int(len(X_train)),
                    "valid_rows": int(len(X_valid)),
                    "accuracy": float(accuracy_score(y_valid, y_pred)),
                    "logloss": float(log_loss(y_valid, y_prob, labels=[0, 1])),
                    "brier": float(brier_score_loss(y_valid, y_prob)),
                    "roc_auc": safe_auc(y_valid, y_prob),
                    "calibration_method": calibration_method,
                    "params": json.dumps(candidate.params, ensure_ascii=False, sort_keys=True),
                }
            )

            fold_meta = full_df.loc[valid_indices, ["s_no", "year", "game_date", "home_win"]].copy()
            fold_meta["model"] = candidate.model_name
            fold_meta["candidate"] = candidate.candidate_name
            fold_meta["validation_year"] = val_year
            fold_meta["pred_home_win_prob"] = y_prob
            fold_meta["pred_home_win"] = y_pred
            prediction_rows.extend(fold_meta.to_dict("records"))
            print(
                f"[{completed_steps}/{total_steps}] done candidate={candidate.candidate_name} "
                f"valid_year={val_year} accuracy={accuracy_score(y_valid, y_pred):.4f} "
                f"logloss={log_loss(y_valid, y_prob, labels=[0, 1]):.4f}",
                flush=True,
            )

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.DataFrame(prediction_rows)
    summary = summarize_metrics(metrics, best_metric=best_metric)
    return metrics, predictions, summary


def summarize_metrics(metrics: pd.DataFrame, best_metric: str) -> pd.DataFrame:
    summary = (
        metrics.groupby(["model", "candidate"], as_index=False)
        .agg(
            folds=("validation_year", "count"),
            mean_accuracy=("accuracy", "mean"),
            mean_logloss=("logloss", "mean"),
            mean_brier=("brier", "mean"),
            mean_roc_auc=("roc_auc", "mean"),
            calibration_method=("calibration_method", "first"),
            params=("params", "first"),
        )
        .reset_index(drop=True)
    )

    sort_rules = {
        "accuracy": (
            ["mean_accuracy", "mean_logloss", "mean_brier", "mean_roc_auc"],
            [False, True, True, False],
        ),
        "logloss": (
            ["mean_logloss", "mean_brier", "mean_roc_auc", "mean_accuracy"],
            [True, True, False, False],
        ),
        "brier": (
            ["mean_brier", "mean_logloss", "mean_roc_auc", "mean_accuracy"],
            [True, True, False, False],
        ),
        "roc_auc": (
            ["mean_roc_auc", "mean_logloss", "mean_brier", "mean_accuracy"],
            [False, True, True, False],
        ),
    }
    sort_by, ascending = sort_rules[best_metric]
    summary = summary.sort_values(by=sort_by, ascending=ascending).reset_index(drop=True)
    return summary


def select_best_candidates(summary: pd.DataFrame) -> list[ModelCandidate]:
    candidates = build_model_candidates(include_catboost=True)
    by_name = {candidate.candidate_name: candidate for candidate in candidates}
    selected = []
    for _, row in summary.drop_duplicates("model").iterrows():
        candidate = by_name.get(str(row["candidate"]))
        if candidate is not None:
            selected.append(candidate)
    return selected


def fit_and_save_selected_models(
    selected: list[ModelCandidate],
    X: pd.DataFrame,
    y: pd.Series,
    numeric_columns: list[str],
    categorical_columns: list[str],
    output_dir: Path,
    calibration_method: str,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    model_paths: dict[str, Path] = {}
    for candidate in selected:
        print(f"saving selected model: {candidate.candidate_name}", flush=True)
        pipeline = build_pipeline(candidate, numeric_columns, categorical_columns)
        fitted = fit_with_optional_calibration(pipeline, X, y, calibration_method)
        model_path = output_dir / f"{candidate.candidate_name}_{calibration_method}_pipeline.joblib"
        dump(fitted, model_path)
        model_paths[candidate.candidate_name] = model_path
    return model_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train tuned RF/LGBM/XGB/CatBoost models with compact feature improvements and calibration."
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--scenario-name", default="enhanced_v1")
    parser.add_argument(
        "--calibration-method",
        choices=["sigmoid", "isotonic", "none"],
        default="sigmoid",
        help="Sigmoid is usually safer than isotonic on small KBO samples.",
    )
    parser.add_argument(
        "--skip-catboost",
        action="store_true",
        help="Skip CatBoost even if it is installed.",
    )
    parser.add_argument(
        "--feature-selection",
        choices=["none", "filter", "mutual-info"],
        default="none",
        help="Feature selection mode. filter removes high-missing columns; mutual-info also keeps top scored features.",
    )
    parser.add_argument(
        "--max-missing-rate",
        type=float,
        default=0.70,
        help="Drop features whose missing rate is above this value when feature selection is enabled.",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=100,
        help="Maximum number of features to keep for mutual-info selection. Use 0 to keep all scored features.",
    )
    parser.add_argument(
        "--force-features-from-manifest",
        type=Path,
        default=None,
        help="Always keep model_input_columns from this manifest when they are available after filtering.",
    )
    parser.add_argument(
        "--extra-lineup-segment-features",
        type=int,
        default=0,
        help="For mutual-info selection, add this many top lineup_123/456/789 features after the base feature limit.",
    )
    parser.add_argument(
        "--exclude-lineup-segments",
        action="store_true",
        help="Remove lineup_123, lineup_456, and lineup_789 features before feature selection.",
    )
    parser.add_argument(
        "--best-metric",
        choices=["accuracy", "logloss", "brier", "roc_auc"],
        default="logloss",
        help="Metric used to sort candidates and select saved models.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    full_df = load_training_base(args.data_dir)
    output_dir = resolve_output_dir(full_df, args.scenario_name, args.data_dir / "model_outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    include_catboost = not args.skip_catboost
    if include_catboost and CatBoostClassifier is None:
        print("CatBoost is not installed; skipping CatBoost candidates. Install with: pip install catboost")
        include_catboost = False

    force_features = list(dict.fromkeys(load_manifest_features(args.force_features_from_manifest) + ALWAYS_FORCE_FEATURES))
    X, y, numeric_columns, categorical_columns = prepare_model_frame(
        full_df,
        exclude_lineup_segments=args.exclude_lineup_segments,
    )
    original_X = X.copy()
    max_features = args.max_features if args.max_features > 0 else None
    X, numeric_columns, categorical_columns, feature_selection_report, feature_scores = apply_feature_selection(
        X=X,
        y=y,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        method=args.feature_selection,
        max_missing_rate=args.max_missing_rate,
        max_features=max_features,
        force_features=force_features,
        extra_lineup_segment_features=max(args.extra_lineup_segment_features, 0),
    )
    removed_features = build_removed_feature_report(
        original_X=original_X,
        selected_columns=list(X.columns),
        high_missing_columns=feature_selection_report.get("dropped_high_missing_feature_names", []),
    )
    metrics, predictions, summary = evaluate_candidates(
        full_df=full_df,
        X=X,
        y=y,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        calibration_method=args.calibration_method,
        include_catboost=include_catboost,
        best_metric=args.best_metric,
    )

    selected = select_best_candidates(summary)
    model_paths = fit_and_save_selected_models(
        selected=selected,
        X=X,
        y=y,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        output_dir=output_dir,
        calibration_method=args.calibration_method,
    )

    metrics.to_csv(output_dir / "enhanced_metrics_by_fold.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(output_dir / "enhanced_validation_predictions.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "enhanced_metrics_summary.csv", index=False, encoding="utf-8-sig")
    feature_scores.to_csv(output_dir / "feature_selection_scores.csv", index=False, encoding="utf-8-sig")
    removed_features.to_csv(output_dir / "feature_selection_removed_features.csv", index=False, encoding="utf-8-sig")

    best_row = summary.iloc[0].to_dict() if not summary.empty else {}
    best_candidate = str(best_row.get("candidate", ""))
    manifest = {
        "scenario": args.scenario_name,
        "training_rows": int(len(X)),
        "training_columns_before_encoding": int(len(X.columns)),
        "numeric_columns": len(numeric_columns),
        "categorical_columns": len(categorical_columns),
        "categorical_feature_names": categorical_columns,
        "model_input_columns": list(X.columns),
        "calibration_method": args.calibration_method,
        "best_metric": args.best_metric,
        "feature_selection": feature_selection_report,
        "feature_selection_scores_path": str(output_dir / "feature_selection_scores.csv"),
        "feature_selection_removed_features_path": str(output_dir / "feature_selection_removed_features.csv"),
        "best_model": best_row.get("model"),
        "best_candidate": best_candidate,
        "best_model_path": str(model_paths.get(best_candidate, "")),
        "catboost_enabled": include_catboost,
        "feature_version": str(full_df.get("feature_version", pd.Series(["unknown"])).dropna().astype(str).mode().iat[0]),
        "output_dir": str(output_dir),
        "model_paths": {name: str(path) for name, path in model_paths.items()},
    }
    (output_dir / "enhanced_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(summary.to_string(index=False))
    print("\nFinal training result", flush=True)
    print(f"scenario={args.scenario_name}", flush=True)
    print(f"best_metric={args.best_metric}", flush=True)
    print(f"best_model={manifest['best_model']}", flush=True)
    print(f"best_candidate={manifest['best_candidate']}", flush=True)
    print(f"best_model_path={manifest['best_model_path']}", flush=True)
    print(f"manifest_path={output_dir / 'enhanced_manifest.json'}", flush=True)
    print(f"summary_path={output_dir / 'enhanced_metrics_summary.csv'}", flush=True)
    print(f"feature_selection={json.dumps(feature_selection_report, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
