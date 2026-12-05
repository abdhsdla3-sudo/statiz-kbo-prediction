from __future__ import annotations

"""Hybrid Statiz matchup pipeline.

This module combines the strongest parts of the current project:
- live API feature generation from ``statiz_live_feature_pipeline.py``
- interpretable batter/pitcher scoring from ``kbo_matchup_model.py``
- lineup / starter fallback heuristics inspired by ``preseason_baseline.py``
- model training / prediction workflow used by ``statiz_model_training.ipynb``
- shared output path handling from ``statiz_project_paths.py``

The key idea is simple:
1. keep the existing live per-game feature table
2. add a compact manual matchup prior for each game
3. train the same family of time-aware classifiers on the combined table
"""

import argparse
import json
import os
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone

from kbo_matchup_model import (
    batter_strength_score,
    pitcher_suppression_score,
    predict_game,
    summarize_recent_batting_games,
)
from preseason_baseline import format_submission_percent
from statiz_api_client import StatizAPIClient
from statiz_api_settings import STATIZ_API_KEY, STATIZ_API_SECRET, STATIZ_BASE_URL
from statiz_live_feature_pipeline import (
    FEATURE_COLUMNS,
    PITCHER_TYPE_TO_SPLIT_KEYS,
    FeatureBuilderConfig,
    StatizFeatureBuilder,
    _filter_logs_before,
    _find_stat_item,
    _first_not_none,
    _to_float,
    _to_int,
    _to_str,
)
from statiz_model_pipeline import (
    BASE_CATEGORICAL_FEATURES,
    BASE_NUMERIC_FEATURES,
    DERIVED_NUMERIC_FEATURES,
    TARGET_COLUMN,
    ModelConfig,
    TrainingBundle,
    _augment_team_stadium_history,
    _available_feature_columns,
    build_estimators,
    build_prediction_json_payload,
    evaluate_estimators,
)
from statiz_project_paths import get_output_dir


MATCHUP_PRIOR_NUMERIC_FEATURES = [
    "hybrid_home_expected_runs",
    "hybrid_away_expected_runs",
    "hybrid_run_diff",
    "hybrid_home_win_probability",
    "hybrid_home_lineup_factor",
    "hybrid_away_lineup_factor",
    "hybrid_home_starter_score",
    "hybrid_away_starter_score",
    "hybrid_starter_score_adv",
    "hybrid_home_lineup_mean_score",
    "hybrid_away_lineup_mean_score",
    "hybrid_lineup_score_adv",
    "hybrid_confirmed_lineup_slots_adv",
]

HYBRID_FEATURE_COLUMNS = FEATURE_COLUMNS + MATCHUP_PRIOR_NUMERIC_FEATURES
HYBRID_NUMERIC_FEATURES = BASE_NUMERIC_FEATURES + MATCHUP_PRIOR_NUMERIC_FEATURES
HYBRID_CATEGORICAL_FEATURES = BASE_CATEGORICAL_FEATURES


def _model_frame_columns() -> list[str]:
    return (
        ["target_date", "game_id"]
        + HYBRID_NUMERIC_FEATURES
        + DERIVED_NUMERIC_FEATURES
        + HYBRID_CATEGORICAL_FEATURES
        + [TARGET_COLUMN]
    )


def _date_range(
    start_date: str | date | datetime,
    end_date: str | date | datetime,
) -> list[pd.Timestamp]:
    dates = pd.date_range(pd.Timestamp(start_date), pd.Timestamp(end_date), freq="D")
    return [pd.Timestamp(item) for item in dates]


def _scaled(series: pd.Series, default: float = 0.5) -> pd.Series:
    """Min-max scale a series while handling all-missing inputs."""
    if series.empty:
        return pd.Series(dtype=float)
    working = pd.to_numeric(series, errors="coerce")
    if working.notna().sum() == 0:
        return pd.Series([default] * len(working), index=working.index, dtype=float)
    filled = working.fillna(float(working.median()))
    s_min = float(filled.min())
    s_max = float(filled.max())
    if s_max == s_min:
        return pd.Series([default] * len(filled), index=filled.index, dtype=float)
    return (filled - s_min) / (s_max - s_min)


def _safe_mean(series: pd.Series) -> float | None:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() == 0:
        return None
    return float(numeric.mean())


def _empty_hybrid_prior() -> dict[str, float | None]:
    return {column: None for column in MATCHUP_PRIOR_NUMERIC_FEATURES}


def _resolve_api_value(explicit_value: str | None, env_name: str, module_value: str) -> str:
    if explicit_value:
        return explicit_value
    env_value = os.environ.get(env_name, "").strip()
    if env_value:
        return env_value
    return module_value.strip()


def _append_submission_percent(prediction_df: pd.DataFrame) -> pd.DataFrame:
    output = prediction_df.copy()
    if "pred_home_win_probability" not in output.columns:
        output["submission_percent"] = np.nan
        return output
    output["submission_percent"] = output["pred_home_win_probability"].map(
        lambda value: format_submission_percent(float(value)) if pd.notna(value) else np.nan
    )
    return output


def _project_lineup_from_scored_batters(
    scored_batters: pd.DataFrame,
    start_order: int = 1,
    top_n: int = 9,
) -> pd.DataFrame:
    """Project a batting order using the preseason baseline heuristics."""
    if scored_batters.empty:
        return pd.DataFrame(columns=["p_no", "p_name", "batting_order", "projected_score"])

    selected = scored_batters.sort_values(
        by=["selection_score", "PA", "wRCplus", "OPS"],
        ascending=False,
    ).head(top_n).copy()
    if selected.empty:
        return pd.DataFrame(columns=["p_no", "p_name", "batting_order", "projected_score"])

    selected["lead_score"] = (
        selected["obp_score"] * 0.50
        + selected["pa_score"] * 0.20
        + selected["ops_score"] * 0.15
        + selected["wrc_score"] * 0.15
    )
    selected["contact_score"] = (
        selected["obp_score"] * 0.45
        + selected["ops_score"] * 0.25
        + selected["pa_score"] * 0.15
        + selected["wrc_score"] * 0.15
    )
    selected["overall_score"] = (
        selected["model_batter_score"] * 0.70
        + selected["wrc_score"] * 20.0
        + selected["ops_score"] * 10.0
    )
    hr_series = (
        selected["HR"]
        if "HR" in selected.columns
        else pd.Series([0.0] * len(selected), index=selected.index, dtype=float)
    )
    selected["power_score"] = (
        selected["slg_score"] * 0.50
        + selected["ops_score"] * 0.20
        + selected["wrc_score"] * 0.15
        + _scaled(hr_series) * 0.15
    )

    picked: list[int] = []
    lineup_rows: list[dict[str, Any]] = []

    def choose(order: int, score_col: str) -> None:
        remaining = selected.loc[~selected.index.isin(picked)].copy()
        if remaining.empty:
            return
        row = remaining.sort_values(by=[score_col, "selection_score"], ascending=False).iloc[0]
        picked.append(int(row.name))
        lineup_rows.append(
            {
                "p_no": int(row["p_no"]),
                "p_name": str(row["p_name"]),
                "batting_order": order,
                "projected_score": float(row["model_batter_score"]),
            }
        )

    opening_slots = [
        (start_order + 0, "lead_score"),
        (start_order + 1, "contact_score"),
        (start_order + 2, "overall_score"),
        (start_order + 3, "power_score"),
        (start_order + 4, "overall_score"),
    ]
    for order, score_col in opening_slots:
        if len(lineup_rows) >= top_n:
            break
        choose(order, score_col)

    remaining = selected.loc[~selected.index.isin(picked)].sort_values(
        by=["overall_score", "selection_score"],
        ascending=False,
    )
    next_order = start_order + len(lineup_rows)
    for _, row in remaining.iterrows():
        if len(lineup_rows) >= top_n:
            break
        lineup_rows.append(
            {
                "p_no": int(row["p_no"]),
                "p_name": str(row["p_name"]),
                "batting_order": next_order,
                "projected_score": float(row["model_batter_score"]),
            }
        )
        next_order += 1

    return pd.DataFrame(lineup_rows).sort_values("batting_order").reset_index(drop=True)


def resolve_api_client(
    api_key: str | None = None,
    api_secret: str | None = None,
    base_url: str | None = None,
    min_interval_seconds: float = 0.5,
    max_retries: int = 8,
    retry_backoff_seconds: float = 10.0,
) -> StatizAPIClient:
    """Create a client from explicit args, env vars, or ``statiz_api_settings.py``."""
    resolved_key = _resolve_api_value(api_key, "STATIZ_API_KEY", STATIZ_API_KEY)
    resolved_secret = _resolve_api_value(api_secret, "STATIZ_API_SECRET", STATIZ_API_SECRET)
    resolved_base_url = _resolve_api_value(base_url, "STATIZ_BASE_URL", STATIZ_BASE_URL)
    if not resolved_key or not resolved_secret:
        raise RuntimeError(
            "Missing Statiz API credentials. Pass --api-key/--api-secret, set "
            "STATIZ_API_KEY/STATIZ_API_SECRET, or fill statiz_api_settings.py."
        )

    return StatizAPIClient(
        api_key=resolved_key,
        secret=resolved_secret,
        base_url=resolved_base_url,
        min_interval_seconds=min_interval_seconds,
        max_retries=max_retries,
        retry_backoff_seconds=retry_backoff_seconds,
    )


class HybridStatizFeatureBuilder(StatizFeatureBuilder):
    """Live feature builder with extra manual matchup-prior features."""

    def __init__(self, client: StatizAPIClient, config: FeatureBuilderConfig | None = None) -> None:
        super().__init__(client=client, config=config)
        self._hybrid_batter_pool_cache: dict[tuple[str, str, int], pd.DataFrame] = {}
        self._hybrid_pitcher_pool_cache: dict[tuple[str, str, int], pd.DataFrame] = {}

    def build_feature_table(self, target_date: str | date | datetime) -> pd.DataFrame:
        target_ts = pd.Timestamp(target_date)
        self._last_build_errors = []
        schedule_df = self.client.get_game_schedule(target_ts)
        self._last_schedule_count = len(schedule_df)
        if schedule_df.empty:
            return pd.DataFrame(columns=HYBRID_FEATURE_COLUMNS)

        rows: list[dict[str, Any]] = []
        for _, schedule_row in schedule_df.iterrows():
            try:
                rows.append(self.build_game_features(schedule_row, target_ts))
            except Exception as exc:
                game_id = _to_int(schedule_row.get("s_no"))
                self._last_build_errors.append(
                    {
                        "target_date": target_ts.date().isoformat(),
                        "game_id": "" if game_id is None else str(game_id),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

        if not rows:
            return pd.DataFrame(columns=HYBRID_FEATURE_COLUMNS)
        return pd.DataFrame(rows).reindex(columns=HYBRID_FEATURE_COLUMNS)

    def build_game_features(self, schedule_row: pd.Series, target_date: pd.Timestamp) -> dict[str, Any]:
        base_row = super().build_game_features(schedule_row, target_date)
        try:
            prior_row = self._build_matchup_prior(schedule_row, target_date)
        except Exception:
            prior_row = _empty_hybrid_prior()

        fallback_away_sp_id = prior_row.pop("__away_sp_id_fallback", None)
        fallback_home_sp_id = prior_row.pop("__home_sp_id_fallback", None)
        if base_row.get("away_sp_id") is None and fallback_away_sp_id is not None:
            base_row["away_sp_id"] = int(fallback_away_sp_id)
        if base_row.get("home_sp_id") is None and fallback_home_sp_id is not None:
            base_row["home_sp_id"] = int(fallback_home_sp_id)

        base_row.update(prior_row)
        return base_row

    def _build_matchup_prior(
        self,
        schedule_row: pd.Series,
        target_date: pd.Timestamp,
    ) -> dict[str, float | None]:
        year = _to_int(_first_not_none(schedule_row.get("year"), target_date.year)) or target_date.year
        game_id = _to_int(schedule_row.get("s_no"))
        if game_id is None:
            return _empty_hybrid_prior()

        away_team = _to_str(schedule_row.get("awayTeam"))
        home_team = _to_str(schedule_row.get("homeTeam"))
        if not away_team or not home_team:
            return _empty_hybrid_prior()

        lineup_df = self._get_game_lineup(game_id)
        away_confirmed = self._extract_confirmed_batters(lineup_df, away_team)
        home_confirmed = self._extract_confirmed_batters(lineup_df, home_team)

        away_sp_id = _to_int(schedule_row.get("awaySP"))
        home_sp_id = _to_int(schedule_row.get("homeSP"))
        away_pitcher_row = self._select_pitcher_row(away_team, target_date, year, away_sp_id)
        home_pitcher_row = self._select_pitcher_row(home_team, target_date, year, home_sp_id)
        if away_pitcher_row is None or home_pitcher_row is None:
            return _empty_hybrid_prior()

        away_pitcher_hand = _to_str(_first_not_none(away_pitcher_row.get("p_throw"), away_pitcher_row.get("hand")))
        home_pitcher_hand = _to_str(_first_not_none(home_pitcher_row.get("p_throw"), home_pitcher_row.get("hand")))

        away_lineup_df = self._build_team_lineup_frame(
            team_code=away_team,
            target_date=target_date,
            year=year,
            confirmed_ids=away_confirmed,
        )
        home_lineup_df = self._build_team_lineup_frame(
            team_code=home_team,
            target_date=target_date,
            year=year,
            confirmed_ids=home_confirmed,
        )
        if away_lineup_df.empty or home_lineup_df.empty:
            return _empty_hybrid_prior()

        batter_ids = home_lineup_df["p_no"].astype(int).tolist() + away_lineup_df["p_no"].astype(int).tolist()
        batter_season_df = self._build_batter_season_rows(batter_ids, year)
        if batter_season_df.empty:
            return _empty_hybrid_prior()

        recent_batting_df = self._build_recent_batting_rows(batter_ids, year, target_date)
        home_vs_hand_df = self._build_vs_hand_rows(
            home_lineup_df["p_no"].astype(int).tolist(),
            year,
            away_pitcher_hand,
        )
        away_vs_hand_df = self._build_vs_hand_rows(
            away_lineup_df["p_no"].astype(int).tolist(),
            year,
            home_pitcher_hand,
        )
        batter_vs_hand_df = None
        if not home_vs_hand_df.empty or not away_vs_hand_df.empty:
            batter_vs_hand_df = pd.concat([home_vs_hand_df, away_vs_hand_df], ignore_index=True)

        result = predict_game(
            home_lineup_df=home_lineup_df[["p_no", "batting_order"]],
            away_lineup_df=away_lineup_df[["p_no", "batting_order"]],
            batter_season_df=batter_season_df,
            home_pitcher_row=home_pitcher_row,
            away_pitcher_row=away_pitcher_row,
            batter_recent5_df=None if recent_batting_df.empty else recent_batting_df,
            batter_vs_hand_df=batter_vs_hand_df,
            stadium=_to_str(_first_not_none(schedule_row.get("s_code"), schedule_row.get("stadium"))),
        )

        home_starter_score = float(pitcher_suppression_score(home_pitcher_row))
        away_starter_score = float(pitcher_suppression_score(away_pitcher_row))
        home_lineup_mean = _safe_mean(home_lineup_df["projected_score"])
        away_lineup_mean = _safe_mean(away_lineup_df["projected_score"])

        return {
            "hybrid_home_expected_runs": float(result["home_expected_runs"]),
            "hybrid_away_expected_runs": float(result["away_expected_runs"]),
            "hybrid_run_diff": float(result["run_diff"]),
            "hybrid_home_win_probability": float(result["home_win_probability"]),
            "hybrid_home_lineup_factor": float(result["home_offense_detail"]["lineup_factor"]),
            "hybrid_away_lineup_factor": float(result["away_offense_detail"]["lineup_factor"]),
            "hybrid_home_starter_score": home_starter_score,
            "hybrid_away_starter_score": away_starter_score,
            "hybrid_starter_score_adv": float(home_starter_score - away_starter_score),
            "hybrid_home_lineup_mean_score": home_lineup_mean,
            "hybrid_away_lineup_mean_score": away_lineup_mean,
            "hybrid_lineup_score_adv": None
            if home_lineup_mean is None or away_lineup_mean is None
            else float(home_lineup_mean - away_lineup_mean),
            "hybrid_confirmed_lineup_slots_adv": float(len(home_confirmed) - len(away_confirmed)),
            "__away_sp_id_fallback": away_pitcher_row.get("p_no"),
            "__home_sp_id_fallback": home_pitcher_row.get("p_no"),
        }

    def _team_cache_key(
        self,
        team_code: str,
        target_date: pd.Timestamp,
        year: int,
    ) -> tuple[str, str, int]:
        return (team_code, target_date.date().isoformat(), year)

    def _build_batter_season_row(
        self,
        player_id: int,
        year: int,
        fallback_name: str = "",
    ) -> dict[str, Any] | None:
        profile = self._get_player_profile(player_id, year)
        if profile.get("role") != "batter":
            return None

        basic = profile.get("basic", {})
        deepen = profile.get("deepen", {})
        return {
            "p_no": int(player_id),
            "player_id": int(player_id),
            "p_name": _to_str(_first_not_none(basic.get("p_name"), basic.get("name"), fallback_name, player_id)),
            "PA": _to_float(basic.get("PA")),
            "AB": _to_float(basic.get("AB")),
            "H": _to_float(basic.get("H")),
            "2B": _to_float(basic.get("2B")),
            "3B": _to_float(basic.get("3B")),
            "HR": _to_float(_first_not_none(basic.get("HR"), deepen.get("HR"))),
            "BB": _to_float(_first_not_none(basic.get("BB"), deepen.get("BB"))),
            "HP": _to_float(_first_not_none(basic.get("HP"), basic.get("HBP"), deepen.get("HP"), deepen.get("HBP"))),
            "SF": _to_float(_first_not_none(basic.get("SF"), deepen.get("SF"))),
            "OPS": _to_float(basic.get("OPS")),
            "OBP": _to_float(basic.get("OBP")),
            "SLG": _to_float(basic.get("SLG")),
            "wRCplus": _to_float(_first_not_none(basic.get("wRCplus"), basic.get("wRC+"))),
            "WAROff": _to_float(_first_not_none(basic.get("WAROff"), deepen.get("WAROff"))),
        }

    def _build_pitcher_row(
        self,
        player_id: int,
        year: int,
        fallback_name: str = "",
    ) -> dict[str, Any] | None:
        profile = self._get_player_profile(player_id, year)
        if profile.get("role") != "pitcher":
            return None

        basic = profile.get("basic", {})
        deepen = profile.get("deepen", {})
        throw_hand = _to_str(_first_not_none(basic.get("p_throw"), basic.get("hand"), deepen.get("p_throw")))
        return {
            "p_no": int(player_id),
            "player_id": int(player_id),
            "pitcher_id": int(player_id),
            "p_name": _to_str(_first_not_none(basic.get("p_name"), basic.get("name"), fallback_name, player_id)),
            "p_throw": throw_hand,
            "hand": throw_hand,
            "IP": _to_float(basic.get("IP")),
            "ERA": _to_float(basic.get("ERA")),
            "FIP": _to_float(_first_not_none(basic.get("FIP"), deepen.get("FIP"))),
            "WHIP": _to_float(_first_not_none(basic.get("WHIP"), deepen.get("WHIP"))),
            "KBB": _to_float(_first_not_none(deepen.get("KBB"), basic.get("KBB"))),
            "HR9": _to_float(_first_not_none(deepen.get("HR9"), basic.get("HR9"))),
            "GS": _to_float(_first_not_none(basic.get("GS"), deepen.get("GS"))),
            "G": _to_float(_first_not_none(basic.get("G"), deepen.get("G"))),
            "GR": _to_float(_first_not_none(basic.get("GR"), deepen.get("GR"))),
        }

    def _build_batter_pool(self, team_code: str, target_date: pd.Timestamp, year: int) -> pd.DataFrame:
        cache_key = self._team_cache_key(team_code, target_date, year)
        if cache_key in self._hybrid_batter_pool_cache:
            return self._hybrid_batter_pool_cache[cache_key].copy()

        roster_df = self._get_team_roster(target_date, team_code)
        rows: list[dict[str, Any]] = []
        for _, roster_row in roster_df.iterrows():
            player_id = _to_int(roster_row.get("p_no"))
            if player_id is None:
                continue
            batter_row = self._build_batter_season_row(player_id, year, fallback_name=_to_str(roster_row.get("p_name")))
            if batter_row is not None:
                rows.append(batter_row)

        df = pd.DataFrame(rows)
        if not df.empty:
            df["model_batter_score"] = df.apply(batter_strength_score, axis=1)
            df["obp_score"] = _scaled(df["OBP"])
            df["slg_score"] = _scaled(df["SLG"])
            df["ops_score"] = _scaled(df["OPS"])
            df["wrc_score"] = _scaled(df["wRCplus"])
            df["pa_score"] = _scaled(df["PA"].fillna(0.0))
            df["selection_score"] = (
                df["model_batter_score"] * 0.55
                + df["pa_score"] * 20.0
                + df["wrc_score"] * 15.0
                + df["ops_score"] * 10.0
            )

        self._hybrid_batter_pool_cache[cache_key] = df.copy()
        return df

    def _build_pitcher_pool(self, team_code: str, target_date: pd.Timestamp, year: int) -> pd.DataFrame:
        cache_key = self._team_cache_key(team_code, target_date, year)
        if cache_key in self._hybrid_pitcher_pool_cache:
            return self._hybrid_pitcher_pool_cache[cache_key].copy()

        roster_df = self._get_team_roster(target_date, team_code)
        rows: list[dict[str, Any]] = []
        for _, roster_row in roster_df.iterrows():
            player_id = _to_int(roster_row.get("p_no"))
            if player_id is None:
                continue
            pitcher_row = self._build_pitcher_row(player_id, year, fallback_name=_to_str(roster_row.get("p_name")))
            if pitcher_row is not None:
                rows.append(pitcher_row)

        df = pd.DataFrame(rows)
        if not df.empty:
            df["model_pitcher_score"] = df.apply(pitcher_suppression_score, axis=1)
            df["starter_value"] = (
                df["GS"].fillna(0.0) * 1.6
                + df["IP"].fillna(0.0) * 0.25
                + df["model_pitcher_score"] * 0.35
            )

        self._hybrid_pitcher_pool_cache[cache_key] = df.copy()
        return df

    def _select_pitcher_row(
        self,
        team_code: str,
        target_date: pd.Timestamp,
        year: int,
        pitcher_id: int | None,
    ) -> dict[str, Any] | None:
        if pitcher_id is not None:
            explicit = self._build_pitcher_row(pitcher_id, year)
            if explicit is not None:
                return explicit

        pitchers = self._build_pitcher_pool(team_code, target_date, year)
        if pitchers.empty:
            return None

        starters = pitchers[pitchers["GS"].fillna(0.0) > 0].copy()
        if starters.empty:
            starters = pitchers.copy()
        starters = starters.sort_values(
            by=["starter_value", "GS", "IP", "model_pitcher_score"],
            ascending=False,
        )
        return starters.iloc[0].to_dict()

    def _build_team_lineup_frame(
        self,
        team_code: str,
        target_date: pd.Timestamp,
        year: int,
        confirmed_ids: list[int],
    ) -> pd.DataFrame:
        batter_pool = self._build_batter_pool(team_code, target_date, year)
        if batter_pool.empty:
            return pd.DataFrame(columns=["p_no", "p_name", "batting_order", "projected_score"])

        rows: list[dict[str, Any]] = []
        used_ids: set[int] = set()
        by_id = batter_pool.drop_duplicates(subset=["p_no"]).set_index("p_no", drop=False)

        for order, player_id in enumerate(confirmed_ids[:9], start=1):
            if player_id in used_ids:
                continue
            if player_id in by_id.index:
                batter_row = by_id.loc[player_id]
                projected_score = float(batter_row["model_batter_score"])
                player_name = str(batter_row["p_name"])
            else:
                manual_row = self._build_batter_season_row(player_id, year)
                if manual_row is None:
                    continue
                projected_score = float(batter_strength_score(manual_row))
                player_name = str(manual_row["p_name"])
            rows.append(
                {
                    "p_no": int(player_id),
                    "p_name": player_name,
                    "batting_order": order,
                    "projected_score": projected_score,
                }
            )
            used_ids.add(int(player_id))

        remaining_slots = max(9 - len(rows), 0)
        if remaining_slots > 0:
            remaining_pool = batter_pool.loc[~batter_pool["p_no"].astype(int).isin(used_ids)].copy()
            projected = _project_lineup_from_scored_batters(
                remaining_pool,
                start_order=len(rows) + 1,
                top_n=remaining_slots,
            )
            if not projected.empty:
                rows.extend(projected.to_dict(orient="records"))

        lineup_df = pd.DataFrame(rows).sort_values("batting_order").reset_index(drop=True)
        if len(lineup_df) > 9:
            lineup_df = lineup_df.iloc[:9].copy()
        return lineup_df

    def _build_batter_season_rows(self, player_ids: list[int], year: int) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        seen: set[int] = set()
        for player_id in player_ids:
            if player_id in seen:
                continue
            seen.add(player_id)
            row = self._build_batter_season_row(player_id, year)
            if row is not None:
                rows.append(row)
        return pd.DataFrame(rows)

    def _build_recent_batting_rows(
        self,
        player_ids: list[int],
        year: int,
        target_date: pd.Timestamp,
    ) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for player_id in player_ids:
            day_logs = self._get_player_day_logs(player_id, year)
            if day_logs.empty:
                continue
            working = _filter_logs_before(day_logs, target_date)
            if working.empty:
                continue
            working = working.copy()
            if "gameDate" in working.columns:
                working["game_date"] = pd.to_datetime(working["gameDate"], errors="coerce")
            elif "game_date" in working.columns:
                working["game_date"] = pd.to_datetime(working["game_date"], errors="coerce")
            else:
                continue
            working["p_no"] = int(player_id)
            frames.append(working)

        if not frames:
            return pd.DataFrame()
        combined = pd.concat(frames, ignore_index=True)
        return summarize_recent_batting_games(
            combined,
            player_id_col="p_no",
            game_date_col="game_date",
            last_n=5,
        )

    def _build_vs_hand_rows(
        self,
        player_ids: list[int],
        year: int,
        pitcher_hand: str | None,
    ) -> pd.DataFrame:
        hand_key = _to_str(pitcher_hand)
        split_keys = PITCHER_TYPE_TO_SPLIT_KEYS.get(hand_key, [])
        if not split_keys:
            return pd.DataFrame()

        rows: list[dict[str, Any]] = []
        for player_id in player_ids:
            payload = self._get_player_situation(player_id, year, 5)
            split_row = _find_stat_item(payload, split_keys)
            if not split_row:
                continue
            rows.append(
                {
                    "player_id": int(player_id),
                    "vs_hand": hand_key,
                    "PA": _to_float(split_row.get("PA")),
                    "OPS": _to_float(split_row.get("OPS")),
                    "OBP": _to_float(split_row.get("OBP")),
                    "SLG": _to_float(split_row.get("SLG")),
                    "wRCplus": _to_float(_first_not_none(split_row.get("wRCplus"), split_row.get("wRC+"))),
                }
            )
        return pd.DataFrame(rows)


def build_hybrid_feature_history(
    client: StatizAPIClient,
    start_date: str | date | datetime,
    end_date: str | date | datetime,
    builder: HybridStatizFeatureBuilder | None = None,
    feature_config: FeatureBuilderConfig | None = None,
    model_config: ModelConfig | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Build historical game rows with base + hybrid features."""
    hybrid_builder = builder or HybridStatizFeatureBuilder(client=client, config=feature_config)
    run_config = model_config or ModelConfig()

    frames: list[pd.DataFrame] = []
    errors: list[dict[str, str]] = []
    empty_dates: list[str] = []

    for current_date in _date_range(start_date, end_date):
        if verbose:
            print(f"[feature-build] {current_date.date().isoformat()}")
        try:
            daily_df = hybrid_builder.build_feature_table(current_date)
            build_errors = list(getattr(hybrid_builder, "_last_build_errors", []))
            schedule_count = int(getattr(hybrid_builder, "_last_schedule_count", 0))
            if build_errors:
                errors.extend(build_errors)
                if verbose:
                    for item in build_errors[:3]:
                        game_id = item.get("game_id") or "unknown"
                        print(f"  skipped game {game_id}: {item.get('error', '')}")
                    if len(build_errors) > 3:
                        print(f"  skipped {len(build_errors) - 3} more games on {current_date.date().isoformat()}")
            if not daily_df.empty:
                frames.append(daily_df.reindex(columns=HYBRID_FEATURE_COLUMNS))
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
                "Hybrid feature history is empty because all requested dates failed during feature building. "
                f"Examples: {sample_errors}"
            )
        if verbose and empty_dates:
            print("[feature-build] no scheduled games or no usable feature rows were found in the requested date range")
        return pd.DataFrame(columns=HYBRID_FEATURE_COLUMNS)

    history_df = pd.concat(frames, ignore_index=True)
    history_df = history_df.drop_duplicates(subset=["target_date", "game_id"], keep="last")
    history_df = history_df.sort_values(["target_date", "game_id"]).reset_index(drop=True)
    return history_df.reindex(columns=HYBRID_FEATURE_COLUMNS)


def prepare_hybrid_model_frame(
    feature_df: pd.DataFrame,
    reference_df: pd.DataFrame | None = None,
    require_target: bool = True,
) -> pd.DataFrame:
    """Prepare the model frame while preserving both base and hybrid features."""
    if feature_df.empty:
        return pd.DataFrame(columns=_model_frame_columns())

    base_source = feature_df.reindex(columns=FEATURE_COLUMNS).copy()
    reference_base = None if reference_df is None else reference_df.reindex(columns=FEATURE_COLUMNS).copy()
    base_enriched = _augment_team_stadium_history(base_source, reference_df=reference_base)

    extra_columns = [column for column in feature_df.columns if column not in base_enriched.columns]
    if extra_columns:
        extra_frame = feature_df[["target_date", "game_id"] + extra_columns].copy()
        df = base_enriched.merge(extra_frame, on=["target_date", "game_id"], how="left")
    else:
        df = base_enriched.copy()

    keep_columns = list(
        dict.fromkeys(
            FEATURE_COLUMNS
            + MATCHUP_PRIOR_NUMERIC_FEATURES
            + HYBRID_NUMERIC_FEATURES
            + HYBRID_CATEGORICAL_FEATURES
        )
    )
    df = df.reindex(columns=keep_columns)
    df["target_date"] = pd.to_datetime(df["target_date"], errors="coerce")
    df = df[df["target_date"].notna()].copy()

    df["game_time"] = df["game_time"].astype(str)
    extracted_hour = df["game_time"].str.extract(r"(?P<hour>\d{1,2})")
    df["game_time_hour"] = pd.to_numeric(extracted_hour["hour"], errors="coerce")
    df["target_month"] = df["target_date"].dt.month
    df["target_dayofweek"] = df["target_date"].dt.dayofweek
    df["is_weekend"] = (df["target_dayofweek"] >= 5).astype(int)

    for column in HYBRID_CATEGORICAL_FEATURES:
        df[column] = df[column].astype("string")

    if TARGET_COLUMN not in df.columns:
        df[TARGET_COLUMN] = pd.NA
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    if require_target:
        df = df[df[TARGET_COLUMN].isin([0, 1])].copy()
        df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    df = df.sort_values(["target_date", "game_id"]).reset_index(drop=True)
    return df.reindex(columns=_model_frame_columns())


def train_hybrid_matchup_model(
    feature_df: pd.DataFrame,
    model_config: ModelConfig | None = None,
) -> TrainingBundle:
    """Train the hybrid model on base + manual-prior features."""
    run_config = model_config or ModelConfig()
    prepared_df = prepare_hybrid_model_frame(feature_df)

    numeric_features = _available_feature_columns(
        prepared_df,
        HYBRID_NUMERIC_FEATURES + DERIVED_NUMERIC_FEATURES,
    )
    categorical_features = _available_feature_columns(prepared_df, HYBRID_CATEGORICAL_FEATURES)
    if not numeric_features and not categorical_features:
        raise ValueError("No usable feature columns were found in the prepared hybrid training frame.")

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
        reference_feature_frame=feature_df.copy().reindex(columns=HYBRID_FEATURE_COLUMNS),
    )


def predict_with_hybrid_bundle(bundle: TrainingBundle, feature_df: pd.DataFrame) -> pd.DataFrame:
    """Predict future games with a trained hybrid bundle."""
    if feature_df.empty:
        output = feature_df.copy()
        output["pred_home_win_probability"] = pd.Series(dtype=float)
        output["pred_home_win"] = pd.Series(dtype="Int64")
        output["pred_model_name"] = pd.Series(dtype="string")
        output["submission_percent"] = pd.Series(dtype=float)
        return output

    prepared = prepare_hybrid_model_frame(
        feature_df,
        reference_df=bundle.reference_feature_frame,
        require_target=False,
    )
    if prepared.empty:
        output = feature_df.copy()
        output["pred_home_win_probability"] = np.nan
        output["pred_home_win"] = pd.Series([pd.NA] * len(output), dtype="Int64")
        output["pred_model_name"] = pd.Series([pd.NA] * len(output), dtype="string")
        output["submission_percent"] = np.nan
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
    return _append_submission_percent(output)


def run_hybrid_workflow(
    history_start_date: str,
    history_end_date: str,
    predict_date: str,
    project_dir: str | None = None,
    output_dir: str | None = None,
    api_key: str | None = None,
    api_secret: str | None = None,
    base_url: str | None = None,
    min_interval_seconds: float = 0.5,
    max_retries: int = 8,
    retry_backoff_seconds: float = 10.0,
    feature_config: FeatureBuilderConfig | None = None,
    model_config: ModelConfig | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run history build, training, prediction, and output export end-to-end."""
    client = resolve_api_client(
        api_key=api_key,
        api_secret=api_secret,
        base_url=base_url,
        min_interval_seconds=min_interval_seconds,
        max_retries=max_retries,
        retry_backoff_seconds=retry_backoff_seconds,
    )
    hybrid_builder = HybridStatizFeatureBuilder(client=client, config=feature_config)
    run_config = model_config or ModelConfig()

    history_df = build_hybrid_feature_history(
        client=client,
        start_date=history_start_date,
        end_date=history_end_date,
        builder=hybrid_builder,
        feature_config=feature_config,
        model_config=run_config,
        verbose=verbose,
    )
    bundle = train_hybrid_matchup_model(history_df, model_config=run_config)
    prediction_feature_df = hybrid_builder.build_feature_table(predict_date).reindex(columns=HYBRID_FEATURE_COLUMNS)
    prediction_df = predict_with_hybrid_bundle(bundle, prediction_feature_df)
    prediction_payload = build_prediction_json_payload(
        bundle=bundle,
        prediction_df=prediction_df,
        history_start_date=history_start_date,
        history_end_date=history_end_date,
        predict_date=predict_date,
    )

    resolved_output_dir = (
        Path(output_dir).expanduser().resolve()
        if output_dir
        else Path(get_output_dir(project_dir))
    )
    resolved_output_dir.mkdir(parents=True, exist_ok=True)

    history_path = resolved_output_dir / f"statiz_hybrid_history_{history_start_date}_{history_end_date}.csv"
    metrics_path = resolved_output_dir / f"statiz_hybrid_metrics_{history_start_date}_{history_end_date}.csv"
    prediction_path = resolved_output_dir / f"statiz_hybrid_predictions_{predict_date}.csv"
    prediction_json_path = resolved_output_dir / f"statiz_hybrid_predictions_{predict_date}.json"

    history_df.to_csv(history_path, index=False, encoding="utf-8-sig")
    bundle.metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    prediction_df.to_csv(prediction_path, index=False, encoding="utf-8-sig")
    with open(prediction_json_path, "w", encoding="utf-8") as fp:
        json.dump(prediction_payload, fp, ensure_ascii=False, indent=2)

    return {
        "history_df": history_df,
        "bundle": bundle,
        "prediction_feature_df": prediction_feature_df,
        "prediction_df": prediction_df,
        "prediction_payload": prediction_payload,
        "written_files": {
            "history_csv": str(history_path),
            "metrics_csv": str(metrics_path),
            "prediction_csv": str(prediction_path),
            "prediction_json": str(prediction_json_path),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and run a hybrid Statiz matchup model with live + manual prior features."
    )
    parser.add_argument("--history-start", required=True, help="Inclusive history start date (YYYY-MM-DD)")
    parser.add_argument("--history-end", required=True, help="Inclusive history end date (YYYY-MM-DD)")
    parser.add_argument("--predict-date", required=True, help="Prediction date (YYYY-MM-DD)")
    parser.add_argument("--project-dir", default="", help="Optional project root override")
    parser.add_argument("--output-dir", default="", help="Optional output directory override")
    parser.add_argument("--api-key", default="", help="Optional Statiz API key override")
    parser.add_argument("--api-secret", default="", help="Optional Statiz API secret override")
    parser.add_argument("--base-url", default="", help="Optional Statiz base URL override")
    parser.add_argument("--min-interval-seconds", type=float, default=0.5, help="API rate-limit interval")
    parser.add_argument("--max-retries", type=int, default=8, help="API retry count")
    parser.add_argument("--retry-backoff-seconds", type=float, default=10.0, help="API retry backoff")
    parser.add_argument("--n-splits", type=int, default=3, help="TimeSeriesSplit fold count")
    parser.add_argument("--min-training-rows", type=int, default=20, help="Minimum labeled rows to train")
    parser.add_argument("--sleep-seconds", type=float, default=0.0, help="Optional sleep between build dates")
    parser.add_argument(
        "--strict-build",
        action="store_true",
        help="Fail immediately on feature-build errors instead of skipping them",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    feature_config = FeatureBuilderConfig(
        roster_code=1,
        recent_pitcher_games=3,
        recent_batter_days=7,
        bullpen_fresh_days=3,
        bullpen_recent_days=7,
        team_record_period="D30",
    )
    model_config = ModelConfig(
        random_state=42,
        n_splits=args.n_splits,
        min_training_rows=args.min_training_rows,
        sleep_seconds=args.sleep_seconds,
        ignore_build_errors=not args.strict_build,
    )

    result = run_hybrid_workflow(
        history_start_date=args.history_start,
        history_end_date=args.history_end,
        predict_date=args.predict_date,
        project_dir=args.project_dir or None,
        output_dir=args.output_dir or None,
        api_key=args.api_key or None,
        api_secret=args.api_secret or None,
        base_url=args.base_url or None,
        min_interval_seconds=args.min_interval_seconds,
        max_retries=args.max_retries,
        retry_backoff_seconds=args.retry_backoff_seconds,
        feature_config=feature_config,
        model_config=model_config,
        verbose=True,
    )

    bundle: TrainingBundle = result["bundle"]
    prediction_df: pd.DataFrame = result["prediction_df"]
    summary = {
        "best_model": bundle.best_model_name,
        "training_rows": len(bundle.training_frame),
        "prediction_rows": len(prediction_df),
        "written_files": result["written_files"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
