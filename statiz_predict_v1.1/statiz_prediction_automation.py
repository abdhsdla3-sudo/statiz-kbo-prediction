from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from preseason_baseline import DEFAULT_DATA_ROOT, build_preseason_prediction, normalize_team_name
from statiz_api_client import StatizAPIClient


TEAM_CODE_MAP: dict[str, str] = {
    "1001": "SAMSUNG",
    "2002": "KIA",
    "3001": "LOTTE",
    "5002": "LG",
    "6002": "DOOSAN",
    "7002": "HANWHA",
    "9002": "SSG",
    "10001": "KIWOOM",
    "11001": "NC",
    "12001": "KT",
}

TEAM_TEXT_ALIASES: dict[str, str] = {
    "lg": "LG",
    "kt": "KT",
    "nc": "NC",
    "ssg": "SSG",
    "kia": "KIA",
    "doosan": "DOOSAN",
    "lotte": "LOTTE",
    "samsung": "SAMSUNG",
    "kiwoom": "KIWOOM",
    "hanwha": "HANWHA",
    "\uc5d8\uc9c0": "LG",
    "\ucf00\uc774\ud2f0": "KT",
    "\ub450\uc0b0": "DOOSAN",
    "\ub86f\ub370": "LOTTE",
    "\uc0bc\uc131": "SAMSUNG",
    "\ud0a4\uc6c0": "KIWOOM",
    "\ud55c\ud654": "HANWHA",
    "\uae30\uc544": "KIA",
}


SCHEDULE_ALIASES: dict[str, list[str]] = {
    "game_id": ["s_no", "game_id"],
    "away_team": ["awayTeam", "away", "away_code", "awayTeamCode"],
    "home_team": ["homeTeam", "home", "home_code", "homeTeamCode"],
    "away_starter_name": ["awaySPName", "awayStarterName"],
    "home_starter_name": ["homeSPName", "homeStarterName"],
    "start_time": ["startTime", "hm", "time"],
    "away_score": ["awayScore"],
    "home_score": ["homeScore"],
    "stadium_code": ["s_code", "stadiumCode"],
}


@dataclass
class PredictionBundle:
    schedule_df: pd.DataFrame
    summary_df: pd.DataFrame
    details: list[dict[str, Any]]


def _pick_value(row: pd.Series | dict[str, Any], keys: list[str]) -> Any:
    data = row if isinstance(row, dict) else row.to_dict()
    for key in keys:
        if key in data and pd.notna(data[key]):
            return data[key]
    return None


def _normalize_team_from_api(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if text in TEAM_CODE_MAP:
        return TEAM_CODE_MAP[text]

    cleaned = text.lower().replace(" ", "")
    if cleaned in TEAM_TEXT_ALIASES:
        return TEAM_TEXT_ALIASES[cleaned]

    try:
        return normalize_team_name(text)
    except Exception:
        return None


def _get_schedule_field(row: pd.Series, field_name: str) -> Any:
    return _pick_value(row, SCHEDULE_ALIASES[field_name])


def _get_team_code_from_lineup(df_team: pd.DataFrame) -> str | None:
    for column in ["t_code", "team_key"]:
        if column in df_team.columns:
            value = df_team[column].dropna()
            if not value.empty:
                return str(value.iloc[0])
    return None


def _extract_team_lineups(lineup_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if lineup_df.empty:
        return {}

    working = lineup_df.copy()
    team_col = "t_code" if "t_code" in working.columns else "team_key"
    working[team_col] = working[team_col].astype(str)
    return {code: team_rows.copy() for code, team_rows in working.groupby(team_col)}


def _extract_batting_order(team_df: pd.DataFrame) -> list[str]:
    if team_df.empty or "p_name" not in team_df.columns:
        return []

    working = team_df.copy()
    if "starting" in working.columns:
        starters = working[working["starting"].astype(str).str.upper() == "Y"].copy()
        if not starters.empty:
            working = starters

    if "battingOrder" in working.columns:
        working["battingOrder"] = pd.to_numeric(working["battingOrder"], errors="coerce")
        working = working[working["battingOrder"].between(1, 9, inclusive="both")]
        working = working.sort_values("battingOrder")

    return working["p_name"].astype(str).tolist()


def _extract_starting_pitcher(team_df: pd.DataFrame) -> str | None:
    if team_df.empty or "p_name" not in team_df.columns:
        return None

    working = team_df.copy()
    if "starting" in working.columns:
        starters = working[working["starting"].astype(str).str.upper() == "Y"].copy()
        if not starters.empty:
            working = starters

    if "position" in working.columns:
        position_candidates = working[pd.to_numeric(working["position"], errors="coerce") == 1]
        if not position_candidates.empty:
            return str(position_candidates.iloc[0]["p_name"])

    if "battingOrder" in working.columns:
        non_batters = working[pd.to_numeric(working["battingOrder"], errors="coerce").isna()]
        if not non_batters.empty:
            return str(non_batters.iloc[0]["p_name"])

    return None


def _resolve_home_away_teams(schedule_row: pd.Series, lineup_groups: dict[str, pd.DataFrame]) -> tuple[str, str]:
    away_schedule = _normalize_team_from_api(_get_schedule_field(schedule_row, "away_team"))
    home_schedule = _normalize_team_from_api(_get_schedule_field(schedule_row, "home_team"))

    if away_schedule and home_schedule:
        return away_schedule, home_schedule

    lineup_codes = list(lineup_groups.keys())
    if len(lineup_codes) != 2:
        raise ValueError("Could not infer home/away teams from lineup response")

    inferred = [_normalize_team_from_api(code) for code in lineup_codes]
    if None in inferred:
        raise ValueError("Could not map API team codes to local team names")

    return inferred[0], inferred[1]


def _map_lineup_groups_to_home_away(
    schedule_row: pd.Series,
    lineup_groups: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    away_team, home_team = _resolve_home_away_teams(schedule_row, lineup_groups)

    away_df = None
    home_df = None
    for _, team_df in lineup_groups.items():
        mapped = _normalize_team_from_api(_get_team_code_from_lineup(team_df))
        if mapped == away_team:
            away_df = team_df
        elif mapped == home_team:
            home_df = team_df

    if away_df is None or home_df is None:
        group_values = list(lineup_groups.values())
        if away_df is None:
            away_df = group_values[0]
        if home_df is None:
            home_df = group_values[-1]

    return away_df, home_df


def predict_game_from_schedule_row(
    client: StatizAPIClient,
    schedule_row: pd.Series,
    data_root: Path = DEFAULT_DATA_ROOT,
    starter_overrides: dict[int, dict[str, str]] | None = None,
    lineup_overrides: dict[int, dict[str, list[str]]] | None = None,
    include_boxscore: bool = False,
) -> dict[str, Any]:
    game_id = int(_get_schedule_field(schedule_row, "game_id"))
    lineup_df = client.get_game_lineup(game_id)
    lineup_groups = _extract_team_lineups(lineup_df)
    away_team_df, home_team_df = _map_lineup_groups_to_home_away(schedule_row, lineup_groups)

    away_team = _normalize_team_from_api(_get_schedule_field(schedule_row, "away_team"))
    home_team = _normalize_team_from_api(_get_schedule_field(schedule_row, "home_team"))
    if away_team is None or home_team is None:
        away_team, home_team = _resolve_home_away_teams(schedule_row, lineup_groups)

    override_starters = (starter_overrides or {}).get(game_id, {})
    override_lineups = (lineup_overrides or {}).get(game_id, {})

    away_pitcher = (
        override_starters.get("away_pitcher")
        or _get_schedule_field(schedule_row, "away_starter_name")
        or _extract_starting_pitcher(away_team_df)
    )
    home_pitcher = (
        override_starters.get("home_pitcher")
        or _get_schedule_field(schedule_row, "home_starter_name")
        or _extract_starting_pitcher(home_team_df)
    )

    away_lineup = override_lineups.get("away_lineup") or _extract_batting_order(away_team_df)
    home_lineup = override_lineups.get("home_lineup") or _extract_batting_order(home_team_df)

    result = build_preseason_prediction(
        home_team=home_team,
        away_team=away_team,
        home_pitcher=home_pitcher,
        away_pitcher=away_pitcher,
        home_lineup=home_lineup,
        away_lineup=away_lineup,
        data_root=data_root,
        stadium=_get_schedule_field(schedule_row, "stadium_code"),
        park_factor=1.0,
    )

    result["game_id"] = game_id
    result["start_time"] = _get_schedule_field(schedule_row, "start_time")
    result["api_lineup_rows"] = len(lineup_df)
    result["submission_payload"] = client.build_save_prediction_payload(
        game_id=game_id,
        percent=result["submission_percent"],
    )

    if include_boxscore:
        try:
            box = client.get_game_boxscore(game_id)
            info = box.get("game_info", {})
            result["actual_away_score"] = _pick_value(info, ["awayScore", "away_score"])
            result["actual_home_score"] = _pick_value(info, ["homeScore", "home_score"])
            result["actual_result_available"] = result["actual_home_score"] is not None
        except Exception as exc:
            result["actual_result_available"] = False
            result["actual_result_error"] = str(exc)

    return result


def predict_games_for_date(
    client: StatizAPIClient,
    target_date: str,
    data_root: Path = DEFAULT_DATA_ROOT,
    starter_overrides: dict[int, dict[str, str]] | None = None,
    lineup_overrides: dict[int, dict[str, list[str]]] | None = None,
    include_boxscore: bool = False,
) -> PredictionBundle:
    schedule_df = client.get_game_schedule(target_date)
    details: list[dict[str, Any]] = []

    for _, row in schedule_df.iterrows():
        try:
            details.append(
                predict_game_from_schedule_row(
                    client=client,
                    schedule_row=row,
                    data_root=data_root,
                    starter_overrides=starter_overrides,
                    lineup_overrides=lineup_overrides,
                    include_boxscore=include_boxscore,
                )
            )
        except Exception as exc:
            game_id = _get_schedule_field(row, "game_id")
            details.append(
                {
                    "game_id": game_id,
                    "status": "error",
                    "error": str(exc),
                }
            )

    summary_rows: list[dict[str, Any]] = []
    for item in details:
        summary_rows.append(
            {
                "game_id": item.get("game_id"),
                "away_team": item.get("away_team"),
                "home_team": item.get("home_team"),
                "away_pitcher": item.get("away_pitcher"),
                "home_pitcher": item.get("home_pitcher"),
                "predicted_score": item.get("predicted_score"),
                "home_win_probability": item.get("home_win_probability"),
                "submission_percent": item.get("submission_percent"),
                "start_time": item.get("start_time"),
                "status": item.get("status", "ok"),
                "error": item.get("error"),
                "actual_away_score": item.get("actual_away_score"),
                "actual_home_score": item.get("actual_home_score"),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    return PredictionBundle(schedule_df=schedule_df, summary_df=summary_df, details=details)
