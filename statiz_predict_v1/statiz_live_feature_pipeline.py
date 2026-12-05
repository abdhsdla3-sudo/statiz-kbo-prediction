from __future__ import annotations

"""Build per-game feature rows from the live Statiz API endpoints.

This module gathers the schedule, probable starters, lineup context, bullpen state, team form,
weather inputs, and opponent-specific starter history needed by the training pipeline.
"""

import argparse
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd

from statiz_api_client import StatizAPIClient
from statiz_api_settings import STATIZ_API_KEY, STATIZ_API_SECRET, STATIZ_BASE_URL


LEAGUE_BASELINE_OPS = 0.737


PITCHER_TYPE_TO_SPLIT_KEYS: dict[str, list[str]] = {
    "1": ["1", "R"],
    "2": ["2", "R"],
    "3": ["3", "L"],
    "4": ["4", "L"],
    "R": ["1", "R"],
    "L": ["3", "L"],
}


FEATURE_COLUMNS = [
    "target_date",
    "game_id",
    "away_team_code",
    "home_team_code",
    "away_sp_id",
    "home_sp_id",
    "stadium_code",
    "game_time",
    "weather_code",
    "temperature",
    "humidity",
    "wind_direction",
    "wind_speed",
    "rain_probability",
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
    "away_score",
    "home_score",
    "home_win_label",
    "lineup_source",
]


@dataclass
class FeatureBuilderConfig:
    """Tunables for how much recent history to fold into each feature row."""
    roster_code: int = 1
    recent_pitcher_games: int = 3
    recent_batter_days: int = 7
    bullpen_fresh_days: int = 3
    bullpen_recent_days: int = 7
    team_record_period: str = "D30"


def _to_datetime(value: Any) -> pd.Timestamp:
    """Normalize a date-like input to pandas Timestamp."""
    return pd.to_datetime(value)


def _to_str(value: Any) -> str:
    """Convert to a stripped string while preserving empty values as ''."""
    return "" if value is None else str(value).strip()


def _to_int(value: Any) -> int | None:
    """Coerce API-style numeric identifiers to Python ints."""
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    text = str(value).strip()
    if text == "":
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def _to_float(value: Any) -> float | None:
    """Coerce numeric-looking values to float while preserving missingness."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    text = str(value).strip()
    if text == "":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _safe_div(numerator: float | None, denominator: float | None) -> float | None:
    """Divide safely, returning `None` when the rate cannot be computed."""
    if numerator is None or denominator in (None, 0):
        return None
    return float(numerator) / float(denominator)


def _calc_ops_from_totals(stats: dict[str, float]) -> float | None:
    """Reconstruct OPS from boxscore-style counting stats."""
    ab = stats.get("AB", 0.0)
    hits = stats.get("H", 0.0)
    doubles = stats.get("2B", 0.0)
    triples = stats.get("3B", 0.0)
    homers = stats.get("HR", 0.0)
    walks = stats.get("BB", 0.0)
    hbp = stats.get("HP", 0.0)
    sf = stats.get("SF", 0.0)

    obp = _safe_div(hits + walks + hbp, ab + walks + hbp + sf)
    singles = max(hits - doubles - triples - homers, 0.0)
    total_bases = singles + (2.0 * doubles) + (3.0 * triples) + (4.0 * homers)
    slg = _safe_div(total_bases, ab)
    if obp is None or slg is None:
        return None
    return obp + slg


def _higher_is_better_adv(home_value: float | None, away_value: float | None) -> float | None:
    """Express a feature as home minus away when larger values are better."""
    if home_value is None or away_value is None:
        return None
    return home_value - away_value


def _lower_is_better_adv(home_value: float | None, away_value: float | None) -> float | None:
    """Express a feature as away minus home when smaller values are better."""
    if home_value is None or away_value is None:
        return None
    return away_value - home_value


def _mean_or_none(values: list[float | None]) -> float | None:
    """Average non-null values, or return `None` when nothing is available."""
    cleaned = [float(value) for value in values if value is not None]
    if not cleaned:
        return None
    return sum(cleaned) / len(cleaned)


def _sum_or_none(values: list[float | None]) -> float | None:
    """Sum non-null values, or return `None` when nothing is available."""
    cleaned = [float(value) for value in values if value is not None]
    if not cleaned:
        return None
    return sum(cleaned)


def _first_not_none(*values: Any) -> Any:
    """Return the first meaningfully populated value from a list of fallbacks."""
    for value in values:
        if value is None:
            continue
        try:
            if pd.isna(value):
                continue
        except TypeError:
            pass
        if str(value).strip() == "":
            continue
        return value
    return None


def _season_section_df(payload: dict[str, Any], section_name: str) -> pd.DataFrame:
    """Extract one named section from a player season payload as a DataFrame."""
    section = payload.get(section_name, {})
    if not isinstance(section, dict):
        return pd.DataFrame()
    records = section.get("list", [])
    if not isinstance(records, list):
        return pd.DataFrame()
    rows = [item for item in records if isinstance(item, dict)]
    return pd.DataFrame.from_records(rows)


def _pick_year_row(df: pd.DataFrame, target_year: int | None) -> dict[str, Any]:
    """Choose the row that best matches the requested year from a season table."""
    if df.empty:
        return {}
    working = df.copy()
    if "year" in working.columns:
        working["__year__"] = pd.to_numeric(working["year"], errors="coerce")
        if target_year is not None:
            matched = working[working["__year__"] == target_year]
            if not matched.empty:
                working = matched
        working = working.sort_values("__year__", na_position="last")
    return working.iloc[-1].drop(labels=["__year__"], errors="ignore").to_dict()


def _is_pitcher_basic_row(row: dict[str, Any]) -> bool:
    """Heuristically identify pitcher payloads from their stat columns."""
    return any(key in row for key in ["ERA", "FIP", "WHIP", "GS", "IP"])


def _is_batter_basic_row(row: dict[str, Any]) -> bool:
    """Heuristically identify batter payloads from their stat columns."""
    return any(key in row for key in ["PA", "OPS", "OBP", "SLG", "wRCplus", "WAROff"])


def _parse_single_game_date(value: Any) -> pd.Timestamp:
    """Parse one Statiz game-date value without relying on pandas array inference.

    The API has returned a mix of unix timestamps, compact yyyymmdd integers, and
    plain date strings. Parsing element-by-element is slower than full-vector parsing,
    but it avoids pandas inference edge cases that were intermittently causing
    whole games to be skipped during history generation.
    """
    if value is None:
        return pd.NaT
    try:
        if pd.isna(value):
            return pd.NaT
    except TypeError:
        pass

    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "nat", "none"}:
        return pd.NaT

    numeric_value = pd.to_numeric(text, errors="coerce")
    if not pd.isna(numeric_value):
        numeric_float = float(numeric_value)
        numeric_int = int(numeric_float)
        if 19_000_101 <= numeric_int <= 29_991_231:
            parsed = pd.to_datetime(str(numeric_int), format="%Y%m%d", errors="coerce")
            if not pd.isna(parsed):
                return parsed
        if 1_000_000_000 <= abs(numeric_float) <= 9_999_999_999:
            parsed = pd.to_datetime(numeric_float, unit="s", errors="coerce")
            if not pd.isna(parsed):
                return parsed
        if 1_000_000_000_000 <= abs(numeric_float) <= 9_999_999_999_999:
            parsed = pd.to_datetime(numeric_float, unit="ms", errors="coerce")
            if not pd.isna(parsed):
                return parsed

    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d", "%Y%m%d", "%Y-%m-%d %H:%M:%S"):
        parsed = pd.to_datetime(text, format=fmt, errors="coerce")
        if not pd.isna(parsed):
            return parsed

    try:
        return pd.Timestamp(text)
    except (TypeError, ValueError):
        return pd.NaT


def _parse_game_date_series(series: pd.Series) -> pd.Series:
    """Parse Statiz `gameDate` values with a defensive scalar parser."""
    parsed = series.apply(_parse_single_game_date)
    return pd.to_datetime(parsed, errors="coerce")


def _filter_logs_before(game_logs: pd.DataFrame, target_date: pd.Timestamp) -> pd.DataFrame:
    if game_logs.empty:
        return game_logs.copy()
    logs = game_logs.copy()
    if "gameDate" in logs.columns:
        logs["gameDate"] = _parse_game_date_series(logs["gameDate"])
        logs = logs[logs["gameDate"] < target_date]
        logs = logs.sort_values("gameDate")
    return logs


def _numeric_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(df[column], errors="coerce")


def _aggregate_ops_from_logs(game_logs: pd.DataFrame) -> float | None:
    if game_logs.empty:
        return None
    totals = {
        "AB": float(_numeric_series(game_logs, "AB").fillna(0).sum()),
        "H": float(_numeric_series(game_logs, "H").fillna(0).sum()),
        "2B": float(_numeric_series(game_logs, "2B").fillna(0).sum()),
        "3B": float(_numeric_series(game_logs, "3B").fillna(0).sum()),
        "HR": float(_numeric_series(game_logs, "HR").fillna(0).sum()),
        "BB": float(_numeric_series(game_logs, "BB").fillna(0).sum()),
        "HP": float(_numeric_series(game_logs, "HP").fillna(0).sum()),
        "SF": float(_numeric_series(game_logs, "SF").fillna(0).sum()),
    }
    return _calc_ops_from_totals(totals)


def _pitcher_recent_summary(game_logs: pd.DataFrame, last_n: int) -> dict[str, float | None]:
    if game_logs.empty:
        return {"ERA": None, "WHIP": None, "last_date": None}

    working = game_logs.copy()
    if "GS" in working.columns:
        starter_logs = working[pd.to_numeric(working["GS"], errors="coerce").fillna(0) >= 1]
        if not starter_logs.empty:
            working = starter_logs

    recent = working.tail(last_n).copy()
    if recent.empty:
        return {"ERA": None, "WHIP": None, "last_date": None}

    ip = _numeric_series(recent, "IP").fillna(0).sum()
    er = _numeric_series(recent, "ER").fillna(0).sum()
    hits = _numeric_series(recent, "H").fillna(0).sum()
    walks = _numeric_series(recent, "BB").fillna(0).sum()
    hbp = _numeric_series(recent, "HP").fillna(0).sum()
    era = None if ip == 0 else (9.0 * er) / ip
    whip = None if ip == 0 else (hits + walks + hbp) / ip
    last_date = recent["gameDate"].max() if "gameDate" in recent.columns else None
    return {"ERA": era, "WHIP": whip, "last_date": last_date}


def _filter_logs_vs_team(game_logs: pd.DataFrame, opponent_team_code: str | int | None) -> pd.DataFrame:
    """Keep only pre-game pitcher logs against the upcoming opponent.

    `playerDay` exposes `vs_tCode`, so we can summarize how the starter historically pitched
    against this exact team before the target date without leaking future information.
    """
    if game_logs.empty or opponent_team_code is None:
        return pd.DataFrame(columns=game_logs.columns)

    if "vs_tCode" not in game_logs.columns:
        return pd.DataFrame(columns=game_logs.columns)

    working = game_logs.copy()
    team_code_int = _to_int(opponent_team_code)
    if team_code_int is not None:
        working = working[pd.to_numeric(working["vs_tCode"], errors="coerce") == team_code_int]
    else:
        working = working[working["vs_tCode"].astype(str).str.strip() == _to_str(opponent_team_code)]

    if working.empty:
        return working

    if "GS" in working.columns:
        starter_logs = working[pd.to_numeric(working["GS"], errors="coerce").fillna(0) >= 1]
        if not starter_logs.empty:
            working = starter_logs

    if "gameDate" in working.columns:
        working = working.sort_values("gameDate")
    return working


def _pitcher_vs_team_summary(game_logs: pd.DataFrame) -> dict[str, float | None]:
    """Collapse a starter's opponent-specific game log into stable training features.

    We keep both sample-size signals (`starts`, `IP`) and run-prevention signals (`ERA`,
    `WHIP`, `OPS`) so the model can distinguish "good against this team" from "only faced
    them once".
    """
    if game_logs.empty:
        return {
            "starts": None,
            "IP": None,
            "ERA": None,
            "WHIP": None,
            "OPS": None,
            "last_date": None,
        }

    working = game_logs.copy()
    starts = None
    if "GS" in working.columns:
        starts = float(pd.to_numeric(working["GS"], errors="coerce").fillna(0).sum())
    if starts is None:
        starts = float(len(working))

    ip = _numeric_series(working, "IP").fillna(0).sum()
    er = _numeric_series(working, "ER").fillna(0).sum()
    hits = _numeric_series(working, "H").fillna(0).sum()
    walks = _numeric_series(working, "BB").fillna(0).sum()
    hbp = _numeric_series(working, "HP").fillna(0).sum()

    era = None if ip == 0 else (9.0 * er) / ip
    whip = None if ip == 0 else (hits + walks + hbp) / ip
    ops = _aggregate_ops_from_logs(working)
    last_date = working["gameDate"].max() if "gameDate" in working.columns else None

    return {
        "starts": starts,
        "IP": float(ip),
        "ERA": era,
        "WHIP": whip,
        "OPS": ops,
        "last_date": last_date,
    }


def _team_batting_fallback_metrics(team_row: dict[str, Any]) -> dict[str, float | None]:
    """Convert one team-level batting row into lineup-like fallback metrics.

    When opening-day style predictions have no confirmed lineup and little recent data, these
    priors keep the model from seeing an almost-empty feature row.
    """
    ops = _to_float(team_row.get("OPS"))
    obp = _to_float(team_row.get("OBP"))
    slg = _to_float(team_row.get("SLG"))
    war = _to_float(team_row.get("WAR"))
    bb = _to_float(team_row.get("BB"))
    so = _to_float(team_row.get("SO"))
    bbk = _safe_div(bb, so)
    wrcplus = None if ops is None else (ops / LEAGUE_BASELINE_OPS) * 100.0
    return {
        "avg_obp": obp,
        "avg_slg": slg,
        "avg_wrcplus": wrcplus,
        "avg_bbk": bbk,
        "sum_waroff": war,
        "avg_vs_hand_ops": ops,
        "avg_recent_ops": ops,
    }


def _merge_metric_fallbacks(
    primary: dict[str, float | None],
    fallback: dict[str, float | None],
) -> dict[str, float | None]:
    """Fill missing metric slots from a fallback dictionary without overwriting live values."""
    keys = set(primary) | set(fallback)
    return {key: _first_not_none(primary.get(key), fallback.get(key)) for key in keys}


def _extract_nested_dicts(value: Any) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    if isinstance(value, dict):
        results.append(value)
        for child in value.values():
            results.extend(_extract_nested_dicts(child))
    elif isinstance(value, list):
        for item in value:
            results.extend(_extract_nested_dicts(item))
    return results


def _find_stat_item(payload: dict[str, Any], preferred_keys: list[str]) -> dict[str, Any]:
    if not payload:
        return {}

    candidates = _extract_nested_dicts(payload.get("type", payload))
    for preferred in preferred_keys:
        for item in candidates:
            if preferred in item and isinstance(item[preferred], dict):
                return item[preferred]

    for item in candidates:
        if all(key in item for key in ["OPS", "OBP", "SLG"]):
            return item
    return {}


class StatizFeatureBuilder:
    """Stateful feature builder that caches repeated API calls within one run."""
    def __init__(self, client: StatizAPIClient, config: FeatureBuilderConfig | None = None) -> None:
        self.client = client
        self.config = config or FeatureBuilderConfig()
        self._player_season_cache: dict[int, dict[str, Any]] = {}
        self._player_day_cache: dict[tuple[int, int], pd.DataFrame] = {}
        self._player_situation_cache: dict[tuple[int, int, int], dict[str, Any]] = {}
        self._lineup_cache: dict[int, pd.DataFrame] = {}
        self._roster_cache: dict[tuple[str, str], pd.DataFrame] = {}
        self._team_record_cache: dict[tuple[tuple[str, str], ...], dict[str, pd.DataFrame]] = {}
        self._last_build_errors: list[dict[str, str]] = []
        self._last_schedule_count: int = 0

    def build_feature_table(self, target_date: str | date | datetime) -> pd.DataFrame:
        """Build one full slate of game features for the requested date."""
        target_ts = _to_datetime(target_date)
        self._last_build_errors = []
        schedule_df = self.client.get_game_schedule(target_ts)
        self._last_schedule_count = len(schedule_df)
        if schedule_df.empty:
            return pd.DataFrame(columns=FEATURE_COLUMNS)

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
            return pd.DataFrame(columns=FEATURE_COLUMNS)
        return pd.DataFrame(rows).reindex(columns=FEATURE_COLUMNS)

    def build_game_features(self, schedule_row: pd.Series, target_date: pd.Timestamp) -> dict[str, Any]:
        """Build the feature dictionary for a single scheduled game."""
        year = _to_int(_first_not_none(schedule_row.get("year"), target_date.year)) or target_date.year
        game_id = _to_int(schedule_row.get("s_no"))
        if game_id is None:
            raise ValueError("Schedule row is missing s_no")

        away_team = _to_str(schedule_row.get("awayTeam"))
        home_team = _to_str(schedule_row.get("homeTeam"))
        away_sp_id = _to_int(schedule_row.get("awaySP"))
        home_sp_id = _to_int(schedule_row.get("homeSP"))

        lineup_df = self._get_game_lineup(game_id)
        away_confirmed = self._extract_confirmed_batters(lineup_df, away_team)
        home_confirmed = self._extract_confirmed_batters(lineup_df, home_team)
        away_batters = away_confirmed or self._fallback_team_batters(away_team, target_date, year)
        home_batters = home_confirmed or self._fallback_team_batters(home_team, target_date, year)

        away_pitcher = self._get_player_profile(away_sp_id, year) if away_sp_id is not None else {}
        home_pitcher = self._get_player_profile(home_sp_id, year) if home_sp_id is not None else {}
        away_recent_pitch = self._get_recent_pitcher_summary(away_sp_id, year, target_date)
        home_recent_pitch = self._get_recent_pitcher_summary(home_sp_id, year, target_date)
        # Opponent-specific starter history is built from pitcher day logs before the game date.
        away_vs_opp_pitch = self._get_pitcher_vs_team_summary(away_sp_id, year, target_date, home_team)
        home_vs_opp_pitch = self._get_pitcher_vs_team_summary(home_sp_id, year, target_date, away_team)

        away_sp_throw = self._find_pitcher_throw_code(lineup_df, away_team, away_sp_id)
        home_sp_throw = self._find_pitcher_throw_code(lineup_df, home_team, home_sp_id)

        away_lineup_metrics = self._compute_lineup_metrics(away_batters, year, target_date, home_sp_throw)
        home_lineup_metrics = self._compute_lineup_metrics(home_batters, year, target_date, away_sp_throw)

        team_batting_d30 = self._get_team_record_rows(m2="batting", year=year, pe=self.config.team_record_period)
        team_pitching_d30 = self._get_team_record_rows(m2="pitching", year=year, pe=self.config.team_record_period)
        previous_year = max(year - 1, 0)
        team_batting_prev = self._get_team_record_rows(m2="batting", year=previous_year) if previous_year else {}
        team_pitching_prev = self._get_team_record_rows(m2="pitching", year=previous_year) if previous_year else {}
        away_team_batting = team_batting_d30.get(away_team, {})
        home_team_batting = team_batting_d30.get(home_team, {})
        away_team_pitching = team_pitching_d30.get(away_team, {})
        home_team_pitching = team_pitching_d30.get(home_team, {})
        away_team_batting_prev = team_batting_prev.get(away_team, {})
        home_team_batting_prev = team_batting_prev.get(home_team, {})
        away_team_pitching_prev = team_pitching_prev.get(away_team, {})
        home_team_pitching_prev = team_pitching_prev.get(home_team, {})

        away_lineup_metrics = _merge_metric_fallbacks(
            away_lineup_metrics,
            _team_batting_fallback_metrics(away_team_batting_prev),
        )
        home_lineup_metrics = _merge_metric_fallbacks(
            home_lineup_metrics,
            _team_batting_fallback_metrics(home_team_batting_prev),
        )

        away_bullpen = self._compute_bullpen_metrics(away_team, away_sp_id, year, target_date)
        home_bullpen = self._compute_bullpen_metrics(home_team, home_sp_id, year, target_date)

        away_basic = away_pitcher.get("basic", {})
        home_basic = home_pitcher.get("basic", {})
        away_deepen = away_pitcher.get("deepen", {})
        home_deepen = home_pitcher.get("deepen", {})
        away_qs_rate = _safe_div(_to_float(away_basic.get("QS")), _to_float(away_basic.get("GS")))
        home_qs_rate = _safe_div(_to_float(home_basic.get("QS")), _to_float(home_basic.get("GS")))

        home_score = _to_float(schedule_row.get("homeScore"))
        away_score = _to_float(schedule_row.get("awayScore"))
        label = None
        if home_score is not None and away_score is not None:
            label = int(home_score > away_score)

        return {
            "target_date": target_date.date().isoformat(),
            "game_id": game_id,
            "away_team_code": away_team,
            "home_team_code": home_team,
            "away_sp_id": away_sp_id,
            "home_sp_id": home_sp_id,
            "stadium_code": _to_int(schedule_row.get("s_code")),
            "game_time": _first_not_none(schedule_row.get("hm"), schedule_row.get("startTime")),
            # Weather-related inputs come directly from the Statiz schedule / boxscore schema.
            "weather_code": _to_int(schedule_row.get("weather")),
            "temperature": _to_float(schedule_row.get("temperature")),
            "humidity": _to_float(schedule_row.get("humidity")),
            "wind_direction": _to_int(schedule_row.get("windDirection")),
            "wind_speed": _to_float(schedule_row.get("windSpeed")),
            "rain_probability": _to_float(schedule_row.get("rainprobability")),
            "sp_fip_adv": _lower_is_better_adv(_to_float(home_basic.get("FIP")), _to_float(away_basic.get("FIP"))),
            "sp_whip_adv": _lower_is_better_adv(_to_float(home_basic.get("WHIP")), _to_float(away_basic.get("WHIP"))),
            "sp_kbb_adv": _higher_is_better_adv(_to_float(home_deepen.get("KBB")), _to_float(away_deepen.get("KBB"))),
            "sp_hr9_adv": _lower_is_better_adv(_to_float(home_deepen.get("HR9")), _to_float(away_deepen.get("HR9"))),
            "sp_qs_rate_adv": _higher_is_better_adv(home_qs_rate, away_qs_rate),
            "sp_recent3_era_adv": _lower_is_better_adv(home_recent_pitch.get("ERA"), away_recent_pitch.get("ERA")),
            "sp_recent3_whip_adv": _lower_is_better_adv(home_recent_pitch.get("WHIP"), away_recent_pitch.get("WHIP")),
            "sp_rest_days_adv": _higher_is_better_adv(
                self._rest_days_from_summary(home_recent_pitch, target_date),
                self._rest_days_from_summary(away_recent_pitch, target_date),
            ),
            "sp_vs_opp_starts_adv": _higher_is_better_adv(
                home_vs_opp_pitch.get("starts"),
                away_vs_opp_pitch.get("starts"),
            ),
            "sp_vs_opp_ip_adv": _higher_is_better_adv(
                home_vs_opp_pitch.get("IP"),
                away_vs_opp_pitch.get("IP"),
            ),
            "sp_vs_opp_era_adv": _lower_is_better_adv(
                home_vs_opp_pitch.get("ERA"),
                away_vs_opp_pitch.get("ERA"),
            ),
            "sp_vs_opp_whip_adv": _lower_is_better_adv(
                home_vs_opp_pitch.get("WHIP"),
                away_vs_opp_pitch.get("WHIP"),
            ),
            "sp_vs_opp_ops_adv": _lower_is_better_adv(
                home_vs_opp_pitch.get("OPS"),
                away_vs_opp_pitch.get("OPS"),
            ),
            "lineup_avg_wrcplus_adv": _higher_is_better_adv(
                home_lineup_metrics.get("avg_wrcplus"),
                away_lineup_metrics.get("avg_wrcplus"),
            ),
            "lineup_avg_obp_adv": _higher_is_better_adv(
                home_lineup_metrics.get("avg_obp"),
                away_lineup_metrics.get("avg_obp"),
            ),
            "lineup_avg_slg_adv": _higher_is_better_adv(
                home_lineup_metrics.get("avg_slg"),
                away_lineup_metrics.get("avg_slg"),
            ),
            "lineup_avg_bbk_adv": _higher_is_better_adv(
                home_lineup_metrics.get("avg_bbk"),
                away_lineup_metrics.get("avg_bbk"),
            ),
            "lineup_sum_waroff_adv": _higher_is_better_adv(
                home_lineup_metrics.get("sum_waroff"),
                away_lineup_metrics.get("sum_waroff"),
            ),
            "lineup_vs_spHand_ops_adv": _higher_is_better_adv(
                home_lineup_metrics.get("avg_vs_hand_ops"),
                away_lineup_metrics.get("avg_vs_hand_ops"),
            ),
            "lineup_recent7_ops_adv": _higher_is_better_adv(
                home_lineup_metrics.get("avg_recent_ops"),
                away_lineup_metrics.get("avg_recent_ops"),
            ),
            "team_batting_ops_d30_adv": _higher_is_better_adv(
                _to_float(_first_not_none(home_team_batting.get("OPS"), home_team_batting_prev.get("OPS"))),
                _to_float(_first_not_none(away_team_batting.get("OPS"), away_team_batting_prev.get("OPS"))),
            ),
            "team_pitching_era_d30_adv": _lower_is_better_adv(
                _to_float(_first_not_none(home_team_pitching.get("ERA"), home_team_pitching_prev.get("ERA"))),
                _to_float(_first_not_none(away_team_pitching.get("ERA"), away_team_pitching_prev.get("ERA"))),
            ),
            "team_pitching_whip_d30_adv": _lower_is_better_adv(
                _to_float(_first_not_none(home_team_pitching.get("WHIP"), home_team_pitching_prev.get("WHIP"))),
                _to_float(_first_not_none(away_team_pitching.get("WHIP"), away_team_pitching_prev.get("WHIP"))),
            ),
            "bullpen_fresh_adv": _higher_is_better_adv(away_bullpen.get("fresh_ip"), home_bullpen.get("fresh_ip")),
            "bullpen_recent7_era_adv": _lower_is_better_adv(
                _first_not_none(home_bullpen.get("recent_era"), _to_float(home_team_pitching_prev.get("ERA"))),
                _first_not_none(away_bullpen.get("recent_era"), _to_float(away_team_pitching_prev.get("ERA"))),
            ),
            "away_score": away_score,
            "home_score": home_score,
            "home_win_label": label,
            "lineup_source": self._resolve_lineup_source(away_confirmed, home_confirmed),
        }

    def _get_game_lineup(self, game_id: int) -> pd.DataFrame:
        """Fetch and cache the lineup response for one game."""
        if game_id not in self._lineup_cache:
            self._lineup_cache[game_id] = self.client.get_game_lineup(game_id)
        return self._lineup_cache[game_id].copy()

    def _get_player_profile(self, player_id: int, year: int) -> dict[str, Any]:
        """Fetch and cache one player's season profile, then choose the row for the target year."""
        if player_id not in self._player_season_cache:
            self._player_season_cache[player_id] = self.client.get_player_season(player_id)

        payload = self._player_season_cache[player_id]
        basic_row = _pick_year_row(_season_section_df(payload, "basic"), year)
        deepen_row = _pick_year_row(_season_section_df(payload, "deepen"), year)

        role = "unknown"
        if _is_pitcher_basic_row(basic_row):
            role = "pitcher"
        elif _is_batter_basic_row(basic_row):
            role = "batter"

        return {"role": role, "basic": basic_row, "deepen": deepen_row}

    def _get_player_day_logs(self, player_id: int, year: int) -> pd.DataFrame:
        """Fetch and cache one player's season game log."""
        cache_key = (player_id, year)
        if cache_key not in self._player_day_cache:
            self._player_day_cache[cache_key] = self.client.get_player_day(player_id, year)
        return self._player_day_cache[cache_key].copy()

    def _get_player_situation(self, player_id: int, year: int, si: int) -> dict[str, Any]:
        """Fetch and cache one player's split-stat payload."""
        cache_key = (player_id, year, si)
        if cache_key not in self._player_situation_cache:
            self._player_situation_cache[cache_key] = self.client.get_player_situation(player_id, year, si)
        return self._player_situation_cache[cache_key]

    def _get_team_roster(self, target_date: pd.Timestamp, team_code: str) -> pd.DataFrame:
        """Fetch and cache one team's roster snapshot for the target date."""
        cache_key = (target_date.date().isoformat(), team_code)
        if cache_key not in self._roster_cache:
            self._roster_cache[cache_key] = self.client.get_player_roster(
                target_date=target_date.date().isoformat(),
                code=self.config.roster_code,
                team_code=team_code,
            )
        return self._roster_cache[cache_key].copy()

    def _get_team_record_rows(self, **params: Any) -> dict[str, dict[str, Any]]:
        """Fetch a team-record table and index it by team code for quick lookup."""
        cache_key = tuple(sorted((str(key), _to_str(value)) for key, value in params.items()))
        if cache_key not in self._team_record_cache:
            self._team_record_cache[cache_key] = self.client.get_team_record_frames(**params)

        team_df = self._team_record_cache[cache_key].get("list", pd.DataFrame()).copy()
        if team_df.empty or "t_code" not in team_df.columns:
            return {}

        rows: dict[str, dict[str, Any]] = {}
        for _, row in team_df.iterrows():
            team_code = _to_str(row.get("t_code"))
            rows[team_code] = row.to_dict()
        return rows

    def _resolve_lineup_source(
        self,
        away_confirmed: list[int],
        home_confirmed: list[int],
    ) -> str:
        """Describe whether the lineup came from confirmed starters or roster fallback."""
        if away_confirmed and home_confirmed:
            return "confirmed"
        if away_confirmed or home_confirmed:
            return "mixed"
        return "roster_fallback"

    def _extract_confirmed_batters(self, lineup_df: pd.DataFrame, team_code: str) -> list[int]:
        """Return the confirmed batting-order player IDs for one team."""
        if lineup_df.empty or "t_code" not in lineup_df.columns:
            return []

        working = lineup_df.copy()
        working = working[working["t_code"].astype(str) == team_code]
        if working.empty:
            return []

        if "starting" in working.columns:
            starters = working[working["starting"].astype(str).str.upper() == "Y"]
            if not starters.empty:
                working = starters

        if "battingOrder" in working.columns:
            working["battingOrder"] = pd.to_numeric(working["battingOrder"], errors="coerce")
            working = working[working["battingOrder"].between(1, 9, inclusive="both")]
            working = working.sort_values("battingOrder")

        player_ids = [
            player_id
            for player_id in (_to_int(value) for value in working.get("p_no", []))
            if player_id is not None
        ]
        return player_ids[:9]

    def _fallback_team_batters(self, team_code: str, target_date: pd.Timestamp, year: int) -> list[int]:
        """Fallback to the most relevant roster batters when the lineup is unavailable."""
        roster_df = self._get_team_roster(target_date, team_code)
        candidates: list[tuple[float, int]] = []
        for _, roster_row in roster_df.iterrows():
            player_id = _to_int(roster_row.get("p_no"))
            if player_id is None:
                continue
            profile = self._get_player_profile(player_id, year)
            if profile.get("role") != "batter":
                continue
            basic = profile.get("basic", {})
            score = (
                (_to_float(basic.get("PA")) or 0.0)
                + ((_to_float(basic.get("wRCplus")) or 0.0) * 2.0)
                + ((_to_float(basic.get("OPS")) or 0.0) * 100.0)
            )
            candidates.append((score, player_id))

        candidates.sort(reverse=True)
        return [player_id for _, player_id in candidates[:9]]

    def _find_pitcher_throw_code(
        self,
        lineup_df: pd.DataFrame,
        team_code: str,
        pitcher_id: int | None,
    ) -> str | None:
        """Infer the starter's throwing handedness from the lineup payload."""
        if pitcher_id is None or lineup_df.empty:
            return None

        working = lineup_df.copy()
        if "t_code" in working.columns:
            working = working[working["t_code"].astype(str) == team_code]
        if working.empty:
            return None

        if "p_no" not in working.columns:
            return None
        matches = working[_numeric_series(working, "p_no") == pitcher_id]
        if matches.empty:
            return None
        return _to_str(_first_not_none(matches.iloc[0].get("p_throw"), matches.iloc[0].get("p_bat")))

    def _compute_lineup_metrics(
        self,
        batter_ids: list[int],
        year: int,
        target_date: pd.Timestamp,
        opponent_pitcher_throw: str | None,
    ) -> dict[str, float | None]:
        """Aggregate lineup-wide offensive context for the projected starters."""
        season_obp: list[float | None] = []
        season_slg: list[float | None] = []
        season_wrcplus: list[float | None] = []
        season_bbk: list[float | None] = []
        season_waroff: list[float | None] = []
        split_ops: list[float | None] = []
        recent_ops: list[float | None] = []

        for batter_id in batter_ids:
            profile = self._get_player_profile(batter_id, year)
            basic = profile.get("basic", {})
            deepen = profile.get("deepen", {})

            season_obp.append(_to_float(basic.get("OBP")))
            season_slg.append(_to_float(basic.get("SLG")))
            season_wrcplus.append(_to_float(basic.get("wRCplus")))
            season_bbk.append(_to_float(deepen.get("BBK")))
            season_waroff.append(_to_float(basic.get("WAROff")))

            if opponent_pitcher_throw:
                split_keys = PITCHER_TYPE_TO_SPLIT_KEYS.get(_to_str(opponent_pitcher_throw), [])
                if split_keys:
                    situation_payload = self._get_player_situation(batter_id, year, 5)
                    split_row = _find_stat_item(situation_payload, split_keys)
                    split_ops.append(_to_float(split_row.get("OPS")))

            day_logs = self._get_player_day_logs(batter_id, year)
            day_logs = _filter_logs_before(day_logs, target_date)
            recent_start = target_date - timedelta(days=self.config.recent_batter_days)
            recent_logs = day_logs[day_logs["gameDate"] >= recent_start] if "gameDate" in day_logs.columns else day_logs
            recent_ops.append(_aggregate_ops_from_logs(recent_logs))

        return {
            "avg_obp": _mean_or_none(season_obp),
            "avg_slg": _mean_or_none(season_slg),
            "avg_wrcplus": _mean_or_none(season_wrcplus),
            "avg_bbk": _mean_or_none(season_bbk),
            "sum_waroff": _sum_or_none(season_waroff),
            "avg_vs_hand_ops": _mean_or_none(split_ops),
            "avg_recent_ops": _mean_or_none(recent_ops),
        }

    def _get_recent_pitcher_summary(
        self,
        pitcher_id: int | None,
        year: int,
        target_date: pd.Timestamp,
    ) -> dict[str, float | None]:
        """Summarize the starter's most recent outings before the game date."""
        if pitcher_id is None:
            return {"ERA": None, "WHIP": None, "last_date": None}
        day_logs = self._get_player_day_logs(pitcher_id, year)
        day_logs = _filter_logs_before(day_logs, target_date)
        return _pitcher_recent_summary(day_logs, self.config.recent_pitcher_games)

    def _get_pitcher_vs_team_summary(
        self,
        pitcher_id: int | None,
        year: int,
        target_date: pd.Timestamp,
        opponent_team_code: str | int | None,
    ) -> dict[str, float | None]:
        """Build one starter-vs-opponent summary for the current matchup."""
        if pitcher_id is None or opponent_team_code is None:
            return {
                "starts": None,
                "IP": None,
                "ERA": None,
                "WHIP": None,
                "OPS": None,
                "last_date": None,
            }
        day_logs = self._get_player_day_logs(pitcher_id, year)
        day_logs = _filter_logs_before(day_logs, target_date)
        day_logs = _filter_logs_vs_team(day_logs, opponent_team_code)
        return _pitcher_vs_team_summary(day_logs)

    def _rest_days_from_summary(
        self,
        summary: dict[str, float | None],
        target_date: pd.Timestamp,
    ) -> float | None:
        """Convert the last pitching date into rest days before the target game."""
        last_date = summary.get("last_date")
        if last_date is None or pd.isna(last_date):
            return None
        return float((target_date.normalize() - pd.Timestamp(last_date).normalize()).days)

    def _compute_bullpen_metrics(
        self,
        team_code: str,
        starter_id: int | None,
        year: int,
        target_date: pd.Timestamp,
    ) -> dict[str, float | None]:
        """Estimate bullpen freshness and recent effectiveness for one team."""
        roster_df = self._get_team_roster(target_date, team_code)
        reliever_ids: list[int] = []

        for _, roster_row in roster_df.iterrows():
            player_id = _to_int(roster_row.get("p_no"))
            if player_id is None or player_id == starter_id:
                continue
            profile = self._get_player_profile(player_id, year)
            if profile.get("role") != "pitcher":
                continue

            basic = profile.get("basic", {})
            gs = _to_float(basic.get("GS")) or 0.0
            g = _to_float(basic.get("G")) or 0.0
            gr = _to_float(basic.get("GR")) or 0.0
            if gr > 0 or gs == 0 or g > gs:
                reliever_ids.append(player_id)

        fresh_ip_total = 0.0
        recent_ip_total = 0.0
        recent_er_total = 0.0
        fresh_start = target_date - timedelta(days=self.config.bullpen_fresh_days)
        recent_start = target_date - timedelta(days=self.config.bullpen_recent_days)

        for reliever_id in reliever_ids:
            day_logs = self._get_player_day_logs(reliever_id, year)
            day_logs = _filter_logs_before(day_logs, target_date)
            if "GS" in day_logs.columns:
                day_logs = day_logs[pd.to_numeric(day_logs["GS"], errors="coerce").fillna(0) == 0]
            if day_logs.empty:
                continue

            fresh_logs = day_logs[day_logs["gameDate"] >= fresh_start] if "gameDate" in day_logs.columns else day_logs
            recent_logs = day_logs[day_logs["gameDate"] >= recent_start] if "gameDate" in day_logs.columns else day_logs

            fresh_ip_total += _numeric_series(fresh_logs, "IP").fillna(0).sum()
            recent_ip_total += _numeric_series(recent_logs, "IP").fillna(0).sum()
            recent_er_total += _numeric_series(recent_logs, "ER").fillna(0).sum()

        recent_era = None if recent_ip_total == 0 else (9.0 * recent_er_total) / recent_ip_total
        return {"fresh_ip": fresh_ip_total, "recent_era": recent_era}


def _build_client_from_settings() -> StatizAPIClient:
    """Create a client from the local settings module for CLI usage."""
    if not STATIZ_API_KEY or not STATIZ_API_SECRET:
        raise RuntimeError(
            "Fill STATIZ_API_KEY and STATIZ_API_SECRET in statiz_api_settings.py first."
        )
    return StatizAPIClient(
        api_key=STATIZ_API_KEY,
        secret=STATIZ_API_SECRET,
        base_url=STATIZ_BASE_URL,
    )


def main() -> None:
    """CLI entry point for exporting one day's live feature table."""
    parser = argparse.ArgumentParser(description="Build Statiz live matchup features.")
    parser.add_argument("--date", required=True, help="Target date in YYYY-MM-DD format.")
    parser.add_argument("--output", default="", help="Optional CSV output path.")
    args = parser.parse_args()

    client = _build_client_from_settings()
    builder = StatizFeatureBuilder(client=client)
    feature_df = builder.build_feature_table(args.date)

    if args.output:
        feature_df.to_csv(args.output, index=False, encoding="utf-8-sig")
    else:
        print(feature_df.to_csv(index=False))


if __name__ == "__main__":
    main()
