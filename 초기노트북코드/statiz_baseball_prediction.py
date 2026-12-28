# %% [markdown]
# # ⚾ Statiz 야구 승부예측 — 통합 Jupyter Notebook
#
# 이 노트북은 `statiz_live_feature_pipeline.py` + `statiz_model_pipeline.py`를 하나의 실행 흐름으로 묶었습니다.
#
# **실행 순서:**
# 1. 패키지 설치
# 2. API 클라이언트/설정 파일 확인
# 3. Feature Builder 코드 등록
# 4. Model Pipeline 코드 등록
# 5. 학습 데이터 생성
# 6. 모델 비교 및 학습
# 7. 예측 날짜의 경기 예측
# 8. JSON 저장
#
# > `statiz_api_client.py`와 `statiz_api_settings.py`는 현재 제공된 두 파일에서 import하고 있으므로 같은 폴더에 있어야 합니다.

# %%
# 1. 필요한 패키지 설치
# %pip install -U numpy pandas scikit-learn lightgbm xgboost

# %%
# 2. 작업 폴더 확인
from pathlib import Path
import sys

PROJECT_DIR = Path.cwd()
print('현재 작업 폴더:', PROJECT_DIR)

# API 클라이언트 파일이 다른 폴더에 있다면 아래 경로를 수정하세요.
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

# %%
# 3. Feature Pipeline 코드를 현재 폴더에 생성

feature_pipeline_source = '''from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd

from statiz_api_client import StatizAPIClient
from statiz_api_settings import STATIZ_API_KEY, STATIZ_API_SECRET, STATIZ_BASE_URL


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
    "away_score",
    "home_score",
    "home_win_label",
    "lineup_source",
]


@dataclass
class FeatureBuilderConfig:
    roster_code: int = 1
    recent_pitcher_games: int = 3
    recent_batter_days: int = 7
    recent_batter_games: int = 5
    bullpen_fresh_days: int = 3
    bullpen_recent_days: int = 7
    team_record_period: str = "D30"


def _to_datetime(value: Any) -> pd.Timestamp:
    return pd.to_datetime(value)


def _to_str(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _to_int(value: Any) -> int | None:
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
    if numerator is None or denominator in (None, 0):
        return None
    return float(numerator) / float(denominator)


def _calc_ops_from_totals(stats: dict[str, float]) -> float | None:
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
    if home_value is None or away_value is None:
        return None
    return home_value - away_value


def _lower_is_better_adv(home_value: float | None, away_value: float | None) -> float | None:
    if home_value is None or away_value is None:
        return None
    return away_value - home_value


def _mean_or_none(values: list[float | None]) -> float | None:
    cleaned = [float(value) for value in values if value is not None]
    if not cleaned:
        return None
    return sum(cleaned) / len(cleaned)


def _sum_or_none(values: list[float | None]) -> float | None:
    cleaned = [float(value) for value in values if value is not None]
    if not cleaned:
        return None
    return sum(cleaned)


def _first_not_none(*values: Any) -> Any:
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
    section = payload.get(section_name, {})
    if not isinstance(section, dict):
        return pd.DataFrame()
    records = section.get("list", [])
    if not isinstance(records, list):
        return pd.DataFrame()
    rows = [item for item in records if isinstance(item, dict)]
    return pd.DataFrame.from_records(rows)


def _pick_year_row(df: pd.DataFrame, target_year: int | None) -> dict[str, Any]:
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
    return any(key in row for key in ["ERA", "FIP", "WHIP", "GS", "IP"])


def _is_batter_basic_row(row: dict[str, Any]) -> bool:
    return any(key in row for key in ["PA", "OPS", "OBP", "SLG", "wRCplus", "WAROff"])


def _filter_logs_before(game_logs: pd.DataFrame, target_date: pd.Timestamp) -> pd.DataFrame:
    if game_logs.empty:
        return game_logs.copy()
    logs = game_logs.copy()
    if "gameDate" in logs.columns:
        logs["gameDate"] = pd.to_datetime(logs["gameDate"].astype(str), errors="coerce")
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


def _aggregate_pa_from_logs(game_logs: pd.DataFrame) -> float | None:
    if game_logs.empty:
        return None
    if "PA" not in game_logs.columns:
        return None
    return float(_numeric_series(game_logs, "PA").fillna(0).sum())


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
    def __init__(self, client: StatizAPIClient, config: FeatureBuilderConfig | None = None) -> None:
        self.client = client
        self.config = config or FeatureBuilderConfig()
        self._player_season_cache: dict[int, dict[str, Any]] = {}
        self._player_day_cache: dict[tuple[int, int], pd.DataFrame] = {}
        self._player_situation_cache: dict[tuple[int, int, int], dict[str, Any]] = {}
        self._lineup_cache: dict[int, pd.DataFrame] = {}
        self._roster_cache: dict[tuple[str, str], pd.DataFrame] = {}
        self._team_record_cache: dict[tuple[tuple[str, str], ...], dict[str, pd.DataFrame]] = {}

    def build_feature_table(self, target_date: str | date | datetime) -> pd.DataFrame:
        target_ts = _to_datetime(target_date)
        schedule_df = self.client.get_game_schedule(target_ts)
        if schedule_df.empty:
            return pd.DataFrame(columns=FEATURE_COLUMNS)

        rows: list[dict[str, Any]] = []
        for _, schedule_row in schedule_df.iterrows():
            rows.append(self.build_game_features(schedule_row, target_ts))
        return pd.DataFrame(rows).reindex(columns=FEATURE_COLUMNS)

    def build_game_features(self, schedule_row: pd.Series, target_date: pd.Timestamp) -> dict[str, Any]:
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

        away_sp_throw = self._find_pitcher_throw_code(lineup_df, away_team, away_sp_id)
        home_sp_throw = self._find_pitcher_throw_code(lineup_df, home_team, home_sp_id)

        away_lineup_metrics = self._compute_lineup_metrics(away_batters, year, target_date, home_sp_throw)
        home_lineup_metrics = self._compute_lineup_metrics(home_batters, year, target_date, away_sp_throw)

        team_batting_d30 = self._get_team_record_rows(m2="batting", year=year, pe=self.config.team_record_period)
        team_pitching_d30 = self._get_team_record_rows(m2="pitching", year=year, pe=self.config.team_record_period)
        away_team_batting = team_batting_d30.get(away_team, {})
        home_team_batting = team_batting_d30.get(home_team, {})
        away_team_pitching = team_pitching_d30.get(away_team, {})
        home_team_pitching = team_pitching_d30.get(home_team, {})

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
            "lineup_recent5_ops_adv": _higher_is_better_adv(
                home_lineup_metrics.get("avg_recent5_ops"),
                away_lineup_metrics.get("avg_recent5_ops"),
            ),
            "lineup_recent5_pa_adv": _higher_is_better_adv(
                home_lineup_metrics.get("avg_recent5_pa"),
                away_lineup_metrics.get("avg_recent5_pa"),
            ),
            "lineup_recent5_minus_season_ops_adv": _higher_is_better_adv(
                home_lineup_metrics.get("avg_recent5_minus_season_ops"),
                away_lineup_metrics.get("avg_recent5_minus_season_ops"),
            ),
            "team_batting_ops_d30_adv": _higher_is_better_adv(
                _to_float(home_team_batting.get("OPS")),
                _to_float(away_team_batting.get("OPS")),
            ),
            "team_pitching_era_d30_adv": _lower_is_better_adv(
                _to_float(home_team_pitching.get("ERA")),
                _to_float(away_team_pitching.get("ERA")),
            ),
            "team_pitching_whip_d30_adv": _lower_is_better_adv(
                _to_float(home_team_pitching.get("WHIP")),
                _to_float(away_team_pitching.get("WHIP")),
            ),
            "bullpen_fresh_adv": _higher_is_better_adv(away_bullpen.get("fresh_ip"), home_bullpen.get("fresh_ip")),
            "bullpen_recent7_era_adv": _lower_is_better_adv(
                home_bullpen.get("recent_era"),
                away_bullpen.get("recent_era"),
            ),
            "away_score": away_score,
            "home_score": home_score,
            "home_win_label": label,
            "lineup_source": self._resolve_lineup_source(away_confirmed, home_confirmed),
        }

    def _get_game_lineup(self, game_id: int) -> pd.DataFrame:
        if game_id not in self._lineup_cache:
            self._lineup_cache[game_id] = self.client.get_game_lineup(game_id)
        return self._lineup_cache[game_id].copy()

    def _get_player_profile(self, player_id: int, year: int) -> dict[str, Any]:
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
        cache_key = (player_id, year)
        if cache_key not in self._player_day_cache:
            self._player_day_cache[cache_key] = self.client.get_player_day(player_id, year)
        return self._player_day_cache[cache_key].copy()

    def _get_player_situation(self, player_id: int, year: int, si: int) -> dict[str, Any]:
        cache_key = (player_id, year, si)
        if cache_key not in self._player_situation_cache:
            self._player_situation_cache[cache_key] = self.client.get_player_situation(player_id, year, si)
        return self._player_situation_cache[cache_key]

    def _get_team_roster(self, target_date: pd.Timestamp, team_code: str) -> pd.DataFrame:
        cache_key = (target_date.date().isoformat(), team_code)
        if cache_key not in self._roster_cache:
            self._roster_cache[cache_key] = self.client.get_player_roster(
                target_date=target_date.date().isoformat(),
                code=self.config.roster_code,
                team_code=team_code,
            )
        return self._roster_cache[cache_key].copy()

    def _get_team_record_rows(self, **params: Any) -> dict[str, dict[str, Any]]:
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
        if away_confirmed and home_confirmed:
            return "confirmed"
        if away_confirmed or home_confirmed:
            return "mixed"
        return "roster_fallback"

    def _extract_confirmed_batters(self, lineup_df: pd.DataFrame, team_code: str) -> list[int]:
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
        season_obp: list[float | None] = []
        season_slg: list[float | None] = []
        season_wrcplus: list[float | None] = []
        season_bbk: list[float | None] = []
        season_waroff: list[float | None] = []
        split_ops: list[float | None] = []
        recent_ops: list[float | None] = []
        recent5_ops: list[float | None] = []
        recent5_pa: list[float | None] = []
        recent5_minus_season_ops: list[float | None] = []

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

            recent5_logs = day_logs.tail(self.config.recent_batter_games).copy()
            batter_recent5_ops = _aggregate_ops_from_logs(recent5_logs)
            batter_recent5_pa = _aggregate_pa_from_logs(recent5_logs)
            season_ops = _to_float(basic.get("OPS"))

            recent5_ops.append(batter_recent5_ops)
            recent5_pa.append(batter_recent5_pa)
            if batter_recent5_ops is None or season_ops is None:
                recent5_minus_season_ops.append(None)
            else:
                recent5_minus_season_ops.append(batter_recent5_ops - season_ops)

        return {
            "avg_obp": _mean_or_none(season_obp),
            "avg_slg": _mean_or_none(season_slg),
            "avg_wrcplus": _mean_or_none(season_wrcplus),
            "avg_bbk": _mean_or_none(season_bbk),
            "sum_waroff": _sum_or_none(season_waroff),
            "avg_vs_hand_ops": _mean_or_none(split_ops),
            "avg_recent_ops": _mean_or_none(recent_ops),
            "avg_recent5_ops": _mean_or_none(recent5_ops),
            "avg_recent5_pa": _mean_or_none(recent5_pa),
            "avg_recent5_minus_season_ops": _mean_or_none(recent5_minus_season_ops),
        }

    def _get_recent_pitcher_summary(
        self,
        pitcher_id: int | None,
        year: int,
        target_date: pd.Timestamp,
    ) -> dict[str, float | None]:
        if pitcher_id is None:
            return {"ERA": None, "WHIP": None, "last_date": None}
        day_logs = self._get_player_day_logs(pitcher_id, year)
        day_logs = _filter_logs_before(day_logs, target_date)
        return _pitcher_recent_summary(day_logs, self.config.recent_pitcher_games)

    def _rest_days_from_summary(
        self,
        summary: dict[str, float | None],
        target_date: pd.Timestamp,
    ) -> float | None:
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
'''
Path('statiz_live_feature_pipeline.py').write_text(feature_pipeline_source, encoding='utf-8')
print('statiz_live_feature_pipeline.py 생성 완료')

# %%
# 4. Model Pipeline 코드를 현재 폴더에 생성
model_pipeline_source = '''from __future__ import annotations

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

    output = feature_df.copy()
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
'''
Path('statiz_model_pipeline.py').write_text(model_pipeline_source, encoding='utf-8')
print('statiz_model_pipeline.py 생성 완료')

# %%
# 5. API 설정 확인
#
# 반드시 같은 폴더에 다음 두 파일이 있어야 합니다.
#   statiz_api_client.py
#   statiz_api_settings.py
#
# statiz_api_settings.py에는 STATIZ_API_KEY, STATIZ_API_SECRET, STATIZ_BASE_URL이 정의되어 있어야 합니다.

required_files = ['statiz_api_client.py', 'statiz_api_settings.py']
for name in required_files:
    print(f'{name}:', 'OK' if Path(name).exists() else '❌ 없음')

if not all(Path(name).exists() for name in required_files):
    print('\n⚠️ API 관련 파일이 없습니다. 해당 파일을 현재 노트북 폴더에 넣은 뒤 다음 셀부터 실행하세요.')

# %%
# 6. 통합 모듈 import
from statiz_api_client import StatizAPIClient
from statiz_model_pipeline import (
    ModelConfig,
    build_feature_history,
    prepare_model_frame,
    train_matchup_model,
    compare_training_strategies,
    predict_with_bundle,
    build_prediction_json_payload,
)
from statiz_live_feature_pipeline import (
    FeatureBuilderConfig,
    StatizFeatureBuilder,
)
import pandas as pd
import json

print('✅ 통합 import 완료')

# %%
# 7. 실행 설정
HISTORY_START = '2025-03-22'
HISTORY_END   = '2025-10-01'
PREDICT_DATE  = '2026-08-25'

model_config = ModelConfig(
    random_state=42,
    n_splits=5,
    min_training_rows=40,
    sleep_seconds=0.2,
    ignore_build_errors=True,
)

feature_config = FeatureBuilderConfig(
    roster_code=1,
    recent_pitcher_games=3,
    recent_batter_days=7,
    recent_batter_games=5,
    bullpen_fresh_days=3,
    bullpen_recent_days=7,
    team_record_period='D30',
)

print('학습기간:', HISTORY_START, '~', HISTORY_END)
print('예측일:', PREDICT_DATE)

# %%
# 8. Statiz API Client 생성
from statiz_api_settings import STATIZ_API_KEY, STATIZ_API_SECRET, STATIZ_BASE_URL

if not STATIZ_API_KEY or not STATIZ_API_SECRET:
    raise RuntimeError('statiz_api_settings.py에 STATIZ_API_KEY / STATIZ_API_SECRET를 입력하세요.')

client = StatizAPIClient(
    api_key=STATIZ_API_KEY,
    secret=STATIZ_API_SECRET,
    base_url=STATIZ_BASE_URL,
)

print('✅ Statiz API Client 생성 완료')

# %%
# 9. Feature Builder 생성
builder = StatizFeatureBuilder(
    client=client,
    config=feature_config,
)
print('✅ Feature Builder 준비 완료')

# %%
# 10. 과거 경기 Feature 데이터 생성
# API 호출량이 많을 수 있으므로 시간이 걸릴 수 있습니다.

feature_df = build_feature_history(
    client=client,
    start_date=HISTORY_START,
    end_date=HISTORY_END,
    builder=builder,
    feature_config=feature_config,
    model_config=model_config,
    verbose=True,
)

print('\nFeature 데이터 크기:', feature_df.shape)
display(feature_df.head())

# %%
# 11. 학습 데이터 확인
prepared_df = prepare_model_frame(feature_df)

print('학습용 데이터:', prepared_df.shape)
print('승/패 라벨 분포:')
display(prepared_df['home_win_label'].value_counts(dropna=False).rename_axis('home_win').to_frame('count'))
display(prepared_df.head())

# %%
# 12. 모델 학습 및 자동 최적 모델 선택
bundle = train_matchup_model(
    feature_df=feature_df,
    model_config=model_config,
)

print('🏆 선택된 모델:', bundle.best_model_name)
print('학습 행 수:', len(bundle.training_frame))
display(bundle.metrics_df)

# %%
# 13. 학습 전략 비교 (선택사항)
strategies = [
    {'name': '전체기간', 'training_window_days': None, 'sample_weight_half_life_days': None},
    {'name': '최근365일', 'training_window_days': 365, 'sample_weight_half_life_days': None},
    {'name': '최근730일', 'training_window_days': 730, 'sample_weight_half_life_days': None},
    {'name': '최근성가중180일', 'training_window_days': None, 'sample_weight_half_life_days': 180},
]

strategy_result = compare_training_strategies(
    feature_df=feature_df,
    strategies=strategies,
    base_model_config=model_config,
)

display(strategy_result)

# %%
# 14. 예측일 경기 Feature 생성
prediction_feature_df = build_feature_history(
    client=client,
    start_date=PREDICT_DATE,
    end_date=PREDICT_DATE,
    builder=builder,
    feature_config=feature_config,
    model_config=model_config,
    verbose=True,
)

print('예측 대상 경기 수:', len(prediction_feature_df))
display(prediction_feature_df.head())

# %%
# 15. 승리 확률 예측
prediction_df = predict_with_bundle(
    bundle=bundle,
    feature_df=prediction_feature_df,
)

result = prediction_df.copy()
result['home_win_pct'] = (result['pred_home_win_probability'] * 100).round(1)
result['away_win_pct'] = (100 - result['home_win_pct']).round(1)
result['predicted_winner'] = result.apply(
    lambda row: row['home_team_code'] if row['pred_home_win'] == 1 else row['away_team_code'],
    axis=1,
)

display(result[
    ['target_date', 'game_id', 'away_team_code', 'home_team_code',
     'game_time', 'home_win_pct', 'away_win_pct',
     'predicted_winner', 'pred_model_name']
].sort_values('home_win_pct', ascending=False))

# %%
# 16. JSON 결과 저장
payload = build_prediction_json_payload(
    bundle=bundle,
    prediction_df=prediction_df,
    history_start_date=HISTORY_START,
    history_end_date=HISTORY_END,
    predict_date=PREDICT_DATE,
)

with open('statiz_prediction.json', 'w', encoding='utf-8') as f:
    json.dump(payload, f, ensure_ascii=False, indent=2)

print('✅ statiz_prediction.json 저장 완료')
print(json.dumps(payload['model_summary'], ensure_ascii=False, indent=2))

# %%
# 17. 결과 CSV도 저장
result.to_csv('statiz_prediction.csv', index=False, encoding='utf-8-sig')
print('✅ statiz_prediction.csv 저장 완료')

# %% [markdown]
# ## 참고
#
# 현재 통합본은 원래 두 파이프라인의 로직을 그대로 사용합니다. Feature Builder는 경기 일정, 선발투수, 라인업, 최근 타격, 팀 D30 기록, 불펜 등을 Feature로 만들고, Model Pipeline은 여러 분류 모델을 TimeSeriesSplit으로 평가한 뒤 Log Loss 등을 기준으로 최적 모델을 선택합니다.
#
# **필수 외부 파일:** `statiz_api_client.py`, `statiz_api_settings.py`
#
