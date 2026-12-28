from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TEAM_WINDOWS = (13, 7)
LINEUP_GROUPS = {
    "123": (1, 2, 3),
    "456": (4, 5, 6),
    "789": (7, 8, 9),
    "all": (1, 2, 3, 4, 5, 6, 7, 8, 9),
}
LINEUP_METRICS = ("ops", "obp", "bb_rate", "k_rate")
WEIGHTED_SHORT_WEIGHTS = {
    "recent25pa": 0.80,
    "season": 0.20,
}
SP_WEIGHTED_ROTATION_WEIGHTS = {
    "last1": 0.45,
    "last3": 0.30,
    "last5": 0.15,
    "season": 0.10,
}
SP_METRICS = (
    "season_whip",
    "season_ops",
    "season_kbb_rate",
    "recent3_whip",
    "recent3_ops",
    "recent3_kbb_rate",
    "recent3_ip_avg",
    "recent3_np_avg",
    "rest_days",
)
BULLPEN_METRICS = (
    "season_whip",
    "season_ops",
    "recent1d_np",
    "recent3d_np",
    "recent7d_np",
    "recent3d_appearances",
    "recent7d_appearances",
)

TEAM_NAME_MAP = {
    1001: "삼성",
    2002: "KIA",
    3001: "롯데",
    5002: "LG",
    6002: "두산",
    7002: "한화",
    9002: "SSG",
    10001: "키움",
    11001: "NC",
    12001: "KT",
}


@dataclass
class ModelRunResult:
    feature_table: pd.DataFrame
    metrics: pd.DataFrame
    best_model_name: str
    pipeline: Pipeline
    feature_columns: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    predictions: pd.DataFrame
    model_path: Path
    submission_path: Path


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator is None or pd.isna(denominator) or denominator == 0:
        return np.nan
    return float(numerator) / float(denominator)


def _parse_epoch_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(pd.to_numeric(series, errors="coerce"), unit="s", errors="coerce").dt.normalize()


def _parse_statiz_mmdd_date(frame: pd.DataFrame) -> pd.Series:
    years = pd.to_numeric(frame.get("source_year"), errors="coerce")
    if years.isna().all() and "s_no" in frame.columns:
        years = pd.to_numeric(frame["s_no"], errors="coerce").floordiv(10000)
    if years.isna().all() and "record_id" in frame.columns:
        years = pd.to_numeric(frame["record_id"], errors="coerce").floordiv(10000)

    raw = frame["gameDate"].astype(str)
    full_date = pd.Series(
        np.where(raw.str.len().gt(5), raw, years.astype("Int64").astype(str) + "-" + raw),
        index=frame.index,
    )
    return pd.to_datetime(full_date, errors="coerce").dt.normalize()


def _baseball_ip_to_outs(value: Any) -> float:
    if value is None or pd.isna(value):
        return np.nan
    text = str(value).strip()
    if not text:
        return np.nan
    if " " in text and "/" in text:
        whole, fraction = text.split(" ", 1)
        numerator, denominator = fraction.split("/", 1)
        return float(whole) * 3 + float(numerator) / float(denominator) * 3
    number = float(text)
    whole = int(np.floor(number))
    frac = int(round((number - whole) * 10))
    if frac in (0, 1, 2):
        return float(whole * 3 + frac)
    return float(number * 3)


def _aggregate_batting(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {"pa": np.nan, "obp": np.nan, "slg": np.nan, "ops": np.nan, "bb_rate": np.nan, "k_rate": np.nan}

    totals = {key: 0.0 for key in ("PA", "AB", "H", "BB", "HP", "SF", "TB", "SO")}
    for row in rows:
        for key in totals:
            totals[key] += float(row.get(key, 0.0) or 0.0)

    obp_denominator = totals["AB"] + totals["BB"] + totals["HP"] + totals["SF"]
    obp = _safe_divide(totals["H"] + totals["BB"] + totals["HP"], obp_denominator)
    slg = _safe_divide(totals["TB"], totals["AB"])
    return {
        "pa": totals["PA"],
        "obp": obp,
        "slg": slg,
        "ops": obp + slg if not pd.isna(obp) and not pd.isna(slg) else np.nan,
        "bb_rate": _safe_divide(totals["BB"], totals["PA"]),
        "k_rate": _safe_divide(totals["SO"], totals["PA"]),
    }


def _weighted_average(values: dict[str, float], weights: dict[str, float]) -> float:
    numerator = 0.0
    denominator = 0.0
    for key, weight in weights.items():
        value = values.get(key)
        if value is None or pd.isna(value):
            continue
        numerator += float(value) * float(weight)
        denominator += float(weight)
    if denominator == 0:
        return np.nan
    return numerator / denominator


def _recent_pa_batting(history: list[dict[str, Any]], pa_window: int = 25) -> dict[str, float]:
    selected: list[dict[str, float]] = []
    remaining = float(pa_window)

    for row in reversed(history):
        pa = float(row.get("PA", 0.0) or 0.0)
        if pa <= 0:
            continue
        take = min(pa, remaining)
        ratio = take / pa
        selected.append(
            {
                "PA": take,
                "AB": float(row.get("AB", 0.0) or 0.0) * ratio,
                "H": float(row.get("H", 0.0) or 0.0) * ratio,
                "BB": float(row.get("BB", 0.0) or 0.0) * ratio,
                "HP": float(row.get("HP", 0.0) or 0.0) * ratio,
                "SF": float(row.get("SF", 0.0) or 0.0) * ratio,
                "TB": float(row.get("TB", 0.0) or 0.0) * ratio,
                "SO": float(row.get("SO", 0.0) or 0.0) * ratio,
            }
        )
        remaining -= take
        if remaining <= 0:
            break

    return _aggregate_batting(selected)


def _aggregate_pitching(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {"whip": np.nan, "ops": np.nan, "kbb_rate": np.nan, "ip_avg": np.nan, "np_avg": np.nan}

    totals = {key: 0.0 for key in ("outs", "H", "BB", "HP", "AB", "SF", "TB", "SO", "TBF", "NP")}
    for row in rows:
        for key in totals:
            totals[key] += float(row.get(key, 0.0) or 0.0)

    innings = totals["outs"] / 3.0
    obp_denominator = totals["AB"] + totals["BB"] + totals["HP"] + totals["SF"]
    obp = _safe_divide(totals["H"] + totals["BB"] + totals["HP"], obp_denominator)
    slg = _safe_divide(totals["TB"], totals["AB"])
    return {
        "whip": _safe_divide(totals["H"] + totals["BB"], innings),
        "ops": obp + slg if not pd.isna(obp) and not pd.isna(slg) else np.nan,
        "kbb_rate": _safe_divide(totals["SO"] - totals["BB"], totals["TBF"]),
        "ip_avg": np.nanmean([float(row.get("outs", np.nan)) / 3.0 for row in rows]),
        "np_avg": np.nanmean([float(row.get("NP", np.nan)) for row in rows]),
    }


def load_source_data(source_data_dir: str | Path) -> dict[str, pd.DataFrame]:
    source_data_dir = Path(source_data_dir)
    files = {
        "games": "raw_games.csv",
        "lineups": "raw_lineups.csv",
        "batter_day": "raw_batter_day.csv",
        "pitcher_day": "raw_pitcher_day.csv",
    }
    missing = [name for name in files.values() if not (source_data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing source files in {source_data_dir}: {missing}")
    return {key: pd.read_csv(source_data_dir / filename, low_memory=False) for key, filename in files.items()}


def prepare_games(games: pd.DataFrame, start_year: int = 2023, end_year: int | None = None) -> pd.DataFrame:
    games = games.copy()
    games["game_date"] = _parse_epoch_date(games["gameDate"])
    games["season"] = games["game_date"].dt.year
    games = games.loc[games["leagueType"].eq(10100)].copy()
    games = games.loc[games["season"].ge(start_year)].copy()
    if end_year is not None:
        games = games.loc[games["season"].le(end_year)].copy()

    for column in ("awayScore", "homeScore", "awayTeam", "homeTeam", "awaySP", "homeSP", "s_no", "s_code"):
        games[column] = pd.to_numeric(games[column], errors="coerce")
    games["has_result"] = games["awayScore"].notna() & games["homeScore"].notna()
    games["is_tie"] = games["has_result"] & games["awayScore"].eq(games["homeScore"])
    games["home_win"] = np.where(games["has_result"], games["homeScore"].gt(games["awayScore"]).astype(int), np.nan)
    games = games.sort_values(["game_date", "s_no"]).reset_index(drop=True)
    return games


def prepare_lineups(lineups: pd.DataFrame) -> pd.DataFrame:
    lineups = lineups.copy()
    for column in ("s_no", "p_no", "t_code", "battingOrder"):
        lineups[column] = pd.to_numeric(lineups[column], errors="coerce")
    lineups = lineups.loc[lineups["starting"].astype(str).str.upper().eq("Y")].copy()
    lineups = lineups.loc[lineups["battingOrder"].between(1, 9)].copy()
    return lineups.sort_values(["s_no", "t_code", "battingOrder"])


def prepare_batter_day(batter_day: pd.DataFrame, valid_snos: set[int]) -> pd.DataFrame:
    batter_day = batter_day.copy()
    batter_day["s_no"] = pd.to_numeric(batter_day["s_no"], errors="coerce")
    batter_day = batter_day.loc[batter_day["s_no"].isin(valid_snos)].copy()
    batter_day["game_date"] = _parse_statiz_mmdd_date(batter_day)
    batter_day["season"] = batter_day["game_date"].dt.year
    for column in ("p_no", "t_code", "PA", "AB", "H", "BB", "HP", "SF", "TB", "SO"):
        batter_day[column] = pd.to_numeric(batter_day[column], errors="coerce").fillna(0)
    return batter_day.sort_values(["game_date", "s_no", "p_no"])


def prepare_pitcher_day(pitcher_day: pd.DataFrame, valid_snos: set[int]) -> pd.DataFrame:
    pitcher_day = pitcher_day.copy()
    pitcher_day["s_no"] = pd.to_numeric(pitcher_day.get("record_id", pitcher_day.get("situation")), errors="coerce")
    pitcher_day = pitcher_day.loc[pitcher_day["s_no"].isin(valid_snos)].copy()
    pitcher_day["game_date"] = _parse_statiz_mmdd_date(pitcher_day)
    pitcher_day["season"] = pitcher_day["game_date"].dt.year
    for column in ("p_no", "t_code", "GS", "H", "BB", "HP", "AB", "SF", "TB", "SO", "TBF", "NP"):
        pitcher_day[column] = pd.to_numeric(pitcher_day[column], errors="coerce").fillna(0)
    pitcher_day["outs"] = pitcher_day["IP"].map(_baseball_ip_to_outs).fillna(0)
    return pitcher_day.sort_values(["game_date", "s_no", "p_no"])


def _team_recent_features(history: list[dict[str, float]], prefix: str) -> dict[str, float]:
    features = {f"{prefix}_team_games_before": len(history)}
    for window in TEAM_WINDOWS:
        recent = history[-window:]
        features[f"{prefix}_team_recent{window}_win_pct"] = np.nanmean([item["win"] for item in recent]) if recent else np.nan
        features[f"{prefix}_team_recent{window}_runs_scored"] = (
            np.nanmean([item["runs_for"] for item in recent]) if recent else np.nan
        )
        features[f"{prefix}_team_recent{window}_runs_allowed"] = (
            np.nanmean([item["runs_against"] for item in recent]) if recent else np.nan
        )
    return features


def _lineup_features(
    lineup_rows: pd.DataFrame,
    batter_history: dict[tuple[int, int], list[dict[str, Any]]],
    season: int,
    prefix: str,
) -> dict[str, float]:
    features: dict[str, float] = {}
    by_order = {
        int(row.battingOrder): int(row.p_no)
        for row in lineup_rows.itertuples(index=False)
        if not pd.isna(row.battingOrder) and not pd.isna(row.p_no)
    }

    player_stats = {}
    for order, p_no in by_order.items():
        history = batter_history.get((season, p_no), [])
        recent25 = _recent_pa_batting(history, pa_window=25)
        season_stats = _aggregate_batting(history)
        weighted_short = {
            metric: _weighted_average(
                {
                    "recent25pa": recent25.get(metric),
                    "season": season_stats.get(metric),
                },
                WEIGHTED_SHORT_WEIGHTS,
            )
            for metric in LINEUP_METRICS
        }
        player_stats[order] = {
            "recent25": recent25,
            "weighted_short": weighted_short,
        }

    for group_name, orders in LINEUP_GROUPS.items():
        selected = [player_stats[order] for order in orders if order in player_stats]
        for metric in LINEUP_METRICS:
            values = [stats["recent25"][metric] for stats in selected if not pd.isna(stats["recent25"][metric])]
            features[f"{prefix}_lineup_{group_name}_{metric}_25pa"] = float(np.mean(values)) if values else np.nan

    selected_all = [player_stats[order] for order in LINEUP_GROUPS["all"] if order in player_stats]
    for metric in LINEUP_METRICS:
        values = [
            stats["weighted_short"][metric]
            for stats in selected_all
            if not pd.isna(stats["weighted_short"][metric])
        ]
        features[f"{prefix}_lineup_all_weighted_short_{metric}"] = float(np.mean(values)) if values else np.nan
    return features


def _starter_features(
    pitcher_history: dict[tuple[int, int], list[dict[str, Any]]],
    season: int,
    pitcher_id: int,
    game_date: pd.Timestamp,
    prefix: str,
) -> dict[str, float]:
    history = pitcher_history.get((season, pitcher_id), [])
    starts = [row for row in history if int(row.get("GS", 0) or 0) == 1]
    season_stats = _aggregate_pitching(starts)
    last1 = _aggregate_pitching(starts[-1:])
    recent3 = _aggregate_pitching(starts[-3:])
    recent5 = _aggregate_pitching(starts[-5:])
    weighted_rotation = {
        metric: _weighted_average(
            {
                "last1": last1.get(metric),
                "last3": recent3.get(metric),
                "last5": recent5.get(metric),
                "season": season_stats.get(metric),
            },
            SP_WEIGHTED_ROTATION_WEIGHTS,
        )
        for metric in ("whip", "ops", "kbb_rate")
    }

    if starts:
        last_start_date = starts[-1]["game_date"]
        rest_days = (game_date - last_start_date).days
    else:
        rest_days = np.nan

    return {
        f"{prefix}_sp_season_whip": season_stats["whip"],
        f"{prefix}_sp_season_ops": season_stats["ops"],
        f"{prefix}_sp_season_kbb_rate": season_stats["kbb_rate"],
        f"{prefix}_sp_recent3_whip": recent3["whip"],
        f"{prefix}_sp_recent3_ops": recent3["ops"],
        f"{prefix}_sp_recent3_kbb_rate": recent3["kbb_rate"],
        f"{prefix}_sp_recent3_ip_avg": recent3["ip_avg"],
        f"{prefix}_sp_recent3_np_avg": recent3["np_avg"],
        f"{prefix}_sp_rest_days": rest_days,
        f"{prefix}_sp_weighted_rotation_whip": weighted_rotation["whip"],
        f"{prefix}_sp_weighted_rotation_ops": weighted_rotation["ops"],
        f"{prefix}_sp_weighted_rotation_kbb_rate": weighted_rotation["kbb_rate"],
    }


def _bullpen_features(
    bullpen_history: dict[tuple[int, int], list[dict[str, Any]]],
    season: int,
    team_id: int,
    game_date: pd.Timestamp,
    prefix: str,
) -> dict[str, float]:
    history = bullpen_history.get((season, team_id), [])
    season_stats = _aggregate_pitching(history)
    features = {
        f"{prefix}_bullpen_season_whip": season_stats["whip"],
        f"{prefix}_bullpen_season_ops": season_stats["ops"],
    }
    for days in (1, 3, 7):
        cutoff = game_date - pd.Timedelta(days=days)
        recent = [row for row in history if cutoff <= row["game_date"] < game_date]
        features[f"{prefix}_bullpen_recent{days}d_np"] = float(np.nansum([row.get("NP", 0.0) for row in recent]))
        if days in (3, 7):
            features[f"{prefix}_bullpen_recent{days}d_appearances"] = len(recent)
    return features


def _series_game_number(
    games_before_today: pd.DataFrame,
    game_date: pd.Timestamp,
    away_team: int,
    home_team: int,
) -> int:
    if games_before_today.empty:
        return 1
    cutoff = game_date - pd.Timedelta(days=6)
    away = pd.to_numeric(games_before_today["awayTeam"], errors="coerce")
    home = pd.to_numeric(games_before_today["homeTeam"], errors="coerce")
    same_pair = ((away.eq(away_team) & home.eq(home_team)) | (away.eq(home_team) & home.eq(away_team)))
    recent_pair = games_before_today.loc[
        games_before_today["game_date"].between(cutoff, game_date - pd.Timedelta(days=1)) & same_pair
    ]
    return int(min(len(recent_pair) + 1, 3))


def _add_diff_features(row: dict[str, Any]) -> None:
    for key, home_value in list(row.items()):
        if not key.startswith("home_"):
            continue
        away_key = "away_" + key[len("home_") :]
        if away_key not in row:
            continue
        if isinstance(home_value, str) or isinstance(row[away_key], str):
            continue
        row["diff_" + key[len("home_") :]] = home_value - row[away_key]


def build_feature_table(source_data_dir: str | Path, start_year: int = 2023, end_year: int | None = None) -> pd.DataFrame:
    data = load_source_data(source_data_dir)
    games = prepare_games(data["games"], start_year=start_year, end_year=end_year)
    valid_snos = set(games["s_no"].dropna().astype(int).tolist())
    lineups = prepare_lineups(data["lineups"])
    batter_day = prepare_batter_day(data["batter_day"], valid_snos)
    pitcher_day = prepare_pitcher_day(data["pitcher_day"], valid_snos)

    lineups_by_sno = {int(s_no): frame for s_no, frame in lineups.groupby("s_no", sort=False)}
    batter_by_date = {date: frame for date, frame in batter_day.groupby("game_date", sort=True)}
    pitcher_by_date = {date: frame for date, frame in pitcher_day.groupby("game_date", sort=True)}

    team_history: dict[tuple[int, int], list[dict[str, float]]] = {}
    batter_history: dict[tuple[int, int], list[dict[str, Any]]] = {}
    pitcher_history: dict[tuple[int, int], list[dict[str, Any]]] = {}
    bullpen_history: dict[tuple[int, int], list[dict[str, Any]]] = {}
    rows: list[dict[str, Any]] = []
    completed_before_today = games.iloc[0:0].copy()

    for game_date, day_games in games.groupby("game_date", sort=True):
        for game in day_games.itertuples(index=False):
            season = int(game.season)
            away_team = int(game.awayTeam)
            home_team = int(game.homeTeam)
            away_sp = int(game.awaySP) if not pd.isna(game.awaySP) else -1
            home_sp = int(game.homeSP) if not pd.isna(game.homeSP) else -1
            s_no = int(game.s_no)

            lineup_frame = lineups_by_sno.get(s_no, pd.DataFrame())
            away_lineup = lineup_frame.loc[lineup_frame["t_code"].eq(away_team)] if not lineup_frame.empty else lineup_frame
            home_lineup = lineup_frame.loc[lineup_frame["t_code"].eq(home_team)] if not lineup_frame.empty else lineup_frame

            row: dict[str, Any] = {
                "s_no": s_no,
                "game_date": game_date,
                "season": season,
                "awayTeam": away_team,
                "homeTeam": home_team,
                "awaySP": away_sp,
                "homeSP": home_sp,
                "awaySPName": getattr(game, "awaySPName", None),
                "homeSPName": getattr(game, "homeSPName", None),
                "awayScore": game.awayScore,
                "homeScore": game.homeScore,
                "home_win": game.home_win,
                "is_tie": bool(game.is_tie),
                "has_result": bool(game.has_result),
                "s_code": int(game.s_code) if not pd.isna(game.s_code) else np.nan,
                "series_game_number": _series_game_number(completed_before_today, game_date, away_team, home_team),
                "home_lineup_count": int(len(home_lineup)),
                "away_lineup_count": int(len(away_lineup)),
            }

            row.update(_team_recent_features(team_history.get((season, home_team), []), "home"))
            row.update(_team_recent_features(team_history.get((season, away_team), []), "away"))
            row.update(_lineup_features(home_lineup, batter_history, season, "home"))
            row.update(_lineup_features(away_lineup, batter_history, season, "away"))
            row.update(_starter_features(pitcher_history, season, home_sp, game_date, "home"))
            row.update(_starter_features(pitcher_history, season, away_sp, game_date, "away"))
            row.update(_bullpen_features(bullpen_history, season, home_team, game_date, "home"))
            row.update(_bullpen_features(bullpen_history, season, away_team, game_date, "away"))
            _add_diff_features(row)
            rows.append(row)

        completed = day_games.loc[day_games["has_result"]].copy()
        for game in completed.itertuples(index=False):
            season = int(game.season)
            away_team = int(game.awayTeam)
            home_team = int(game.homeTeam)
            if bool(game.is_tie):
                away_win = home_win = 0.5
            elif float(game.awayScore) > float(game.homeScore):
                away_win, home_win = 1.0, 0.0
            else:
                away_win, home_win = 0.0, 1.0
            team_history.setdefault((season, away_team), []).append(
                {"win": away_win, "runs_for": float(game.awayScore), "runs_against": float(game.homeScore)}
            )
            team_history.setdefault((season, home_team), []).append(
                {"win": home_win, "runs_for": float(game.homeScore), "runs_against": float(game.awayScore)}
            )

        for row in batter_by_date.get(game_date, pd.DataFrame()).itertuples(index=False):
            season = int(row.season)
            p_no = int(row.p_no)
            batter_history.setdefault((season, p_no), []).append(
                {
                    "PA": float(row.PA),
                    "AB": float(row.AB),
                    "H": float(row.H),
                    "BB": float(row.BB),
                    "HP": float(row.HP),
                    "SF": float(row.SF),
                    "TB": float(row.TB),
                    "SO": float(row.SO),
                }
            )

        for row in pitcher_by_date.get(game_date, pd.DataFrame()).itertuples(index=False):
            season = int(row.season)
            p_no = int(row.p_no)
            team_id = int(row.t_code)
            pitcher_row = {
                "game_date": game_date,
                "GS": int(row.GS),
                "outs": float(row.outs),
                "H": float(row.H),
                "BB": float(row.BB),
                "HP": float(row.HP),
                "AB": float(row.AB),
                "SF": float(row.SF),
                "TB": float(row.TB),
                "SO": float(row.SO),
                "TBF": float(row.TBF),
                "NP": float(row.NP),
            }
            pitcher_history.setdefault((season, p_no), []).append(pitcher_row)
            if int(row.GS) == 0:
                bullpen_history.setdefault((season, team_id), []).append(pitcher_row)

        completed_before_today = pd.concat([completed_before_today, completed], ignore_index=True)

    return pd.DataFrame(rows)


def get_feature_columns(feature_table: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    numeric_features = sorted(
        [
            column
            for column in feature_table.columns
            if column.startswith("diff_") or column in ("series_game_number",)
        ]
    )
    replaced_by_weighted_features = {
        "diff_lineup_all_bb_rate_25pa",
        "diff_lineup_all_k_rate_25pa",
        "diff_lineup_all_obp_25pa",
        "diff_lineup_all_ops_25pa",
        "diff_sp_recent3_kbb_rate",
        "diff_sp_recent3_ops",
        "diff_sp_recent3_whip",
        "diff_sp_season_kbb_rate",
        "diff_sp_season_ops",
        "diff_sp_season_whip",
    }
    numeric_features = [column for column in numeric_features if column not in replaced_by_weighted_features]
    categorical_features = ["s_code"]
    feature_columns = numeric_features + categorical_features
    return feature_columns, numeric_features, categorical_features


def _make_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, numeric_features),
            ("cat", categorical, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_candidate_models(random_state: int = 42) -> dict[str, Any]:
    models: dict[str, Any] = {
        "logistic": LogisticRegression(max_iter=2000, C=0.5, solver="lbfgs"),
        "random_forest": RandomForestClassifier(
            n_estimators=500,
            max_depth=6,
            min_samples_leaf=18,
            max_features="sqrt",
            random_state=random_state,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.03,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=random_state,
        ),
    }

    try:
        from xgboost import XGBClassifier

        models["xgboost"] = XGBClassifier(
            n_estimators=250,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=5.0,
            min_child_weight=8,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        )
    except Exception:
        pass

    try:
        from lightgbm import LGBMClassifier

        models["lightgbm"] = LGBMClassifier(
            n_estimators=250,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=5.0,
            min_child_samples=25,
            random_state=random_state,
            verbose=-1,
        )
    except Exception:
        pass

    return models


def make_pipeline(model: Any, numeric_features: list[str], categorical_features: list[str]) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", _make_preprocessor(numeric_features, categorical_features)),
            ("model", model),
        ]
    )


def _safe_auc(y_true: pd.Series, prob: np.ndarray) -> float:
    if y_true.nunique() < 2:
        return np.nan
    return float(roc_auc_score(y_true, prob))


def evaluate_models(
    feature_table: pd.DataFrame,
    train_start_year: int = 2023,
    train_end_year: int = 2025,
    select_by: str = "logloss",
    random_state: int = 42,
) -> tuple[pd.DataFrame, str, list[str], list[str], list[str]]:
    training = feature_table.loc[
        feature_table["has_result"]
        & ~feature_table["is_tie"]
        & feature_table["season"].between(train_start_year, train_end_year)
    ].copy()
    feature_columns, numeric_features, categorical_features = get_feature_columns(training)
    models = make_candidate_models(random_state=random_state)
    metric_rows: list[dict[str, Any]] = []

    for model_name, model in models.items():
        for valid_year in range(train_start_year + 1, train_end_year + 1):
            train = training.loc[training["season"].between(train_start_year, valid_year - 1)]
            valid = training.loc[training["season"].eq(valid_year)]
            if train.empty or valid.empty or train["home_win"].nunique() < 2:
                continue

            pipeline = make_pipeline(model, numeric_features, categorical_features)
            pipeline.fit(train[feature_columns], train["home_win"].astype(int))
            prob = pipeline.predict_proba(valid[feature_columns])[:, 1]
            pred = (prob >= 0.5).astype(int)

            metric_rows.append(
                {
                    "model": model_name,
                    "valid_year": valid_year,
                    "train_rows": len(train),
                    "valid_rows": len(valid),
                    "accuracy": accuracy_score(valid["home_win"].astype(int), pred),
                    "logloss": log_loss(valid["home_win"].astype(int), prob, labels=[0, 1]),
                    "brier": brier_score_loss(valid["home_win"].astype(int), prob),
                    "roc_auc": _safe_auc(valid["home_win"].astype(int), prob),
                }
            )

    metrics = pd.DataFrame(metric_rows)
    if metrics.empty:
        raise RuntimeError("No validation metrics were produced. Check train years and source data.")

    mean_metrics = (
        metrics.groupby("model", as_index=False)
        .agg(
            folds=("valid_year", "count"),
            train_rows=("train_rows", "mean"),
            valid_rows=("valid_rows", "mean"),
            accuracy=("accuracy", "mean"),
            logloss=("logloss", "mean"),
            brier=("brier", "mean"),
            roc_auc=("roc_auc", "mean"),
        )
        .sort_values(["logloss", "accuracy"], ascending=[True, False])
        .reset_index(drop=True)
    )
    metrics = pd.concat([mean_metrics.assign(valid_year="mean"), metrics], ignore_index=True)

    if select_by == "accuracy":
        best_model_name = mean_metrics.sort_values(["accuracy", "logloss"], ascending=[False, True]).iloc[0]["model"]
    else:
        best_model_name = mean_metrics.sort_values(["logloss", "accuracy"], ascending=[True, False]).iloc[0]["model"]

    return metrics, str(best_model_name), feature_columns, numeric_features, categorical_features


def fit_final_model(
    feature_table: pd.DataFrame,
    best_model_name: str,
    numeric_features: list[str],
    categorical_features: list[str],
    train_start_year: int = 2023,
    train_end_year: int = 2025,
    random_state: int = 42,
) -> Pipeline:
    training = feature_table.loc[
        feature_table["has_result"]
        & ~feature_table["is_tie"]
        & feature_table["season"].between(train_start_year, train_end_year)
    ].copy()
    feature_columns = numeric_features + categorical_features
    models = make_candidate_models(random_state=random_state)
    if best_model_name not in models:
        raise ValueError(f"Unknown model name: {best_model_name}")
    pipeline = make_pipeline(models[best_model_name], numeric_features, categorical_features)
    pipeline.fit(training[feature_columns], training["home_win"].astype(int))
    return pipeline


def predict_target_date(
    feature_table: pd.DataFrame,
    pipeline: Pipeline,
    feature_columns: list[str],
    target_date: str,
    best_model_name: str,
) -> pd.DataFrame:
    target_day = pd.Timestamp(target_date).normalize()
    target = feature_table.loc[feature_table["game_date"].eq(target_day)].copy()
    if target.empty:
        raise ValueError(f"No games found for target_date={target_date}")

    prob = pipeline.predict_proba(target[feature_columns])[:, 1]
    target["pred_home_win_prob"] = prob
    target["pred_home_win_pct"] = (prob * 100).round(2)
    target["pick"] = np.where(target["pred_home_win_prob"].ge(0.5), "home", "away")
    target["awayTeamName"] = target["awayTeam"].map(TEAM_NAME_MAP).fillna(target["awayTeam"].astype(str))
    target["homeTeamName"] = target["homeTeam"].map(TEAM_NAME_MAP).fillna(target["homeTeam"].astype(str))
    target["pickTeamName"] = np.where(target["pick"].eq("home"), target["homeTeamName"], target["awayTeamName"])
    target["selected_model"] = best_model_name
    display_columns = [
        "s_no",
        "game_date",
        "awayTeam",
        "awayTeamName",
        "homeTeam",
        "homeTeamName",
        "awaySPName",
        "homeSPName",
        "pred_home_win_prob",
        "pred_home_win_pct",
        "pick",
        "pickTeamName",
        "selected_model",
    ]
    return target[display_columns].sort_values("s_no").reset_index(drop=True)


def save_outputs(
    output_dir: str | Path,
    feature_table: pd.DataFrame,
    metrics: pd.DataFrame,
    pipeline: Pipeline,
    predictions: pd.DataFrame,
    target_date: str,
) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_table.to_csv(output_dir / "compact_feature_table.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(output_dir / "compact_model_metrics.csv", index=False, encoding="utf-8-sig")
    model_path = output_dir / "compact_model_pipeline.joblib"
    joblib.dump(pipeline, model_path)

    submission = predictions[["s_no", "pred_home_win_pct"]].rename(columns={"pred_home_win_pct": "percent"})
    submission_path = output_dir / f"submission_ready_{pd.Timestamp(target_date).strftime('%Y-%m-%d')}.csv"
    submission.to_csv(submission_path, index=False, encoding="utf-8-sig")
    predictions.to_csv(output_dir / f"predictions_{pd.Timestamp(target_date).strftime('%Y-%m-%d')}.csv", index=False, encoding="utf-8-sig")
    return model_path, submission_path


def run_compact_model(
    source_data_dir: str | Path,
    output_dir: str | Path,
    target_date: str,
    start_year: int = 2023,
    feature_end_year: int | None = None,
    train_start_year: int = 2023,
    train_end_year: int = 2025,
    select_by: str = "logloss",
    random_state: int = 42,
) -> ModelRunResult:
    feature_table = build_feature_table(source_data_dir, start_year=start_year, end_year=feature_end_year)
    metrics, best_model_name, feature_columns, numeric_features, categorical_features = evaluate_models(
        feature_table,
        train_start_year=train_start_year,
        train_end_year=train_end_year,
        select_by=select_by,
        random_state=random_state,
    )
    pipeline = fit_final_model(
        feature_table,
        best_model_name=best_model_name,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        train_start_year=train_start_year,
        train_end_year=train_end_year,
        random_state=random_state,
    )
    predictions = predict_target_date(
        feature_table,
        pipeline=pipeline,
        feature_columns=feature_columns,
        target_date=target_date,
        best_model_name=best_model_name,
    )
    model_path, submission_path = save_outputs(output_dir, feature_table, metrics, pipeline, predictions, target_date)
    return ModelRunResult(
        feature_table=feature_table,
        metrics=metrics,
        best_model_name=best_model_name,
        pipeline=pipeline,
        feature_columns=feature_columns,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        predictions=predictions,
        model_path=model_path,
        submission_path=submission_path,
    )
