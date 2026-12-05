from __future__ import annotations

import argparse
import json
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load

from build_training_base import (
    add_difference_columns,
    add_rate_columns,
    build_lineup_group_features,
    build_regular_games,
    ip_to_outs,
    merge_side_features,
)
from statiz_api_client import StatizApiClient, load_credentials


def resolve_script_dir() -> Path:
    if "__file__" in globals():
        return Path(__file__).resolve().parent

    cwd = Path.cwd().resolve()
    required_files = ("build_training_base.py", "statiz_api_client.py")
    if all((cwd / file_name).exists() for file_name in required_files):
        return cwd

    fallback = Path(r"C:\Users\USER\OneDrive\바탕 화면\스탯티즈 대회\Codex코드")
    if all((fallback / file_name).exists() for file_name in required_files):
        return fallback

    return cwd


SCRIPT_DIR = resolve_script_dir()
DATA_DIR = SCRIPT_DIR / "data"
PREDICTION_DIR = DATA_DIR / "predictions"
DEFAULT_MODEL_PATH = DATA_DIR / "model_outputs" / "minus_recent_days" / "random_forest_pipeline.joblib"
DEFAULT_MANIFEST_PATH = DATA_DIR / "model_outputs" / "minus_recent_days" / "baseline_manifest.json"
DEFAULT_NOTEBOOK = SCRIPT_DIR / "api코드만.ipynb"

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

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

GAME_NUMERIC_COLS = [
    "s_no",
    "state",
    "leagueType",
    "year",
    "month",
    "day",
    "week",
    "temperature",
    "humidity",
    "windDirection",
    "windSpeed",
    "rainprobability",
    "s_code",
    "awayTeam",
    "awaySP",
    "homeTeam",
    "homeSP",
    "awayScore",
    "homeScore",
]
LINEUP_NUMERIC_COLS = ["s_no", "p_no", "t_code", "position", "battingOrder", "p_bat", "p_throw"]
PITCHER_NUMERIC_COLS = [
    "record_id",
    "source_year",
    "p_no",
    "t_code",
    "GS",
    "IP",
    "ER",
    "TBF",
    "AB",
    "H",
    "BB",
    "HP",
    "SO",
    "HR",
    "TB",
    "NP",
]
BATTER_NUMERIC_COLS = ["record_id", "source_year", "p_no", "t_code", "PA", "AB", "H", "TB", "BB", "HP", "SO", "HR"]

PITCHER_FEATURE_COLS = [
    "s_no", "p_no", "pitcher_games_before",
    "season_era", "season_whip", "season_k9", "season_bb9", "season_hr9", "season_ops",
    "last3_era", "last3_whip", "last3_k9", "last3_bb9", "last3_hr9", "last3_ops",
    "last5_era", "last5_whip", "last5_k9", "last5_bb9", "last5_hr9", "last5_ops",
    "last14d_era", "last14d_whip", "last14d_k9", "last14d_bb9", "last14d_hr9", "last14d_ops",
    "rest_days",
]
BATTER_FEATURE_COLS = [
    "s_no", "p_no", "batter_games_before",
    "season_ops", "season_obp", "season_slg", "season_bb_rate", "season_so_rate", "season_hr_rate",
    "last5_ops", "last5_obp", "last5_slg", "last5_bb_rate", "last5_so_rate", "last5_hr_rate",
    "last10_ops", "last10_obp", "last10_slg", "last10_bb_rate", "last10_so_rate", "last10_hr_rate",
    "last7d_ops", "last7d_obp", "last7d_slg", "last7d_bb_rate", "last7d_so_rate", "last7d_hr_rate",
    "last14d_ops", "last14d_obp", "last14d_slg", "last14d_bb_rate", "last14d_so_rate", "last14d_hr_rate",
]
TEAM_FEATURE_COLS = [
    "s_no", "team_code", "is_home", "team_games_before",
    "season_win_pct_before", "season_runs_scored_avg_before", "season_runs_allowed_avg_before",
    "win_last5", "runs_scored_last5", "runs_allowed_last5",
    "win_last10", "runs_scored_last10", "runs_allowed_last10",
]
BULLPEN_FEATURE_COLS = [
    "s_no", "team_code", "bullpen_games_before",
    "bullpen_season_era", "bullpen_season_whip", "bullpen_season_k9", "bullpen_season_bb9", "bullpen_season_hr9", "bullpen_season_ops",
    "bullpen_season_np_per_game", "bullpen_season_appearances_per_game", "bullpen_season_pitchers_used_per_game",
    "last1d_outs", "last1d_np", "last1d_appearances", "last1d_pitchers_used",
    "last3d_outs", "last3d_np", "last3d_appearances", "last3d_pitchers_used",
    "bullpen_last3d_era", "bullpen_last3d_whip", "bullpen_last3d_k9", "bullpen_last3d_bb9", "bullpen_last3d_hr9", "bullpen_last3d_ops",
    "last7d_outs", "last7d_np", "last7d_appearances", "last7d_pitchers_used",
    "bullpen_last7d_era", "bullpen_last7d_whip", "bullpen_last7d_k9", "bullpen_last7d_bb9", "bullpen_last7d_hr9", "bullpen_last7d_ops",
]


def flatten_schedule_response(query_day: date, response: dict) -> list[dict]:
    records = response.get(query_day.strftime("%m%d"), [])
    if not isinstance(records, list):
        return []
    fetched_at = pd.Timestamp.now().isoformat(timespec="seconds")
    return [dict(record, query_date=query_day.isoformat(), fetched_at=fetched_at) for record in records if isinstance(record, dict)]


def flatten_lineup_response(s_no: int, response: dict) -> list[dict]:
    fetched_at = pd.Timestamp.now().isoformat(timespec="seconds")
    rows: list[dict] = []
    for response_team_key, players in response.items():
        if not isinstance(players, list):
            continue
        for player in players:
            if isinstance(player, dict):
                row = dict(player)
                row["source_s_no"] = s_no
                row["response_team_key"] = response_team_key
                row["fetched_at"] = fetched_at
                rows.append(row)
    return rows


def blank_feature_row(columns: list[str], base_values: dict[str, object]) -> dict[str, object]:
    row = {col: np.nan for col in columns}
    row.update(base_values)
    return row


def choose_history(
    frame: pd.DataFrame,
    entity_col: str,
    entity_value: int,
    year_col: str,
    target_date: pd.Timestamp,
    target_year: int,
    carryover_year: int | None,
) -> tuple[pd.DataFrame, bool]:
    mask = frame[entity_col] == entity_value
    same_year = frame.loc[mask & (frame[year_col] == target_year) & (frame["game_date"] < target_date)].copy()
    if not same_year.empty:
        return same_year.sort_values(["game_date", "s_no"]).copy(), False
    if carryover_year is None:
        return same_year, False
    carry = frame.loc[mask & (frame[year_col] == carryover_year)].copy()
    return carry.sort_values(["game_date", "s_no"]).copy(), not carry.empty


def repair_simple_imputer_compat(estimator: object) -> int:
    repaired = 0
    visited: set[int] = set()

    def walk(node: object) -> None:
        nonlocal repaired
        if node is None:
            return
        node_id = id(node)
        if node_id in visited:
            return
        visited.add(node_id)

        if node.__class__.__name__ == "SimpleImputer" and not hasattr(node, "_fill_dtype"):
            statistics = getattr(node, "statistics_", None)
            fill_dtype = getattr(statistics, "dtype", np.dtype(object))
            try:
                node._fill_dtype = np.dtype(fill_dtype)
            except TypeError:
                node._fill_dtype = np.dtype(object)
            repaired += 1

        steps = getattr(node, "steps", None)
        if steps is not None:
            for _, step in steps:
                walk(step)

        transformers = getattr(node, "transformers_", None)
        if transformers is None:
            transformers = getattr(node, "transformers", None)
        if transformers is not None:
            for _, transformer, _ in transformers:
                if transformer in {"drop", "passthrough"}:
                    continue
                walk(transformer)

        named_transformers = getattr(node, "named_transformers_", None)
        if named_transformers is not None:
            for transformer in named_transformers.values():
                if transformer in {"drop", "passthrough"}:
                    continue
                walk(transformer)

    walk(estimator)
    return repaired


def load_model_bundle(model_path: Path, manifest_path: Path | None) -> tuple[object, list[str], list[str]]:
    pipeline = load(model_path)
    repair_simple_imputer_compat(pipeline)
    expected_columns = list(getattr(pipeline, "feature_names_in_", []))
    categorical_columns: list[str] = []
    if manifest_path is not None and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        categorical_columns = manifest.get("categorical_feature_names", [])
    return pipeline, expected_columns, categorical_columns


def normalize_target_games(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    games = pd.DataFrame(rows)
    for col in GAME_NUMERIC_COLS:
        if col in games.columns:
            games[col] = pd.to_numeric(games[col], errors="coerce")
    games["game_date"] = pd.to_datetime(
        dict(year=games["year"], month=games["month"], day=games["day"]),
        errors="coerce",
    )
    games["start_datetime"] = pd.to_datetime(
        games["game_date"].dt.strftime("%Y-%m-%d") + " " + games["hm"].fillna("00:00:00"),
        errors="coerce",
    )
    games["home_win"] = np.nan
    games = games.sort_values(["game_date", "s_no"]).drop_duplicates("s_no")
    if "leagueType" in games.columns:
        games = games.loc[games["leagueType"] == 10100].copy()
    return games


def normalize_lineups(frame: pd.DataFrame) -> pd.DataFrame:
    lineup = frame.copy()
    for col in LINEUP_NUMERIC_COLS:
        if col in lineup.columns:
            lineup[col] = pd.to_numeric(lineup[col], errors="coerce")
    return lineup


def live_batter_lineup_mask(lineup: pd.DataFrame) -> pd.Series:
    if lineup.empty:
        return pd.Series(dtype=bool)
    batting_order = pd.to_numeric(lineup["battingOrder"], errors="coerce")
    position = pd.to_numeric(lineup["position"], errors="coerce")
    return batting_order.between(1, 9, inclusive="both") & (position != 1)


def build_team_target_frame(games: pd.DataFrame) -> pd.DataFrame:
    away = games[["s_no", "game_date", "awayTeam"]].copy()
    away = away.rename(columns={"awayTeam": "team_code"})
    away["team_side"] = "away"
    home = games[["s_no", "game_date", "homeTeam"]].copy()
    home = home.rename(columns={"homeTeam": "team_code"})
    home["team_side"] = "home"
    teams = pd.concat([away, home], ignore_index=True)
    teams["team_code"] = pd.to_numeric(teams["team_code"], errors="coerce")
    return teams.dropna(subset=["s_no", "team_code", "game_date"]).copy()


def fetch_live_target_lineups(client: StatizApiClient, games: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for s_no in games["s_no"].dropna().astype(int).tolist():
        response = client.request_json("prediction/gameLineup", {"s_no": s_no})
        rows.extend(flatten_lineup_response(s_no, response))
    return normalize_lineups(pd.DataFrame(rows))


def fetch_schedule_for_day(client: StatizApiClient, query_day: date) -> pd.DataFrame:
    response = client.request_json("prediction/gameSchedule", {"year": query_day.year, "month": query_day.month, "day": query_day.day})
    return normalize_target_games(flatten_schedule_response(query_day, response))


def fetch_previous_lineup_for_team(
    client: StatizApiClient,
    team_code: int,
    target_date: pd.Timestamp,
    schedule_cache: dict[date, pd.DataFrame],
    lineup_cache: dict[int, pd.DataFrame],
    max_days_back: int = 400,
) -> tuple[pd.DataFrame, pd.Timestamp | None]:
    for offset in range(1, max_days_back + 1):
        query_day = (target_date - pd.Timedelta(days=offset)).date()
        if query_day not in schedule_cache:
            schedule_cache[query_day] = fetch_schedule_for_day(client, query_day)

        day_games = schedule_cache[query_day]
        if day_games.empty:
            continue

        team_games = day_games.loc[
            (pd.to_numeric(day_games["awayTeam"], errors="coerce") == team_code)
            | (pd.to_numeric(day_games["homeTeam"], errors="coerce") == team_code)
        ].sort_values(["game_date", "s_no"])
        if team_games.empty:
            continue

        previous_game = team_games.iloc[-1]
        previous_s_no = int(previous_game["s_no"])
        if previous_s_no not in lineup_cache:
            response = client.request_json("prediction/gameLineup", {"s_no": previous_s_no})
            lineup_cache[previous_s_no] = normalize_lineups(pd.DataFrame(flatten_lineup_response(previous_s_no, response)))

        previous_lineup = lineup_cache[previous_s_no]
        if previous_lineup.empty:
            continue

        team_lineup = previous_lineup.loc[
            (pd.to_numeric(previous_lineup["t_code"], errors="coerce") == team_code)
            & live_batter_lineup_mask(previous_lineup)
        ].sort_values("battingOrder").copy()
        team_lineup = team_lineup.drop_duplicates(subset=["battingOrder"], keep="first").copy()
        if len(team_lineup) < 9:
            continue

        return team_lineup, pd.Timestamp(previous_game["game_date"])

    return pd.DataFrame(), None


def resolve_target_lineups(
    client: StatizApiClient,
    games: pd.DataFrame,
    live_lineups: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    resolved_lineups = live_lineups.copy()
    team_targets = build_team_target_frame(games)
    live_batter_rows = live_lineups.loc[live_batter_lineup_mask(live_lineups)].copy()
    live_counts = live_batter_rows.groupby(["s_no", "t_code"]).size().to_dict()
    schedule_cache: dict[date, pd.DataFrame] = {}
    lineup_cache: dict[int, pd.DataFrame] = {}

    source_rows: list[dict[str, object]] = []
    fetched_at = pd.Timestamp.now().isoformat(timespec="seconds")

    for _, team_row in team_targets.iterrows():
        s_no = int(team_row["s_no"])
        team_code = int(team_row["team_code"])
        team_side = str(team_row["team_side"])
        target_date = pd.Timestamp(team_row["game_date"])
        live_count = int(live_counts.get((s_no, team_code), 0))

        if live_count >= 9:
            source_rows.append({
                "s_no": s_no,
                "team_code": team_code,
                "team_side": team_side,
                "starting_batters_found": live_count,
                "lineup_source": "official_today",
                "lineup_source_date": target_date.date().isoformat(),
                "used_previous_lineup": False,
            })
            continue

        live_team_mask = (
            pd.to_numeric(resolved_lineups.get("s_no"), errors="coerce") == s_no
        ) & (
            pd.to_numeric(resolved_lineups.get("t_code"), errors="coerce") == team_code
        ) & live_batter_lineup_mask(resolved_lineups)
        resolved_lineups = resolved_lineups.loc[~live_team_mask].copy()

        previous_lineup, source_date = fetch_previous_lineup_for_team(
            client=client,
            team_code=team_code,
            target_date=target_date,
            schedule_cache=schedule_cache,
            lineup_cache=lineup_cache,
        )
        if previous_lineup.empty or source_date is None:
            source_rows.append({
                "s_no": s_no,
                "team_code": team_code,
                "team_side": team_side,
                "starting_batters_found": live_count,
                "lineup_source": "missing",
                "lineup_source_date": None,
                "used_previous_lineup": False,
            })
            continue

        previous_lineup = previous_lineup.copy()
        original_source_s_no = previous_lineup["s_no"].copy() if "s_no" in previous_lineup.columns else pd.Series([np.nan] * len(previous_lineup))
        previous_lineup["s_no"] = s_no
        previous_lineup["source_s_no"] = previous_lineup.get("source_s_no", original_source_s_no)
        previous_lineup["response_team_key"] = previous_lineup.get("response_team_key", previous_lineup["t_code"]).fillna(previous_lineup["t_code"])
        previous_lineup["fetched_at"] = fetched_at
        previous_lineup["lineup_source"] = "previous_game"
        previous_lineup["lineup_source_date"] = source_date.date().isoformat()
        if resolved_lineups.empty:
            resolved_lineups = previous_lineup.copy()
        else:
            resolved_lineups = pd.concat([resolved_lineups, previous_lineup], ignore_index=True, sort=False)

        source_rows.append({
            "s_no": s_no,
            "team_code": team_code,
            "team_side": team_side,
            "starting_batters_found": 9,
            "lineup_source": "previous_game",
            "lineup_source_date": source_date.date().isoformat(),
            "used_previous_lineup": True,
        })

    source_frame = pd.DataFrame(
        source_rows,
        columns=[
            "s_no",
            "team_code",
            "team_side",
            "starting_batters_found",
            "lineup_source",
            "lineup_source_date",
            "used_previous_lineup",
        ],
    )
    missing_sources = source_frame.loc[source_frame["lineup_source"] == "missing", ["s_no", "team_side"]]
    if not missing_sources.empty:
        missing_pairs = [f"{int(row.s_no)}:{row.team_side}" for row in missing_sources.itertuples(index=False)]
        raise RuntimeError(f"Missing lineup data with no previous lineup fallback available: {missing_pairs}")

    resolved_lineups = resolved_lineups.drop(
        columns=["game_date", "lineup_source", "lineup_source_date", "team_side"],
        errors="ignore",
    )
    return normalize_lineups(resolved_lineups), source_frame


def load_pitcher_history(data_dir: Path) -> pd.DataFrame:
    pitcher = pd.read_csv(data_dir / "raw_pitcher_day.csv", encoding="utf-8-sig")
    for col in PITCHER_NUMERIC_COLS:
        if col in pitcher.columns:
            pitcher[col] = pd.to_numeric(pitcher[col], errors="coerce")
    pitcher["s_no"] = pitcher["record_id"].astype("Int64")
    pitcher["game_date"] = pd.to_datetime(
        pitcher["source_year"].astype("Int64").astype(str) + "-" + pitcher["gameDate"].astype(str),
        format="%Y-%m-%d",
        errors="coerce",
    )
    pitcher["outs"] = ip_to_outs(pitcher["IP"])
    return pitcher.sort_values(["source_year", "p_no", "game_date", "s_no"]).copy()


def load_batter_history(data_dir: Path) -> pd.DataFrame:
    batter = pd.read_csv(data_dir / "raw_batter_day.csv", encoding="utf-8-sig")
    for col in BATTER_NUMERIC_COLS:
        if col in batter.columns:
            batter[col] = pd.to_numeric(batter[col], errors="coerce")
    batter["s_no"] = batter["record_id"].astype("Int64")
    batter["game_date"] = pd.to_datetime(
        batter["source_year"].astype("Int64").astype(str) + "-" + batter["gameDate"].astype(str),
        format="%Y-%m-%d",
        errors="coerce",
    )
    return batter.sort_values(["source_year", "p_no", "game_date", "s_no"]).copy()


def build_team_game_history(games: pd.DataFrame) -> pd.DataFrame:
    away = games[["s_no", "year", "game_date", "awayTeam", "awayScore", "homeScore"]].copy()
    away = away.rename(columns={"awayTeam": "team_code", "awayScore": "runs_scored", "homeScore": "runs_allowed"})
    away["is_home"] = 0
    home = games[["s_no", "year", "game_date", "homeTeam", "homeScore", "awayScore"]].copy()
    home = home.rename(columns={"homeTeam": "team_code", "homeScore": "runs_scored", "awayScore": "runs_allowed"})
    home["is_home"] = 1
    team_games = pd.concat([away, home], ignore_index=True)
    team_games["win"] = np.where(
        team_games["runs_scored"] > team_games["runs_allowed"],
        1.0,
        np.where(team_games["runs_scored"] < team_games["runs_allowed"], 0.0, np.nan),
    )
    return team_games.sort_values(["year", "team_code", "game_date", "s_no"]).copy()


def build_relief_game_history(pitcher: pd.DataFrame) -> pd.DataFrame:
    relief = pitcher.loc[pitcher["GS"].fillna(0) != 1].copy()
    grouped = (
        relief.groupby(["source_year", "t_code", "s_no", "game_date"], as_index=False)
        .agg(
            bullpen_outs=("outs", "sum"),
            bullpen_er=("ER", "sum"),
            bullpen_hits=("H", "sum"),
            bullpen_walks=("BB", "sum"),
            bullpen_hbp=("HP", "sum"),
            bullpen_at_bats=("AB", "sum"),
            bullpen_total_bases=("TB", "sum"),
            bullpen_batters_faced=("TBF", "sum"),
            bullpen_strikeouts=("SO", "sum"),
            bullpen_home_runs=("HR", "sum"),
            bullpen_np=("NP", "sum"),
            bullpen_appearances=("p_no", "size"),
            bullpen_pitchers_used=("p_no", "nunique"),
        )
        .rename(columns={"source_year": "year", "t_code": "team_code"})
    )
    return grouped.sort_values(["year", "team_code", "game_date", "s_no"]).copy()


def summarize_pitching(history: pd.DataFrame, prefix: str) -> dict[str, float]:
    if history.empty:
        return {f"{prefix}_{name}": np.nan for name in ["era", "whip", "k9", "bb9", "hr9", "ops"]}
    totals = pd.DataFrame([{
        "hits": history["H"].fillna(0).sum(),
        "walks": history["BB"].fillna(0).sum(),
        "hbp": history["HP"].fillna(0).sum(),
        "at_bats": history["AB"].fillna(0).sum(),
        "total_bases": history["TB"].fillna(0).sum(),
        "batters_faced": history["TBF"].fillna(0).sum(),
        "strikeouts": history["SO"].fillna(0).sum(),
        "home_runs": history["HR"].fillna(0).sum(),
        "earned_runs": history["ER"].fillna(0).sum(),
        "outs": history["outs"].fillna(0).sum(),
    }])
    totals = add_rate_columns(
        totals, prefix=prefix, hits_col="hits", walks_col="walks", hbp_col="hbp",
        at_bats_col="at_bats", total_bases_col="total_bases", plate_appearances_col="batters_faced",
        strikeouts_col="strikeouts", home_runs_col="home_runs", earned_runs_col="earned_runs", outs_col="outs",
    )
    return totals.iloc[0][[f"{prefix}_era", f"{prefix}_whip", f"{prefix}_k9", f"{prefix}_bb9", f"{prefix}_hr9", f"{prefix}_ops"]].to_dict()


def summarize_batting(history: pd.DataFrame, prefix: str) -> dict[str, float]:
    if history.empty:
        return {f"{prefix}_{name}": np.nan for name in ["ops", "obp", "slg", "bb_rate", "so_rate", "hr_rate"]}
    totals = pd.DataFrame([{
        "hits": history["H"].fillna(0).sum(),
        "walks": history["BB"].fillna(0).sum(),
        "hbp": history["HP"].fillna(0).sum(),
        "at_bats": history["AB"].fillna(0).sum(),
        "total_bases": history["TB"].fillna(0).sum(),
        "plate_appearances": history["PA"].fillna(0).sum(),
        "strikeouts": history["SO"].fillna(0).sum(),
        "home_runs": history["HR"].fillna(0).sum(),
    }])
    totals = add_rate_columns(
        totals, prefix=prefix, hits_col="hits", walks_col="walks", hbp_col="hbp",
        at_bats_col="at_bats", total_bases_col="total_bases", plate_appearances_col="plate_appearances",
        strikeouts_col="strikeouts", home_runs_col="home_runs",
    )
    return totals.iloc[0][[f"{prefix}_ops", f"{prefix}_obp", f"{prefix}_slg", f"{prefix}_bb_rate", f"{prefix}_so_rate", f"{prefix}_hr_rate"]].to_dict()


def summarize_bullpen(history: pd.DataFrame, prefix: str) -> dict[str, float]:
    if history.empty:
        return {f"{prefix}_{name}": np.nan for name in ["era", "whip", "k9", "bb9", "hr9", "ops"]}
    totals = pd.DataFrame([{
        "hits": history["bullpen_hits"].fillna(0).sum(),
        "walks": history["bullpen_walks"].fillna(0).sum(),
        "hbp": history["bullpen_hbp"].fillna(0).sum(),
        "at_bats": history["bullpen_at_bats"].fillna(0).sum(),
        "total_bases": history["bullpen_total_bases"].fillna(0).sum(),
        "batters_faced": history["bullpen_batters_faced"].fillna(0).sum(),
        "strikeouts": history["bullpen_strikeouts"].fillna(0).sum(),
        "home_runs": history["bullpen_home_runs"].fillna(0).sum(),
        "earned_runs": history["bullpen_er"].fillna(0).sum(),
        "outs": history["bullpen_outs"].fillna(0).sum(),
    }])
    totals = add_rate_columns(
        totals, prefix=prefix, hits_col="hits", walks_col="walks", hbp_col="hbp",
        at_bats_col="at_bats", total_bases_col="total_bases", plate_appearances_col="batters_faced",
        strikeouts_col="strikeouts", home_runs_col="home_runs", earned_runs_col="earned_runs", outs_col="outs",
    )
    return totals.iloc[0][[f"{prefix}_era", f"{prefix}_whip", f"{prefix}_k9", f"{prefix}_bb9", f"{prefix}_hr9", f"{prefix}_ops"]].to_dict()


def fetch_target_games(client: StatizApiClient, target_day: date) -> pd.DataFrame:
    response = client.request_json("prediction/gameSchedule", {"year": target_day.year, "month": target_day.month, "day": target_day.day})
    games = normalize_target_games(flatten_schedule_response(target_day, response))
    if games.empty:
        raise RuntimeError(f"{target_day.isoformat()} 일정이 비어 있습니다.")
    return games


def summarize_lineup_readiness(games: pd.DataFrame, lineup: pd.DataFrame) -> pd.DataFrame:
    status = games[["s_no", "game_date", "awayTeam", "homeTeam", "awaySPName", "homeSPName"]].copy()
    if lineup.empty:
        status["starting_batters_found"] = 0
        status["lineup_ready"] = False
        return status

    batter_rows = lineup[
        pd.to_numeric(lineup["battingOrder"], errors="coerce").between(1, 9, inclusive="both")
        & (pd.to_numeric(lineup["position"], errors="coerce") != 1)
    ]
    counts = batter_rows.groupby("s_no").size()
    status["starting_batters_found"] = status["s_no"].map(counts).fillna(0).astype(int)
    status["lineup_ready"] = status["starting_batters_found"] >= 18
    return status


def check_lineup_status_for_date(
    target_date: str | date,
    notebook_path: Path | str = DEFAULT_NOTEBOOK,
    sleep_seconds: float = 1.0,
) -> dict[str, object]:
    target_day = target_date if isinstance(target_date, date) else date.fromisoformat(str(target_date))
    notebook_path = Path(notebook_path)

    api_key, secret = load_credentials(notebook_path)
    client = StatizApiClient(api_key=api_key, secret=secret, sleep_seconds=sleep_seconds)
    games = fetch_target_games(client, target_day)

    lineup = fetch_live_target_lineups(client, games)
    status = summarize_lineup_readiness(games, lineup)

    return {
        "target_day": target_day,
        "games": games,
        "lineups": lineup,
        "status": status,
    }


def fetch_target_lineups(client: StatizApiClient, games: pd.DataFrame) -> pd.DataFrame:
    lineup = fetch_live_target_lineups(client, games)
    if lineup.empty:
        raise RuntimeError("라인업 조회 결과가 비어 있습니다. 아직 라인업이 공개되지 않았을 수 있습니다.")
    batter_rows = lineup[live_batter_lineup_mask(lineup)]
    counts = batter_rows.groupby("s_no").size().to_dict()
    missing = [int(s_no) for s_no in games["s_no"] if counts.get(s_no, 0) < 18]
    if missing:
        raise RuntimeError(f"다음 경기의 선발 타순 데이터가 부족합니다: {missing}")
    return lineup


def build_target_pitcher_features(games: pd.DataFrame, pitcher_history: pd.DataFrame, carryover_year: int | None) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for _, game in games.iterrows():
        target_date = pd.Timestamp(game["game_date"])
        target_year = int(game["year"])
        for pitcher_col in ["awaySP", "homeSP"]:
            p_no = pd.to_numeric(game.get(pitcher_col), errors="coerce")
            if pd.isna(p_no):
                continue
            history, used_carryover = choose_history(pitcher_history, "p_no", int(p_no), "source_year", target_date, target_year, carryover_year)
            row = blank_feature_row(PITCHER_FEATURE_COLS, {"s_no": int(game["s_no"]), "p_no": int(p_no)})
            row["pitcher_games_before"] = len(history)
            row.update(summarize_pitching(history, "season"))
            row.update(summarize_pitching(history.tail(3), "last3"))
            row.update(summarize_pitching(history.tail(5), "last5"))
            row.update(summarize_pitching(history.iloc[0:0] if used_carryover else history.loc[history["game_date"] >= (target_date - pd.Timedelta(days=14))], "last14d"))
            row["rest_days"] = np.nan if used_carryover or history.empty else (target_date - history["game_date"].max()).days
            rows.append(row)
    return pd.DataFrame(rows, columns=PITCHER_FEATURE_COLS)


def build_target_batter_features(games: pd.DataFrame, lineups: pd.DataFrame, batter_history: pd.DataFrame, carryover_year: int | None) -> pd.DataFrame:
    lineup = lineups.merge(games[["s_no", "year", "game_date"]], on="s_no", how="inner")
    lineup = lineup[
        pd.to_numeric(lineup["battingOrder"], errors="coerce").between(1, 9, inclusive="both")
        & (pd.to_numeric(lineup["position"], errors="coerce") != 1)
    ].copy()
    rows: list[dict[str, object]] = []
    for _, item in lineup.iterrows():
        p_no = pd.to_numeric(item["p_no"], errors="coerce")
        if pd.isna(p_no):
            continue
        history, _ = choose_history(batter_history, "p_no", int(p_no), "source_year", pd.Timestamp(item["game_date"]), int(item["year"]), carryover_year)
        row = blank_feature_row(BATTER_FEATURE_COLS, {"s_no": int(item["s_no"]), "p_no": int(p_no)})
        row["batter_games_before"] = len(history)
        row.update(summarize_batting(history, "season"))
        row.update(summarize_batting(history.tail(5), "last5"))
        row.update(summarize_batting(history.tail(10), "last10"))
        row.update(summarize_batting(history.iloc[0:0], "last7d"))
        row.update(summarize_batting(history.iloc[0:0], "last14d"))
        rows.append(row)
    return pd.DataFrame(rows, columns=BATTER_FEATURE_COLS)


def build_target_team_features(games: pd.DataFrame, team_history: pd.DataFrame, carryover_year: int | None) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for _, game in games.iterrows():
        target_date = pd.Timestamp(game["game_date"])
        target_year = int(game["year"])
        for team_col, is_home in [("awayTeam", 0), ("homeTeam", 1)]:
            team_code = pd.to_numeric(game.get(team_col), errors="coerce")
            if pd.isna(team_code):
                continue
            history, _ = choose_history(team_history, "team_code", int(team_code), "year", target_date, target_year, carryover_year)
            row = blank_feature_row(TEAM_FEATURE_COLS, {"s_no": int(game["s_no"]), "team_code": int(team_code), "is_home": is_home})
            row["team_games_before"] = len(history)
            if not history.empty:
                row["season_win_pct_before"] = history["win"].mean()
                row["season_runs_scored_avg_before"] = history["runs_scored"].mean()
                row["season_runs_allowed_avg_before"] = history["runs_allowed"].mean()
                row["win_last5"] = history["win"].tail(5).mean()
                row["runs_scored_last5"] = history["runs_scored"].tail(5).mean()
                row["runs_allowed_last5"] = history["runs_allowed"].tail(5).mean()
                row["win_last10"] = history["win"].tail(10).mean()
                row["runs_scored_last10"] = history["runs_scored"].tail(10).mean()
                row["runs_allowed_last10"] = history["runs_allowed"].tail(10).mean()
            rows.append(row)
    return pd.DataFrame(rows, columns=TEAM_FEATURE_COLS)


def build_target_bullpen_features(games: pd.DataFrame, relief_history: pd.DataFrame, carryover_year: int | None) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for _, game in games.iterrows():
        target_date = pd.Timestamp(game["game_date"])
        target_year = int(game["year"])
        for team_col in ["awayTeam", "homeTeam"]:
            team_code = pd.to_numeric(game.get(team_col), errors="coerce")
            if pd.isna(team_code):
                continue
            history, used_carryover = choose_history(relief_history, "team_code", int(team_code), "year", target_date, target_year, carryover_year)
            row = blank_feature_row(BULLPEN_FEATURE_COLS, {"s_no": int(game["s_no"]), "team_code": int(team_code)})
            row["bullpen_games_before"] = len(history)
            row.update(summarize_bullpen(history, "bullpen_season"))
            if not history.empty:
                row["bullpen_season_np_per_game"] = history["bullpen_np"].mean()
                row["bullpen_season_appearances_per_game"] = history["bullpen_appearances"].mean()
                row["bullpen_season_pitchers_used_per_game"] = history["bullpen_pitchers_used"].mean()
            if used_carryover:
                for col in ["last1d_outs", "last1d_np", "last1d_appearances", "last1d_pitchers_used", "last3d_outs", "last3d_np", "last3d_appearances", "last3d_pitchers_used", "last7d_outs", "last7d_np", "last7d_appearances", "last7d_pitchers_used"]:
                    row[col] = 0.0
                row.update(summarize_bullpen(history.iloc[0:0], "bullpen_last3d"))
                row.update(summarize_bullpen(history.iloc[0:0], "bullpen_last7d"))
            else:
                last1d = history.loc[history["game_date"] >= (target_date - pd.Timedelta(days=1))]
                last3d = history.loc[history["game_date"] >= (target_date - pd.Timedelta(days=3))]
                last7d = history.loc[history["game_date"] >= (target_date - pd.Timedelta(days=7))]
                row["last1d_outs"], row["last1d_np"], row["last1d_appearances"], row["last1d_pitchers_used"] = last1d["bullpen_outs"].sum(), last1d["bullpen_np"].sum(), last1d["bullpen_appearances"].sum(), last1d["bullpen_pitchers_used"].sum()
                row["last3d_outs"], row["last3d_np"], row["last3d_appearances"], row["last3d_pitchers_used"] = last3d["bullpen_outs"].sum(), last3d["bullpen_np"].sum(), last3d["bullpen_appearances"].sum(), last3d["bullpen_pitchers_used"].sum()
                row["last7d_outs"], row["last7d_np"], row["last7d_appearances"], row["last7d_pitchers_used"] = last7d["bullpen_outs"].sum(), last7d["bullpen_np"].sum(), last7d["bullpen_appearances"].sum(), last7d["bullpen_pitchers_used"].sum()
                row.update(summarize_bullpen(last3d, "bullpen_last3d"))
                row.update(summarize_bullpen(last7d, "bullpen_last7d"))
            rows.append(row)
    return pd.DataFrame(rows, columns=BULLPEN_FEATURE_COLS)


def align_for_model(frame: pd.DataFrame, expected_columns: list[str], categorical_columns: list[str]) -> pd.DataFrame:
    aligned = frame.copy()
    for col in expected_columns:
        if col not in aligned.columns:
            aligned[col] = np.nan
    aligned = aligned[expected_columns].copy()
    for col in categorical_columns:
        if col in aligned.columns:
            aligned[col] = aligned[col].astype("Int64").astype(str)
    return aligned


def probability_to_submission_pct(probabilities: np.ndarray) -> np.ndarray:
    pct = np.round(np.clip(probabilities * 100.0, 0.01, 99.99), 2)
    pct = np.where((pct == 50.00) & (probabilities >= 0.5), 50.01, pct)
    pct = np.where((pct == 50.00) & (probabilities < 0.5), 49.99, pct)
    return pct


def predict_for_date(
    target_date: str | date,
    carryover_year: int | None = None,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    manifest_path: Path | str | None = DEFAULT_MANIFEST_PATH,
    data_dir: Path | str = DATA_DIR,
    notebook_path: Path | str = DEFAULT_NOTEBOOK,
    sleep_seconds: float = 1.0,
    save_outputs: bool = True,
    verbose: bool = True,
) -> dict[str, object]:
    target_day = target_date if isinstance(target_date, date) else date.fromisoformat(str(target_date))
    carryover_year = carryover_year if carryover_year is not None else target_day.year - 1
    data_dir = Path(data_dir)
    model_path = Path(model_path)
    manifest_path = Path(manifest_path) if manifest_path is not None else None
    notebook_path = Path(notebook_path)

    api_key, secret = load_credentials(notebook_path)
    client = StatizApiClient(api_key=api_key, secret=secret, sleep_seconds=sleep_seconds)
    pipeline, expected_columns, categorical_columns = load_model_bundle(model_path, manifest_path)
    if not expected_columns:
        raise RuntimeError("Unable to load model input column metadata.")

    target_games = fetch_target_games(client, target_day)
    live_target_lineups = fetch_live_target_lineups(client, target_games)
    target_lineups, lineup_sources = resolve_target_lineups(client, target_games, live_target_lineups)
    hist_games = build_regular_games(data_dir)
    hist_games = hist_games.loc[hist_games["game_date"] < pd.Timestamp(target_day)].copy()
    team_history = build_team_game_history(hist_games)
    pitcher_history = load_pitcher_history(data_dir)
    batter_history = load_batter_history(data_dir)
    relief_history = build_relief_game_history(pitcher_history)

    team_features = build_target_team_features(target_games, team_history, carryover_year)
    pitcher_features = build_target_pitcher_features(target_games, pitcher_history, carryover_year)
    bullpen_features = build_target_bullpen_features(target_games, relief_history, carryover_year)
    batter_features = build_target_batter_features(target_games, target_lineups, batter_history, carryover_year)
    lineup_features = build_lineup_group_features(target_games, target_lineups, batter_features)

    feature_frame = merge_side_features(target_games, team_features, pitcher_features, bullpen_features)
    feature_frame = feature_frame.merge(lineup_features, on="s_no", how="left")
    feature_frame = add_difference_columns(feature_frame)
    feature_frame["feature_version"] = "prediction"

    X_pred = align_for_model(feature_frame, expected_columns, categorical_columns)
    probabilities = pipeline.predict_proba(X_pred)[:, 1]
    prediction_frame = target_games[["s_no", "game_date", "awayTeam", "homeTeam", "awaySPName", "homeSPName"]].copy()
    prediction_frame["awayTeamName"] = prediction_frame["awayTeam"].map(TEAM_NAME_MAP).fillna(prediction_frame["awayTeam"].astype(str))
    prediction_frame["homeTeamName"] = prediction_frame["homeTeam"].map(TEAM_NAME_MAP).fillna(prediction_frame["homeTeam"].astype(str))
    prediction_frame["pred_home_win_prob"] = probabilities
    prediction_frame["pred_home_win_pct"] = probability_to_submission_pct(probabilities)
    prediction_frame["pick"] = np.where(probabilities >= 0.5, "home", "away")
    away_sources = lineup_sources.loc[lineup_sources["team_side"] == "away", ["s_no", "lineup_source", "lineup_source_date", "used_previous_lineup"]].copy()
    away_sources = away_sources.rename(columns={
        "lineup_source": "away_lineup_source",
        "lineup_source_date": "away_lineup_source_date",
        "used_previous_lineup": "away_used_previous_lineup",
    })
    home_sources = lineup_sources.loc[lineup_sources["team_side"] == "home", ["s_no", "lineup_source", "lineup_source_date", "used_previous_lineup"]].copy()
    home_sources = home_sources.rename(columns={
        "lineup_source": "home_lineup_source",
        "lineup_source_date": "home_lineup_source_date",
        "used_previous_lineup": "home_used_previous_lineup",
    })
    prediction_frame = prediction_frame.merge(away_sources, on="s_no", how="left")
    prediction_frame = prediction_frame.merge(home_sources, on="s_no", how="left")

    feature_path = None
    prediction_path = None
    submission_path = None
    if save_outputs:
        PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
        feature_path = PREDICTION_DIR / f"features_{target_day.isoformat()}.csv"
        prediction_path = PREDICTION_DIR / f"predictions_{target_day.isoformat()}.csv"
        submission_path = PREDICTION_DIR / f"submission_ready_{target_day.isoformat()}.csv"
        feature_frame.to_csv(feature_path, index=False, encoding="utf-8-sig")
        prediction_frame.to_csv(prediction_path, index=False, encoding="utf-8-sig")
        prediction_frame[["s_no", "pred_home_win_pct"]].rename(columns={"pred_home_win_pct": "homeWinPct"}).to_csv(submission_path, index=False, encoding="utf-8-sig")

    if verbose:
        fallback_rows = lineup_sources.loc[lineup_sources["used_previous_lineup"]].copy()
        if not fallback_rows.empty:
            for item in fallback_rows.itertuples(index=False):
                print(
                    f"used_previous_lineup s_no={int(item.s_no)} team_side={item.team_side} "
                    f"source_date={item.lineup_source_date}"
                )
        print(prediction_frame.to_string(index=False))
        if save_outputs:
            print(f"saved_features={feature_path}")
            print(f"saved_predictions={prediction_path}")
            print(f"saved_submission_ready={submission_path}")
        print(f"carryover_year={carryover_year}")

    return {
        "target_day": target_day,
        "carryover_year": carryover_year,
        "features": feature_frame,
        "predictions": prediction_frame,
        "lineup_sources": lineup_sources,
        "feature_path": feature_path,
        "prediction_path": prediction_path,
        "submission_path": submission_path,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="당일 경기 feature 생성 후 저장된 모델로 홈팀 승률을 예측합니다.")
    parser.add_argument("--date", required=True, help="예측 날짜 YYYY-MM-DD")
    parser.add_argument("--carryover-year", type=int, default=None, help="같은 시즌 선행 데이터가 없으면 대신 쓸 전년도")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--notebook-path", type=Path, default=DEFAULT_NOTEBOOK)
    parser.add_argument("--sleep-seconds", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predict_for_date(
        target_date=args.date,
        carryover_year=args.carryover_year,
        model_path=args.model_path,
        manifest_path=args.manifest_path,
        data_dir=args.data_dir,
        notebook_path=args.notebook_path,
        sleep_seconds=args.sleep_seconds,
        save_outputs=True,
        verbose=True,
    )
    return
    target_day = date.fromisoformat(args.date)
    carryover_year = args.carryover_year if args.carryover_year is not None else target_day.year - 1
    api_key, secret = load_credentials(args.notebook_path)
    client = StatizApiClient(api_key=api_key, secret=secret, sleep_seconds=args.sleep_seconds)
    pipeline, expected_columns, categorical_columns = load_model_bundle(args.model_path, args.manifest_path)
    if not expected_columns:
        raise RuntimeError("저장된 모델의 입력 컬럼 정보를 읽지 못했습니다.")

    target_games = fetch_target_games(client, target_day)
    target_lineups = fetch_target_lineups(client, target_games)
    hist_games = build_regular_games(args.data_dir)
    hist_games = hist_games.loc[hist_games["game_date"] < pd.Timestamp(target_day)].copy()
    team_history = build_team_game_history(hist_games)
    pitcher_history = load_pitcher_history(args.data_dir)
    batter_history = load_batter_history(args.data_dir)
    relief_history = build_relief_game_history(pitcher_history)

    team_features = build_target_team_features(target_games, team_history, carryover_year)
    pitcher_features = build_target_pitcher_features(target_games, pitcher_history, carryover_year)
    bullpen_features = build_target_bullpen_features(target_games, relief_history, carryover_year)
    batter_features = build_target_batter_features(target_games, target_lineups, batter_history, carryover_year)
    lineup_features = build_lineup_group_features(target_games, target_lineups, batter_features)

    feature_frame = merge_side_features(target_games, team_features, pitcher_features, bullpen_features)
    feature_frame = feature_frame.merge(lineup_features, on="s_no", how="left")
    feature_frame = add_difference_columns(feature_frame)
    feature_frame["feature_version"] = "prediction"

    X_pred = align_for_model(feature_frame, expected_columns, categorical_columns)
    probabilities = pipeline.predict_proba(X_pred)[:, 1]
    prediction_frame = target_games[["s_no", "game_date", "awayTeam", "homeTeam", "awaySPName", "homeSPName"]].copy()
    prediction_frame["awayTeamName"] = prediction_frame["awayTeam"].map(TEAM_NAME_MAP).fillna(prediction_frame["awayTeam"].astype(str))
    prediction_frame["homeTeamName"] = prediction_frame["homeTeam"].map(TEAM_NAME_MAP).fillna(prediction_frame["homeTeam"].astype(str))
    prediction_frame["pred_home_win_prob"] = probabilities
    prediction_frame["pred_home_win_pct"] = probability_to_submission_pct(probabilities)
    prediction_frame["pick"] = np.where(probabilities >= 0.5, "home", "away")

    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    feature_path = PREDICTION_DIR / f"features_{target_day.isoformat()}.csv"
    prediction_path = PREDICTION_DIR / f"predictions_{target_day.isoformat()}.csv"
    submission_path = PREDICTION_DIR / f"submission_ready_{target_day.isoformat()}.csv"
    feature_frame.to_csv(feature_path, index=False, encoding="utf-8-sig")
    prediction_frame.to_csv(prediction_path, index=False, encoding="utf-8-sig")
    prediction_frame[["s_no", "pred_home_win_pct"]].rename(columns={"pred_home_win_pct": "homeWinPct"}).to_csv(submission_path, index=False, encoding="utf-8-sig")

    print(prediction_frame.to_string(index=False))
    print(f"saved_features={feature_path}")
    print(f"saved_predictions={prediction_path}")
    print(f"saved_submission_ready={submission_path}")
    print(f"carryover_year={carryover_year}")


if __name__ == "__main__":
    main()
