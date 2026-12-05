from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    numerator = numerator.astype(float)
    denominator = denominator.astype(float)
    result = numerator / denominator.replace(0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan)


def ip_to_outs(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").fillna(0.0)
    whole = np.floor(values).astype(int)
    remainder = np.round((values - whole) * 10).astype(int)
    return pd.Series(whole * 3 + remainder, index=series.index, dtype="float64")


def add_rate_columns(
    df: pd.DataFrame,
    prefix: str,
    hits_col: str,
    walks_col: str,
    hbp_col: str,
    at_bats_col: str,
    total_bases_col: str,
    plate_appearances_col: str,
    strikeouts_col: str,
    home_runs_col: str | None = None,
    earned_runs_col: str | None = None,
    outs_col: str | None = None,
) -> pd.DataFrame:
    df[f"{prefix}_avg"] = safe_divide(df[hits_col], df[at_bats_col])
    df[f"{prefix}_obp"] = safe_divide(
        df[hits_col] + df[walks_col] + df[hbp_col],
        df[at_bats_col] + df[walks_col] + df[hbp_col],
    )
    df[f"{prefix}_slg"] = safe_divide(df[total_bases_col], df[at_bats_col])
    df[f"{prefix}_ops"] = df[f"{prefix}_obp"] + df[f"{prefix}_slg"]
    df[f"{prefix}_bb_rate"] = safe_divide(df[walks_col], df[plate_appearances_col])
    df[f"{prefix}_so_rate"] = safe_divide(df[strikeouts_col], df[plate_appearances_col])
    if home_runs_col is not None:
        df[f"{prefix}_hr_rate"] = safe_divide(df[home_runs_col], df[plate_appearances_col])
    if earned_runs_col is not None and outs_col is not None:
        df[f"{prefix}_era"] = safe_divide(df[earned_runs_col] * 27.0, df[outs_col])
        df[f"{prefix}_whip"] = safe_divide((df[hits_col] + df[walks_col]) * 3.0, df[outs_col])
        df[f"{prefix}_k9"] = safe_divide(df[strikeouts_col] * 27.0, df[outs_col])
        df[f"{prefix}_bb9"] = safe_divide(df[walks_col] * 27.0, df[outs_col])
        if home_runs_col is not None:
            df[f"{prefix}_hr9"] = safe_divide(df[home_runs_col] * 27.0, df[outs_col])
    return df


def add_day_window_sum_columns(
    df: pd.DataFrame,
    group_keys: list[str],
    date_col: str,
    source_to_suffix: dict[str, str],
    window_days: int,
) -> pd.DataFrame:
    window_ns = pd.Timedelta(days=window_days).value
    output_cols = [f"last{window_days}d_{suffix}" for suffix in source_to_suffix.values()]
    for col in output_cols:
        df[col] = np.nan

    sort_cols = [date_col]
    if "s_no" in df.columns:
        sort_cols.append("s_no")

    for _, group_index in df.groupby(group_keys, sort=False).indices.items():
        group = df.loc[group_index].sort_values(sort_cols).copy()
        valid_dates = pd.to_datetime(group[date_col], errors="coerce")
        valid_mask = valid_dates.notna()
        if not valid_mask.any():
            continue

        dated_group = group.loc[valid_mask].copy()
        date_values = dated_group[date_col].to_numpy(dtype="datetime64[ns]").astype("int64")
        start_positions = np.searchsorted(date_values, date_values - window_ns, side="left")
        end_positions = np.arange(len(dated_group), dtype=int)

        for source_col, suffix in source_to_suffix.items():
            values = pd.to_numeric(dated_group[source_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            cumulative = np.concatenate(([0.0], np.cumsum(values)))
            sums = cumulative[end_positions] - cumulative[start_positions]
            df.loc[dated_group.index, f"last{window_days}d_{suffix}"] = sums

    return df


def build_regular_games(data_dir: Path) -> pd.DataFrame:
    games = pd.read_csv(data_dir / "raw_games.csv", encoding="utf-8-sig")
    numeric_cols = [
        "s_no",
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
    for col in numeric_cols:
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
    games["home_win"] = np.where(
        games["homeScore"] > games["awayScore"],
        1.0,
        np.where(games["homeScore"] < games["awayScore"], 0.0, np.nan),
    )

    regular = games.loc[games["leagueType"] == 10100].copy()
    regular = regular.sort_values(["game_date", "s_no"]).drop_duplicates("s_no")
    return regular


def build_team_features(games: pd.DataFrame) -> pd.DataFrame:
    away = games[
        ["s_no", "year", "game_date", "awayTeam", "awayScore", "homeScore"]
    ].copy()
    away = away.rename(
        columns={
            "awayTeam": "team_code",
            "awayScore": "runs_scored",
            "homeScore": "runs_allowed",
        }
    )
    away["is_home"] = 0

    home = games[
        ["s_no", "year", "game_date", "homeTeam", "homeScore", "awayScore"]
    ].copy()
    home = home.rename(
        columns={
            "homeTeam": "team_code",
            "homeScore": "runs_scored",
            "awayScore": "runs_allowed",
        }
    )
    home["is_home"] = 1

    team_games = pd.concat([away, home], ignore_index=True)
    team_games["win"] = np.where(
        team_games["runs_scored"] > team_games["runs_allowed"],
        1.0,
        np.where(team_games["runs_scored"] < team_games["runs_allowed"], 0.0, np.nan),
    )
    team_games = team_games.sort_values(["year", "team_code", "game_date", "s_no"]).copy()
    group_keys = ["year", "team_code"]

    team_games["team_games_before"] = team_games.groupby(group_keys).cumcount()
    for col in ["win", "runs_scored", "runs_allowed"]:
        team_games[f"cum_{col}"] = team_games.groupby(group_keys)[col].cumsum() - team_games[col]

    team_games["season_win_pct_before"] = safe_divide(
        team_games["cum_win"], team_games["team_games_before"]
    )
    team_games["season_runs_scored_avg_before"] = safe_divide(
        team_games["cum_runs_scored"], team_games["team_games_before"]
    )
    team_games["season_runs_allowed_avg_before"] = safe_divide(
        team_games["cum_runs_allowed"], team_games["team_games_before"]
    )

    for window in [5, 10]:
        for col in ["win", "runs_scored", "runs_allowed"]:
            team_games[f"{col}_last{window}"] = (
                team_games.groupby(group_keys)[col]
                .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
            )

    base_cols = [
        "s_no",
        "team_code",
        "is_home",
        "team_games_before",
        "season_win_pct_before",
        "season_runs_scored_avg_before",
        "season_runs_allowed_avg_before",
        "win_last5",
        "runs_scored_last5",
        "runs_allowed_last5",
        "win_last10",
        "runs_scored_last10",
        "runs_allowed_last10",
    ]
    return team_games[base_cols].copy()


def build_bullpen_features(games: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    pitcher = pd.read_csv(data_dir / "raw_pitcher_day.csv", encoding="utf-8-sig")
    numeric_cols = [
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
    for col in numeric_cols:
        if col in pitcher.columns:
            pitcher[col] = pd.to_numeric(pitcher[col], errors="coerce")

    pitcher["s_no"] = pitcher["record_id"].astype("Int64")
    pitcher["game_date"] = pd.to_datetime(
        pitcher["source_year"].astype("Int64").astype(str) + "-" + pitcher["gameDate"].astype(str),
        format="%Y-%m-%d",
        errors="coerce",
    )
    pitcher["outs"] = ip_to_outs(pitcher["IP"])
    pitcher["GS"] = pitcher["GS"].fillna(0)

    relief = pitcher.loc[pitcher["GS"] != 1].copy()
    relief_game = (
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
    )

    away = games[["s_no", "year", "game_date", "awayTeam"]].copy()
    away = away.rename(columns={"awayTeam": "team_code"})
    home = games[["s_no", "year", "game_date", "homeTeam"]].copy()
    home = home.rename(columns={"homeTeam": "team_code"})
    team_schedule = pd.concat([away, home], ignore_index=True)

    team_schedule = team_schedule.merge(
        relief_game,
        left_on=["s_no", "year", "game_date", "team_code"],
        right_on=["s_no", "source_year", "game_date", "t_code"],
        how="left",
    )
    team_schedule = team_schedule.drop(columns=["source_year", "t_code"], errors="ignore")

    per_game_cols = [
        "bullpen_outs",
        "bullpen_er",
        "bullpen_hits",
        "bullpen_walks",
        "bullpen_hbp",
        "bullpen_at_bats",
        "bullpen_total_bases",
        "bullpen_batters_faced",
        "bullpen_strikeouts",
        "bullpen_home_runs",
        "bullpen_np",
        "bullpen_appearances",
        "bullpen_pitchers_used",
    ]
    for col in per_game_cols:
        team_schedule[col] = pd.to_numeric(team_schedule[col], errors="coerce").fillna(0.0)

    team_schedule = team_schedule.sort_values(["year", "team_code", "game_date", "s_no"]).copy()
    group_keys = ["year", "team_code"]
    team_schedule["bullpen_games_before"] = team_schedule.groupby(group_keys).cumcount()

    cumulative_cols = {
        "bullpen_outs": "outs",
        "bullpen_er": "er",
        "bullpen_hits": "hits",
        "bullpen_walks": "walks",
        "bullpen_hbp": "hbp",
        "bullpen_at_bats": "at_bats",
        "bullpen_total_bases": "total_bases",
        "bullpen_batters_faced": "batters_faced",
        "bullpen_strikeouts": "strikeouts",
        "bullpen_home_runs": "home_runs",
        "bullpen_np": "np",
        "bullpen_appearances": "appearances",
        "bullpen_pitchers_used": "pitchers_used",
    }
    for source_col, target_suffix in cumulative_cols.items():
        team_schedule[f"season_{target_suffix}"] = (
            team_schedule.groupby(group_keys)[source_col].cumsum() - team_schedule[source_col]
        )

    team_schedule = add_rate_columns(
        team_schedule,
        prefix="bullpen_season",
        hits_col="season_hits",
        walks_col="season_walks",
        hbp_col="season_hbp",
        at_bats_col="season_at_bats",
        total_bases_col="season_total_bases",
        plate_appearances_col="season_batters_faced",
        strikeouts_col="season_strikeouts",
        home_runs_col="season_home_runs",
        earned_runs_col="season_er",
        outs_col="season_outs",
    )
    team_schedule["bullpen_season_np_per_game"] = safe_divide(
        team_schedule["season_np"], team_schedule["bullpen_games_before"]
    )
    team_schedule["bullpen_season_appearances_per_game"] = safe_divide(
        team_schedule["season_appearances"], team_schedule["bullpen_games_before"]
    )
    team_schedule["bullpen_season_pitchers_used_per_game"] = safe_divide(
        team_schedule["season_pitchers_used"], team_schedule["bullpen_games_before"]
    )

    for window_days in [1, 3, 7]:
        team_schedule = add_day_window_sum_columns(
            team_schedule,
            group_keys=group_keys,
            date_col="game_date",
            source_to_suffix=cumulative_cols,
            window_days=window_days,
        )

    for window_days in [3, 7]:
        team_schedule = add_rate_columns(
            team_schedule,
            prefix=f"bullpen_last{window_days}d",
            hits_col=f"last{window_days}d_hits",
            walks_col=f"last{window_days}d_walks",
            hbp_col=f"last{window_days}d_hbp",
            at_bats_col=f"last{window_days}d_at_bats",
            total_bases_col=f"last{window_days}d_total_bases",
            plate_appearances_col=f"last{window_days}d_batters_faced",
            strikeouts_col=f"last{window_days}d_strikeouts",
            home_runs_col=f"last{window_days}d_home_runs",
            earned_runs_col=f"last{window_days}d_er",
            outs_col=f"last{window_days}d_outs",
        )

    keep_cols = [
        "s_no",
        "team_code",
        "bullpen_games_before",
        "bullpen_season_era",
        "bullpen_season_whip",
        "bullpen_season_k9",
        "bullpen_season_bb9",
        "bullpen_season_hr9",
        "bullpen_season_ops",
        "bullpen_season_np_per_game",
        "bullpen_season_appearances_per_game",
        "bullpen_season_pitchers_used_per_game",
        "last1d_outs",
        "last1d_np",
        "last1d_appearances",
        "last1d_pitchers_used",
        "last3d_outs",
        "last3d_np",
        "last3d_appearances",
        "last3d_pitchers_used",
        "bullpen_last3d_era",
        "bullpen_last3d_whip",
        "bullpen_last3d_k9",
        "bullpen_last3d_bb9",
        "bullpen_last3d_hr9",
        "bullpen_last3d_ops",
        "last7d_outs",
        "last7d_np",
        "last7d_appearances",
        "last7d_pitchers_used",
        "bullpen_last7d_era",
        "bullpen_last7d_whip",
        "bullpen_last7d_k9",
        "bullpen_last7d_bb9",
        "bullpen_last7d_hr9",
        "bullpen_last7d_ops",
    ]
    return team_schedule[keep_cols].copy()


def build_pitcher_pre_game_features(data_dir: Path) -> pd.DataFrame:
    pitcher = pd.read_csv(data_dir / "raw_pitcher_day.csv", encoding="utf-8-sig")
    numeric_cols = [
        "record_id",
        "source_year",
        "p_no",
        "t_code",
        "vs_tCode",
        "awayTeam",
        "awayScore",
        "homeScore",
        "G",
        "GS",
        "IP",
        "R",
        "rRA",
        "ER",
        "TBF",
        "AB",
        "H",
        "2B",
        "3B",
        "HR",
        "BB",
        "IB",
        "HP",
        "SO",
        "NP",
        "TB",
        "SF",
    ]
    for col in numeric_cols:
        if col in pitcher.columns:
            pitcher[col] = pd.to_numeric(pitcher[col], errors="coerce")

    pitcher["s_no"] = pitcher["record_id"].astype("Int64")
    pitcher["game_date"] = pd.to_datetime(
        pitcher["source_year"].astype("Int64").astype(str) + "-" + pitcher["gameDate"].astype(str),
        format="%Y-%m-%d",
        errors="coerce",
    )
    pitcher["outs"] = ip_to_outs(pitcher["IP"])
    pitcher = pitcher.sort_values(["source_year", "p_no", "game_date", "s_no"]).copy()
    group_keys = ["source_year", "p_no"]

    pitcher["pitcher_games_before"] = pitcher.groupby(group_keys).cumcount()
    cumulative_cols = {
        "outs": "outs",
        "ER": "er",
        "H": "hits",
        "BB": "walks",
        "HP": "hbp",
        "AB": "at_bats",
        "TB": "total_bases",
        "TBF": "batters_faced",
        "SO": "strikeouts",
        "HR": "home_runs",
    }
    for source_col, target_suffix in cumulative_cols.items():
        pitcher[f"season_{target_suffix}"] = pitcher.groupby(group_keys)[source_col].cumsum() - pitcher[source_col]

    pitcher = add_rate_columns(
        pitcher,
        prefix="season",
        hits_col="season_hits",
        walks_col="season_walks",
        hbp_col="season_hbp",
        at_bats_col="season_at_bats",
        total_bases_col="season_total_bases",
        plate_appearances_col="season_batters_faced",
        strikeouts_col="season_strikeouts",
        home_runs_col="season_home_runs",
        earned_runs_col="season_er",
        outs_col="season_outs",
    )

    for window in [3, 5]:
        for source_col, target_suffix in cumulative_cols.items():
            pitcher[f"last{window}_{target_suffix}"] = (
                pitcher.groupby(group_keys)[source_col]
                .transform(lambda s: s.shift(1).rolling(window, min_periods=1).sum())
            )
        pitcher = add_rate_columns(
            pitcher,
            prefix=f"last{window}",
            hits_col=f"last{window}_hits",
            walks_col=f"last{window}_walks",
            hbp_col=f"last{window}_hbp",
            at_bats_col=f"last{window}_at_bats",
            total_bases_col=f"last{window}_total_bases",
            plate_appearances_col=f"last{window}_batters_faced",
            strikeouts_col=f"last{window}_strikeouts",
            home_runs_col=f"last{window}_home_runs",
            earned_runs_col=f"last{window}_er",
            outs_col=f"last{window}_outs",
        )

    pitcher = add_day_window_sum_columns(
        pitcher,
        group_keys=group_keys,
        date_col="game_date",
        source_to_suffix=cumulative_cols,
        window_days=14,
    )
    pitcher = add_rate_columns(
        pitcher,
        prefix="last14d",
        hits_col="last14d_hits",
        walks_col="last14d_walks",
        hbp_col="last14d_hbp",
        at_bats_col="last14d_at_bats",
        total_bases_col="last14d_total_bases",
        plate_appearances_col="last14d_batters_faced",
        strikeouts_col="last14d_strikeouts",
        home_runs_col="last14d_home_runs",
        earned_runs_col="last14d_er",
        outs_col="last14d_outs",
    )

    pitcher["previous_game_date"] = pitcher.groupby(group_keys)["game_date"].shift(1)
    pitcher["rest_days"] = (pitcher["game_date"] - pitcher["previous_game_date"]).dt.days

    keep_cols = [
        "s_no",
        "p_no",
        "pitcher_games_before",
        "season_era",
        "season_whip",
        "season_k9",
        "season_bb9",
        "season_hr9",
        "season_ops",
        "last3_era",
        "last3_whip",
        "last3_k9",
        "last3_bb9",
        "last3_hr9",
        "last3_ops",
        "last5_era",
        "last5_whip",
        "last5_k9",
        "last5_bb9",
        "last5_hr9",
        "last5_ops",
        "last14d_era",
        "last14d_whip",
        "last14d_k9",
        "last14d_bb9",
        "last14d_hr9",
        "last14d_ops",
        "rest_days",
    ]
    return pitcher[keep_cols].copy()


def build_batter_pre_game_features(data_dir: Path) -> pd.DataFrame:
    batter = pd.read_csv(data_dir / "raw_batter_day.csv", encoding="utf-8-sig")
    numeric_cols = [
        "record_id",
        "source_year",
        "p_no",
        "t_code",
        "vs_tCode",
        "awayTeam",
        "awayScore",
        "homeScore",
        "GS",
        "G",
        "PA",
        "ePA",
        "AB",
        "R",
        "H",
        "1B",
        "2B",
        "3B",
        "HR",
        "TB",
        "RBI",
        "SB",
        "CS",
        "BB",
        "HP",
        "IB",
        "SO",
        "GDP",
        "SH",
        "SF",
        "NP",
    ]
    for col in numeric_cols:
        if col in batter.columns:
            batter[col] = pd.to_numeric(batter[col], errors="coerce")

    batter["s_no"] = batter["record_id"].astype("Int64")
    batter["game_date"] = pd.to_datetime(
        batter["source_year"].astype("Int64").astype(str) + "-" + batter["gameDate"].astype(str),
        format="%Y-%m-%d",
        errors="coerce",
    )
    batter = batter.sort_values(["source_year", "p_no", "game_date", "s_no"]).copy()
    group_keys = ["source_year", "p_no"]

    batter["batter_games_before"] = batter.groupby(group_keys).cumcount()
    cumulative_cols = {
        "PA": "plate_appearances",
        "AB": "at_bats",
        "H": "hits",
        "TB": "total_bases",
        "BB": "walks",
        "HP": "hbp",
        "SO": "strikeouts",
        "HR": "home_runs",
    }
    for source_col, target_suffix in cumulative_cols.items():
        batter[f"season_{target_suffix}"] = batter.groupby(group_keys)[source_col].cumsum() - batter[source_col]

    batter = add_rate_columns(
        batter,
        prefix="season",
        hits_col="season_hits",
        walks_col="season_walks",
        hbp_col="season_hbp",
        at_bats_col="season_at_bats",
        total_bases_col="season_total_bases",
        plate_appearances_col="season_plate_appearances",
        strikeouts_col="season_strikeouts",
        home_runs_col="season_home_runs",
    )

    for window in [5, 10]:
        for source_col, target_suffix in cumulative_cols.items():
            batter[f"last{window}_{target_suffix}"] = (
                batter.groupby(group_keys)[source_col]
                .transform(lambda s: s.shift(1).rolling(window, min_periods=1).sum())
            )
        batter = add_rate_columns(
            batter,
            prefix=f"last{window}",
            hits_col=f"last{window}_hits",
            walks_col=f"last{window}_walks",
            hbp_col=f"last{window}_hbp",
            at_bats_col=f"last{window}_at_bats",
            total_bases_col=f"last{window}_total_bases",
            plate_appearances_col=f"last{window}_plate_appearances",
            strikeouts_col=f"last{window}_strikeouts",
            home_runs_col=f"last{window}_home_runs",
        )

    for window_days in [7, 14]:
        batter = add_day_window_sum_columns(
            batter,
            group_keys=group_keys,
            date_col="game_date",
            source_to_suffix=cumulative_cols,
            window_days=window_days,
        )
        batter = add_rate_columns(
            batter,
            prefix=f"last{window_days}d",
            hits_col=f"last{window_days}d_hits",
            walks_col=f"last{window_days}d_walks",
            hbp_col=f"last{window_days}d_hbp",
            at_bats_col=f"last{window_days}d_at_bats",
            total_bases_col=f"last{window_days}d_total_bases",
            plate_appearances_col=f"last{window_days}d_plate_appearances",
            strikeouts_col=f"last{window_days}d_strikeouts",
            home_runs_col=f"last{window_days}d_home_runs",
        )

    keep_cols = [
        "s_no",
        "p_no",
        "batter_games_before",
        "season_ops",
        "season_obp",
        "season_slg",
        "season_bb_rate",
        "season_so_rate",
        "season_hr_rate",
        "last5_ops",
        "last5_obp",
        "last5_slg",
        "last5_bb_rate",
        "last5_so_rate",
        "last5_hr_rate",
        "last10_ops",
        "last10_obp",
        "last10_slg",
        "last10_bb_rate",
        "last10_so_rate",
        "last10_hr_rate",
        "last7d_ops",
        "last7d_obp",
        "last7d_slg",
        "last7d_bb_rate",
        "last7d_so_rate",
        "last7d_hr_rate",
        "last14d_ops",
        "last14d_obp",
        "last14d_slg",
        "last14d_bb_rate",
        "last14d_so_rate",
        "last14d_hr_rate",
    ]
    return batter[keep_cols].copy()


def build_lineup_group_features(
    games: pd.DataFrame,
    lineups: pd.DataFrame,
    batter_pre_game: pd.DataFrame,
) -> pd.DataFrame:
    lineup = lineups.copy()
    for col in ["s_no", "p_no", "t_code", "position", "battingOrder", "p_bat", "p_throw"]:
        if col in lineup.columns:
            lineup[col] = pd.to_numeric(lineup[col], errors="coerce")

    lineup = lineup.merge(
        games[["s_no", "homeTeam", "awayTeam"]],
        on="s_no",
        how="inner",
    )
    lineup["team_side"] = None
    lineup.loc[lineup["t_code"] == lineup["homeTeam"], "team_side"] = "home"
    lineup.loc[lineup["t_code"] == lineup["awayTeam"], "team_side"] = "away"
    lineup = lineup.dropna(subset=["team_side"]).copy()
    starter_rows = lineup[lineup["position"] == 1].copy()
    starter_throw = (
        starter_rows.groupby(["s_no", "team_side"])["p_throw"]
        .first()
        .unstack("team_side")
        .rename(
            columns={
                "home": "home_sp_throw_code",
                "away": "away_sp_throw_code",
            }
        )
        .reset_index()
    )

    lineup = lineup[
        lineup["battingOrder"].between(1, 9, inclusive="both") & (lineup["position"] != 1)
    ].copy()
    lineup["slot_group"] = pd.cut(
        lineup["battingOrder"],
        bins=[0, 3, 6, 9],
        labels=["123", "456", "789"],
    ).astype(str)
    lineup["lineup_group"] = lineup["slot_group"]
    full_group = lineup.copy()
    full_group["lineup_group"] = "all"
    lineup = pd.concat([lineup, full_group], ignore_index=True)
    for bat_code in [1, 2, 3]:
        lineup[f"bat_code{bat_code}_count"] = (lineup["p_bat"] == bat_code).astype(float)

    lineup = lineup.merge(
        batter_pre_game,
        on=["s_no", "p_no"],
        how="left",
    )

    agg_specs = {
        "batter_games_before": "mean",
        "season_ops": "mean",
        "season_obp": "mean",
        "season_slg": "mean",
        "season_bb_rate": "mean",
        "season_so_rate": "mean",
        "season_hr_rate": "mean",
        "last5_ops": "mean",
        "last5_obp": "mean",
        "last5_slg": "mean",
        "last5_bb_rate": "mean",
        "last5_so_rate": "mean",
        "last5_hr_rate": "mean",
        "last10_ops": "mean",
        "last10_obp": "mean",
        "last10_slg": "mean",
        "last10_bb_rate": "mean",
        "last10_so_rate": "mean",
        "last10_hr_rate": "mean",
        "last7d_ops": "mean",
        "last7d_obp": "mean",
        "last7d_slg": "mean",
        "last7d_bb_rate": "mean",
        "last7d_so_rate": "mean",
        "last7d_hr_rate": "mean",
        "last14d_ops": "mean",
        "last14d_obp": "mean",
        "last14d_slg": "mean",
        "last14d_bb_rate": "mean",
        "last14d_so_rate": "mean",
        "last14d_hr_rate": "mean",
        "bat_code1_count": "sum",
        "bat_code2_count": "sum",
        "bat_code3_count": "sum",
        "p_no": "count",
    }
    grouped = (
        lineup.groupby(["s_no", "team_side", "lineup_group"])
        .agg(agg_specs)
        .rename(columns={"p_no": "group_batter_count"})
        .reset_index()
    )
    for bat_code in [1, 2, 3]:
        grouped[f"bat_code{bat_code}_share"] = safe_divide(
            grouped[f"bat_code{bat_code}_count"],
            grouped["group_batter_count"],
        )

    grouped["prefix"] = grouped["team_side"] + "_lineup_" + grouped["lineup_group"] + "_"
    grouped = grouped.drop(columns=["team_side", "lineup_group"])

    wide_rows = []
    for s_no, game_group in grouped.groupby("s_no"):
        row = {"s_no": s_no}
        for _, item in game_group.iterrows():
            prefix = item["prefix"]
            for col in item.index:
                if col in {"s_no", "prefix"}:
                    continue
                row[f"{prefix}{col}"] = item[col]
        wide_rows.append(row)

    return starter_throw.merge(pd.DataFrame(wide_rows), on="s_no", how="outer")


def merge_side_features(
    games: pd.DataFrame,
    team_features: pd.DataFrame,
    pitcher_features: pd.DataFrame,
    bullpen_features: pd.DataFrame,
) -> pd.DataFrame:
    frame = games.copy()

    home_team = team_features.rename(
        columns={
            col: f"home_{col}" for col in team_features.columns if col not in {"s_no", "team_code"}
        }
    ).rename(columns={"team_code": "homeTeam"})
    away_team = team_features.rename(
        columns={
            col: f"away_{col}" for col in team_features.columns if col not in {"s_no", "team_code"}
        }
    ).rename(columns={"team_code": "awayTeam"})

    frame = frame.merge(home_team, on=["s_no", "homeTeam"], how="left")
    frame = frame.merge(away_team, on=["s_no", "awayTeam"], how="left")

    home_pitcher = pitcher_features.rename(
        columns={col: f"home_sp_{col}" for col in pitcher_features.columns if col not in {"s_no", "p_no"}}
    ).rename(columns={"p_no": "homeSP"})
    away_pitcher = pitcher_features.rename(
        columns={col: f"away_sp_{col}" for col in pitcher_features.columns if col not in {"s_no", "p_no"}}
    ).rename(columns={"p_no": "awaySP"})

    frame = frame.merge(home_pitcher, on=["s_no", "homeSP"], how="left")
    frame = frame.merge(away_pitcher, on=["s_no", "awaySP"], how="left")

    home_bullpen = bullpen_features.rename(
        columns={
            col: f"home_{col}" for col in bullpen_features.columns if col not in {"s_no", "team_code"}
        }
    ).rename(columns={"team_code": "homeTeam"})
    away_bullpen = bullpen_features.rename(
        columns={
            col: f"away_{col}" for col in bullpen_features.columns if col not in {"s_no", "team_code"}
        }
    ).rename(columns={"team_code": "awayTeam"})

    frame = frame.merge(home_bullpen, on=["s_no", "homeTeam"], how="left")
    frame = frame.merge(away_bullpen, on=["s_no", "awayTeam"], how="left")

    return frame


def add_difference_columns(frame: pd.DataFrame) -> pd.DataFrame:
    diff_pairs = [
        ("home_team_games_before", "away_team_games_before"),
        ("home_season_win_pct_before", "away_season_win_pct_before"),
        ("home_season_runs_scored_avg_before", "away_season_runs_scored_avg_before"),
        ("home_season_runs_allowed_avg_before", "away_season_runs_allowed_avg_before"),
        ("home_win_last5", "away_win_last5"),
        ("home_runs_scored_last5", "away_runs_scored_last5"),
        ("home_runs_allowed_last5", "away_runs_allowed_last5"),
        ("home_win_last10", "away_win_last10"),
        ("home_runs_scored_last10", "away_runs_scored_last10"),
        ("home_runs_allowed_last10", "away_runs_allowed_last10"),
        ("home_sp_season_era", "away_sp_season_era"),
        ("home_sp_season_whip", "away_sp_season_whip"),
        ("home_sp_season_k9", "away_sp_season_k9"),
        ("home_sp_season_bb9", "away_sp_season_bb9"),
        ("home_sp_season_hr9", "away_sp_season_hr9"),
        ("home_sp_season_ops", "away_sp_season_ops"),
        ("home_sp_last3_era", "away_sp_last3_era"),
        ("home_sp_last3_whip", "away_sp_last3_whip"),
        ("home_sp_last3_k9", "away_sp_last3_k9"),
        ("home_sp_last3_bb9", "away_sp_last3_bb9"),
        ("home_sp_last3_hr9", "away_sp_last3_hr9"),
        ("home_sp_last3_ops", "away_sp_last3_ops"),
        ("home_sp_last5_era", "away_sp_last5_era"),
        ("home_sp_last5_whip", "away_sp_last5_whip"),
        ("home_sp_last5_k9", "away_sp_last5_k9"),
        ("home_sp_last5_bb9", "away_sp_last5_bb9"),
        ("home_sp_last5_hr9", "away_sp_last5_hr9"),
        ("home_sp_last5_ops", "away_sp_last5_ops"),
        ("home_sp_last14d_era", "away_sp_last14d_era"),
        ("home_sp_last14d_whip", "away_sp_last14d_whip"),
        ("home_sp_last14d_k9", "away_sp_last14d_k9"),
        ("home_sp_last14d_bb9", "away_sp_last14d_bb9"),
        ("home_sp_last14d_hr9", "away_sp_last14d_hr9"),
        ("home_sp_last14d_ops", "away_sp_last14d_ops"),
        ("home_sp_rest_days", "away_sp_rest_days"),
        ("home_bullpen_games_before", "away_bullpen_games_before"),
        ("home_bullpen_season_era", "away_bullpen_season_era"),
        ("home_bullpen_season_whip", "away_bullpen_season_whip"),
        ("home_bullpen_season_k9", "away_bullpen_season_k9"),
        ("home_bullpen_season_bb9", "away_bullpen_season_bb9"),
        ("home_bullpen_season_hr9", "away_bullpen_season_hr9"),
        ("home_bullpen_season_ops", "away_bullpen_season_ops"),
        ("home_bullpen_season_np_per_game", "away_bullpen_season_np_per_game"),
        ("home_bullpen_season_appearances_per_game", "away_bullpen_season_appearances_per_game"),
        ("home_bullpen_season_pitchers_used_per_game", "away_bullpen_season_pitchers_used_per_game"),
        ("home_last1d_outs", "away_last1d_outs"),
        ("home_last1d_np", "away_last1d_np"),
        ("home_last1d_appearances", "away_last1d_appearances"),
        ("home_last1d_pitchers_used", "away_last1d_pitchers_used"),
        ("home_last3d_outs", "away_last3d_outs"),
        ("home_last3d_np", "away_last3d_np"),
        ("home_last3d_appearances", "away_last3d_appearances"),
        ("home_last3d_pitchers_used", "away_last3d_pitchers_used"),
        ("home_bullpen_last3d_era", "away_bullpen_last3d_era"),
        ("home_bullpen_last3d_whip", "away_bullpen_last3d_whip"),
        ("home_bullpen_last3d_k9", "away_bullpen_last3d_k9"),
        ("home_bullpen_last3d_bb9", "away_bullpen_last3d_bb9"),
        ("home_bullpen_last3d_hr9", "away_bullpen_last3d_hr9"),
        ("home_bullpen_last3d_ops", "away_bullpen_last3d_ops"),
        ("home_last7d_outs", "away_last7d_outs"),
        ("home_last7d_np", "away_last7d_np"),
        ("home_last7d_appearances", "away_last7d_appearances"),
        ("home_last7d_pitchers_used", "away_last7d_pitchers_used"),
        ("home_bullpen_last7d_era", "away_bullpen_last7d_era"),
        ("home_bullpen_last7d_whip", "away_bullpen_last7d_whip"),
        ("home_bullpen_last7d_k9", "away_bullpen_last7d_k9"),
        ("home_bullpen_last7d_bb9", "away_bullpen_last7d_bb9"),
        ("home_bullpen_last7d_hr9", "away_bullpen_last7d_hr9"),
        ("home_bullpen_last7d_ops", "away_bullpen_last7d_ops"),
    ]

    lineup_metric_suffixes = [
        "group_batter_count",
        "batter_games_before",
        "bat_code1_count",
        "bat_code2_count",
        "bat_code3_count",
        "bat_code1_share",
        "bat_code2_share",
        "bat_code3_share",
        "season_ops",
        "season_obp",
        "season_slg",
        "season_bb_rate",
        "season_so_rate",
        "season_hr_rate",
        "last5_ops",
        "last5_obp",
        "last5_slg",
        "last5_bb_rate",
        "last5_so_rate",
        "last5_hr_rate",
        "last10_ops",
        "last10_obp",
        "last10_slg",
        "last10_bb_rate",
        "last10_so_rate",
        "last10_hr_rate",
        "last7d_ops",
        "last7d_obp",
        "last7d_slg",
        "last7d_bb_rate",
        "last7d_so_rate",
        "last7d_hr_rate",
        "last14d_ops",
        "last14d_obp",
        "last14d_slg",
        "last14d_bb_rate",
        "last14d_so_rate",
        "last14d_hr_rate",
    ]
    for slot_group in ["all", "123", "456", "789"]:
        for metric in lineup_metric_suffixes:
            diff_pairs.append(
                (
                    f"home_lineup_{slot_group}_{metric}",
                    f"away_lineup_{slot_group}_{metric}",
                )
            )

    for home_col, away_col in diff_pairs:
        if home_col in frame.columns and away_col in frame.columns:
            frame[f"diff__{home_col[5:]}"] = frame[home_col] - frame[away_col]

    return frame


def main() -> None:
    games = build_regular_games(DATA_DIR)
    team_features = build_team_features(games)
    pitcher_features = build_pitcher_pre_game_features(DATA_DIR)
    bullpen_features = build_bullpen_features(games, DATA_DIR)
    batter_features = build_batter_pre_game_features(DATA_DIR)
    lineups = pd.read_csv(DATA_DIR / "raw_lineups.csv", encoding="utf-8-sig")
    lineup_features = build_lineup_group_features(games, lineups, batter_features)

    training = merge_side_features(games, team_features, pitcher_features, bullpen_features)
    training = training.merge(lineup_features, on="s_no", how="left")
    training = add_difference_columns(training)
    training["feature_version"] = "v3"

    output_path = DATA_DIR / "training_base.csv"
    training.to_csv(output_path, index=False, encoding="utf-8-sig")

    summary = {
        "rows": len(training),
        "columns": len(training.columns),
        "regular_season_games": int((training["leagueType"] == 10100).sum()),
        "completed_labels": int(training["home_win"].notna().sum()),
    }
    print(summary)
    print(f"saved_to={output_path}")


if __name__ == "__main__":
    main()
