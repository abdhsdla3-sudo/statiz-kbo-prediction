from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


CONDITION_CONTEXT_SPECS = [
    ("homeaway", "is_home"),
    ("venue", "s_code"),
    ("weather", "weather_key"),
    ("weekday", "dayofweek"),
    ("start_bucket", "start_time_bucket"),
]
CONDITION_PERFORMANCE_STATS = [
    "games_before",
    "win_pct_before",
    "runs_scored_avg_before",
    "runs_allowed_avg_before",
]
CONDITION_PERFORMANCE_COLS = [
    f"{prefix}_{stat}"
    for prefix, _ in CONDITION_CONTEXT_SPECS
    for stat in CONDITION_PERFORMANCE_STATS
]
GAME_DURATION_FEATURE_COLS = [
    "prev_game_duration_minutes",
    "prev_game_extra_innings",
    "recent3_games_weighted_duration_minutes",
    "recent3_games_extra_innings_share",
]
BATTER_PREV_SEASON_FEATURE_COLS = [
    "prev_season_wrcplus",
    "prev_season_war",
    "prev_season_waroff",
    "prev_season_wardef",
    "prev_season_woba",
    "prev_season_babip",
    "prev_season_bbk",
    "prev_season_ops",
    "prev_season_obp",
    "prev_season_slg",
]
PITCHER_PREV_SEASON_FEATURE_COLS = [
    "prev_season_war",
    "prev_season_fip",
    "prev_season_k9",
    "prev_season_bb9",
    "prev_season_kbb",
    "prev_season_hr9",
    "prev_season_era",
    "prev_season_whip",
    "prev_season_ops",
    "prev_season_qs",
]
BATTER_SITUATION_FEATURE_COLS = [
    f"prev_sit_{context}_{metric}"
    for context in ["homeaway", "stadium", "vsteam"]
    for metric in ["pa", "ops", "obp", "slg", "bb_rate", "so_rate", "hr_rate"]
]
BATTER_LAST_PA_WINDOW = 25
BATTER_LAST_PA_FEATURE_COLS = [
    f"last{BATTER_LAST_PA_WINDOW}pa_plate_appearances",
    f"last{BATTER_LAST_PA_WINDOW}pa_at_bats",
    f"last{BATTER_LAST_PA_WINDOW}pa_avg",
    f"last{BATTER_LAST_PA_WINDOW}pa_obp",
    f"last{BATTER_LAST_PA_WINDOW}pa_slg",
    f"last{BATTER_LAST_PA_WINDOW}pa_ops",
    f"last{BATTER_LAST_PA_WINDOW}pa_bb_rate",
    f"last{BATTER_LAST_PA_WINDOW}pa_so_rate",
    f"last{BATTER_LAST_PA_WINDOW}pa_hr_rate",
    f"last{BATTER_LAST_PA_WINDOW}pa_iso",
    f"last{BATTER_LAST_PA_WINDOW}pa_babip",
    f"last{BATTER_LAST_PA_WINDOW}pa_ops_minus_season_ops",
]
PITCHER_SITUATION_FEATURE_COLS = [
    f"prev_sit_{context}_{metric}"
    for context in ["homeaway", "stadium", "vsteam"]
    for metric in ["tbf", "era", "whip", "k9", "bb9", "hr9", "ops"]
]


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


def weighted_recent_average(values: np.ndarray, weights: np.ndarray) -> float:
    values = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    active_weights = weights[-len(values) :]
    valid = ~np.isnan(values)
    if not valid.any():
        return np.nan
    return float(np.average(values[valid], weights=active_weights[valid]))


def max_consecutive_losses(values: pd.Series) -> float:
    streak = 0
    best = 0
    for value in pd.to_numeric(values, errors="coerce"):
        if pd.isna(value):
            continue
        if value == 0:
            streak += 1
            best = max(best, streak)
        else:
            streak = 0
    return float(best)


def add_team_flow_features(team_games: pd.DataFrame) -> pd.DataFrame:
    output = team_games.copy()
    output["game_date"] = pd.to_datetime(output["game_date"], errors="coerce")
    flow_cols = [
        "current_win_streak_before",
        "current_loss_streak_before",
        "win_count_last14d",
        "loss_count_last14d",
        "win_pct_last14d",
        "max_loss_streak_last14d",
        "loss_pressure_last14d",
        "run_diff_avg_last14d",
    ]
    for col in flow_cols:
        output[col] = np.nan

    for _, group in output.groupby(["year", "team_code"], sort=False):
        group = group.sort_values(["game_date", "s_no"])
        history_wins: list[float] = []
        for idx, row in group.iterrows():
            current_date = pd.Timestamp(row["game_date"])
            prior = group.loc[
                (group["game_date"] < current_date)
                | ((group["game_date"] == current_date) & (group["s_no"] < row["s_no"]))
            ]

            win_streak = 0
            loss_streak = 0
            for value in reversed(history_wins):
                if pd.isna(value):
                    continue
                if value == 1:
                    if loss_streak:
                        break
                    win_streak += 1
                else:
                    if win_streak:
                        break
                    loss_streak += 1

            recent = prior.loc[prior["game_date"] >= current_date - pd.Timedelta(days=14)].copy()
            output.at[idx, "current_win_streak_before"] = win_streak
            output.at[idx, "current_loss_streak_before"] = loss_streak
            if not recent.empty:
                recent_wins = pd.to_numeric(recent["win"], errors="coerce")
                losses = 1 - recent_wins
                days_ago = (current_date - pd.to_datetime(recent["game_date"])).dt.days.clip(lower=1)
                weights = np.power(0.5, days_ago.to_numpy(dtype=float) / 7.0)
                valid_losses = losses.notna().to_numpy()
                output.at[idx, "win_count_last14d"] = float(recent_wins.sum())
                output.at[idx, "loss_count_last14d"] = float(losses.sum())
                output.at[idx, "win_pct_last14d"] = float(recent_wins.mean())
                output.at[idx, "max_loss_streak_last14d"] = max_consecutive_losses(recent["win"])
                if valid_losses.any():
                    output.at[idx, "loss_pressure_last14d"] = float(
                        np.average(losses[valid_losses].to_numpy(dtype=float), weights=weights[valid_losses])
                    )
                run_diff = pd.to_numeric(recent["runs_scored"], errors="coerce") - pd.to_numeric(
                    recent["runs_allowed"], errors="coerce"
                )
                output.at[idx, "run_diff_avg_last14d"] = float(run_diff.mean()) if run_diff.notna().any() else np.nan

            history_wins.append(row["win"])

    return output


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


def add_babip_columns(
    df: pd.DataFrame,
    prefix: str,
    hits_col: str,
    home_runs_col: str,
    at_bats_col: str,
    strikeouts_col: str,
    sacrifice_flies_col: str,
) -> pd.DataFrame:
    df[f"{prefix}_iso"] = df[f"{prefix}_slg"] - df[f"{prefix}_avg"]
    df[f"{prefix}_babip"] = safe_divide(
        df[hits_col] - df[home_runs_col],
        df[at_bats_col] - df[strikeouts_col] - df[home_runs_col] + df[sacrifice_flies_col],
    )
    return df


def add_plate_appearance_window_sum_columns(
    df: pd.DataFrame,
    group_keys: list[str],
    source_to_suffix: dict[str, str],
    window_pa: int,
    prefix: str,
) -> pd.DataFrame:
    output_cols = [f"{prefix}_{suffix}" for suffix in source_to_suffix.values()]
    for col in output_cols:
        df[col] = np.nan

    sort_cols = ["game_date"]
    if "s_no" in df.columns:
        sort_cols.append("s_no")

    for _, group_index in df.groupby(group_keys, sort=False).indices.items():
        group = df.loc[group_index].sort_values(sort_cols).copy()
        source_values = {
            source_col: pd.to_numeric(group[source_col], errors="coerce").fillna(0.0).to_numpy()
            for source_col in source_to_suffix
        }
        pa_values = source_values.get("PA")
        if pa_values is None:
            continue

        sorted_positions = group.index.to_numpy()
        for pos, original_index in enumerate(sorted_positions):
            selected_positions = []
            pa_total = 0.0
            cursor = pos - 1
            while cursor >= 0 and (pa_total < window_pa or not selected_positions):
                selected_positions.append(cursor)
                pa_total += max(float(pa_values[cursor]), 0.0)
                cursor -= 1

            if not selected_positions:
                continue

            for source_col, suffix in source_to_suffix.items():
                df.at[original_index, f"{prefix}_{suffix}"] = source_values[source_col][selected_positions].sum()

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


def parse_start_hour(series: pd.Series) -> pd.Series:
    times = pd.to_datetime(series, format="%H:%M:%S", errors="coerce")
    return times.dt.hour + times.dt.minute / 60.0


def parse_clock_minutes(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    parsed = pd.to_datetime(text, format="%H:%M:%S", errors="coerce")
    fallback = pd.to_datetime(text, format="%H:%M", errors="coerce")
    full_datetime = pd.to_datetime(text, errors="coerce")
    parsed = parsed.fillna(fallback).fillna(full_datetime)
    return parsed.dt.hour * 60.0 + parsed.dt.minute + parsed.dt.second / 60.0


def load_boxscore_game_features(data_dir: Path) -> pd.DataFrame:
    path = data_dir / "raw_boxscores.csv"
    if not path.exists():
        return pd.DataFrame(columns=["s_no", "box_start_time", "box_end_time", "game_duration_minutes", "is_extra_innings"])

    box = pd.read_csv(path, encoding="utf-8-sig")
    if box.empty:
        return pd.DataFrame(columns=["s_no", "box_start_time", "box_end_time", "game_duration_minutes", "is_extra_innings"])

    if "source_s_no" in box.columns:
        box["s_no"] = pd.to_numeric(box["source_s_no"], errors="coerce")
    else:
        box["s_no"] = pd.to_numeric(box.get("s_no"), errors="coerce")
    box = box.dropna(subset=["s_no"]).copy()
    box["s_no"] = box["s_no"].astype(int)

    start_col = "startTime" if "startTime" in box.columns else "hm"
    end_col = "endTime" if "endTime" in box.columns else None
    box["box_start_time"] = box[start_col] if start_col in box.columns else pd.NA
    box["box_end_time"] = box[end_col] if end_col in box.columns else pd.NA

    start_minutes = parse_clock_minutes(box["box_start_time"])
    end_minutes = parse_clock_minutes(box["box_end_time"])
    duration = end_minutes - start_minutes
    duration = duration.where(duration >= 0, duration + 24 * 60)
    duration = duration.where(duration.between(60, 600), np.nan)
    box["game_duration_minutes"] = duration
    if "is_extra_innings" in box.columns:
        box["is_extra_innings"] = pd.to_numeric(box["is_extra_innings"], errors="coerce")
    elif "scoreboard_max_inning" in box.columns:
        box["is_extra_innings"] = (pd.to_numeric(box["scoreboard_max_inning"], errors="coerce") > 9).astype("float64")
    else:
        box["is_extra_innings"] = np.nan

    return (
        box.sort_values("s_no")
        .drop_duplicates("s_no", keep="last")[["s_no", "box_start_time", "box_end_time", "game_duration_minutes", "is_extra_innings"]]
        .copy()
    )


def add_condition_context_columns(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()

    if "game_date" in output.columns:
        output["game_date"] = pd.to_datetime(output["game_date"], errors="coerce")
        output["dayofweek"] = output["game_date"].dt.dayofweek.astype("float64")
    elif "dayofweek" not in output.columns:
        output["dayofweek"] = np.nan

    if "hm" in output.columns:
        output["game_start_hour"] = parse_start_hour(output["hm"])
    elif "game_start_hour" not in output.columns:
        output["game_start_hour"] = np.nan

    start_hour = pd.to_numeric(output["game_start_hour"], errors="coerce")
    output["start_time_bucket"] = np.select(
        [
            start_hour < 17.0,
            start_hour.between(17.0, 18.499999, inclusive="both"),
            start_hour >= 18.5,
        ],
        [1.0, 2.0, 3.0],
        default=np.nan,
    )

    if "weather" in output.columns:
        output["weather_key"] = (
            output["weather"]
            .astype("string")
            .str.strip()
            .replace({"": pd.NA})
            .fillna("unknown")
        )
    elif "weather_key" not in output.columns:
        output["weather_key"] = "unknown"

    return output


def add_condition_performance_features(team_games: pd.DataFrame) -> pd.DataFrame:
    output = add_condition_context_columns(team_games)

    for prefix, context_col in CONDITION_CONTEXT_SPECS:
        for stat in CONDITION_PERFORMANCE_STATS:
            output[f"{prefix}_{stat}"] = np.nan

        if context_col not in output.columns:
            continue

        group_keys = ["year", "team_code", context_col]
        output[f"{prefix}_games_before"] = output.groupby(group_keys, dropna=False).cumcount()
        for col in ["win", "runs_scored", "runs_allowed"]:
            cumulative = output.groupby(group_keys, dropna=False)[col].cumsum() - output[col]
            output[f"{prefix}_cum_{col}"] = cumulative

        output[f"{prefix}_win_pct_before"] = safe_divide(
            output[f"{prefix}_cum_win"], output[f"{prefix}_games_before"]
        )
        output[f"{prefix}_runs_scored_avg_before"] = safe_divide(
            output[f"{prefix}_cum_runs_scored"], output[f"{prefix}_games_before"]
        )
        output[f"{prefix}_runs_allowed_avg_before"] = safe_divide(
            output[f"{prefix}_cum_runs_allowed"], output[f"{prefix}_games_before"]
        )

    return output


def summarize_condition_performance(
    history: pd.DataFrame,
    target_context: dict[str, object],
) -> dict[str, float]:
    result: dict[str, float] = {}
    for prefix, context_col in CONDITION_CONTEXT_SPECS:
        result[f"{prefix}_games_before"] = 0.0
        result[f"{prefix}_win_pct_before"] = np.nan
        result[f"{prefix}_runs_scored_avg_before"] = np.nan
        result[f"{prefix}_runs_allowed_avg_before"] = np.nan

        if history.empty or context_col not in history.columns:
            continue

        target_value = target_context.get(context_col, np.nan)
        if pd.isna(target_value):
            condition_history = history.loc[history[context_col].isna()].copy()
        else:
            condition_history = history.loc[history[context_col] == target_value].copy()

        result[f"{prefix}_games_before"] = float(len(condition_history))
        if condition_history.empty:
            continue

        result[f"{prefix}_win_pct_before"] = condition_history["win"].mean()
        result[f"{prefix}_runs_scored_avg_before"] = condition_history["runs_scored"].mean()
        result[f"{prefix}_runs_allowed_avg_before"] = condition_history["runs_allowed"].mean()

    return result


def add_doubleheader_context(games: pd.DataFrame) -> pd.DataFrame:
    output = games.copy()
    if output.empty:
        output["doubleheader_game_number"] = pd.Series(dtype="float64")
        output["is_doubleheader_game_2"] = pd.Series(dtype="float64")
        return output

    output["game_date"] = pd.to_datetime(output["game_date"], errors="coerce")
    home = pd.to_numeric(output["homeTeam"], errors="coerce").astype("Int64").astype(str)
    away = pd.to_numeric(output["awayTeam"], errors="coerce").astype("Int64").astype(str)
    output["dh_pair_key"] = np.where(home <= away, home + "_" + away, away + "_" + home)
    output = output.sort_values(["game_date", "dh_pair_key", "start_datetime", "s_no"]).copy()
    group_keys = ["game_date", "dh_pair_key"]
    group_size = output.groupby(group_keys, dropna=False)["s_no"].transform("size")
    game_number = output.groupby(group_keys, dropna=False).cumcount() + 1
    output["doubleheader_game_number"] = np.where(group_size > 1, game_number, 1).astype("float64")
    output["is_doubleheader_game_2"] = ((group_size > 1) & (game_number >= 2)).astype("float64")
    return output.drop(columns=["dh_pair_key"])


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
    boxscore_features = load_boxscore_game_features(data_dir)
    if not boxscore_features.empty:
        regular = regular.merge(boxscore_features, on="s_no", how="left")
    regular = add_doubleheader_context(regular)
    regular.loc[regular["is_doubleheader_game_2"] == 1, "home_win"] = np.nan
    return regular


def _series_half_from_dayofweek(dayofweek: pd.Series) -> pd.Series:
    first_half = dayofweek.isin([1, 2, 3])
    second_half = dayofweek.isin([4, 5, 6])
    return np.select([first_half, second_half], [1.0, 2.0], default=np.nan)


def _series_slot_from_dayofweek(dayofweek: pd.Series) -> pd.Series:
    mapping = {1: 1.0, 2: 2.0, 3: 3.0, 4: 1.0, 5: 2.0, 6: 3.0}
    return dayofweek.map(mapping).astype("float64")


def add_series_context(games: pd.DataFrame) -> pd.DataFrame:
    """Add KBO-style three-game series context without using future results."""
    output = games.copy()
    if output.empty:
        return output

    output["game_date"] = pd.to_datetime(output["game_date"], errors="coerce")
    output = output.sort_values(["game_date", "s_no"]).copy()
    home = pd.to_numeric(output["homeTeam"], errors="coerce").astype("Int64").astype(str)
    away = pd.to_numeric(output["awayTeam"], errors="coerce").astype("Int64").astype(str)
    output["same_venue_pair_key"] = home + "_" + away
    output["matchup_pair_key"] = np.where(home <= away, home + "_" + away, away + "_" + home)

    dayofweek = output["game_date"].dt.dayofweek
    output["series_week_half"] = _series_half_from_dayofweek(dayofweek)
    output["series_week_slot"] = _series_slot_from_dayofweek(dayofweek)
    output["is_monday_game"] = (dayofweek == 0).astype("float64")

    output["series_game_number"] = np.nan
    output["series_elapsed_games"] = np.nan
    output["days_since_series_previous_game"] = np.nan
    output["is_series_opener"] = np.nan
    output["is_series_game_2"] = np.nan
    output["is_series_game_3plus"] = np.nan
    output["same_venue_pair_games_last7d"] = np.nan
    output["same_opponent_games_last7d"] = np.nan

    for _, group_positions in output.groupby("same_venue_pair_key", sort=False).indices.items():
        group = output.iloc[group_positions].sort_values(["game_date", "s_no"]).copy()
        dates = group["game_date"]
        previous_dates = dates.shift(1)
        day_gap = (dates - previous_dates).dt.days
        new_series = previous_dates.isna() | (day_gap > 3)
        segment_id = new_series.cumsum()
        series_game_number = group.groupby(segment_id).cumcount() + 1
        output.loc[group.index, "series_game_number"] = series_game_number.astype(float)
        output.loc[group.index, "series_elapsed_games"] = (series_game_number - 1).astype(float)
        output.loc[group.index, "days_since_series_previous_game"] = day_gap.astype(float)
        output.loc[group.index, "is_series_opener"] = (series_game_number == 1).astype(float)
        output.loc[group.index, "is_series_game_2"] = (series_game_number == 2).astype(float)
        output.loc[group.index, "is_series_game_3plus"] = (series_game_number >= 3).astype(float)

        date_values = dates.to_numpy(dtype="datetime64[ns]").astype("int64")
        start_positions = np.searchsorted(date_values, date_values - pd.Timedelta(days=7).value, side="left")
        counts = np.arange(len(group), dtype=float) - start_positions
        output.loc[group.index, "same_venue_pair_games_last7d"] = counts

    for _, group_positions in output.groupby("matchup_pair_key", sort=False).indices.items():
        group = output.iloc[group_positions].sort_values(["game_date", "s_no"]).copy()
        date_values = group["game_date"].to_numpy(dtype="datetime64[ns]").astype("int64")
        start_positions = np.searchsorted(date_values, date_values - pd.Timedelta(days=7).value, side="left")
        counts = np.arange(len(group), dtype=float) - start_positions
        output.loc[group.index, "same_opponent_games_last7d"] = counts

    output["series_game_number_capped"] = pd.to_numeric(
        output["series_game_number"], errors="coerce"
    ).clip(upper=3)
    return output.drop(columns=["same_venue_pair_key", "matchup_pair_key"])


def build_team_features(games: pd.DataFrame) -> pd.DataFrame:
    context_cols = [
        col
        for col in ["weather", "s_code", "hm", "game_duration_minutes", "is_extra_innings"]
        if col in games.columns
    ]
    away = games[
        ["s_no", "year", "game_date", "awayTeam", "awayScore", "homeScore"] + context_cols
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
        ["s_no", "year", "game_date", "homeTeam", "homeScore", "awayScore"] + context_cols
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
    team_games = add_condition_context_columns(team_games)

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
    team_games = add_team_flow_features(team_games)

    for col in ["game_duration_minutes", "is_extra_innings"]:
        if col not in team_games.columns:
            team_games[col] = np.nan
    team_games["prev_game_duration_minutes"] = team_games.groupby(group_keys)["game_duration_minutes"].shift(1)
    team_games["prev_game_extra_innings"] = team_games.groupby(group_keys)["is_extra_innings"].shift(1)

    duration_weights = np.array([0.2, 0.3, 0.5])

    def weighted_last3(series: pd.Series) -> pd.Series:
        shifted = pd.to_numeric(series, errors="coerce").shift(1)
        return shifted.rolling(3, min_periods=1).apply(
            lambda values: weighted_recent_average(values, duration_weights),
            raw=True,
        )

    team_games["recent3_games_weighted_duration_minutes"] = (
        team_games.groupby(group_keys)["game_duration_minutes"].transform(weighted_last3)
    )
    team_games["recent3_games_extra_innings_share"] = (
        team_games.groupby(group_keys)["is_extra_innings"].transform(weighted_last3)
    )

    team_games = add_condition_performance_features(team_games)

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
        "current_win_streak_before",
        "current_loss_streak_before",
        "win_count_last14d",
        "loss_count_last14d",
        "win_pct_last14d",
        "max_loss_streak_last14d",
        "loss_pressure_last14d",
        "run_diff_avg_last14d",
    ] + GAME_DURATION_FEATURE_COLS + CONDITION_PERFORMANCE_COLS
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


def load_player_previous_season_features(
    data_dir: Path,
    source_kind: str,
    feature_cols: list[str],
    rename_map: dict[str, str],
) -> pd.DataFrame:
    file_name = f"raw_player_season_{source_kind}.csv"
    path = data_dir / file_name
    if not path.exists():
        return pd.DataFrame(columns=["p_no", "target_year"] + feature_cols)

    season = pd.read_csv(path, encoding="utf-8-sig")
    if season.empty:
        return pd.DataFrame(columns=["p_no", "target_year"] + feature_cols)

    if "p_no" not in season.columns and "source_p_no" in season.columns:
        season["p_no"] = season["source_p_no"]
    for col in ["p_no", "year"] + list(rename_map.keys()):
        if col in season.columns:
            season[col] = pd.to_numeric(season[col], errors="coerce")
    if {"p_no", "year"}.issubset(season.columns) and season["year"].isna().any():
        section_key = "season_section" if "season_section" in season.columns else None
        group_keys = ["p_no"] + ([section_key] if section_key else [])
        known_years_by_player = {
            p_no: sorted(player_rows["year"].dropna().astype(int).unique())
            for p_no, player_rows in season.dropna(subset=["p_no"]).groupby("p_no", sort=False)
        }
        for keys, section_rows in season.dropna(subset=["p_no"]).groupby(group_keys, sort=False):
            p_no = keys[0] if isinstance(keys, tuple) else keys
            known_years = known_years_by_player.get(p_no, [])
            if not known_years:
                continue
            missing_indexes = section_rows.index[section_rows["year"].isna()]
            fill_count = min(len(missing_indexes), len(known_years))
            if fill_count:
                season.loc[missing_indexes[:fill_count], "year"] = known_years[:fill_count]
    season = season.dropna(subset=["p_no", "year"]).copy()
    season["p_no"] = season["p_no"].astype(int)
    season["target_year"] = season["year"].astype(int) + 1

    selected = ["p_no", "target_year"] + [col for col in rename_map if col in season.columns]
    output = season[selected].rename(columns=rename_map).copy()
    for col in feature_cols:
        if col not in output.columns:
            output[col] = np.nan

    def last_valid_value(series: pd.Series) -> float:
        valid = series.dropna()
        if valid.empty:
            return np.nan
        return valid.iloc[-1]

    output = (
        output[["p_no", "target_year"] + feature_cols]
        .groupby(["p_no", "target_year"], as_index=False)
        .agg({col: last_valid_value for col in feature_cols})
    )
    return output[["p_no", "target_year"] + feature_cols].copy()


def load_player_previous_situation_features(data_dir: Path, source_kind: str) -> pd.DataFrame:
    file_name = f"raw_player_situation_{source_kind}.csv"
    path = data_dir / file_name
    base_cols = ["p_no", "target_year", "situation_path"]
    metric_cols = BATTER_SITUATION_FEATURE_COLS if source_kind == "batter" else PITCHER_SITUATION_FEATURE_COLS
    generic_cols = sorted({col.replace("prev_sit_homeaway_", "prev_sit_").replace("prev_sit_stadium_", "prev_sit_").replace("prev_sit_vsteam_", "prev_sit_") for col in metric_cols})
    if not path.exists():
        return pd.DataFrame(columns=base_cols + generic_cols)

    situation = pd.read_csv(path, encoding="utf-8-sig")
    if situation.empty:
        return pd.DataFrame(columns=base_cols + generic_cols)

    if "p_no" not in situation.columns and "source_p_no" in situation.columns:
        situation["p_no"] = situation["source_p_no"]
    for col in [
        "p_no",
        "source_year",
        "PA",
        "AB",
        "H",
        "TB",
        "BB",
        "HP",
        "SO",
        "HR",
        "TBF",
        "ER",
        "IP",
    ]:
        if col in situation.columns:
            situation[col] = pd.to_numeric(situation[col], errors="coerce")

    if "source_year" not in situation.columns or "situation_path" not in situation.columns:
        return pd.DataFrame(columns=base_cols + generic_cols)

    situation = situation.dropna(subset=["p_no", "source_year", "situation_path"]).copy()
    situation["p_no"] = situation["p_no"].astype(int)
    situation["target_year"] = situation["source_year"].astype(int) + 1
    situation["situation_path"] = situation["situation_path"].astype("string")
    situation = situation[
        situation["situation_path"].str.startswith(("location.", "stadium.", "vsTeam."), na=False)
    ].copy()

    if source_kind == "batter":
        totals = pd.DataFrame(
            {
                "hits": situation.get("H", pd.Series(np.nan, index=situation.index)),
                "walks": situation.get("BB", pd.Series(np.nan, index=situation.index)),
                "hbp": situation.get("HP", pd.Series(np.nan, index=situation.index)),
                "at_bats": situation.get("AB", pd.Series(np.nan, index=situation.index)),
                "total_bases": situation.get("TB", pd.Series(np.nan, index=situation.index)),
                "plate_appearances": situation.get("PA", pd.Series(np.nan, index=situation.index)),
                "strikeouts": situation.get("SO", pd.Series(np.nan, index=situation.index)),
                "home_runs": situation.get("HR", pd.Series(np.nan, index=situation.index)),
            },
            index=situation.index,
        )
        totals = add_rate_columns(
            totals,
            prefix="prev_sit",
            hits_col="hits",
            walks_col="walks",
            hbp_col="hbp",
            at_bats_col="at_bats",
            total_bases_col="total_bases",
            plate_appearances_col="plate_appearances",
            strikeouts_col="strikeouts",
            home_runs_col="home_runs",
        )
        situation["prev_sit_pa"] = totals["plate_appearances"]
        for metric in ["ops", "obp", "slg", "bb_rate", "so_rate", "hr_rate"]:
            situation[f"prev_sit_{metric}"] = totals[f"prev_sit_{metric}"]
        generic_cols = ["prev_sit_pa", "prev_sit_ops", "prev_sit_obp", "prev_sit_slg", "prev_sit_bb_rate", "prev_sit_so_rate", "prev_sit_hr_rate"]
    else:
        outs = ip_to_outs(situation.get("IP", pd.Series(np.nan, index=situation.index)))
        totals = pd.DataFrame(
            {
                "hits": situation.get("H", pd.Series(np.nan, index=situation.index)),
                "walks": situation.get("BB", pd.Series(np.nan, index=situation.index)),
                "hbp": situation.get("HP", pd.Series(np.nan, index=situation.index)),
                "at_bats": situation.get("AB", pd.Series(np.nan, index=situation.index)),
                "total_bases": situation.get("TB", pd.Series(np.nan, index=situation.index)),
                "batters_faced": situation.get("TBF", pd.Series(np.nan, index=situation.index)),
                "strikeouts": situation.get("SO", pd.Series(np.nan, index=situation.index)),
                "home_runs": situation.get("HR", pd.Series(np.nan, index=situation.index)),
                "earned_runs": situation.get("ER", pd.Series(np.nan, index=situation.index)),
                "outs": outs,
            },
            index=situation.index,
        )
        totals = add_rate_columns(
            totals,
            prefix="prev_sit",
            hits_col="hits",
            walks_col="walks",
            hbp_col="hbp",
            at_bats_col="at_bats",
            total_bases_col="total_bases",
            plate_appearances_col="batters_faced",
            strikeouts_col="strikeouts",
            home_runs_col="home_runs",
            earned_runs_col="earned_runs",
            outs_col="outs",
        )
        situation["prev_sit_tbf"] = totals["batters_faced"]
        for metric in ["era", "whip", "k9", "bb9", "hr9", "ops"]:
            situation[f"prev_sit_{metric}"] = totals[f"prev_sit_{metric}"]
        generic_cols = ["prev_sit_tbf", "prev_sit_era", "prev_sit_whip", "prev_sit_k9", "prev_sit_bb9", "prev_sit_hr9", "prev_sit_ops"]

    def last_valid_value(series: pd.Series) -> float:
        valid = series.dropna()
        if valid.empty:
            return np.nan
        return valid.iloc[-1]

    output = (
        situation[base_cols + generic_cols]
        .groupby(base_cols, as_index=False)
        .agg({col: last_valid_value for col in generic_cols})
    )
    return output[base_cols + generic_cols].copy()


def add_context_situation_features(
    frame: pd.DataFrame,
    situation_features: pd.DataFrame | None,
    metric_cols: list[str],
) -> pd.DataFrame:
    output = frame.copy()
    for col in metric_cols:
        if col not in output.columns:
            output[col] = np.nan
    if situation_features is None or situation_features.empty:
        return output

    generic_cols = [col for col in situation_features.columns if col.startswith("prev_sit_")]
    if not generic_cols:
        return output

    for context_name, path_col in [
        ("homeaway", "_sit_homeaway_path"),
        ("stadium", "_sit_stadium_path"),
        ("vsteam", "_sit_vsteam_path"),
    ]:
        if path_col not in output.columns:
            continue
        merge_cols = ["p_no", "target_year", path_col]
        temp = situation_features.rename(columns={"situation_path": path_col})
        output = output.merge(temp, on=merge_cols, how="left", suffixes=("", "_new"))
        for generic_col in generic_cols:
            context_col = generic_col.replace("prev_sit_", f"prev_sit_{context_name}_", 1)
            new_col = f"{generic_col}_new"
            source_col = new_col if new_col in output.columns else generic_col
            if source_col in output.columns:
                output[context_col] = output[source_col]
        output = output.drop(columns=[col for col in generic_cols + [f"{col}_new" for col in generic_cols] if col in output.columns], errors="ignore")

    return output


def build_pitcher_pre_game_features(
    data_dir: Path,
    games: pd.DataFrame | None = None,
    pitcher_situation: pd.DataFrame | None = None,
) -> pd.DataFrame:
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

    for window in [1, 3, 5]:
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

    pitcher["previous_game_date"] = pitcher.groupby(group_keys)["game_date"].shift(1)
    pitcher["rest_days"] = (pitcher["game_date"] - pitcher["previous_game_date"]).dt.days

    pitcher_prev_season = load_player_previous_season_features(
        data_dir,
        source_kind="pitcher",
        feature_cols=PITCHER_PREV_SEASON_FEATURE_COLS,
        rename_map={
            "WAR": "prev_season_war",
            "FIP": "prev_season_fip",
            "K9": "prev_season_k9",
            "BB9": "prev_season_bb9",
            "KBB": "prev_season_kbb",
            "HR9": "prev_season_hr9",
            "ERA": "prev_season_era",
            "WHIP": "prev_season_whip",
            "OPS": "prev_season_ops",
            "QS": "prev_season_qs",
        },
    )
    pitcher = pitcher.merge(
        pitcher_prev_season,
        left_on=["p_no", "source_year"],
        right_on=["p_no", "target_year"],
        how="left",
    ).drop(columns=["target_year"], errors="ignore")

    if games is not None:
        game_context = games[["s_no", "year", "s_code", "awayTeam", "homeTeam"]].rename(
            columns={"awayTeam": "game_awayTeam", "homeTeam": "game_homeTeam"}
        ).copy()
        pitcher = pitcher.merge(game_context, on="s_no", how="left")
        pitcher["target_year"] = pd.to_numeric(pitcher["year"], errors="coerce")
        pitcher["team_side"] = np.where(
            pd.to_numeric(pitcher["t_code"], errors="coerce") == pd.to_numeric(pitcher["game_homeTeam"], errors="coerce"),
            "Home",
            np.where(
                pd.to_numeric(pitcher["t_code"], errors="coerce") == pd.to_numeric(pitcher["game_awayTeam"], errors="coerce"),
                "Away",
                pd.NA,
            ),
        )
        pitcher["opponent_team"] = np.where(
            pitcher["team_side"] == "Home",
            pitcher["game_awayTeam"],
            np.where(pitcher["team_side"] == "Away", pitcher["game_homeTeam"], np.nan),
        )
        pitcher["_sit_homeaway_path"] = "location." + pitcher["team_side"].astype("string")
        pitcher["_sit_stadium_path"] = "stadium." + pd.to_numeric(pitcher["s_code"], errors="coerce").astype("Int64").astype("string")
        pitcher["_sit_vsteam_path"] = "vsTeam." + pd.to_numeric(pitcher["opponent_team"], errors="coerce").astype("Int64").astype("string")
        pitcher = add_context_situation_features(pitcher, pitcher_situation, PITCHER_SITUATION_FEATURE_COLS)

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
        "last1_era",
        "last1_whip",
        "last1_k9",
        "last1_bb9",
        "last1_hr9",
        "last1_ops",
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
        "rest_days",
    ] + PITCHER_PREV_SEASON_FEATURE_COLS + PITCHER_SITUATION_FEATURE_COLS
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
        "SF": "sacrifice_flies",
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

    for window_days in [1, 3, 7, 14]:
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

    last_pa_prefix = f"last{BATTER_LAST_PA_WINDOW}pa"
    batter = add_plate_appearance_window_sum_columns(
        batter,
        group_keys=group_keys,
        source_to_suffix=cumulative_cols,
        window_pa=BATTER_LAST_PA_WINDOW,
        prefix=last_pa_prefix,
    )
    batter = add_rate_columns(
        batter,
        prefix=last_pa_prefix,
        hits_col=f"{last_pa_prefix}_hits",
        walks_col=f"{last_pa_prefix}_walks",
        hbp_col=f"{last_pa_prefix}_hbp",
        at_bats_col=f"{last_pa_prefix}_at_bats",
        total_bases_col=f"{last_pa_prefix}_total_bases",
        plate_appearances_col=f"{last_pa_prefix}_plate_appearances",
        strikeouts_col=f"{last_pa_prefix}_strikeouts",
        home_runs_col=f"{last_pa_prefix}_home_runs",
    )
    batter = add_babip_columns(
        batter,
        prefix=last_pa_prefix,
        hits_col=f"{last_pa_prefix}_hits",
        home_runs_col=f"{last_pa_prefix}_home_runs",
        at_bats_col=f"{last_pa_prefix}_at_bats",
        strikeouts_col=f"{last_pa_prefix}_strikeouts",
        sacrifice_flies_col=f"{last_pa_prefix}_sacrifice_flies",
    )
    batter[f"{last_pa_prefix}_ops_minus_season_ops"] = (
        batter[f"{last_pa_prefix}_ops"] - batter["season_ops"]
    )

    batter_prev_season = load_player_previous_season_features(
        data_dir,
        source_kind="batter",
        feature_cols=BATTER_PREV_SEASON_FEATURE_COLS,
        rename_map={
            "wRCplus": "prev_season_wrcplus",
            "WAR": "prev_season_war",
            "WAROff": "prev_season_waroff",
            "WARDef": "prev_season_wardef",
            "wOBA": "prev_season_woba",
            "BABIP": "prev_season_babip",
            "BBK": "prev_season_bbk",
            "OPS": "prev_season_ops",
            "OBP": "prev_season_obp",
            "SLG": "prev_season_slg",
        },
    )
    batter = batter.merge(
        batter_prev_season,
        left_on=["p_no", "source_year"],
        right_on=["p_no", "target_year"],
        how="left",
    ).drop(columns=["target_year"], errors="ignore")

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
        "last1d_ops",
        "last1d_obp",
        "last1d_slg",
        "last1d_bb_rate",
        "last1d_so_rate",
        "last1d_hr_rate",
        "last3d_ops",
        "last3d_obp",
        "last3d_slg",
        "last3d_bb_rate",
        "last3d_so_rate",
        "last3d_hr_rate",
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
    ] + BATTER_LAST_PA_FEATURE_COLS + BATTER_PREV_SEASON_FEATURE_COLS + BATTER_SITUATION_FEATURE_COLS
    for col in BATTER_SITUATION_FEATURE_COLS:
        if col not in batter.columns:
            batter[col] = np.nan
    return batter[keep_cols].copy()


def build_lineup_group_features(
    games: pd.DataFrame,
    lineups: pd.DataFrame,
    batter_pre_game: pd.DataFrame,
    batter_situation: pd.DataFrame | None = None,
) -> pd.DataFrame:
    lineup = lineups.copy()
    for col in ["s_no", "p_no", "t_code", "position", "battingOrder", "p_bat", "p_throw"]:
        if col in lineup.columns:
            lineup[col] = pd.to_numeric(lineup[col], errors="coerce")

    lineup = lineup.merge(
        games[["s_no", "year", "s_code", "homeTeam", "awayTeam"]],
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
    lineup["target_year"] = pd.to_numeric(lineup["year"], errors="coerce")
    lineup["opponent_team"] = np.where(
        lineup["team_side"] == "home",
        lineup["awayTeam"],
        np.where(lineup["team_side"] == "away", lineup["homeTeam"], np.nan),
    )
    lineup["_sit_homeaway_path"] = "location." + np.where(lineup["team_side"] == "home", "Home", "Away")
    lineup["_sit_stadium_path"] = "stadium." + pd.to_numeric(lineup["s_code"], errors="coerce").astype("Int64").astype("string")
    lineup["_sit_vsteam_path"] = "vsTeam." + pd.to_numeric(lineup["opponent_team"], errors="coerce").astype("Int64").astype("string")
    lineup = add_context_situation_features(lineup, batter_situation, BATTER_SITUATION_FEATURE_COLS)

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
        "last1d_ops": "mean",
        "last1d_obp": "mean",
        "last1d_slg": "mean",
        "last1d_bb_rate": "mean",
        "last1d_so_rate": "mean",
        "last1d_hr_rate": "mean",
        "last3d_ops": "mean",
        "last3d_obp": "mean",
        "last3d_slg": "mean",
        "last3d_bb_rate": "mean",
        "last3d_so_rate": "mean",
        "last3d_hr_rate": "mean",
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
        "last25pa_plate_appearances": "mean",
        "last25pa_at_bats": "mean",
        "last25pa_avg": "mean",
        "last25pa_obp": "mean",
        "last25pa_slg": "mean",
        "last25pa_ops": "mean",
        "last25pa_bb_rate": "mean",
        "last25pa_so_rate": "mean",
        "last25pa_hr_rate": "mean",
        "last25pa_iso": "mean",
        "last25pa_babip": "mean",
        "last25pa_ops_minus_season_ops": "mean",
        "prev_season_wrcplus": "mean",
        "prev_season_war": "mean",
        "prev_season_waroff": "mean",
        "prev_season_wardef": "mean",
        "prev_season_woba": "mean",
        "prev_season_babip": "mean",
        "prev_season_bbk": "mean",
        "prev_season_ops": "mean",
        "prev_season_obp": "mean",
        "prev_season_slg": "mean",
        "bat_code1_count": "sum",
        "bat_code2_count": "sum",
        "bat_code3_count": "sum",
        "p_no": "count",
    }
    for col in BATTER_SITUATION_FEATURE_COLS:
        agg_specs[col] = "mean"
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
        ("home_current_win_streak_before", "away_current_win_streak_before"),
        ("home_current_loss_streak_before", "away_current_loss_streak_before"),
        ("home_win_count_last14d", "away_win_count_last14d"),
        ("home_loss_count_last14d", "away_loss_count_last14d"),
        ("home_win_pct_last14d", "away_win_pct_last14d"),
        ("home_max_loss_streak_last14d", "away_max_loss_streak_last14d"),
        ("home_loss_pressure_last14d", "away_loss_pressure_last14d"),
        ("home_run_diff_avg_last14d", "away_run_diff_avg_last14d"),
        ("home_prev_game_duration_minutes", "away_prev_game_duration_minutes"),
        ("home_prev_game_extra_innings", "away_prev_game_extra_innings"),
        ("home_recent3_games_weighted_duration_minutes", "away_recent3_games_weighted_duration_minutes"),
        ("home_recent3_games_extra_innings_share", "away_recent3_games_extra_innings_share"),
        ("home_sp_season_era", "away_sp_season_era"),
        ("home_sp_season_whip", "away_sp_season_whip"),
        ("home_sp_season_k9", "away_sp_season_k9"),
        ("home_sp_season_bb9", "away_sp_season_bb9"),
        ("home_sp_season_hr9", "away_sp_season_hr9"),
        ("home_sp_season_ops", "away_sp_season_ops"),
        ("home_sp_last1_era", "away_sp_last1_era"),
        ("home_sp_last1_whip", "away_sp_last1_whip"),
        ("home_sp_last1_k9", "away_sp_last1_k9"),
        ("home_sp_last1_bb9", "away_sp_last1_bb9"),
        ("home_sp_last1_hr9", "away_sp_last1_hr9"),
        ("home_sp_last1_ops", "away_sp_last1_ops"),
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
        ("home_sp_rest_days", "away_sp_rest_days"),
        ("home_sp_prev_season_war", "away_sp_prev_season_war"),
        ("home_sp_prev_season_fip", "away_sp_prev_season_fip"),
        ("home_sp_prev_season_k9", "away_sp_prev_season_k9"),
        ("home_sp_prev_season_bb9", "away_sp_prev_season_bb9"),
        ("home_sp_prev_season_kbb", "away_sp_prev_season_kbb"),
        ("home_sp_prev_season_hr9", "away_sp_prev_season_hr9"),
        ("home_sp_prev_season_era", "away_sp_prev_season_era"),
        ("home_sp_prev_season_whip", "away_sp_prev_season_whip"),
        ("home_sp_prev_season_ops", "away_sp_prev_season_ops"),
        ("home_sp_prev_season_qs", "away_sp_prev_season_qs"),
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
    for metric in PITCHER_SITUATION_FEATURE_COLS:
        diff_pairs.append((f"home_sp_{metric}", f"away_sp_{metric}"))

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
        "last1d_ops",
        "last1d_obp",
        "last1d_slg",
        "last1d_bb_rate",
        "last1d_so_rate",
        "last1d_hr_rate",
        "last3d_ops",
        "last3d_obp",
        "last3d_slg",
        "last3d_bb_rate",
        "last3d_so_rate",
        "last3d_hr_rate",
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
        "last25pa_plate_appearances",
        "last25pa_at_bats",
        "last25pa_avg",
        "last25pa_obp",
        "last25pa_slg",
        "last25pa_ops",
        "last25pa_bb_rate",
        "last25pa_so_rate",
        "last25pa_hr_rate",
        "last25pa_iso",
        "last25pa_babip",
        "last25pa_ops_minus_season_ops",
        "prev_season_wrcplus",
        "prev_season_war",
        "prev_season_waroff",
        "prev_season_wardef",
        "prev_season_woba",
        "prev_season_babip",
        "prev_season_bbk",
        "prev_season_ops",
        "prev_season_obp",
        "prev_season_slg",
    ] + BATTER_SITUATION_FEATURE_COLS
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build training_base.csv from collected Statiz raw CSV files.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir
    games = add_series_context(build_regular_games(data_dir))
    team_features = build_team_features(games)
    batter_situation = load_player_previous_situation_features(data_dir, "batter")
    pitcher_situation = load_player_previous_situation_features(data_dir, "pitcher")
    pitcher_features = build_pitcher_pre_game_features(data_dir, games, pitcher_situation)
    bullpen_features = build_bullpen_features(games, data_dir)
    batter_features = build_batter_pre_game_features(data_dir)
    lineups = pd.read_csv(data_dir / "raw_lineups.csv", encoding="utf-8-sig")
    lineup_features = build_lineup_group_features(games, lineups, batter_features, batter_situation)

    training = merge_side_features(games, team_features, pitcher_features, bullpen_features)
    training = training.merge(lineup_features, on="s_no", how="left")
    training = add_difference_columns(training)
    training["feature_version"] = "v4_situation"

    output_path = data_dir / "training_base.csv"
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
