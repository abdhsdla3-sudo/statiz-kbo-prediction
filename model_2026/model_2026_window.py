from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline


WORKSPACE_DIR = Path(__file__).resolve().parent
CODEX_CODE_DIR = WORKSPACE_DIR.parent / "Codex코드"

if str(CODEX_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODEX_CODE_DIR))


from train_baseline_models import build_models, build_preprocessor, clip_probabilities  # noqa: E402
from model_2026_utils import TEAM_NAME_MAP, probability_to_submission_pct  # noqa: E402


EXCLUDED_COLUMNS = {
    "s_no",
    "game_date",
    "start_datetime",
    "home_win",
    "awaySPName",
    "homeSPName",
}

CATEGORICAL_CANDIDATES = [
    "month",
    "week",
    "weather",
    "windDirection",
    "s_code",
    "awayTeam",
    "awaySP",
    "homeTeam",
    "homeSP",
]


def safe_divide(numerator: float, denominator: float) -> float:
    if denominator in (0, 0.0) or pd.isna(denominator):
        return np.nan
    return float(numerator) / float(denominator)


def ip_to_outs(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").fillna(0.0)
    whole = np.floor(values).astype(int)
    remainder = np.round((values - whole) * 10).astype(int)
    return pd.Series(whole * 3 + remainder, index=series.index, dtype="float64")


def normalize_games(raw_games: pd.DataFrame, target_year: int, cutoff_date: pd.Timestamp) -> pd.DataFrame:
    games = raw_games.copy()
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
    games = games.loc[
        (games["leagueType"] == 10100) & (games["year"] == target_year) & (games["game_date"] < cutoff_date)
    ].copy()
    return games.sort_values(["game_date", "s_no"]).drop_duplicates("s_no")


def normalize_lineups(raw_lineups: pd.DataFrame) -> pd.DataFrame:
    lineups = raw_lineups.copy()
    if "s_no" not in lineups.columns and "source_s_no" in lineups.columns:
        lineups = lineups.rename(columns={"source_s_no": "s_no"})
    for col in ["s_no", "p_no", "t_code", "position", "battingOrder", "p_bat", "p_throw"]:
        if col in lineups.columns:
            lineups[col] = pd.to_numeric(lineups[col], errors="coerce")
    return lineups


def normalize_batter_day(raw_batter: pd.DataFrame, target_year: int, cutoff_date: pd.Timestamp) -> pd.DataFrame:
    batter = raw_batter.copy()
    numeric_cols = [
        "record_id",
        "source_year",
        "p_no",
        "t_code",
        "PA",
        "AB",
        "H",
        "TB",
        "BB",
        "HP",
        "SO",
        "HR",
    ]
    for col in numeric_cols:
        if col in batter.columns:
            batter[col] = pd.to_numeric(batter[col], errors="coerce")

    batter["game_date"] = pd.to_datetime(
        batter["source_year"].astype("Int64").astype(str) + "-" + batter["gameDate"].astype(str),
        format="%Y-%m-%d",
        errors="coerce",
    )
    batter = batter.loc[(batter["source_year"] == target_year) & (batter["game_date"] < cutoff_date)].copy()
    return batter


def normalize_pitcher_day(raw_pitcher: pd.DataFrame, target_year: int, cutoff_date: pd.Timestamp) -> pd.DataFrame:
    pitcher = raw_pitcher.copy()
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

    pitcher["game_date"] = pd.to_datetime(
        pitcher["source_year"].astype("Int64").astype(str) + "-" + pitcher["gameDate"].astype(str),
        format="%Y-%m-%d",
        errors="coerce",
    )
    pitcher["outs"] = ip_to_outs(pitcher["IP"])
    pitcher = pitcher.loc[(pitcher["source_year"] == target_year) & (pitcher["game_date"] < cutoff_date)].copy()
    return pitcher


def build_team_history(games: pd.DataFrame) -> pd.DataFrame:
    away = games[["s_no", "game_date", "awayTeam", "awayScore", "homeScore"]].copy()
    away = away.rename(
        columns={
            "awayTeam": "team_code",
            "awayScore": "runs_scored",
            "homeScore": "runs_allowed",
        }
    )
    home = games[["s_no", "game_date", "homeTeam", "homeScore", "awayScore"]].copy()
    home = home.rename(
        columns={
            "homeTeam": "team_code",
            "homeScore": "runs_scored",
            "awayScore": "runs_allowed",
        }
    )
    team_history = pd.concat([away, home], ignore_index=True)
    team_history["win"] = np.where(
        team_history["runs_scored"] > team_history["runs_allowed"],
        1.0,
        np.where(team_history["runs_scored"] < team_history["runs_allowed"], 0.0, np.nan),
    )
    return team_history


def summarize_team_window(team_history: pd.DataFrame) -> dict[str, float]:
    if team_history.empty:
        return {
            "window_team_games": np.nan,
            "window_win_pct": np.nan,
            "window_runs_scored_avg": np.nan,
            "window_runs_allowed_avg": np.nan,
        }
    return {
        "window_team_games": float(len(team_history)),
        "window_win_pct": float(team_history["win"].mean()),
        "window_runs_scored_avg": float(team_history["runs_scored"].mean()),
        "window_runs_allowed_avg": float(team_history["runs_allowed"].mean()),
    }


def summarize_pitcher_window(history: pd.DataFrame, target_date: pd.Timestamp) -> dict[str, float]:
    if history.empty:
        return {
            "window_pitcher_games": np.nan,
            "window_era": np.nan,
            "window_whip": np.nan,
            "window_k9": np.nan,
            "window_bb9": np.nan,
            "window_hr9": np.nan,
            "window_ops": np.nan,
            "window_rest_days": np.nan,
        }

    outs = history["outs"].sum()
    hits = history["H"].sum()
    walks = history["BB"].sum()
    hbp = history["HP"].sum()
    at_bats = history["AB"].sum()
    total_bases = history["TB"].sum()
    batters_faced = history["TBF"].sum()
    strikeouts = history["SO"].sum()
    home_runs = history["HR"].sum()
    earned_runs = history["ER"].sum()
    previous_game_date = history["game_date"].max()

    obp = safe_divide(hits + walks + hbp, at_bats + walks + hbp)
    slg = safe_divide(total_bases, at_bats)
    return {
        "window_pitcher_games": float(len(history)),
        "window_era": safe_divide(earned_runs * 27.0, outs),
        "window_whip": safe_divide((hits + walks) * 3.0, outs),
        "window_k9": safe_divide(strikeouts * 27.0, outs),
        "window_bb9": safe_divide(walks * 27.0, outs),
        "window_hr9": safe_divide(home_runs * 27.0, outs),
        "window_ops": np.nan if pd.isna(obp) or pd.isna(slg) else obp + slg,
        "window_rest_days": float((target_date - previous_game_date).days),
    }


def summarize_bullpen_window(history: pd.DataFrame) -> dict[str, float]:
    if history.empty:
        return {
            "window_bullpen_games": np.nan,
            "window_bullpen_era": np.nan,
            "window_bullpen_whip": np.nan,
            "window_bullpen_k9": np.nan,
            "window_bullpen_bb9": np.nan,
            "window_bullpen_hr9": np.nan,
            "window_bullpen_ops": np.nan,
            "window_bullpen_outs": np.nan,
            "window_bullpen_np": np.nan,
            "window_bullpen_appearances": np.nan,
            "window_bullpen_pitchers_used": np.nan,
        }

    outs = history["outs"].sum()
    hits = history["H"].sum()
    walks = history["BB"].sum()
    hbp = history["HP"].sum()
    at_bats = history["AB"].sum()
    total_bases = history["TB"].sum()
    strikeouts = history["SO"].sum()
    home_runs = history["HR"].sum()
    earned_runs = history["ER"].sum()
    obp = safe_divide(hits + walks + hbp, at_bats + walks + hbp)
    slg = safe_divide(total_bases, at_bats)

    return {
        "window_bullpen_games": float(history["game_date"].nunique()),
        "window_bullpen_era": safe_divide(earned_runs * 27.0, outs),
        "window_bullpen_whip": safe_divide((hits + walks) * 3.0, outs),
        "window_bullpen_k9": safe_divide(strikeouts * 27.0, outs),
        "window_bullpen_bb9": safe_divide(walks * 27.0, outs),
        "window_bullpen_hr9": safe_divide(home_runs * 27.0, outs),
        "window_bullpen_ops": np.nan if pd.isna(obp) or pd.isna(slg) else obp + slg,
        "window_bullpen_outs": float(outs),
        "window_bullpen_np": float(history["NP"].sum()),
        "window_bullpen_appearances": float(len(history)),
        "window_bullpen_pitchers_used": float(history["p_no"].nunique()),
    }


def summarize_batter_window(history: pd.DataFrame) -> dict[str, float]:
    if history.empty:
        return {
            "window_batter_games": np.nan,
            "window_ops": np.nan,
            "window_obp": np.nan,
            "window_slg": np.nan,
            "window_bb_rate": np.nan,
            "window_so_rate": np.nan,
            "window_hr_rate": np.nan,
        }
    plate_appearances = history["PA"].sum()
    at_bats = history["AB"].sum()
    hits = history["H"].sum()
    total_bases = history["TB"].sum()
    walks = history["BB"].sum()
    hbp = history["HP"].sum()
    strikeouts = history["SO"].sum()
    home_runs = history["HR"].sum()

    obp = safe_divide(hits + walks + hbp, at_bats + walks + hbp)
    slg = safe_divide(total_bases, at_bats)
    return {
        "window_batter_games": float(history["game_date"].nunique()),
        "window_ops": np.nan if pd.isna(obp) or pd.isna(slg) else obp + slg,
        "window_obp": obp,
        "window_slg": slg,
        "window_bb_rate": safe_divide(walks, plate_appearances),
        "window_so_rate": safe_divide(strikeouts, plate_appearances),
        "window_hr_rate": safe_divide(home_runs, plate_appearances),
    }


def summarize_lineup_group(
    lineup_group: pd.DataFrame,
    batter_day: pd.DataFrame,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
) -> dict[str, float]:
    if lineup_group.empty:
        return {
            "group_batter_count": np.nan,
            "window_batter_games": np.nan,
            "window_ops": np.nan,
            "window_obp": np.nan,
            "window_slg": np.nan,
            "window_bb_rate": np.nan,
            "window_so_rate": np.nan,
            "window_hr_rate": np.nan,
            "bat_code1_share": np.nan,
            "bat_code2_share": np.nan,
            "bat_code3_share": np.nan,
        }

    player_rows: list[dict[str, float]] = []
    for item in lineup_group.itertuples(index=False):
        history = batter_day.loc[
            (batter_day["p_no"] == item.p_no)
            & (batter_day["game_date"] >= window_start)
            & (batter_day["game_date"] <= window_end)
        ].copy()
        summary = summarize_batter_window(history)
        player_rows.append(summary)

    player_frame = pd.DataFrame(player_rows)
    count = float(len(lineup_group))
    return {
        "group_batter_count": count,
        "window_batter_games": float(player_frame["window_batter_games"].mean()),
        "window_ops": float(player_frame["window_ops"].mean()),
        "window_obp": float(player_frame["window_obp"].mean()),
        "window_slg": float(player_frame["window_slg"].mean()),
        "window_bb_rate": float(player_frame["window_bb_rate"].mean()),
        "window_so_rate": float(player_frame["window_so_rate"].mean()),
        "window_hr_rate": float(player_frame["window_hr_rate"].mean()),
        "bat_code1_share": float((pd.to_numeric(lineup_group["p_bat"], errors="coerce") == 1).mean()),
        "bat_code2_share": float((pd.to_numeric(lineup_group["p_bat"], errors="coerce") == 2).mean()),
        "bat_code3_share": float((pd.to_numeric(lineup_group["p_bat"], errors="coerce") == 3).mean()),
    }


def resolve_window_dates(
    target_date: pd.Timestamp,
    mode: str,
    window_days: int,
    start_date: pd.Timestamp | None,
    end_date: pd.Timestamp | None,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    if mode == "explicit":
        if start_date is None or end_date is None:
            raise ValueError("Explicit mode requires start_date and end_date.")
        return start_date, end_date
    window_end = target_date - pd.Timedelta(days=1)
    window_start = target_date - pd.Timedelta(days=window_days)
    return window_start, window_end


def build_feature_frame(
    games: pd.DataFrame,
    lineups: pd.DataFrame,
    all_completed_games: pd.DataFrame,
    batter_day: pd.DataFrame,
    pitcher_day: pd.DataFrame,
    mode: str,
    window_days: int,
    start_date: pd.Timestamp | None = None,
    end_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    team_history = build_team_history(all_completed_games)
    relief_day = pitcher_day.loc[pd.to_numeric(pitcher_day["GS"], errors="coerce").fillna(0) != 1].copy()
    rows: list[dict[str, object]] = []

    starter_throw = (
        lineups.loc[pd.to_numeric(lineups["position"], errors="coerce") == 1, ["s_no", "t_code", "p_throw"]]
        .drop_duplicates(["s_no", "t_code"])
        .copy()
    )

    for game in games.itertuples(index=False):
        target_dt = pd.Timestamp(game.game_date)
        window_start, window_end = resolve_window_dates(target_dt, mode, window_days, start_date, end_date)
        lineup_game = lineups.loc[lineups["s_no"] == game.s_no].copy()

        row: dict[str, object] = {
            "s_no": int(game.s_no),
            "game_date": target_dt,
            "start_datetime": getattr(game, "start_datetime", pd.NaT),
            "month": int(game.month) if not pd.isna(game.month) else np.nan,
            "day": int(game.day) if not pd.isna(game.day) else np.nan,
            "week": int(game.week) if not pd.isna(game.week) else np.nan,
            "weather": game.weather,
            "temperature": game.temperature,
            "humidity": game.humidity,
            "windDirection": game.windDirection,
            "windSpeed": game.windSpeed,
            "rainprobability": game.rainprobability,
            "s_code": game.s_code,
            "awayTeam": game.awayTeam,
            "awaySP": game.awaySP,
            "homeTeam": game.homeTeam,
            "homeSP": game.homeSP,
            "awaySPName": getattr(game, "awaySPName", None),
            "homeSPName": getattr(game, "homeSPName", None),
            "start_hour": pd.to_datetime(getattr(game, "start_datetime", pd.NaT), errors="coerce").hour,
            "home_win": getattr(game, "home_win", np.nan),
        }

        for side, team_col, sp_col in [("home", "homeTeam", "homeSP"), ("away", "awayTeam", "awaySP")]:
            team_code = getattr(game, team_col)
            sp_no = getattr(game, sp_col)

            team_window = team_history.loc[
                (team_history["team_code"] == team_code)
                & (team_history["game_date"] >= window_start)
                & (team_history["game_date"] <= window_end)
            ].copy()
            for key, value in summarize_team_window(team_window).items():
                row[f"{side}_{key}"] = value

            pitcher_window = pitcher_day.loc[
                (pitcher_day["p_no"] == sp_no)
                & (pitcher_day["game_date"] >= window_start)
                & (pitcher_day["game_date"] <= window_end)
            ].copy()
            for key, value in summarize_pitcher_window(pitcher_window, target_dt).items():
                row[f"{side}_sp_{key}"] = value

            bullpen_window = relief_day.loc[
                (relief_day["t_code"] == team_code)
                & (relief_day["game_date"] >= window_start)
                & (relief_day["game_date"] <= window_end)
            ].copy()
            for key, value in summarize_bullpen_window(bullpen_window).items():
                row[f"{side}_{key}"] = value

            team_lineup = lineup_game.loc[
                (pd.to_numeric(lineup_game["t_code"], errors="coerce") == team_code)
                & pd.to_numeric(lineup_game["battingOrder"], errors="coerce").between(1, 9, inclusive="both")
                & (pd.to_numeric(lineup_game["position"], errors="coerce") != 1)
            ].copy()
            for group_name, order_min, order_max in [("123", 1, 3), ("456", 4, 6), ("789", 7, 9), ("all", 1, 9)]:
                if group_name == "all":
                    group_lineup = team_lineup.copy()
                else:
                    batting_order = pd.to_numeric(team_lineup["battingOrder"], errors="coerce")
                    group_lineup = team_lineup.loc[batting_order.between(order_min, order_max, inclusive="both")].copy()
                summary = summarize_lineup_group(group_lineup, batter_day, window_start, window_end)
                for key, value in summary.items():
                    row[f"{side}_lineup_{group_name}_{key}"] = value

            throw_match = starter_throw.loc[
                (starter_throw["s_no"] == game.s_no) & (starter_throw["t_code"] == team_code),
                "p_throw",
            ]
            row[f"{side}_sp_throw_code"] = throw_match.iloc[0] if not throw_match.empty else np.nan

        rows.append(row)

    frame = pd.DataFrame(rows)
    frame = add_diff_columns(frame)
    return frame


def add_diff_columns(frame: pd.DataFrame) -> pd.DataFrame:
    pairs = []
    for home_col in frame.columns:
        if not home_col.startswith("home_"):
            continue
        away_col = "away_" + home_col[5:]
        if away_col in frame.columns:
            pairs.append((home_col, away_col))

    diff_frame = frame.copy()
    for home_col, away_col in pairs:
        diff_frame[f"diff__{home_col[5:]}"] = diff_frame[home_col] - diff_frame[away_col]
    return diff_frame


def prepare_model_inputs(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], list[str], pd.DataFrame]:
    working = frame.loc[frame["home_win"].notna()].copy()
    working["home_win"] = working["home_win"].astype(int)
    categorical_columns = [col for col in CATEGORICAL_CANDIDATES if col in working.columns]
    for col in categorical_columns:
        working[col] = working[col].astype("Int64").astype(str)

    feature_columns = [col for col in working.columns if col not in EXCLUDED_COLUMNS]
    all_null = [col for col in feature_columns if working[col].isna().all()]
    feature_columns = [col for col in feature_columns if col not in all_null]
    constant = [col for col in feature_columns if working[col].nunique(dropna=False) <= 1]
    feature_columns = [col for col in feature_columns if col not in constant]
    categorical_columns = [col for col in categorical_columns if col in feature_columns]
    numeric_columns = [col for col in feature_columns if col not in categorical_columns]
    X = working[feature_columns].copy()
    y = working["home_win"].copy()
    return X, y, numeric_columns, categorical_columns, working


def safe_auc(y_true: pd.Series, y_prob: np.ndarray) -> float:
    if pd.Series(y_true).nunique() < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def split_time_validation(frame: pd.DataFrame) -> tuple[pd.Index, pd.Index]:
    ordered = frame.sort_values(["game_date", "s_no"]).copy()
    valid_size = max(15, int(len(ordered) * 0.2))
    if len(ordered) - valid_size < 20:
        valid_size = max(10, min(15, len(ordered) // 3))
    train_idx = ordered.index[:-valid_size]
    valid_idx = ordered.index[-valid_size:]
    if len(train_idx) == 0 or len(valid_idx) == 0:
        raise RuntimeError("Not enough rows to build a time-based validation split.")
    return train_idx, valid_idx


def choose_best_model(
    X: pd.DataFrame,
    y: pd.Series,
    numeric_columns: list[str],
    categorical_columns: list[str],
    ordered_frame: pd.DataFrame,
) -> tuple[str, Pipeline, pd.DataFrame]:
    train_idx, valid_idx = split_time_validation(ordered_frame)
    metrics_rows: list[dict[str, object]] = []
    best_name = ""
    best_pipeline: Pipeline | None = None
    best_accuracy = -1.0

    for model_name, estimator in build_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(numeric_columns, categorical_columns)),
                ("model", estimator),
            ]
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Skipping features without any observed values:.*")
            warnings.filterwarnings("ignore", message="X does not have valid feature names, but .*")
            pipeline.fit(X.loc[train_idx], y.loc[train_idx])
            probs = clip_probabilities(pipeline.predict_proba(X.loc[valid_idx])[:, 1])
        pred = (probs >= 0.5).astype(int)
        accuracy = float(accuracy_score(y.loc[valid_idx], pred))
        metrics_rows.append(
            {
                "model": model_name,
                "train_rows": int(len(train_idx)),
                "valid_rows": int(len(valid_idx)),
                "accuracy": accuracy,
                "logloss": float(log_loss(y.loc[valid_idx], probs)),
                "brier": float(brier_score_loss(y.loc[valid_idx], probs)),
                "roc_auc": safe_auc(y.loc[valid_idx], probs),
            }
        )
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_name = model_name
            best_pipeline = pipeline

    assert best_pipeline is not None

    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_columns, categorical_columns)),
            ("model", build_models()[best_name]),
        ]
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Skipping features without any observed values:.*")
        warnings.filterwarnings("ignore", message="X does not have valid feature names, but .*")
        final_pipeline.fit(X, y)
    metrics = pd.DataFrame(metrics_rows).sort_values(["accuracy", "logloss"], ascending=[False, True]).reset_index(drop=True)
    return best_name, final_pipeline, metrics


def align_target_frame(frame: pd.DataFrame, feature_columns: list[str], categorical_columns: list[str]) -> pd.DataFrame:
    aligned = frame.copy()
    for col in feature_columns:
        if col not in aligned.columns:
            aligned[col] = np.nan
    aligned = aligned[feature_columns].copy()
    for col in categorical_columns:
        if col in aligned.columns:
            aligned[col] = aligned[col].astype("Int64").astype(str)
    return aligned


@dataclass
class WindowModelResult:
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    best_model_name: str
    training_rows: int
    feature_columns: list[str]
    training_frame: pd.DataFrame
    target_feature_frame: pd.DataFrame


def fit_and_predict_window_model(
    target_games: pd.DataFrame,
    target_lineups: pd.DataFrame,
    source_data_dir: Path | str,
    target_date: str | date,
    start_date: str | date,
    end_date: str | date,
) -> WindowModelResult:
    source_data_dir = Path(source_data_dir)
    target_day = pd.Timestamp(target_date)
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    target_year = int(target_day.year)
    window_days = int((end_ts - start_ts).days) + 1

    raw_games = pd.read_csv(source_data_dir / "raw_games.csv", encoding="utf-8-sig")
    raw_lineups = pd.read_csv(source_data_dir / "raw_lineups.csv", encoding="utf-8-sig")
    raw_batter = pd.read_csv(source_data_dir / "raw_batter_day.csv", encoding="utf-8-sig")
    raw_pitcher = pd.read_csv(source_data_dir / "raw_pitcher_day.csv", encoding="utf-8-sig")

    completed_games = normalize_games(raw_games, target_year=target_year, cutoff_date=target_day)
    historical_lineups = normalize_lineups(raw_lineups)
    historical_lineups = historical_lineups.loc[
        pd.to_numeric(historical_lineups["s_no"], errors="coerce").isin(
            pd.to_numeric(completed_games["s_no"], errors="coerce")
        )
    ].copy()
    batter_day = normalize_batter_day(raw_batter, target_year=target_year, cutoff_date=target_day)
    pitcher_day = normalize_pitcher_day(raw_pitcher, target_year=target_year, cutoff_date=target_day)

    training_frame = build_feature_frame(
        games=completed_games,
        lineups=historical_lineups,
        all_completed_games=completed_games,
        batter_day=batter_day,
        pitcher_day=pitcher_day,
        mode="rolling",
        window_days=window_days,
    )

    X, y, numeric_columns, categorical_columns, ordered_frame = prepare_model_inputs(training_frame)
    best_model_name, final_pipeline, metrics = choose_best_model(
        X=X,
        y=y,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        ordered_frame=ordered_frame,
    )

    live_lineups = target_lineups.copy()
    if "source_s_no" in live_lineups.columns and "s_no" not in live_lineups.columns:
        live_lineups = live_lineups.rename(columns={"source_s_no": "s_no"})
    for col in ["s_no", "p_no", "t_code", "position", "battingOrder", "p_bat", "p_throw"]:
        if col in live_lineups.columns:
            live_lineups[col] = pd.to_numeric(live_lineups[col], errors="coerce")

    target_feature_frame = build_feature_frame(
        games=target_games.copy(),
        lineups=live_lineups,
        all_completed_games=completed_games,
        batter_day=batter_day,
        pitcher_day=pitcher_day,
        mode="explicit",
        window_days=window_days,
        start_date=start_ts,
        end_date=end_ts,
    )

    feature_columns = list(X.columns)
    X_target = align_target_frame(target_feature_frame, feature_columns, categorical_columns)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Skipping features without any observed values:.*")
        warnings.filterwarnings("ignore", message="X does not have valid feature names, but .*")
        probs = clip_probabilities(final_pipeline.predict_proba(X_target)[:, 1])

    predictions = target_games[["s_no", "game_date", "awayTeam", "homeTeam", "awaySPName", "homeSPName"]].copy()
    predictions["awayTeamName"] = predictions["awayTeam"].map(TEAM_NAME_MAP).fillna(predictions["awayTeam"].astype(str))
    predictions["homeTeamName"] = predictions["homeTeam"].map(TEAM_NAME_MAP).fillna(predictions["homeTeam"].astype(str))
    predictions["pred_home_win_prob"] = probs
    predictions["pred_home_win_pct"] = probability_to_submission_pct(probs)
    predictions["pick"] = np.where(probs >= 0.5, "home", "away")
    predictions["selected_model"] = best_model_name
    predictions["window_start_date"] = start_ts.date().isoformat()
    predictions["window_end_date"] = end_ts.date().isoformat()

    return WindowModelResult(
        predictions=predictions,
        metrics=metrics,
        best_model_name=best_model_name,
        training_rows=int(len(X)),
        feature_columns=feature_columns,
        training_frame=training_frame,
        target_feature_frame=target_feature_frame,
    )
