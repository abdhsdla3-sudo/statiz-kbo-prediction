from __future__ import annotations

import argparse
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score


@dataclass(frozen=True)
class Fold:
    train_years: tuple[int, ...]
    valid_year: int


FOLDS = (
    Fold(train_years=(2023,), valid_year=2024),
    Fold(train_years=(2023, 2024), valid_year=2025),
)


def parse_game_date(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return pd.to_datetime(numeric, unit="s", errors="coerce")


def load_regular_games(raw_games_path: Path, start_year: int, end_year: int) -> pd.DataFrame:
    games = pd.read_csv(raw_games_path, low_memory=False)
    games["game_date"] = parse_game_date(games["gameDate"])
    games["season"] = games["game_date"].dt.year

    required = [
        "s_no",
        "season",
        "game_date",
        "leagueType",
        "awayTeam",
        "homeTeam",
        "awayScore",
        "homeScore",
    ]
    missing = [column for column in required if column not in games.columns]
    if missing:
        raise ValueError(f"raw_games.csv is missing required columns: {missing}")

    games = games.loc[
        games["leagueType"].eq(10100)
        & games["season"].between(start_year, end_year)
        & games["awayScore"].notna()
        & games["homeScore"].notna()
    ].copy()

    games["awayScore"] = pd.to_numeric(games["awayScore"], errors="coerce")
    games["homeScore"] = pd.to_numeric(games["homeScore"], errors="coerce")
    games = games.dropna(subset=["awayScore", "homeScore", "game_date"])
    games["is_tie"] = games["awayScore"].eq(games["homeScore"])
    games["home_win"] = games["homeScore"].gt(games["awayScore"]).astype(int)
    games = games.sort_values(["season", "game_date", "s_no"]).reset_index(drop=True)
    return games


def build_window_dataset(games: pd.DataFrame, window: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for season, season_games in games.groupby("season", sort=True):
        team_history: dict[int, deque[float]] = defaultdict(deque)

        # Use only results available at the start of each date.
        for game_date, date_games in season_games.groupby("game_date", sort=True):
            for game in date_games.itertuples(index=False):
                away_team = int(game.awayTeam)
                home_team = int(game.homeTeam)
                away_history = team_history[away_team]
                home_history = team_history[home_team]

                if len(away_history) >= window and len(home_history) >= window and not bool(game.is_tie):
                    away_recent = np.mean(list(away_history)[-window:])
                    home_recent = np.mean(list(home_history)[-window:])
                    rows.append(
                        {
                            "window": window,
                            "season": int(season),
                            "game_date": game_date,
                            "s_no": int(game.s_no),
                            "awayTeam": away_team,
                            "homeTeam": home_team,
                            "away_recent_win_pct": away_recent,
                            "home_recent_win_pct": home_recent,
                            "recent_win_pct_diff": home_recent - away_recent,
                            "home_win": int(game.home_win),
                        }
                    )

            for game in date_games.itertuples(index=False):
                away_team = int(game.awayTeam)
                home_team = int(game.homeTeam)
                if bool(game.is_tie):
                    away_result = 0.5
                    home_result = 0.5
                elif float(game.awayScore) > float(game.homeScore):
                    away_result = 1.0
                    home_result = 0.0
                else:
                    away_result = 0.0
                    home_result = 1.0

                team_history[away_team].append(away_result)
                team_history[home_team].append(home_result)

    return pd.DataFrame(rows)


def safe_auc(y_true: pd.Series, prob: np.ndarray) -> float:
    if y_true.nunique() < 2:
        return np.nan
    return float(roc_auc_score(y_true, prob))


def evaluate_window(frame: pd.DataFrame, window: int) -> dict[str, object]:
    if frame.empty:
        return {
            "window": window,
            "rows": 0,
            "rule_accuracy": np.nan,
            "valid_accuracy": np.nan,
            "valid_logloss": np.nan,
            "valid_brier": np.nan,
            "valid_auc": np.nan,
            "mean_coef": np.nan,
            "mean_intercept": np.nan,
        }

    y = frame["home_win"].astype(int)
    rule_pick = frame["recent_win_pct_diff"].ge(0).astype(int)
    rule_accuracy = accuracy_score(y, rule_pick)

    fold_metrics = []
    coefs = []
    intercepts = []
    for fold in FOLDS:
        train = frame.loc[frame["season"].isin(fold.train_years)]
        valid = frame.loc[frame["season"].eq(fold.valid_year)]
        if train.empty or valid.empty or train["home_win"].nunique() < 2:
            continue

        model = LogisticRegression(solver="lbfgs")
        model.fit(train[["recent_win_pct_diff"]], train["home_win"].astype(int))
        prob = model.predict_proba(valid[["recent_win_pct_diff"]])[:, 1]
        pred = (prob >= 0.5).astype(int)

        fold_metrics.append(
            {
                "valid_year": fold.valid_year,
                "accuracy": accuracy_score(valid["home_win"].astype(int), pred),
                "logloss": log_loss(valid["home_win"].astype(int), prob, labels=[0, 1]),
                "brier": brier_score_loss(valid["home_win"].astype(int), prob),
                "auc": safe_auc(valid["home_win"].astype(int), prob),
                "valid_rows": len(valid),
            }
        )
        coefs.append(float(model.coef_[0][0]))
        intercepts.append(float(model.intercept_[0]))

    if not fold_metrics:
        return {
            "window": window,
            "rows": len(frame),
            "rule_accuracy": rule_accuracy,
            "valid_accuracy": np.nan,
            "valid_logloss": np.nan,
            "valid_brier": np.nan,
            "valid_auc": np.nan,
            "mean_coef": np.nan,
            "mean_intercept": np.nan,
        }

    metrics = pd.DataFrame(fold_metrics)
    result = {
        "window": window,
        "rows": len(frame),
        "rule_accuracy": rule_accuracy,
        "valid_accuracy": metrics["accuracy"].mean(),
        "valid_logloss": metrics["logloss"].mean(),
        "valid_brier": metrics["brier"].mean(),
        "valid_auc": metrics["auc"].mean(),
        "mean_coef": np.mean(coefs),
        "mean_intercept": np.mean(intercepts),
        "folds": fold_metrics,
    }
    return result


def run_experiment(raw_games_path: Path, output_dir: Path, start_year: int, end_year: int, max_window: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    games = load_regular_games(raw_games_path, start_year, end_year)

    summary_rows = []
    fold_rows = []
    for window in range(1, max_window + 1):
        window_frame = build_window_dataset(games, window)
        window_frame.to_csv(output_dir / f"recent_win_dataset_n{window:02d}.csv", index=False, encoding="utf-8-sig")

        result = evaluate_window(window_frame, window)
        folds = result.pop("folds", [])
        summary_rows.append(result)
        for fold in folds:
            fold_rows.append({"window": window, **fold})

    summary = pd.DataFrame(summary_rows)
    summary = summary.sort_values(["valid_logloss", "valid_auc", "valid_accuracy"], ascending=[True, False, False])
    folds = pd.DataFrame(fold_rows)

    summary.to_csv(output_dir / "recent_win_window_summary.csv", index=False, encoding="utf-8-sig")
    folds.to_csv(output_dir / "recent_win_window_folds.csv", index=False, encoding="utf-8-sig")

    print("games_rows =", len(games))
    print("output_dir =", output_dir)
    print(summary.head(15).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-games", required=True, type=Path)
    parser.add_argument("--output-dir", default=Path("outputs") / "recent_win_window_experiment", type=Path)
    parser.add_argument("--start-year", default=2023, type=int)
    parser.add_argument("--end-year", default=2025, type=int)
    parser.add_argument("--max-window", default=30, type=int)
    args = parser.parse_args()

    run_experiment(
        raw_games_path=args.raw_games,
        output_dir=args.output_dir,
        start_year=args.start_year,
        end_year=args.end_year,
        max_window=args.max_window,
    )


if __name__ == "__main__":
    main()
