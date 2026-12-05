from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from collect_raw_data import (
    DEFAULT_DATA_DIR,
    DEFAULT_NOTEBOOK,
    collect_lineups,
    collect_game_boxscores,
    collect_player_days,
    collect_player_seasons,
    collect_player_situations,
    collect_schedules,
    collect_team_records,
)
from statiz_api_client import DEFAULT_CREDENTIALS_PATH, StatizApiClient, load_credentials


def normalize_game_dates(games: pd.DataFrame) -> pd.DataFrame:
    output = games.copy()
    for col in ["s_no", "leagueType", "year", "month", "day", "awayScore", "homeScore"]:
        if col in output.columns:
            output[col] = pd.to_numeric(output[col], errors="coerce")
    output["game_date"] = pd.to_datetime(
        dict(year=output["year"], month=output["month"], day=output["day"]),
        errors="coerce",
    )
    return output


def load_local_games(data_dir: Path) -> pd.DataFrame:
    games_path = data_dir / "raw_games.csv"
    if not games_path.exists():
        return pd.DataFrame()
    return normalize_game_dates(pd.read_csv(games_path, encoding="utf-8-sig"))


def completed_regular_games_before(games: pd.DataFrame, target_day: date) -> pd.DataFrame:
    if games.empty:
        return games
    completed = games.copy()
    completed = completed.loc[completed["game_date"] < pd.Timestamp(target_day)]
    if "leagueType" in completed.columns:
        completed = completed.loc[completed["leagueType"] == 10100]
    if "awayScore" in completed.columns and "homeScore" in completed.columns:
        completed = completed.loc[completed["awayScore"].notna() & completed["homeScore"].notna()]
    completed = completed.sort_values(["game_date", "s_no"]).drop_duplicates("s_no")
    return completed


def resolve_recent_window(
    data_dir: Path,
    target_day: date,
    lookback_days: int,
) -> tuple[date, date, int]:
    start_day = target_day - timedelta(days=lookback_days)
    end_day = target_day - timedelta(days=1)
    games = load_local_games(data_dir)
    completed = completed_regular_games_before(games, target_day)
    if not completed.empty:
        completed = completed.loc[
            (completed["game_date"] >= pd.Timestamp(start_day))
            & (completed["game_date"] <= pd.Timestamp(end_day))
        ]
    return start_day, end_day, int(len(completed))


def collect_schedule_until_window_exists(
    client: StatizApiClient,
    data_dir: Path,
    target_day: date,
    lookback_days: int,
    max_retries: int,
    retry_sleep_seconds: float,
) -> tuple[date, date, int]:
    start_day = target_day - timedelta(days=lookback_days)
    end_day = target_day - timedelta(days=1)
    collect_schedules(
        client=client,
        data_dir=data_dir,
        start_day=start_day,
        end_day=end_day,
        max_retries=max_retries,
        retry_sleep_seconds=retry_sleep_seconds,
    )
    start_day, resolved_end_day, resolved_games = resolve_recent_window(
        data_dir=data_dir,
        target_day=target_day,
        lookback_days=lookback_days,
    )
    return start_day, resolved_end_day, resolved_games


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Collect data for prediction using completed games through the day before "
            "the target date and a recent N-day calendar lookback window."
        )
    )
    parser.add_argument("--target-date", required=True, help="Prediction date in YYYY-MM-DD format.")
    parser.add_argument("--lookback-days", type=int, default=None)
    parser.add_argument("--lookback-games", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--max-calendar-days-back", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--notebook-path", type=Path, default=DEFAULT_NOTEBOOK)
    parser.add_argument("--credentials-path", type=Path, default=DEFAULT_CREDENTIALS_PATH)
    parser.add_argument("--sleep-seconds", type=float, default=0.1)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-sleep-seconds", type=float, default=5.0)
    parser.add_argument(
        "--phase",
        choices=[
            "all",
            "schedules",
            "lineups",
            "batter-day",
            "pitcher-day",
            "boxscores",
            "player-season",
            "player-situation",
            "team-record",
            "window-only",
        ],
        default="all",
        help="Use window-only to only resolve and print the date range.",
    )
    parser.add_argument("--situation-codes", type=str, default="2,5")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target_day = date.fromisoformat(args.target_date)
    lookback_days = args.lookback_days if args.lookback_days is not None else args.lookback_games
    if lookback_days is None:
        lookback_days = 30
    if lookback_days <= 0:
        raise ValueError("--lookback-days must be positive.")

    args.data_dir.mkdir(parents=True, exist_ok=True)

    if args.phase == "window-only":
        start_day, end_day, resolved_games = resolve_recent_window(
            data_dir=args.data_dir,
            target_day=target_day,
            lookback_days=lookback_days,
        )
        print(
            f"resolved_window start_date={start_day.isoformat()} "
            f"end_date={end_day.isoformat()} lookback_days={lookback_days} "
            f"completed_games_in_window={resolved_games}"
        )
        print("Recent prediction-window collection completed.")
        return

    api_key, secret = load_credentials(args.notebook_path, credentials_path=args.credentials_path)
    client = StatizApiClient(
        api_key=api_key,
        secret=secret,
        sleep_seconds=args.sleep_seconds,
    )

    start_day, end_day, resolved_games = collect_schedule_until_window_exists(
        client=client,
        data_dir=args.data_dir,
        target_day=target_day,
        lookback_days=lookback_days,
        max_retries=args.max_retries,
        retry_sleep_seconds=args.retry_sleep_seconds,
    )
    print(
        f"resolved_window start_date={start_day.isoformat()} "
        f"end_date={end_day.isoformat()} lookback_days={lookback_days} "
        f"completed_games_in_window={resolved_games}"
    )

    if args.phase in {"all", "schedules"}:
        collect_schedules(
            client=client,
            data_dir=args.data_dir,
            start_day=start_day,
            end_day=end_day,
            max_retries=args.max_retries,
            retry_sleep_seconds=args.retry_sleep_seconds,
        )

    if args.phase in {"all", "lineups"}:
        collect_lineups(
            client=client,
            data_dir=args.data_dir,
            max_retries=args.max_retries,
            retry_sleep_seconds=args.retry_sleep_seconds,
            start_day=start_day,
            end_day=end_day,
        )

    if args.phase in {"all", "boxscores"}:
        collect_game_boxscores(
            client=client,
            data_dir=args.data_dir,
            max_retries=args.max_retries,
            retry_sleep_seconds=args.retry_sleep_seconds,
            start_day=start_day,
            end_day=end_day,
        )

    if args.phase in {"all", "batter-day"}:
        collect_player_days(
            client=client,
            data_dir=args.data_dir,
            source_kind="batter",
            max_retries=args.max_retries,
            retry_sleep_seconds=args.retry_sleep_seconds,
            start_day=start_day,
            end_day=end_day,
        )

    if args.phase in {"all", "pitcher-day"}:
        collect_player_days(
            client=client,
            data_dir=args.data_dir,
            source_kind="pitcher",
            max_retries=args.max_retries,
            retry_sleep_seconds=args.retry_sleep_seconds,
            start_day=start_day,
            end_day=end_day,
        )

    if args.phase in {"all", "player-season"}:
        for source_kind in ["batter", "pitcher"]:
            collect_player_seasons(
                client=client,
                data_dir=args.data_dir,
                source_kind=source_kind,
                max_retries=args.max_retries,
                retry_sleep_seconds=args.retry_sleep_seconds,
                start_day=start_day,
                end_day=end_day,
            )

    if args.phase == "player-situation":
        situation_codes = [int(item.strip()) for item in args.situation_codes.split(",") if item.strip()]
        for source_kind in ["batter", "pitcher"]:
            collect_player_situations(
                client=client,
                data_dir=args.data_dir,
                source_kind=source_kind,
                situation_codes=situation_codes,
                max_retries=args.max_retries,
                retry_sleep_seconds=args.retry_sleep_seconds,
                start_day=start_day,
                end_day=end_day,
            )

    if args.phase in {"all", "team-record"}:
        years = list(range(start_day.year, end_day.year + 1))
        for source_kind in ["batting", "pitching"]:
            collect_team_records(
                client=client,
                data_dir=args.data_dir,
                source_kind=source_kind,
                years=years,
                max_retries=args.max_retries,
                retry_sleep_seconds=args.retry_sleep_seconds,
            )

    print("Recent prediction-window collection completed.")


if __name__ == "__main__":
    main()
