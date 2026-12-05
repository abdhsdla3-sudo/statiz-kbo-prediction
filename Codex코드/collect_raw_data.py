from __future__ import annotations

import argparse
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable

import pandas as pd

from statiz_api_client import StatizApiClient, load_credentials


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_NOTEBOOK = SCRIPT_DIR / "api코드만.ipynb"
DEFAULT_DATA_DIR = SCRIPT_DIR / "data"


def append_rows(csv_path: Path, rows: list[dict]) -> None:
    if not rows:
        return

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(
        csv_path,
        mode="a",
        index=False,
        header=not csv_path.exists(),
        encoding="utf-8-sig",
    )


def load_success_keys(log_path: Path) -> set[str]:
    if not log_path.exists():
        return set()

    frame = pd.read_csv(log_path, usecols=["fetch_key", "status"], encoding="utf-8-sig")
    return set(frame.loc[frame["status"] == "success", "fetch_key"].astype(str))


def iso_now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def safe_message(exc: Exception) -> str:
    message = str(exc).replace("\n", " ").replace("\r", " ").strip()
    return message[:500]


def daterange(start_day: date, end_day: date) -> Iterable[date]:
    current = start_day
    while current <= end_day:
        yield current
        current += timedelta(days=1)


def flush_buffers(data_path: Path, log_path: Path, data_rows: list[dict], log_rows: list[dict]) -> None:
    append_rows(data_path, data_rows)
    append_rows(log_path, log_rows)
    data_rows.clear()
    log_rows.clear()


def request_with_retry(
    client: StatizApiClient,
    path: str,
    params: dict,
    max_retries: int,
    retry_sleep_seconds: float,
) -> dict:
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            return client.request_json(path, params)
        except Exception as exc:  # pragma: no cover - defensive branch for long-running collection
            last_error = exc
            print(
                f"[retry] path={path} params={params} attempt={attempt}/{max_retries} "
                f"error={safe_message(exc)}"
            )
            if attempt < max_retries:
                time.sleep(retry_sleep_seconds)

    assert last_error is not None
    raise last_error


def flatten_schedule_response(query_day: date, response: dict) -> list[dict]:
    key = query_day.strftime("%m%d")
    records = response.get(key, [])
    if not isinstance(records, list):
        return []

    fetched_at = iso_now()
    rows: list[dict] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        row = dict(record)
        row["query_date"] = query_day.isoformat()
        row["fetched_at"] = fetched_at
        rows.append(row)
    return rows


def collect_schedules(
    client: StatizApiClient,
    data_dir: Path,
    start_day: date,
    end_day: date,
    max_retries: int,
    retry_sleep_seconds: float,
    limit: int | None = None,
) -> None:
    data_path = data_dir / "raw_games.csv"
    log_path = data_dir / "_schedule_fetch_log.csv"
    completed = load_success_keys(log_path)
    buffered_rows: list[dict] = []
    buffered_logs: list[dict] = []
    processed = 0

    for query_day in daterange(start_day, end_day):
        fetch_key = query_day.isoformat()
        if fetch_key in completed:
            continue

        try:
            response = request_with_retry(
                client,
                "prediction/gameSchedule",
                {
                    "year": query_day.year,
                    "month": query_day.month,
                    "day": query_day.day,
                },
                max_retries=max_retries,
                retry_sleep_seconds=retry_sleep_seconds,
            )
            rows = flatten_schedule_response(query_day, response)
            buffered_rows.extend(rows)
            buffered_logs.append(
                {
                    "fetch_key": fetch_key,
                    "status": "success",
                    "row_count": len(rows),
                    "fetched_at": iso_now(),
                    "message": "",
                }
            )
        except Exception as exc:
            buffered_logs.append(
                {
                    "fetch_key": fetch_key,
                    "status": "failed",
                    "row_count": 0,
                    "fetched_at": iso_now(),
                    "message": safe_message(exc),
                }
            )
            print(f"[schedules] failed={fetch_key} error={safe_message(exc)}")
            continue
        processed += 1

        if processed % 25 == 0:
            flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
            print(f"[schedules] processed={processed} last={fetch_key} rows={len(rows)}")

        if limit is not None and processed >= limit:
            break

    flush_buffers(data_path, log_path, buffered_rows, buffered_logs)


def flatten_lineup_response(s_no: int, response: dict) -> list[dict]:
    fetched_at = iso_now()
    rows: list[dict] = []

    for response_team_key, players in response.items():
        if not isinstance(players, list):
            continue

        for player in players:
            if not isinstance(player, dict):
                continue
            row = dict(player)
            row["source_s_no"] = s_no
            row["response_team_key"] = response_team_key
            row["fetched_at"] = fetched_at
            rows.append(row)

    return rows


def collect_lineups(
    client: StatizApiClient,
    data_dir: Path,
    max_retries: int,
    retry_sleep_seconds: float,
    limit: int | None = None,
) -> None:
    games_path = data_dir / "raw_games.csv"
    if not games_path.exists():
        raise FileNotFoundError(
            "raw_games.csv not found. Run the schedules phase first."
        )

    data_path = data_dir / "raw_lineups.csv"
    log_path = data_dir / "_lineup_fetch_log.csv"
    completed = load_success_keys(log_path)
    games = pd.read_csv(games_path, encoding="utf-8-sig")
    if "s_no" not in games.columns:
        raise RuntimeError("raw_games.csv does not contain an s_no column.")

    schedule_order = []
    sort_columns = [col for col in ["gameDate", "s_no"] if col in games.columns]
    ordered_games = games.sort_values(sort_columns).drop_duplicates("s_no")
    for _, row in ordered_games.iterrows():
        s_no = int(row["s_no"])
        schedule_order.append(s_no)

    buffered_rows: list[dict] = []
    buffered_logs: list[dict] = []
    processed = 0

    for s_no in schedule_order:
        fetch_key = str(s_no)
        if fetch_key in completed:
            continue

        try:
            response = request_with_retry(
                client,
                "prediction/gameLineup",
                {"s_no": s_no},
                max_retries=max_retries,
                retry_sleep_seconds=retry_sleep_seconds,
            )
            rows = flatten_lineup_response(s_no, response)
            buffered_rows.extend(rows)
            buffered_logs.append(
                {
                    "fetch_key": fetch_key,
                    "status": "success",
                    "row_count": len(rows),
                    "fetched_at": iso_now(),
                    "message": "",
                }
            )
        except Exception as exc:
            buffered_logs.append(
                {
                    "fetch_key": fetch_key,
                    "status": "failed",
                    "row_count": 0,
                    "fetched_at": iso_now(),
                    "message": safe_message(exc),
                }
            )
            print(f"[lineups] failed={fetch_key} error={safe_message(exc)}")
            continue
        processed += 1

        if processed % 25 == 0:
            flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
            print(f"[lineups] processed={processed} last_s_no={s_no} rows={len(rows)}")

        if limit is not None and processed >= limit:
            break

    flush_buffers(data_path, log_path, buffered_rows, buffered_logs)


def flatten_player_day_response(source_kind: str, p_no: int, year: int, response: dict) -> list[dict]:
    fetched_at = iso_now()
    rows: list[dict] = []

    for record_id, record in response.items():
        if not isinstance(record, dict):
            continue
        row = dict(record)
        row["record_id"] = record_id
        row["source_kind"] = source_kind
        row["source_p_no"] = p_no
        row["source_year"] = year
        row["fetched_at"] = fetched_at
        rows.append(row)

    return rows


def build_batter_targets(data_dir: Path) -> list[tuple[int, int]]:
    lineups_path = data_dir / "raw_lineups.csv"
    games_path = data_dir / "raw_games.csv"
    if not lineups_path.exists() or not games_path.exists():
        raise FileNotFoundError(
            "raw_lineups.csv and raw_games.csv are required before collecting batter-day data."
        )

    lineups = pd.read_csv(lineups_path, encoding="utf-8-sig")
    games = pd.read_csv(games_path, encoding="utf-8-sig", usecols=["s_no", "year"])
    source_game_col = "source_s_no" if "source_s_no" in lineups.columns else "s_no"
    needed_cols = [source_game_col, "p_no"]
    if any(col not in lineups.columns for col in needed_cols):
        raise RuntimeError("raw_lineups.csv does not contain the columns needed for batter targets.")

    batter_candidates = lineups.copy()
    if "position" in batter_candidates.columns:
        position_num = pd.to_numeric(batter_candidates["position"], errors="coerce")
        batter_candidates = batter_candidates[position_num != 1]
    if "battingOrder" in batter_candidates.columns:
        batting_order_num = pd.to_numeric(batter_candidates["battingOrder"], errors="coerce")
        batter_candidates = batter_candidates[batting_order_num.between(1, 9, inclusive="both")]

    merged = batter_candidates[[source_game_col, "p_no"]].merge(
        games,
        left_on=source_game_col,
        right_on="s_no",
        how="left",
    )
    merged = merged.dropna(subset=["p_no", "year"])
    merged["p_no"] = merged["p_no"].astype(int)
    merged["year"] = merged["year"].astype(int)
    targets = (
        merged[["p_no", "year"]]
        .drop_duplicates()
        .sort_values(["year", "p_no"])
        .itertuples(index=False, name=None)
    )
    return list(targets)


def build_pitcher_targets(data_dir: Path) -> list[tuple[int, int]]:
    games_path = data_dir / "raw_games.csv"
    if not games_path.exists():
        raise FileNotFoundError(
            "raw_games.csv is required before collecting pitcher-day data."
        )

    games = pd.read_csv(games_path, encoding="utf-8-sig")
    needed_cols = [col for col in ["year", "awaySP", "homeSP"] if col in games.columns]
    if "year" not in needed_cols or len(needed_cols) < 3:
        raise RuntimeError("raw_games.csv does not contain awaySP/homeSP/year columns.")

    away = games[["year", "awaySP"]].rename(columns={"awaySP": "p_no"})
    home = games[["year", "homeSP"]].rename(columns={"homeSP": "p_no"})
    pitchers = pd.concat([away, home], ignore_index=True)
    pitchers = pitchers.dropna(subset=["p_no", "year"])
    pitchers["p_no"] = pitchers["p_no"].astype(int)
    pitchers["year"] = pitchers["year"].astype(int)
    pitchers = pitchers[pitchers["p_no"] > 0]
    targets = (
        pitchers[["p_no", "year"]]
        .drop_duplicates()
        .sort_values(["year", "p_no"])
        .itertuples(index=False, name=None)
    )
    return list(targets)


def collect_player_days(
    client: StatizApiClient,
    data_dir: Path,
    source_kind: str,
    max_retries: int,
    retry_sleep_seconds: float,
    limit: int | None = None,
) -> None:
    if source_kind not in {"batter", "pitcher"}:
        raise ValueError("source_kind must be 'batter' or 'pitcher'.")

    if source_kind == "batter":
        targets = build_batter_targets(data_dir)
        data_path = data_dir / "raw_batter_day.csv"
        log_path = data_dir / "_batter_day_fetch_log.csv"
    else:
        targets = build_pitcher_targets(data_dir)
        data_path = data_dir / "raw_pitcher_day.csv"
        log_path = data_dir / "_pitcher_day_fetch_log.csv"

    completed = load_success_keys(log_path)
    buffered_rows: list[dict] = []
    buffered_logs: list[dict] = []
    processed = 0

    for p_no, year in targets:
        fetch_key = f"{year}:{p_no}"
        if fetch_key in completed:
            continue

        try:
            response = request_with_retry(
                client,
                "prediction/playerDay",
                {"p_no": p_no, "year": year},
                max_retries=max_retries,
                retry_sleep_seconds=retry_sleep_seconds,
            )
            rows = flatten_player_day_response(source_kind, p_no, year, response)
            buffered_rows.extend(rows)
            buffered_logs.append(
                {
                    "fetch_key": fetch_key,
                    "status": "success",
                    "row_count": len(rows),
                    "fetched_at": iso_now(),
                    "message": "",
                }
            )
        except Exception as exc:
            buffered_logs.append(
                {
                    "fetch_key": fetch_key,
                    "status": "failed",
                    "row_count": 0,
                    "fetched_at": iso_now(),
                    "message": safe_message(exc),
                }
            )
            print(f"[{source_kind}_day] failed={fetch_key} error={safe_message(exc)}")
            continue
        processed += 1

        if processed % 20 == 0:
            flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
            print(
                f"[{source_kind}_day] processed={processed} "
                f"last={fetch_key} rows={len(rows)}"
            )

        if limit is not None and processed >= limit:
            break

    flush_buffers(data_path, log_path, buffered_rows, buffered_logs)


def parse_args() -> argparse.Namespace:
    today = date.today()
    parser = argparse.ArgumentParser(
        description="Collect Statiz raw data into CSV files for model training."
    )
    parser.add_argument(
        "--phase",
        choices=["all", "schedules", "lineups", "batter-day", "pitcher-day"],
        default="all",
        help="Which data collection phase to run.",
    )
    parser.add_argument("--start-year", type=int, default=2022)
    parser.add_argument("--end-year", type=int, default=today.year)
    parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="Lower bound for schedule collection in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default=today.isoformat(),
        help="Upper bound for schedule collection in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=1.0,
        help="Delay between API request starts.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap for quick smoke tests.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="How many times to retry a failed API call before logging it as failed.",
    )
    parser.add_argument(
        "--retry-sleep-seconds",
        type=float,
        default=5.0,
        help="Delay between retry attempts after a failed API call.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
    )
    parser.add_argument(
        "--notebook-path",
        type=Path,
        default=DEFAULT_NOTEBOOK,
        help="Notebook used as a credential fallback when env vars are not set.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    end_day = date.fromisoformat(args.end_date)
    start_day = date.fromisoformat(args.start_date) if args.start_date else date(args.start_year, 1, 1)
    latest_by_year = date(args.end_year, 12, 31)
    if end_day > latest_by_year:
        end_day = latest_by_year
    if start_day > end_day:
        raise ValueError("start_day cannot be later than end_day.")

    api_key, secret = load_credentials(args.notebook_path)
    client = StatizApiClient(
        api_key=api_key,
        secret=secret,
        sleep_seconds=args.sleep_seconds,
    )

    args.data_dir.mkdir(parents=True, exist_ok=True)

    if args.phase in {"all", "schedules"}:
        collect_schedules(
            client,
            args.data_dir,
            start_day,
            end_day,
            max_retries=args.max_retries,
            retry_sleep_seconds=args.retry_sleep_seconds,
            limit=args.limit,
        )

    if args.phase in {"all", "lineups"}:
        collect_lineups(
            client,
            args.data_dir,
            max_retries=args.max_retries,
            retry_sleep_seconds=args.retry_sleep_seconds,
            limit=args.limit,
        )

    if args.phase in {"all", "batter-day"}:
        collect_player_days(
            client,
            args.data_dir,
            "batter",
            max_retries=args.max_retries,
            retry_sleep_seconds=args.retry_sleep_seconds,
            limit=args.limit,
        )

    if args.phase in {"all", "pitcher-day"}:
        collect_player_days(
            client,
            args.data_dir,
            "pitcher",
            max_retries=args.max_retries,
            retry_sleep_seconds=args.retry_sleep_seconds,
            limit=args.limit,
        )

    print("Collection phase completed.")


if __name__ == "__main__":
    main()
