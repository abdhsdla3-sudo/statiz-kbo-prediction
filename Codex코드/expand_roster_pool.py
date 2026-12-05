from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from statiz_api_client import StatizApiClient, load_credentials


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
DEFAULT_NOTEBOOK = SCRIPT_DIR / "api코드만.ipynb"
PITCHER_DAY_COLUMNS = [
    "gameDate",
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
    "W",
    "L",
    "CG",
    "SHO",
    "S",
    "HD",
    "BS",
    "BH",
    "WHIP",
    "AVG",
    "OBP",
    "SLG",
    "OPS",
    "ERA",
    "situation",
    "record_id",
    "source_kind",
    "source_p_no",
    "source_year",
    "fetched_at",
]
BATTER_DAY_COLUMNS = [
    "s_no",
    "gameDate",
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
    "AVG",
    "OBP",
    "SLG",
    "OPS",
    "NP",
    "situation",
    "battingOrder",
    "position",
    "record_id",
    "source_kind",
    "source_p_no",
    "source_year",
    "fetched_at",
]


def append_rows(csv_path: Path, rows: list[dict]) -> None:
    if not rows:
        return

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        csv_path,
        mode="a",
        index=False,
        header=not csv_path.exists(),
        encoding="utf-8-sig",
    )


def iso_now() -> str:
    return pd.Timestamp.now().isoformat(timespec="seconds")


def safe_message(exc: Exception) -> str:
    message = str(exc).replace("\n", " ").replace("\r", " ").strip()
    return message[:500]


def load_success_keys(log_path: Path, success_statuses: set[str] | None = None) -> set[str]:
    if not log_path.exists():
        return set()
    if success_statuses is None:
        success_statuses = {"success"}
    frame = pd.read_csv(log_path, usecols=["fetch_key", "status"], encoding="utf-8-sig")
    mask = frame["status"].astype(str).isin(success_statuses)
    return set(frame.loc[mask, "fetch_key"].astype(str))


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
        except Exception as exc:
            last_error = exc
            print(
                f"[retry] path={path} params={params} attempt={attempt}/{max_retries} "
                f"error={safe_message(exc)}"
            )
            if attempt < max_retries:
                time.sleep(retry_sleep_seconds)

    assert last_error is not None
    raise last_error


def flush_buffers(path_to_rows: dict[Path, list[dict]]) -> None:
    for path, rows in path_to_rows.items():
        append_rows(path, rows)
        rows.clear()


def flatten_roster_response(query_date: str, response: dict) -> list[dict]:
    rows: list[dict] = []
    fetched_at = iso_now()
    for roster_key, record in response.items():
        if not isinstance(record, dict):
            continue
        row = dict(record)
        row["query_date"] = query_date
        row["roster_key"] = roster_key
        row["fetched_at"] = fetched_at
        rows.append(row)
    return rows


def collect_rosters(
    client: StatizApiClient,
    data_dir: Path,
    max_retries: int,
    retry_sleep_seconds: float,
    limit: int | None = None,
) -> None:
    games_path = data_dir / "raw_games.csv"
    if not games_path.exists():
        raise FileNotFoundError("raw_games.csv not found. Run the schedules phase first.")

    games = pd.read_csv(games_path, usecols=["query_date"], encoding="utf-8-sig")
    query_dates = sorted(games["query_date"].dropna().astype(str).unique())

    roster_path = data_dir / "raw_rosters.csv"
    log_path = data_dir / "_roster_fetch_log.csv"
    completed = load_success_keys(log_path)

    buffers = {
        roster_path: [],
        log_path: [],
    }
    processed = 0

    for query_date in query_dates:
        fetch_key = query_date
        if fetch_key in completed:
            continue

        try:
            response = request_with_retry(
                client,
                "prediction/playerRoster",
                {"date": query_date, "code": 1},
                max_retries=max_retries,
                retry_sleep_seconds=retry_sleep_seconds,
            )
            rows = flatten_roster_response(query_date, response)
            buffers[roster_path].extend(rows)
            buffers[log_path].append(
                {
                    "fetch_key": fetch_key,
                    "status": "success",
                    "row_count": len(rows),
                    "fetched_at": iso_now(),
                    "message": "",
                }
            )
        except Exception as exc:
            buffers[log_path].append(
                {
                    "fetch_key": fetch_key,
                    "status": "failed",
                    "row_count": 0,
                    "fetched_at": iso_now(),
                    "message": safe_message(exc),
                }
            )
            print(f"[rosters] failed={fetch_key} error={safe_message(exc)}")
            continue

        processed += 1
        if processed % 25 == 0:
            flush_buffers(buffers)
            print(f"[rosters] processed={processed} last={fetch_key} rows={len(rows)}")

        if limit is not None and processed >= limit:
            break

    flush_buffers(buffers)


def build_roster_targets(data_dir: Path) -> list[tuple[int, int]]:
    roster_path = data_dir / "raw_rosters.csv"
    if not roster_path.exists():
        raise FileNotFoundError("raw_rosters.csv not found. Run the rosters phase first.")

    rosters = pd.read_csv(roster_path, usecols=["p_no", "query_date"], encoding="utf-8-sig")
    rosters["p_no"] = pd.to_numeric(rosters["p_no"], errors="coerce")
    rosters["year"] = pd.to_datetime(rosters["query_date"], errors="coerce").dt.year
    rosters = rosters.dropna(subset=["p_no", "year"]).copy()
    rosters["p_no"] = rosters["p_no"].astype(int)
    rosters["year"] = rosters["year"].astype(int)
    targets = (
        rosters[["p_no", "year"]]
        .drop_duplicates()
        .sort_values(["year", "p_no"])
        .itertuples(index=False, name=None)
    )
    return list(targets)


def detect_player_day_kind(response: dict) -> str:
    first_record: dict | None = None
    for record in response.values():
        if isinstance(record, dict):
            first_record = record
            break

    if first_record is None:
        return "empty"

    keys = set(first_record.keys())
    if {"IP", "TBF", "ER", "SO"} & keys:
        return "pitcher"
    if {"PA", "AB", "TB", "RBI"} & keys:
        return "batter"
    return "unknown"


def flatten_player_day_response(source_kind: str, p_no: int, year: int, response: dict) -> list[dict]:
    fetched_at = iso_now()
    rows: list[dict] = []
    allowed_columns = PITCHER_DAY_COLUMNS if source_kind == "pitcher" else BATTER_DAY_COLUMNS
    for record_id, record in response.items():
        if not isinstance(record, dict):
            continue
        row = {key: record.get(key) for key in allowed_columns if key not in {"record_id", "source_kind", "source_p_no", "source_year", "fetched_at"}}
        row["record_id"] = record_id
        row["source_kind"] = source_kind
        row["source_p_no"] = p_no
        row["source_year"] = year
        row["fetched_at"] = fetched_at
        rows.append(row)
    return rows


def collect_missing_player_days(
    client: StatizApiClient,
    data_dir: Path,
    max_retries: int,
    retry_sleep_seconds: float,
    limit: int | None = None,
) -> None:
    targets = build_roster_targets(data_dir)
    done_statuses = {"success", "empty", "unknown"}
    completed = set()
    completed.update(load_success_keys(data_dir / "_batter_day_fetch_log.csv"))
    completed.update(load_success_keys(data_dir / "_pitcher_day_fetch_log.csv"))
    completed.update(load_success_keys(data_dir / "_roster_player_day_fetch_log.csv", done_statuses))

    batter_path = data_dir / "raw_batter_day.csv"
    pitcher_path = data_dir / "raw_pitcher_day.csv"
    log_path = data_dir / "_roster_player_day_fetch_log.csv"
    buffers = {
        batter_path: [],
        pitcher_path: [],
        log_path: [],
    }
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
            detected_kind = detect_player_day_kind(response)
            rows: list[dict] = []
            status = "success"
            if detected_kind == "pitcher":
                rows = flatten_player_day_response("pitcher", p_no, year, response)
                buffers[pitcher_path].extend(rows)
            elif detected_kind == "batter":
                rows = flatten_player_day_response("batter", p_no, year, response)
                buffers[batter_path].extend(rows)
            elif detected_kind == "empty":
                status = "empty"
            else:
                status = "unknown"

            log_entry = {
                "fetch_key": fetch_key,
                "status": status,
                "detected_kind": detected_kind,
                "row_count": len(rows),
                "fetched_at": iso_now(),
                "message": "",
            }
            buffers[log_path].append(log_entry)
        except Exception as exc:
            buffers[log_path].append(
                {
                    "fetch_key": fetch_key,
                    "status": "failed",
                    "detected_kind": "",
                    "row_count": 0,
                    "fetched_at": iso_now(),
                    "message": safe_message(exc),
                }
            )
            print(f"[roster_player_day] failed={fetch_key} error={safe_message(exc)}")
            continue

        processed += 1
        if processed % 20 == 0:
            flush_buffers(buffers)
            print(
                f"[roster_player_day] processed={processed} last={fetch_key} "
                f"kind={log_entry['detected_kind']} rows={log_entry['row_count']}"
            )

        if limit is not None and processed >= limit:
            break

    flush_buffers(buffers)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Expand Statiz player-day coverage from daily roster snapshots."
    )
    parser.add_argument(
        "--phase",
        choices=["all", "rosters", "player-days"],
        default="all",
        help="Which roster expansion phase to run.",
    )
    parser.add_argument("--sleep-seconds", type=float, default=1.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-sleep-seconds", type=float, default=5.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--notebook-path", type=Path, default=DEFAULT_NOTEBOOK)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api_key, secret = load_credentials(args.notebook_path)
    client = StatizApiClient(api_key=api_key, secret=secret, sleep_seconds=args.sleep_seconds)

    if args.phase in {"all", "rosters"}:
        collect_rosters(
            client=client,
            data_dir=args.data_dir,
            max_retries=args.max_retries,
            retry_sleep_seconds=args.retry_sleep_seconds,
            limit=args.limit,
        )

    if args.phase in {"all", "player-days"}:
        collect_missing_player_days(
            client=client,
            data_dir=args.data_dir,
            max_retries=args.max_retries,
            retry_sleep_seconds=args.retry_sleep_seconds,
            limit=args.limit,
        )

    print("Roster expansion completed.")


if __name__ == "__main__":
    main()
