from __future__ import annotations

import argparse
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable

import pandas as pd

from statiz_api_client import DEFAULT_CREDENTIALS_PATH, StatizApiClient, load_credentials


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_NOTEBOOK = SCRIPT_DIR.parent / "Codex\ucf54\ub4dc" / "api\ucf54\ub4dc\ub9cc.ipynb"
DEFAULT_DATA_DIR = SCRIPT_DIR / "data"


def append_rows(csv_path: Path, rows: list[dict]) -> None:
    if not rows:
        return

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    if csv_path.exists():
        existing_columns = pd.read_csv(csv_path, nrows=0, encoding="utf-8-sig").columns.tolist()
        for column in existing_columns:
            if column not in frame.columns:
                frame[column] = pd.NA
        frame = frame[existing_columns]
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


def load_existing_values(csv_path: Path, column: str) -> set[str]:
    if not csv_path.exists():
        return set()
    try:
        frame = pd.read_csv(csv_path, usecols=[column], encoding="utf-8-sig")
    except ValueError:
        return set()
    return set(frame[column].dropna().astype(str))


def iso_now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def safe_message(exc: Exception) -> str:
    message = str(exc).replace("\n", " ").replace("\r", " ").strip()
    return message[:500]


def extract_cooldown_seconds(exc: Exception) -> int | None:
    match = re.search(r'"cooldown_sec"\s*:\s*(\d+)', str(exc))
    if not match:
        return None
    return int(match.group(1))


def sleep_with_progress(seconds: float, label: str, tick_seconds: int = 30) -> None:
    seconds = max(0.0, float(seconds))
    if seconds <= 0:
        return
    end_at = time.monotonic() + seconds
    while True:
        remaining = end_at - time.monotonic()
        if remaining <= 0:
            break
        print(f"[cooldown] {label} waiting {int(remaining) + 1}s remaining", flush=True)
        time.sleep(min(tick_seconds, remaining))


def print_phase_start(phase: str, total: int, completed_count: int, pending_count: int) -> None:
    print(
        f"[{phase}] total={total} already_success={completed_count} pending={pending_count}",
        flush=True,
    )


def print_phase_progress(
    phase: str,
    attempted: int,
    pending_count: int,
    success_count: int,
    failed_count: int,
    last_key: str,
    row_count: int,
) -> None:
    pct = (attempted / pending_count * 100.0) if pending_count else 100.0
    print(
        f"[{phase}] progress={attempted}/{pending_count} ({pct:.1f}%) "
        f"success={success_count} failed={failed_count} last={last_key} rows={row_count}",
        flush=True,
    )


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
                f"error={safe_message(exc)}",
                flush=True,
            )
            if attempt < max_retries:
                cooldown_seconds = extract_cooldown_seconds(exc)
                if cooldown_seconds is not None:
                    sleep_with_progress(
                        cooldown_seconds + 2,
                        f"path={path} attempt={attempt}/{max_retries}",
                    )
                else:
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
    completed = load_success_keys(log_path) | load_existing_values(data_path, "query_date")
    buffered_rows: list[dict] = []
    buffered_logs: list[dict] = []
    all_days = list(daterange(start_day, end_day))
    pending_days = [query_day for query_day in all_days if query_day.isoformat() not in completed]
    print_phase_start("schedules", len(all_days), len(all_days) - len(pending_days), len(pending_days))
    processed = 0
    failed = 0

    for query_day in pending_days:
        fetch_key = query_day.isoformat()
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
            failed += 1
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
            flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
            continue
        processed += 1

        if processed % 25 == 0:
            flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
            print_phase_progress(
                "schedules",
                processed + failed,
                len(pending_days),
                processed,
                failed,
                fetch_key,
                len(rows),
            )

        if limit is not None and processed >= limit:
            break

    flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
    print_phase_progress(
        "schedules",
        processed + failed,
        len(pending_days),
        processed,
        failed,
        "done",
        0,
    )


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
    start_day: date | None = None,
    end_day: date | None = None,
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
    if start_day is not None or end_day is not None:
        games = games.copy()
        games["game_date"] = pd.to_datetime(
            dict(year=games["year"], month=games["month"], day=games["day"]),
            errors="coerce",
        )
        if start_day is not None:
            games = games.loc[games["game_date"] >= pd.Timestamp(start_day)]
        if end_day is not None:
            games = games.loc[games["game_date"] <= pd.Timestamp(end_day)]

    schedule_order = []
    sort_columns = [col for col in ["gameDate", "s_no"] if col in games.columns]
    ordered_games = games.sort_values(sort_columns).drop_duplicates("s_no")
    for _, row in ordered_games.iterrows():
        s_no = int(row["s_no"])
        schedule_order.append(s_no)

    buffered_rows: list[dict] = []
    buffered_logs: list[dict] = []
    pending_s_nos = [s_no for s_no in schedule_order if str(s_no) not in completed]
    print_phase_start("lineups", len(schedule_order), len(schedule_order) - len(pending_s_nos), len(pending_s_nos))
    processed = 0
    failed = 0

    for s_no in pending_s_nos:
        fetch_key = str(s_no)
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
            failed += 1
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
            flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
            continue
        processed += 1

        if processed % 25 == 0:
            flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
            print_phase_progress("lineups", processed + failed, len(pending_s_nos), processed, failed, fetch_key, len(rows))

        if limit is not None and processed >= limit:
            break

    flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
    print_phase_progress("lineups", processed + failed, len(pending_s_nos), processed, failed, "done", 0)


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


def flatten_game_boxscore_response(s_no: int, response: dict) -> list[dict]:
    fetched_at = iso_now()
    game_info = response.get("gameInfo", [])
    if isinstance(game_info, dict):
        game_info = [game_info]
    if not isinstance(game_info, list):
        game_info = []

    score_board = response.get("scoreBoard", [])
    if not isinstance(score_board, list):
        score_board = []
    innings = [
        pd.to_numeric(item.get("inning"), errors="coerce")
        for item in score_board
        if isinstance(item, dict)
    ]
    max_inning = max([int(value) for value in innings if pd.notna(value)], default=None)

    rows: list[dict] = []
    for item in game_info:
        if not isinstance(item, dict):
            continue
        row = dict(item)
        row["source_s_no"] = s_no
        row["scoreboard_max_inning"] = max_inning
        row["is_extra_innings"] = float(max_inning > 9) if max_inning is not None else None
        row["fetched_at"] = fetched_at
        rows.append(row)
    if not rows:
        rows.append(
            {
                "source_s_no": s_no,
                "scoreboard_max_inning": max_inning,
                "is_extra_innings": float(max_inning > 9) if max_inning is not None else None,
                "fetched_at": fetched_at,
            }
        )
    return rows


def flatten_player_season_response(source_kind: str, p_no: int, response: dict) -> list[dict]:
    fetched_at = iso_now()
    rows: list[dict] = []
    for section_name, section_value in response.items():
        if not isinstance(section_value, dict):
            continue
        records = section_value.get("list", [])
        if isinstance(records, dict):
            records = [records]
        if not isinstance(records, list):
            continue
        for record in records:
            if not isinstance(record, dict):
                continue
            row = dict(record)
            row["source_kind"] = source_kind
            row["source_p_no"] = p_no
            row["season_section"] = section_name
            row["fetched_at"] = fetched_at
            rows.append(row)
    return rows


def flatten_nested_stat_response(
    source_kind: str,
    p_no: int,
    year: int,
    situation_code: int,
    response: dict,
) -> list[dict]:
    fetched_at = iso_now()
    rows: list[dict] = []

    def walk(node: object, path: list[str]) -> None:
        if isinstance(node, dict):
            stat_like = any(key in node for key in ["PA", "TBF", "IP", "OPS", "ERA", "G"])
            if stat_like:
                row = dict(node)
                row["source_kind"] = source_kind
                row["source_p_no"] = p_no
                row["source_year"] = year
                row["situation_code"] = situation_code
                row["situation_path"] = ".".join(path)
                row["fetched_at"] = fetched_at
                rows.append(row)
            for key, value in node.items():
                if isinstance(value, (dict, list)):
                    walk(value, path + [str(key)])
        elif isinstance(node, list):
            for idx, value in enumerate(node):
                walk(value, path + [str(idx)])

    walk(response, [])
    return rows


def flatten_team_record_response(source_kind: str, year: int, params: dict, response: dict) -> list[dict]:
    fetched_at = iso_now()
    rows: list[dict] = []
    for section_name in ["list", "list2"]:
        records = response.get(section_name, [])
        if isinstance(records, dict):
            records = [records]
        if not isinstance(records, list):
            continue
        for record in records:
            if not isinstance(record, dict):
                continue
            row = dict(record)
            row["source_kind"] = source_kind
            row["source_year"] = year
            row["record_section"] = section_name
            row["query_params"] = "&".join(f"{key}={params[key]}" for key in sorted(params))
            row["fetched_at"] = fetched_at
            rows.append(row)
    return rows


def collect_game_boxscores(
    client: StatizApiClient,
    data_dir: Path,
    max_retries: int,
    retry_sleep_seconds: float,
    limit: int | None = None,
    start_day: date | None = None,
    end_day: date | None = None,
) -> None:
    games_path = data_dir / "raw_games.csv"
    if not games_path.exists():
        raise FileNotFoundError("raw_games.csv not found. Run the schedules phase first.")

    games = pd.read_csv(games_path, encoding="utf-8-sig")
    if start_day is not None or end_day is not None:
        games = games.copy()
        games["game_date"] = pd.to_datetime(
            dict(year=games["year"], month=games["month"], day=games["day"]),
            errors="coerce",
        )
        if start_day is not None:
            games = games.loc[games["game_date"] >= pd.Timestamp(start_day)]
        if end_day is not None:
            games = games.loc[games["game_date"] <= pd.Timestamp(end_day)]

    data_path = data_dir / "raw_boxscores.csv"
    log_path = data_dir / "_boxscore_fetch_log.csv"
    completed = load_success_keys(log_path)
    s_nos = games["s_no"].dropna().astype(int).drop_duplicates().sort_values().tolist()
    buffered_rows: list[dict] = []
    buffered_logs: list[dict] = []
    pending_s_nos = [s_no for s_no in s_nos if str(s_no) not in completed]
    print_phase_start("boxscores", len(s_nos), len(s_nos) - len(pending_s_nos), len(pending_s_nos))
    processed = 0
    failed = 0

    for s_no in pending_s_nos:
        fetch_key = str(s_no)
        try:
            response = request_with_retry(
                client,
                "prediction/gameBoxscore",
                {"s_no": s_no},
                max_retries=max_retries,
                retry_sleep_seconds=retry_sleep_seconds,
            )
            rows = flatten_game_boxscore_response(s_no, response)
            buffered_rows.extend(rows)
            buffered_logs.append({"fetch_key": fetch_key, "status": "success", "row_count": len(rows), "fetched_at": iso_now(), "message": ""})
        except Exception as exc:
            failed += 1
            buffered_logs.append({"fetch_key": fetch_key, "status": "failed", "row_count": 0, "fetched_at": iso_now(), "message": safe_message(exc)})
            print(f"[boxscores] failed={fetch_key} error={safe_message(exc)}")
            flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
            continue
        processed += 1
        if processed % 25 == 0:
            flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
            print_phase_progress("boxscores", processed + failed, len(pending_s_nos), processed, failed, fetch_key, len(rows))
        if limit is not None and processed >= limit:
            break
    flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
    print_phase_progress("boxscores", processed + failed, len(pending_s_nos), processed, failed, "done", 0)


def collect_player_seasons(
    client: StatizApiClient,
    data_dir: Path,
    source_kind: str,
    max_retries: int,
    retry_sleep_seconds: float,
    limit: int | None = None,
    start_day: date | None = None,
    end_day: date | None = None,
) -> None:
    if source_kind == "batter":
        targets = build_batter_targets(data_dir, start_day=start_day, end_day=end_day)
        data_path = data_dir / "raw_player_season_batter.csv"
        log_path = data_dir / "_player_season_batter_fetch_log.csv"
    elif source_kind == "pitcher":
        targets = build_pitcher_targets(data_dir, start_day=start_day, end_day=end_day)
        data_path = data_dir / "raw_player_season_pitcher.csv"
        log_path = data_dir / "_player_season_pitcher_fetch_log.csv"
    else:
        raise ValueError("source_kind must be 'batter' or 'pitcher'.")

    completed = load_success_keys(log_path)
    buffered_rows: list[dict] = []
    buffered_logs: list[dict] = []
    target_players = sorted({p_no for p_no, _ in targets})
    pending_players = [p_no for p_no in target_players if str(p_no) not in completed]
    print_phase_start(f"player_season_{source_kind}", len(target_players), len(target_players) - len(pending_players), len(pending_players))
    processed = 0
    failed = 0
    for p_no in pending_players:
        fetch_key = str(p_no)
        try:
            response = request_with_retry(
                client,
                "prediction/playerSeason",
                {"p_no": p_no},
                max_retries=max_retries,
                retry_sleep_seconds=retry_sleep_seconds,
            )
            rows = flatten_player_season_response(source_kind, p_no, response)
            buffered_rows.extend(rows)
            buffered_logs.append({"fetch_key": fetch_key, "status": "success", "row_count": len(rows), "fetched_at": iso_now(), "message": ""})
        except Exception as exc:
            failed += 1
            buffered_logs.append({"fetch_key": fetch_key, "status": "failed", "row_count": 0, "fetched_at": iso_now(), "message": safe_message(exc)})
            print(f"[player_season_{source_kind}] failed={fetch_key} error={safe_message(exc)}")
            flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
            continue
        processed += 1
        if processed % 20 == 0:
            flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
            print_phase_progress(f"player_season_{source_kind}", processed + failed, len(pending_players), processed, failed, fetch_key, len(rows))
        if limit is not None and processed >= limit:
            break
    flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
    print_phase_progress(f"player_season_{source_kind}", processed + failed, len(pending_players), processed, failed, "done", 0)


def collect_player_situations(
    client: StatizApiClient,
    data_dir: Path,
    source_kind: str,
    situation_codes: list[int],
    max_retries: int,
    retry_sleep_seconds: float,
    limit: int | None = None,
    start_day: date | None = None,
    end_day: date | None = None,
) -> None:
    if source_kind == "batter":
        targets = build_batter_targets(data_dir, start_day=start_day, end_day=end_day)
        data_path = data_dir / "raw_player_situation_batter.csv"
        log_path = data_dir / "_player_situation_batter_fetch_log.csv"
    elif source_kind == "pitcher":
        targets = build_pitcher_targets(data_dir, start_day=start_day, end_day=end_day)
        data_path = data_dir / "raw_player_situation_pitcher.csv"
        log_path = data_dir / "_player_situation_pitcher_fetch_log.csv"
    else:
        raise ValueError("source_kind must be 'batter' or 'pitcher'.")

    completed = load_success_keys(log_path)
    buffered_rows: list[dict] = []
    buffered_logs: list[dict] = []
    all_requests = [
        (p_no, year, situation_code)
        for p_no, year in targets
        for situation_code in situation_codes
    ]
    pending_requests = [
        item for item in all_requests if f"{item[1]}:{item[0]}:{item[2]}" not in completed
    ]
    print_phase_start(
        f"player_situation_{source_kind}",
        len(all_requests),
        len(all_requests) - len(pending_requests),
        len(pending_requests),
    )
    processed = 0
    failed = 0
    for p_no, year, situation_code in pending_requests:
            fetch_key = f"{year}:{p_no}:{situation_code}"
            try:
                response = request_with_retry(
                    client,
                    "prediction/playerSituation",
                    {"p_no": p_no, "year": year, "si": situation_code},
                    max_retries=max_retries,
                    retry_sleep_seconds=retry_sleep_seconds,
                )
                rows = flatten_nested_stat_response(source_kind, p_no, year, situation_code, response)
                buffered_rows.extend(rows)
                buffered_logs.append({"fetch_key": fetch_key, "status": "success", "row_count": len(rows), "fetched_at": iso_now(), "message": ""})
            except Exception as exc:
                failed += 1
                buffered_logs.append({"fetch_key": fetch_key, "status": "failed", "row_count": 0, "fetched_at": iso_now(), "message": safe_message(exc)})
                print(f"[player_situation_{source_kind}] failed={fetch_key} error={safe_message(exc)}")
                flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
                continue
            processed += 1
            if processed % 20 == 0:
                flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
                print_phase_progress(
                    f"player_situation_{source_kind}",
                    processed + failed,
                    len(pending_requests),
                    processed,
                    failed,
                    fetch_key,
                    len(rows),
                )
            if limit is not None and processed >= limit:
                flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
                return
    flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
    print_phase_progress(
        f"player_situation_{source_kind}",
        processed + failed,
        len(pending_requests),
        processed,
        failed,
        "done",
        0,
    )


def collect_team_records(
    client: StatizApiClient,
    data_dir: Path,
    source_kind: str,
    years: list[int],
    max_retries: int,
    retry_sleep_seconds: float,
    limit: int | None = None,
) -> None:
    if source_kind not in {"batting", "pitching"}:
        raise ValueError("source_kind must be 'batting' or 'pitching'.")

    data_path = data_dir / f"raw_team_record_{source_kind}.csv"
    log_path = data_dir / f"_team_record_{source_kind}_fetch_log.csv"
    completed = load_success_keys(log_path)
    query_variants = [
        {"pe": "", "we": "", "hr": "", "ha": "", "ii": ""},
        {"pe": "D30", "we": "", "hr": "", "ha": "", "ii": ""},
        {"pe": "", "we": "", "hr": "D", "ha": "", "ii": ""},
        {"pe": "", "we": "", "hr": "N", "ha": "", "ii": ""},
        {"pe": "", "we": "", "hr": "", "ha": "H", "ii": ""},
        {"pe": "", "we": "", "hr": "", "ha": "N", "ii": ""},
    ]
    buffered_rows: list[dict] = []
    buffered_logs: list[dict] = []
    all_requests = [(year, variant) for year in years for variant in query_variants]
    pending_requests = []
    for year, variant in all_requests:
        params = {"m2": source_kind, "year": year, **{k: v for k, v in variant.items() if v != ""}}
        fetch_key = "&".join(f"{key}={params[key]}" for key in sorted(params))
        if fetch_key not in completed:
            pending_requests.append((year, variant, fetch_key))
    print_phase_start(
        f"team_record_{source_kind}",
        len(all_requests),
        len(all_requests) - len(pending_requests),
        len(pending_requests),
    )
    processed = 0
    failed = 0
    for year, variant, fetch_key in pending_requests:
            params = {"m2": source_kind, "year": year, **{k: v for k, v in variant.items() if v != ""}}
            try:
                response = request_with_retry(
                    client,
                    "prediction/teamRecord",
                    params,
                    max_retries=max_retries,
                    retry_sleep_seconds=retry_sleep_seconds,
                )
                rows = flatten_team_record_response(source_kind, year, params, response)
                buffered_rows.extend(rows)
                buffered_logs.append({"fetch_key": fetch_key, "status": "success", "row_count": len(rows), "fetched_at": iso_now(), "message": ""})
            except Exception as exc:
                failed += 1
                buffered_logs.append({"fetch_key": fetch_key, "status": "failed", "row_count": 0, "fetched_at": iso_now(), "message": safe_message(exc)})
                print(f"[team_record_{source_kind}] failed={fetch_key} error={safe_message(exc)}")
                flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
                continue
            processed += 1
            if processed % 10 == 0:
                flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
                print_phase_progress(f"team_record_{source_kind}", processed + failed, len(pending_requests), processed, failed, fetch_key, len(rows))
            if limit is not None and processed >= limit:
                flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
                return
    flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
    print_phase_progress(f"team_record_{source_kind}", processed + failed, len(pending_requests), processed, failed, "done", 0)


def build_batter_targets(
    data_dir: Path,
    start_day: date | None = None,
    end_day: date | None = None,
) -> list[tuple[int, int]]:
    lineups_path = data_dir / "raw_lineups.csv"
    games_path = data_dir / "raw_games.csv"
    if not lineups_path.exists() or not games_path.exists():
        raise FileNotFoundError(
            "raw_lineups.csv and raw_games.csv are required before collecting batter-day data."
        )

    lineups = pd.read_csv(lineups_path, encoding="utf-8-sig")
    game_cols = ["s_no", "year"]
    all_game_cols = pd.read_csv(games_path, encoding="utf-8-sig", nrows=0).columns
    if start_day is not None or end_day is not None:
        game_cols.extend([col for col in ["month", "day"] if col in all_game_cols])
    games = pd.read_csv(games_path, encoding="utf-8-sig", usecols=game_cols)
    if start_day is not None or end_day is not None:
        games = games.copy()
        games["game_date"] = pd.to_datetime(
            dict(year=games["year"], month=games["month"], day=games["day"]),
            errors="coerce",
        )
        if start_day is not None:
            games = games.loc[games["game_date"] >= pd.Timestamp(start_day)]
        if end_day is not None:
            games = games.loc[games["game_date"] <= pd.Timestamp(end_day)]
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


def build_pitcher_targets(
    data_dir: Path,
    start_day: date | None = None,
    end_day: date | None = None,
) -> list[tuple[int, int]]:
    games_path = data_dir / "raw_games.csv"
    if not games_path.exists():
        raise FileNotFoundError(
            "raw_games.csv is required before collecting pitcher-day data."
        )

    games = pd.read_csv(games_path, encoding="utf-8-sig")
    if start_day is not None or end_day is not None:
        games = games.copy()
        games["game_date"] = pd.to_datetime(
            dict(year=games["year"], month=games["month"], day=games["day"]),
            errors="coerce",
        )
        if start_day is not None:
            games = games.loc[games["game_date"] >= pd.Timestamp(start_day)]
        if end_day is not None:
            games = games.loc[games["game_date"] <= pd.Timestamp(end_day)]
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
    start_day: date | None = None,
    end_day: date | None = None,
) -> None:
    if source_kind not in {"batter", "pitcher"}:
        raise ValueError("source_kind must be 'batter' or 'pitcher'.")

    if source_kind == "batter":
        targets = build_batter_targets(data_dir, start_day=start_day, end_day=end_day)
        data_path = data_dir / "raw_batter_day.csv"
        log_path = data_dir / "_batter_day_fetch_log.csv"
    else:
        targets = build_pitcher_targets(data_dir, start_day=start_day, end_day=end_day)
        data_path = data_dir / "raw_pitcher_day.csv"
        log_path = data_dir / "_pitcher_day_fetch_log.csv"

    completed = load_success_keys(log_path)
    buffered_rows: list[dict] = []
    buffered_logs: list[dict] = []
    pending_targets = [(p_no, year) for p_no, year in targets if f"{year}:{p_no}" not in completed]
    print_phase_start(f"{source_kind}_day", len(targets), len(targets) - len(pending_targets), len(pending_targets))
    processed = 0
    failed = 0

    for p_no, year in pending_targets:
        fetch_key = f"{year}:{p_no}"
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
            failed += 1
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
            flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
            continue
        processed += 1

        if processed % 20 == 0:
            flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
            print_phase_progress(f"{source_kind}_day", processed + failed, len(pending_targets), processed, failed, fetch_key, len(rows))

        if limit is not None and processed >= limit:
            break

    flush_buffers(data_path, log_path, buffered_rows, buffered_logs)
    print_phase_progress(f"{source_kind}_day", processed + failed, len(pending_targets), processed, failed, "done", 0)


def parse_args() -> argparse.Namespace:
    today = date.today()
    parser = argparse.ArgumentParser(
        description="Collect Statiz raw data into CSV files for model training."
    )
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
        ],
        default="all",
        help="Which data collection phase to run.",
    )
    parser.add_argument("--start-year", type=int, default=2023)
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
    parser.add_argument(
        "--credentials-path",
        type=Path,
        default=DEFAULT_CREDENTIALS_PATH,
        help="JSON file containing api_key and api_secret. Environment variables still take priority.",
    )
    parser.add_argument(
        "--situation-codes",
        type=str,
        default="2,5",
        help="Comma-separated playerSituation si values. Defaults to venue/opponent and pitch/bat type splits.",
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

    api_key, secret = load_credentials(args.notebook_path, credentials_path=args.credentials_path)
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
            start_day=start_day,
            end_day=end_day,
        )

    if args.phase in {"all", "boxscores"}:
        collect_game_boxscores(
            client,
            args.data_dir,
            max_retries=args.max_retries,
            retry_sleep_seconds=args.retry_sleep_seconds,
            limit=args.limit,
            start_day=start_day,
            end_day=end_day,
        )

    if args.phase in {"all", "batter-day"}:
        collect_player_days(
            client,
            args.data_dir,
            "batter",
            max_retries=args.max_retries,
            retry_sleep_seconds=args.retry_sleep_seconds,
            limit=args.limit,
            start_day=start_day,
            end_day=end_day,
        )

    if args.phase in {"all", "pitcher-day"}:
        collect_player_days(
            client,
            args.data_dir,
            "pitcher",
            max_retries=args.max_retries,
            retry_sleep_seconds=args.retry_sleep_seconds,
            limit=args.limit,
            start_day=start_day,
            end_day=end_day,
        )

    if args.phase in {"all", "player-season"}:
        for source_kind in ["batter", "pitcher"]:
            collect_player_seasons(
                client,
                args.data_dir,
                source_kind,
                max_retries=args.max_retries,
                retry_sleep_seconds=args.retry_sleep_seconds,
                limit=args.limit,
                start_day=start_day,
                end_day=end_day,
            )

    if args.phase == "player-situation":
        situation_codes = [int(item.strip()) for item in args.situation_codes.split(",") if item.strip()]
        for source_kind in ["batter", "pitcher"]:
            collect_player_situations(
                client,
                args.data_dir,
                source_kind,
                situation_codes=situation_codes,
                max_retries=args.max_retries,
                retry_sleep_seconds=args.retry_sleep_seconds,
                limit=args.limit,
                start_day=start_day,
                end_day=end_day,
            )

    if args.phase in {"all", "team-record"}:
        years = list(range(start_day.year, end_day.year + 1))
        for source_kind in ["batting", "pitching"]:
            collect_team_records(
                client,
                args.data_dir,
                source_kind,
                years=years,
                max_retries=args.max_retries,
                retry_sleep_seconds=args.retry_sleep_seconds,
                limit=args.limit,
            )

    print("Collection phase completed.")


if __name__ == "__main__":
    main()
