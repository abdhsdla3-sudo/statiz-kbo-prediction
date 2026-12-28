from __future__ import annotations

import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Iterable

import pandas as pd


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


def latest_raw_game_date(data_dir: str | Path) -> date | None:
    path = Path(data_dir) / "raw_games.csv"
    if not path.exists():
        return None
    games = pd.read_csv(path, usecols=["gameDate"], low_memory=False)
    dates = pd.to_datetime(
        pd.to_numeric(games["gameDate"], errors="coerce"),
        unit="s",
        errors="coerce",
    ).dt.date.dropna()
    return dates.max() if not dates.empty else None


def _date_range(start_day: date, end_day: date) -> list[date]:
    return [start_day + timedelta(days=offset) for offset in range((end_day - start_day).days + 1)]


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def _remove_log_keys(log_path: Path, keys: Iterable[str]) -> int:
    if not log_path.exists():
        return 0
    keys = {str(key) for key in keys}
    if not keys:
        return 0
    frame = pd.read_csv(log_path, low_memory=False)
    if "fetch_key" not in frame.columns:
        return 0
    before = len(frame)
    frame = frame.loc[~frame["fetch_key"].astype(str).isin(keys)].copy()
    removed = before - len(frame)
    if removed:
        _write_csv(log_path, frame)
    return removed


def _remove_games_for_dates(data_dir: Path, days: Iterable[date]) -> int:
    games_path = data_dir / "raw_games.csv"
    frame = _read_csv(games_path)
    if frame.empty:
        return 0

    wanted = {day.isoformat() for day in days}
    remove_mask = pd.Series(False, index=frame.index)

    if "query_date" in frame.columns:
        remove_mask = remove_mask | frame["query_date"].astype(str).isin(wanted)

    if "gameDate" in frame.columns:
        game_dates = pd.to_datetime(
            pd.to_numeric(frame["gameDate"], errors="coerce"),
            unit="s",
            errors="coerce",
        ).dt.date.astype(str)
        remove_mask = remove_mask | game_dates.isin(wanted)

    removed = int(remove_mask.sum())
    if removed:
        _write_csv(games_path, frame.loc[~remove_mask].copy())
    return removed


def _remove_lineups_for_snos(data_dir: Path, snos: Iterable[int]) -> int:
    lineups_path = data_dir / "raw_lineups.csv"
    frame = _read_csv(lineups_path)
    if frame.empty or "s_no" not in frame.columns:
        return 0

    wanted = {int(s_no) for s_no in snos}
    lineup_snos = pd.to_numeric(frame["s_no"], errors="coerce")
    remove_mask = lineup_snos.isin(wanted)
    removed = int(remove_mask.sum())
    if removed:
        _write_csv(lineups_path, frame.loc[~remove_mask].copy())
    return removed


def _dedupe_csv(path: Path, subset: list[str]) -> tuple[int, int]:
    frame = _read_csv(path)
    if frame.empty:
        return (0, 0)
    before = len(frame)
    subset = [column for column in subset if column in frame.columns]
    if subset:
        frame = frame.drop_duplicates(subset=subset, keep="last")
    else:
        frame = frame.drop_duplicates(keep="last")
    after = len(frame)
    if after != before:
        _write_csv(path, frame)
    return before, after


def dedupe_local_raw_data(data_dir: str | Path) -> dict[str, tuple[int, int]]:
    data_dir = Path(data_dir)
    return {
        "raw_games.csv": _dedupe_csv(data_dir / "raw_games.csv", ["s_no"]),
        "raw_lineups.csv": _dedupe_csv(
            data_dir / "raw_lineups.csv",
            ["s_no", "p_no", "t_code", "battingOrder", "position"],
        ),
        "raw_batter_day.csv": _dedupe_csv(
            data_dir / "raw_batter_day.csv",
            ["source_year", "source_p_no", "record_id", "p_no"],
        ),
        "raw_pitcher_day.csv": _dedupe_csv(
            data_dir / "raw_pitcher_day.csv",
            ["source_year", "source_p_no", "record_id", "p_no"],
        ),
    }


def _game_dates(frame: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(
        pd.to_numeric(frame["gameDate"], errors="coerce"),
        unit="s",
        errors="coerce",
    ).dt.date


def _snos_for_dates(data_dir: Path, days: Iterable[date]) -> list[int]:
    games_path = data_dir / "raw_games.csv"
    games = _read_csv(games_path)
    if games.empty or "gameDate" not in games.columns or "s_no" not in games.columns:
        return []
    wanted = set(days)
    game_dates = _game_dates(games)
    snos = pd.to_numeric(games.loc[game_dates.isin(wanted), "s_no"], errors="coerce").dropna()
    return sorted(snos.astype(int).unique().tolist())


def _player_day_target_keys(data_dir: Path, start_day: date, end_day: date) -> tuple[list[str], list[str]]:
    import collect_raw_data

    batter_targets = collect_raw_data.build_batter_targets(data_dir, start_day=start_day, end_day=end_day)
    pitcher_targets = collect_raw_data.build_pitcher_targets(data_dir, start_day=start_day, end_day=end_day)
    batter_keys = [f"{year}:{p_no}" for p_no, year in batter_targets]
    pitcher_keys = [f"{year}:{p_no}" for p_no, year in pitcher_targets]
    return batter_keys, pitcher_keys


def _run_collect_phase(
    project_dir: Path,
    data_dir: Path,
    credentials_path: Path,
    phase: str,
    start_day: date,
    end_day: date,
    sleep_seconds: float,
    max_retries: int,
    retry_sleep_seconds: float,
) -> None:
    args = [
        sys.executable,
        "collect_raw_data.py",
        "--phase",
        phase,
        "--start-date",
        start_day.isoformat(),
        "--end-date",
        end_day.isoformat(),
        "--data-dir",
        str(data_dir),
        "--credentials-path",
        str(credentials_path),
        "--sleep-seconds",
        str(sleep_seconds),
        "--max-retries",
        str(max_retries),
        "--retry-sleep-seconds",
        str(retry_sleep_seconds),
    ]
    print("실행 명령:")
    print(" ".join(map(str, args)))
    completed = subprocess.run(args, cwd=project_dir)
    if completed.returncode != 0:
        raise subprocess.CalledProcessError(completed.returncode, args)


def check_target_date_data(data_dir: str | Path, target_date: str) -> dict[str, pd.DataFrame | bool]:
    data_dir = Path(data_dir)
    target_day = pd.Timestamp(target_date).date()
    games_path = data_dir / "raw_games.csv"
    lineups_path = data_dir / "raw_lineups.csv"

    if not games_path.exists():
        raise FileNotFoundError(f"raw_games.csv not found: {games_path}")

    games = pd.read_csv(games_path, low_memory=False)
    if games.empty:
        raise RuntimeError("raw_games.csv is empty.")

    games = games.copy()
    games["game_date"] = pd.to_datetime(
        pd.to_numeric(games["gameDate"], errors="coerce"),
        unit="s",
        errors="coerce",
    ).dt.date
    games = games.loc[games["game_date"].eq(target_day)].copy()

    if games.empty:
        detail = pd.DataFrame()
        summary = pd.DataFrame(
            [
                {
                    "target_date": target_day.isoformat(),
                    "games": 0,
                    "sp_ready_games": 0,
                    "lineup_ready_games": 0,
                    "missing_sp_games": 0,
                    "missing_lineup_games": 0,
                    "ready_for_prediction": False,
                    "message": "해당 날짜 경기 일정이 raw_games.csv에 없습니다.",
                }
            ]
        )
        return {"summary": summary, "games": detail, "ready": False}

    games["s_no"] = pd.to_numeric(games["s_no"], errors="coerce").astype("Int64")
    for column in ["awayTeam", "homeTeam", "awaySP", "homeSP"]:
        if column in games.columns:
            games[column] = pd.to_numeric(games[column], errors="coerce")

    lineup_counts = pd.DataFrame(columns=["s_no", "t_code", "lineup_count"])
    if lineups_path.exists():
        lineups = pd.read_csv(lineups_path, low_memory=False)
        if not lineups.empty and {"s_no", "t_code", "starting", "battingOrder"}.issubset(lineups.columns):
            lineups = lineups.copy()
            lineups["s_no"] = pd.to_numeric(lineups["s_no"], errors="coerce")
            lineups["t_code"] = pd.to_numeric(lineups["t_code"], errors="coerce")
            lineups["battingOrder"] = pd.to_numeric(lineups["battingOrder"], errors="coerce")
            lineups = lineups.loc[
                lineups["starting"].astype(str).str.upper().eq("Y")
                & lineups["battingOrder"].between(1, 9)
            ].copy()
            lineup_counts = (
                lineups.groupby(["s_no", "t_code"], as_index=False)
                .size()
                .rename(columns={"size": "lineup_count"})
            )

    detail = games[
        [
            column
            for column in [
                "s_no",
                "game_date",
                "state",
                "awayTeam",
                "homeTeam",
                "awaySP",
                "homeSP",
                "awaySPName",
                "homeSPName",
                "awayScore",
                "homeScore",
                "fetched_at",
            ]
            if column in games.columns
        ]
    ].copy()

    detail["awayTeamName"] = detail["awayTeam"].map(TEAM_NAME_MAP).fillna(detail["awayTeam"].astype("Int64").astype(str))
    detail["homeTeamName"] = detail["homeTeam"].map(TEAM_NAME_MAP).fillna(detail["homeTeam"].astype("Int64").astype(str))

    for side in ["away", "home"]:
        team_column = f"{side}Team"
        counts = lineup_counts.rename(
            columns={
                "t_code": team_column,
                "lineup_count": f"{side}_lineup_count",
            }
        )[["s_no", team_column, f"{side}_lineup_count"]]
        detail = detail.merge(counts, on=["s_no", team_column], how="left")
        detail[f"{side}_lineup_count"] = detail[f"{side}_lineup_count"].fillna(0).astype(int)

    detail["away_sp_ready"] = detail["awaySPName"].notna() & detail["awaySP"].fillna(0).ne(0)
    detail["home_sp_ready"] = detail["homeSPName"].notna() & detail["homeSP"].fillna(0).ne(0)
    detail["sp_ready"] = detail["away_sp_ready"] & detail["home_sp_ready"]
    detail["lineup_ready"] = detail["away_lineup_count"].ge(9) & detail["home_lineup_count"].ge(9)
    detail["ready_for_prediction"] = detail["sp_ready"] & detail["lineup_ready"]

    display_columns = [
        "s_no",
        "game_date",
        "awayTeamName",
        "homeTeamName",
        "awaySPName",
        "homeSPName",
        "away_lineup_count",
        "home_lineup_count",
        "sp_ready",
        "lineup_ready",
        "ready_for_prediction",
        "state",
        "fetched_at",
    ]
    detail = detail[[column for column in display_columns if column in detail.columns]].sort_values("s_no").reset_index(drop=True)

    games_count = len(detail)
    sp_ready_games = int(detail["sp_ready"].sum()) if games_count else 0
    lineup_ready_games = int(detail["lineup_ready"].sum()) if games_count else 0
    ready = bool(games_count > 0 and detail["ready_for_prediction"].all())

    summary = pd.DataFrame(
        [
            {
                "target_date": target_day.isoformat(),
                "games": games_count,
                "sp_ready_games": sp_ready_games,
                "lineup_ready_games": lineup_ready_games,
                "missing_sp_games": games_count - sp_ready_games,
                "missing_lineup_games": games_count - lineup_ready_games,
                "ready_for_prediction": ready,
                "message": "예측 가능" if ready else "일정/선발/라인업 중 부족한 항목이 있습니다.",
            }
        ]
    )
    return {"summary": summary, "games": detail, "ready": ready}


def refresh_data_to_target_date(
    project_dir: str | Path,
    data_dir: str | Path,
    credentials_path: str | Path,
    target_date: str,
    update_start_date: str | None = None,
    refresh_recent_days: int = 3,
    sleep_seconds: float = 1.0,
    max_retries: int = 3,
    retry_sleep_seconds: float = 5.0,
    run_data_update: bool = True,
    collect_player_days: bool = True,
) -> dict[str, object]:
    project_dir = Path(project_dir)
    data_dir = Path(data_dir)
    credentials_path = Path(credentials_path)
    target_day = pd.Timestamp(target_date).date()

    latest_day = latest_raw_game_date(data_dir)
    if update_start_date:
        start_day = pd.Timestamp(update_start_date).date()
    elif latest_day is None:
        start_day = date(target_day.year, 1, 1)
    else:
        start_day = min(latest_day + timedelta(days=1), target_day)

    # Recently collected future schedules often contain empty SP/lineup data.
    # Re-check a small recent window so stale "success with empty rows" logs do not block updates.
    recent_start_day = target_day - timedelta(days=max(0, int(refresh_recent_days)))
    start_day = min(start_day, recent_start_day)
    if start_day > target_day:
        start_day = target_day

    refresh_days = _date_range(start_day, target_day)
    result: dict[str, object] = {
        "target_day": target_day.isoformat(),
        "update_start_day": start_day.isoformat(),
        "refresh_days": [day.isoformat() for day in refresh_days],
        "data_dir": str(data_dir),
    }

    print("target_day =", target_day)
    print("update_start_day =", start_day)
    print("refresh_days =", ", ".join(result["refresh_days"]))
    print("data_dir =", data_dir)

    if not run_data_update:
        print("RUN_DATA_UPDATE=False 이므로 API 수집을 건너뜁니다.")
        result["latest_raw_game_date"] = latest_raw_game_date(data_dir)
        return result

    schedule_keys = [day.isoformat() for day in refresh_days]
    removed_schedule_logs = _remove_log_keys(data_dir / "_schedule_fetch_log.csv", schedule_keys)
    removed_game_rows = _remove_games_for_dates(data_dir, refresh_days)
    result["removed_schedule_logs"] = removed_schedule_logs
    result["removed_game_rows"] = removed_game_rows
    print("removed_schedule_logs =", removed_schedule_logs)
    print("removed_game_rows =", removed_game_rows)

    _run_collect_phase(
        project_dir,
        data_dir,
        credentials_path,
        "schedules",
        start_day,
        target_day,
        sleep_seconds,
        max_retries,
        retry_sleep_seconds,
    )
    result["dedupe_after_schedules"] = dedupe_local_raw_data(data_dir)

    refreshed_snos = _snos_for_dates(data_dir, refresh_days)
    result["refreshed_snos"] = refreshed_snos
    removed_lineup_logs = _remove_log_keys(data_dir / "_lineup_fetch_log.csv", [str(s_no) for s_no in refreshed_snos])
    removed_lineup_rows = _remove_lineups_for_snos(data_dir, refreshed_snos)
    result["removed_lineup_logs"] = removed_lineup_logs
    result["removed_lineup_rows"] = removed_lineup_rows
    print("refreshed_snos =", refreshed_snos)
    print("removed_lineup_logs =", removed_lineup_logs)
    print("removed_lineup_rows =", removed_lineup_rows)

    _run_collect_phase(
        project_dir,
        data_dir,
        credentials_path,
        "lineups",
        start_day,
        target_day,
        sleep_seconds,
        max_retries,
        retry_sleep_seconds,
    )
    result["dedupe_after_lineups"] = dedupe_local_raw_data(data_dir)

    if not collect_player_days:
        print("collect_player_days=False, skipping batter-day/pitcher-day collection.")
        result["removed_batter_day_logs"] = 0
        result["removed_pitcher_day_logs"] = 0
        result["dedupe_final"] = dedupe_local_raw_data(data_dir)
        result["latest_raw_game_date"] = latest_raw_game_date(data_dir)
        print("latest_raw_game_date =", result["latest_raw_game_date"])
        return result

    batter_keys, pitcher_keys = _player_day_target_keys(data_dir, start_day, target_day)
    removed_batter_logs = _remove_log_keys(data_dir / "_batter_day_fetch_log.csv", batter_keys)
    removed_pitcher_logs = _remove_log_keys(data_dir / "_pitcher_day_fetch_log.csv", pitcher_keys)
    result["removed_batter_day_logs"] = removed_batter_logs
    result["removed_pitcher_day_logs"] = removed_pitcher_logs
    print("removed_batter_day_logs =", removed_batter_logs)
    print("removed_pitcher_day_logs =", removed_pitcher_logs)

    _run_collect_phase(
        project_dir,
        data_dir,
        credentials_path,
        "batter-day",
        start_day,
        target_day,
        sleep_seconds,
        max_retries,
        retry_sleep_seconds,
    )
    _run_collect_phase(
        project_dir,
        data_dir,
        credentials_path,
        "pitcher-day",
        start_day,
        target_day,
        sleep_seconds,
        max_retries,
        retry_sleep_seconds,
    )
    result["dedupe_final"] = dedupe_local_raw_data(data_dir)
    result["latest_raw_game_date"] = latest_raw_game_date(data_dir)
    print("latest_raw_game_date =", result["latest_raw_game_date"])
    return result
