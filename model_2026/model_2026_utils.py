from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import json
from pathlib import Path
import shutil
from typing import Iterable
import sys

import numpy as np
import pandas as pd


WORKSPACE_DIR = Path(__file__).resolve().parent
CODEX_CODE_DIR = WORKSPACE_DIR.parent / "Codex코드"
DEFAULT_NOTEBOOK_PATH = CODEX_CODE_DIR / "api코드만.ipynb"
DEFAULT_OUTPUT_DIR = WORKSPACE_DIR / "outputs"
RETRAIN_MODEL_ROOT = WORKSPACE_DIR.parent / "재학습 모델"


if str(CODEX_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODEX_CODE_DIR))


from statiz_api_client import StatizApiClient, load_credentials  # noqa: E402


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

RAW_SOURCE_FILES = [
    "raw_games.csv",
    "raw_lineups.csv",
    "raw_batter_day.csv",
    "raw_pitcher_day.csv",
]


@dataclass
class WindowConfig:
    target_date: date
    start_date: date
    end_date: date

    @classmethod
    def from_strings(cls, target_date: str, start_date: str, end_date: str) -> "WindowConfig":
        return cls(
            target_date=date.fromisoformat(target_date),
            start_date=date.fromisoformat(start_date),
            end_date=date.fromisoformat(end_date),
        )

    def validate(self) -> None:
        if self.start_date > self.end_date:
            raise ValueError("START_DATE cannot be later than END_DATE.")
        if self.end_date >= self.target_date:
            raise ValueError("END_DATE must be earlier than TARGET_DATE.")


def resolve_default_source_data_dir() -> Path:
    codex_data_dir = CODEX_CODE_DIR / "data"
    if (codex_data_dir / "raw_games.csv").exists():
        return codex_data_dir

    if RETRAIN_MODEL_ROOT.exists():
        snapshot_dirs = sorted(
            [
                path / "data_snapshot"
                for path in RETRAIN_MODEL_ROOT.iterdir()
                if path.is_dir() and (path / "data_snapshot" / "raw_games.csv").exists()
            ]
        )
        if snapshot_dirs:
            return snapshot_dirs[-1]

    return codex_data_dir


UPSTREAM_SOURCE_DATA_DIR = resolve_default_source_data_dir()
LOCAL_SOURCE_DATA_DIR = WORKSPACE_DIR / "data"
LOCAL_SOURCE_MANIFEST_PATH = LOCAL_SOURCE_DATA_DIR / "_source_manifest.json"
DEFAULT_SOURCE_DATA_DIR = LOCAL_SOURCE_DATA_DIR


def ensure_local_source_data_dir(
    upstream_source_dir: Path | str | None = None,
    force_refresh: bool = False,
) -> Path:
    upstream_dir = Path(upstream_source_dir) if upstream_source_dir is not None else UPSTREAM_SOURCE_DATA_DIR
    local_dir = LOCAL_SOURCE_DATA_DIR
    local_dir.mkdir(parents=True, exist_ok=True)

    copied_files: list[str] = []
    for filename in RAW_SOURCE_FILES:
        source_path = upstream_dir / filename
        if not source_path.exists():
            raise FileNotFoundError(f"Missing source data file: {source_path}")
        destination_path = local_dir / filename
        should_copy = (
            force_refresh
            or not destination_path.exists()
            or source_path.stat().st_mtime > destination_path.stat().st_mtime
        )
        if should_copy:
            shutil.copy2(source_path, destination_path)
            copied_files.append(filename)

    manifest = {
        "local_data_dir": str(local_dir),
        "upstream_source_dir": str(upstream_dir),
        "copied_files": copied_files,
        "checked_at": datetime.now().isoformat(timespec="seconds"),
    }
    LOCAL_SOURCE_MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return local_dir


def read_local_source_manifest() -> dict[str, object]:
    if not LOCAL_SOURCE_MANIFEST_PATH.exists():
        return {}
    return json.loads(LOCAL_SOURCE_MANIFEST_PATH.read_text(encoding="utf-8"))


def resolve_runtime_source_data_dir(source_data_dir: Path | str = DEFAULT_SOURCE_DATA_DIR) -> Path:
    source_data_dir = Path(source_data_dir)
    if source_data_dir == LOCAL_SOURCE_DATA_DIR:
        return ensure_local_source_data_dir()
    return source_data_dir


def build_client(
    notebook_path: Path | str = DEFAULT_NOTEBOOK_PATH,
    sleep_seconds: float = 1.0,
) -> StatizApiClient:
    api_key, secret = load_credentials(notebook_path)
    return StatizApiClient(api_key=api_key, secret=secret, sleep_seconds=sleep_seconds)


def flatten_schedule_response(query_day: date, response: dict) -> list[dict]:
    key = query_day.strftime("%m%d")
    records = response.get(key, [])
    if not isinstance(records, list):
        return []
    return [dict(record) for record in records if isinstance(record, dict)]


def normalize_games(rows: Iterable[dict]) -> pd.DataFrame:
    games = pd.DataFrame(list(rows))
    if games.empty:
        return games
    for col in GAME_NUMERIC_COLS:
        if col in games.columns:
            games[col] = pd.to_numeric(games[col], errors="coerce")
    games["game_date"] = pd.to_datetime(
        dict(year=games["year"], month=games["month"], day=games["day"]),
        errors="coerce",
    )
    if "hm" in games.columns:
        games["start_datetime"] = pd.to_datetime(
            games["game_date"].dt.strftime("%Y-%m-%d") + " " + games["hm"].fillna("00:00:00"),
            errors="coerce",
        )
    games = games.sort_values(["game_date", "s_no"]).drop_duplicates("s_no")
    if "leagueType" in games.columns:
        games = games.loc[games["leagueType"] == 10100].copy()
    return games


def fetch_games_for_date(client: StatizApiClient, target_day: date) -> pd.DataFrame:
    response = client.request_json(
        "prediction/gameSchedule",
        {"year": target_day.year, "month": target_day.month, "day": target_day.day},
    )
    games = normalize_games(flatten_schedule_response(target_day, response))
    if games.empty:
        raise RuntimeError(f"No regular-season games found for {target_day.isoformat()}.")
    return games


def flatten_lineup_response(s_no: int, response: dict) -> list[dict]:
    rows: list[dict] = []
    for response_team_key, players in response.items():
        if not isinstance(players, list):
            continue
        for player in players:
            if isinstance(player, dict):
                row = dict(player)
                row["source_s_no"] = s_no
                row["response_team_key"] = response_team_key
                rows.append(row)
    return rows


def normalize_lineups(rows: Iterable[dict]) -> pd.DataFrame:
    lineups = pd.DataFrame(list(rows))
    if lineups.empty:
        return lineups
    for col in LINEUP_NUMERIC_COLS:
        if col in lineups.columns:
            lineups[col] = pd.to_numeric(lineups[col], errors="coerce")
    return lineups


def fetch_lineups_for_games(client: StatizApiClient, games: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for s_no in games["s_no"].dropna().astype(int).tolist():
        response = client.request_json("prediction/gameLineup", {"s_no": s_no})
        rows.extend(flatten_lineup_response(s_no, response))
    return normalize_lineups(rows)


def lineup_status_table(games: pd.DataFrame, lineups: pd.DataFrame) -> pd.DataFrame:
    if lineups.empty:
        status = games[["s_no", "awayTeam", "homeTeam"]].copy()
        status["away_ready"] = False
        status["home_ready"] = False
        return status

    counts = (
        lineups.loc[
            pd.to_numeric(lineups["battingOrder"], errors="coerce").between(1, 9, inclusive="both")
            & (pd.to_numeric(lineups["position"], errors="coerce") != 1)
        ]
        .groupby(["source_s_no", "t_code"])
        .size()
        .rename("count")
        .reset_index()
    )

    rows: list[dict] = []
    for game in games.itertuples(index=False):
        away_count = counts.loc[
            (counts["source_s_no"] == game.s_no) & (counts["t_code"] == game.awayTeam),
            "count",
        ]
        home_count = counts.loc[
            (counts["source_s_no"] == game.s_no) & (counts["t_code"] == game.homeTeam),
            "count",
        ]
        rows.append(
            {
                "s_no": int(game.s_no),
                "awayTeam": TEAM_NAME_MAP.get(int(game.awayTeam), str(game.awayTeam)),
                "homeTeam": TEAM_NAME_MAP.get(int(game.homeTeam), str(game.homeTeam)),
                "away_ready": bool(not away_count.empty and int(away_count.iloc[0]) >= 9),
                "home_ready": bool(not home_count.empty and int(home_count.iloc[0]) >= 9),
            }
        )
    return pd.DataFrame(rows)


def probability_to_submission_pct(probabilities: Iterable[float]) -> np.ndarray:
    raw = np.array(list(probabilities), dtype=float)
    pct = np.round(np.clip(raw * 100.0, 0.01, 99.99), 2)
    pct = np.where((pct == 50.00) & (raw >= 0.5), 50.01, pct)
    pct = np.where((pct == 50.00) & (raw < 0.5), 49.99, pct)
    return pct


def build_submission_frame(predictions: pd.DataFrame) -> pd.DataFrame:
    required = {"s_no", "pred_home_win_pct"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"predictions is missing required columns: {sorted(missing)}")
    submission = predictions[["s_no", "pred_home_win_pct"]].copy()
    submission = submission.rename(columns={"pred_home_win_pct": "percent"})
    submission["s_no"] = pd.to_numeric(submission["s_no"], errors="coerce").astype("Int64")
    submission["percent"] = pd.to_numeric(submission["percent"], errors="coerce").round(2)
    return submission


def save_submission_csv(
    submission: pd.DataFrame,
    target_date: str | date,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target_label = target_date if isinstance(target_date, str) else target_date.isoformat()
    output_path = output_dir / f"submission_ready_{target_label}.csv"
    submission.to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path


def submit_predictions(
    client: StatizApiClient,
    submission: pd.DataFrame,
    dry_run: bool = True,
) -> pd.DataFrame:
    rows: list[dict] = []
    for item in submission.itertuples(index=False):
        payload = {"s_no": int(item.s_no), "percent": float(item.percent)}
        if dry_run:
            rows.append(
                {
                    "s_no": int(item.s_no),
                    "percent": float(item.percent),
                    "status": "dry_run",
                    "response": "",
                }
            )
            continue
        response = client.request_json("prediction/savePrediction", payload, method="POST")
        rows.append(
            {
                "s_no": int(item.s_no),
                "percent": float(item.percent),
                "status": "submitted",
                "response": str(response),
            }
        )
    return pd.DataFrame(rows)


def load_window_source_data(
    start_date: str | date,
    end_date: str | date,
    source_data_dir: Path | str = DEFAULT_SOURCE_DATA_DIR,
) -> dict[str, pd.DataFrame]:
    source_data_dir = resolve_runtime_source_data_dir(source_data_dir)
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)

    games = pd.read_csv(source_data_dir / "raw_games.csv", encoding="utf-8-sig")
    games["game_date"] = pd.to_datetime(
        dict(
            year=pd.to_numeric(games["year"], errors="coerce"),
            month=pd.to_numeric(games["month"], errors="coerce"),
            day=pd.to_numeric(games["day"], errors="coerce"),
        ),
        errors="coerce",
    )
    games = games.loc[(games["game_date"] >= start_ts) & (games["game_date"] <= end_ts)].copy()

    lineups = pd.read_csv(source_data_dir / "raw_lineups.csv", encoding="utf-8-sig")
    source_game_col = "source_s_no" if "source_s_no" in lineups.columns else "s_no"
    valid_games = set(pd.to_numeric(games["s_no"], errors="coerce").dropna().astype(int).tolist())
    lineups = lineups.loc[pd.to_numeric(lineups[source_game_col], errors="coerce").isin(valid_games)].copy()

    batter = pd.read_csv(source_data_dir / "raw_batter_day.csv", encoding="utf-8-sig")
    batter["game_date"] = pd.to_datetime(
        batter["source_year"].astype(str) + "-" + batter["gameDate"].astype(str),
        format="%Y-%m-%d",
        errors="coerce",
    )
    batter = batter.loc[(batter["game_date"] >= start_ts) & (batter["game_date"] <= end_ts)].copy()

    pitcher = pd.read_csv(source_data_dir / "raw_pitcher_day.csv", encoding="utf-8-sig")
    pitcher["game_date"] = pd.to_datetime(
        pitcher["source_year"].astype(str) + "-" + pitcher["gameDate"].astype(str),
        format="%Y-%m-%d",
        errors="coerce",
    )
    pitcher = pitcher.loc[(pitcher["game_date"] >= start_ts) & (pitcher["game_date"] <= end_ts)].copy()

    return {
        "games": games,
        "lineups": lineups,
        "batter_day": batter,
        "pitcher_day": pitcher,
    }
