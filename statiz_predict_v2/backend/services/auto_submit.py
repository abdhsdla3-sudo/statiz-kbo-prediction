from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from services.jobs import JobManager


KST = ZoneInfo("Asia/Seoul")


def normalize_hm(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.isdigit() and len(text) <= 4:
        text = text.zfill(4)
        return f"{text[:2]}:{text[2:]}:00"
    if len(text.split(":")) == 2:
        return f"{text}:00"
    return text


def infer_companion_prediction_path(path: Path) -> Path | None:
    name = path.name
    if not name.startswith("submission_ready_"):
        return None
    return path.with_name(name.replace("submission_ready_", "predictions_", 1))


def load_schedule_times(data_dir: Path, prediction_path: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    companion_path = infer_companion_prediction_path(prediction_path)
    if companion_path and companion_path.exists():
        prediction_frame = pd.read_csv(companion_path, encoding="utf-8-sig")
        cols = [col for col in ["s_no", "game_date", "hm", "start_time", "game_time"] if col in prediction_frame.columns]
        if "s_no" in cols and "game_date" in cols:
            frames.append(prediction_frame[cols].copy())

    raw_games_path = data_dir / "raw_games.csv"
    if raw_games_path.exists():
        raw = pd.read_csv(raw_games_path, encoding="utf-8-sig", low_memory=False)
        cols = [col for col in ["s_no", "query_date", "game_date", "hm"] if col in raw.columns]
        if "s_no" in cols:
            schedule = raw[cols].copy()
            if "game_date" not in schedule.columns and "query_date" in schedule.columns:
                schedule["game_date"] = schedule["query_date"]
            frames.append(schedule)

    if not frames:
        return pd.DataFrame(columns=["s_no", "game_start_at"])

    merged = pd.concat(frames, ignore_index=True, sort=False)
    merged["s_no"] = pd.to_numeric(merged["s_no"], errors="coerce")
    merged = merged.dropna(subset=["s_no"]).copy()
    merged["s_no"] = merged["s_no"].astype(int)
    if "game_date" not in merged.columns:
        return pd.DataFrame(columns=["s_no", "game_start_at"])

    time_source = None
    for candidate in ["hm", "start_time", "game_time"]:
        if candidate in merged.columns:
            time_source = candidate
            break
    if time_source is None:
        return pd.DataFrame(columns=["s_no", "game_start_at"])

    merged["game_date"] = pd.to_datetime(merged["game_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    merged["start_time"] = merged[time_source].map(normalize_hm)
    merged = merged.dropna(subset=["game_date", "start_time"]).copy()
    merged["game_start_at"] = pd.to_datetime(
        merged["game_date"] + " " + merged["start_time"],
        errors="coerce",
    )
    merged = merged.dropna(subset=["game_start_at"]).copy()
    merged["game_start_at"] = merged["game_start_at"].dt.tz_localize(KST, nonexistent="shift_forward", ambiguous="NaT")
    return merged.sort_values("game_start_at").drop_duplicates("s_no", keep="last")[["s_no", "game_start_at"]]


def calculate_auto_submit_time(
    data_dir: Path,
    submission_path: Path,
    minutes_before_start: int,
    cutoff_minutes: int,
) -> pd.Timestamp:
    rows = pd.read_csv(submission_path, encoding="utf-8-sig")
    if "s_no" not in rows.columns:
        raise ValueError(f"제출 파일에 s_no 컬럼이 없습니다: {submission_path}")

    target_snos = set(pd.to_numeric(rows["s_no"], errors="coerce").dropna().astype(int).tolist())
    schedule = load_schedule_times(data_dir, submission_path)
    schedule = schedule.loc[schedule["s_no"].isin(target_snos)].copy()
    if schedule.empty:
        raise ValueError("경기 시작 시간을 찾을 수 없어 자동 제출 예약을 만들 수 없습니다.")

    now = pd.Timestamp.now(tz=KST)
    schedule["auto_submit_at"] = schedule["game_start_at"] - pd.Timedelta(minutes=minutes_before_start)
    schedule["deadline_at"] = schedule["game_start_at"] - pd.Timedelta(minutes=cutoff_minutes)

    future_auto_times = schedule.loc[schedule["auto_submit_at"] >= now, "auto_submit_at"]
    if not future_auto_times.empty:
        return future_auto_times.min()

    open_games = schedule.loc[now < schedule["deadline_at"]]
    if not open_games.empty:
        return now

    raise ValueError("이미 모든 경기의 제출 마감 시간이 지났습니다.")


@dataclass
class AutoSubmitTask:
    id: str
    key: str
    target_date: str
    scenario: str | None
    run_at: str
    minutes_before_start: int
    cutoff_minutes: int
    command: list[str]
    cwd: Path
    status: str = "scheduled"
    created_at: str = field(default_factory=lambda: datetime.now(tz=KST).isoformat(timespec="seconds"))
    job_id: str | None = None

    def to_dict(self, job: object | None = None) -> dict[str, object]:
        job_status = getattr(job, "status", None)
        status = self.status
        if job_status in {"running", "queued"}:
            status = "running"
        elif job_status in {"success", "failed"}:
            status = job_status

        return {
            "id": self.id,
            "status": status,
            "target_date": self.target_date,
            "scenario": self.scenario,
            "run_at": self.run_at,
            "minutes_before_start": self.minutes_before_start,
            "cutoff_minutes": self.cutoff_minutes,
            "created_at": self.created_at,
            "job_id": self.job_id,
            "job_status": job_status,
        }


class AutoSubmitScheduler:
    def __init__(self, job_manager: JobManager) -> None:
        self._job_manager = job_manager
        self._tasks: dict[str, AutoSubmitTask] = {}
        self._timers: dict[str, threading.Timer] = {}
        self._key_to_id: dict[str, str] = {}
        self._lock = threading.Lock()

    def schedule(
        self,
        *,
        target_date: str,
        scenario: str | None,
        run_at: pd.Timestamp,
        minutes_before_start: int,
        cutoff_minutes: int,
        command: list[str],
        cwd: Path,
    ) -> AutoSubmitTask:
        key = f"{target_date}::{scenario or ''}"
        with self._lock:
            old_id = self._key_to_id.get(key)
            if old_id:
                self._cancel_locked(old_id)

            task = AutoSubmitTask(
                id=uuid.uuid4().hex,
                key=key,
                target_date=target_date,
                scenario=scenario,
                run_at=run_at.isoformat(),
                minutes_before_start=minutes_before_start,
                cutoff_minutes=cutoff_minutes,
                command=command,
                cwd=cwd,
            )
            self._tasks[task.id] = task
            self._key_to_id[key] = task.id
            delay_seconds = max(0.0, (run_at.to_pydatetime() - datetime.now(tz=KST)).total_seconds())
            timer = threading.Timer(delay_seconds, self._fire, args=(task.id,))
            timer.daemon = True
            self._timers[task.id] = timer
            timer.start()
            return task

    def cancel(self, task_id: str) -> AutoSubmitTask | None:
        with self._lock:
            return self._cancel_locked(task_id)

    def get(self, task_id: str) -> AutoSubmitTask | None:
        with self._lock:
            return self._tasks.get(task_id)

    def list_recent(self) -> list[dict[str, object]]:
        with self._lock:
            tasks = sorted(self._tasks.values(), key=lambda item: item.created_at, reverse=True)[:25]
        return [task.to_dict(self._job_manager.get(task.job_id) if task.job_id else None) for task in tasks]

    def _cancel_locked(self, task_id: str) -> AutoSubmitTask | None:
        task = self._tasks.get(task_id)
        if task is None:
            return None
        timer = self._timers.pop(task_id, None)
        if timer is not None:
            timer.cancel()
        if task.status == "scheduled":
            task.status = "cancelled"
        self._key_to_id.pop(task.key, None)
        return task

    def _fire(self, task_id: str) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or task.status != "scheduled":
                return
            task.status = "running"
            self._timers.pop(task_id, None)

        job = self._job_manager.start("auto-submit", task.command, task.cwd)
        with self._lock:
            task.job_id = job.id
