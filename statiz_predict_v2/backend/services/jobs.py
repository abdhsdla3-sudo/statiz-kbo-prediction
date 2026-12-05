from __future__ import annotations

import subprocess
import threading
import uuid
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal


JobStatus = Literal["queued", "running", "success", "failed"]


@dataclass
class Job:
    id: str
    kind: str
    command: list[str]
    cwd: Path
    status: JobStatus = "queued"
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    started_at: str | None = None
    finished_at: str | None = None
    returncode: int | None = None
    logs: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "returncode": self.returncode,
            "command": self.command,
            "logs": self.logs,
            "error": self.error,
        }


class JobManager:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._run_lock = threading.Lock()

    def start(self, kind: str, command: list[str], cwd: Path) -> Job:
        job = Job(id=uuid.uuid4().hex, kind=kind, command=command, cwd=cwd)
        with self._lock:
            self._jobs[job.id] = job
        thread = threading.Thread(target=self._run, args=(job.id,), daemon=True)
        thread.start()
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_recent(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda item: item.created_at, reverse=True)[:25]

    def _append_log(self, job: Job, line: str) -> None:
        with self._lock:
            job.logs.append(line.rstrip("\n"))
            if len(job.logs) > 2000:
                job.logs = job.logs[-2000:]

    def _run(self, job_id: str) -> None:
        job = self.get(job_id)
        if job is None:
            return

        with self._lock:
            job.status = "running"
            job.started_at = datetime.now().isoformat(timespec="seconds")

        try:
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            with self._run_lock:
                process = subprocess.Popen(
                    job.command,
                    cwd=str(job.cwd),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=env,
                )
                assert process.stdout is not None
                for line in process.stdout:
                    self._append_log(job, line)
                returncode = process.wait()
            with self._lock:
                job.returncode = returncode
                job.status = "success" if returncode == 0 else "failed"
                if returncode != 0:
                    job.error = f"프로세스가 종료 코드 {returncode}로 실패했습니다."
        except FileNotFoundError as exc:
            with self._lock:
                job.status = "failed"
                job.error = f"실행 파일을 찾을 수 없습니다: {exc}"
                job.logs.append(job.error)
        except Exception as exc:  # pragma: no cover - defensive runtime guard
            with self._lock:
                job.status = "failed"
                job.error = str(exc)
                job.logs.append(f"예상하지 못한 오류: {exc}")
        finally:
            with self._lock:
                job.finished_at = datetime.now().isoformat(timespec="seconds")
