from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from services.config import DashboardConfig, load_config
from services.auto_submit import AutoSubmitScheduler, calculate_auto_submit_time
from services.csv_reader import load_predictions, prediction_paths
from services.jobs import JobManager


app = FastAPI(title="KBO Statiz Prediction Dashboard API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CONFIG: DashboardConfig = load_config()
JOBS = JobManager()
AUTO_SUBMIT = AutoSubmitScheduler(JOBS)


class CollectRequest(BaseModel):
    collect_type: Literal["full", "recent"] = Field(..., description="full 또는 recent")
    collect_start_date: str | None = None
    collect_end_date: str | None = None
    recent_target_date: str | None = None
    lookback_days: int = 14
    sleep_seconds: float | None = None


class PredictRequest(BaseModel):
    predict_target_date: str
    manifest_path: str | None = None
    scenario: str | None = None
    ensemble_average: bool = True
    history_lookback_days: int | None = 14
    sleep_seconds: float | None = None


class SubmitRequest(BaseModel):
    predict_target_date: str
    scenario: str | None = None
    sleep_seconds: float | None = None
    allow_equal_50: bool = False
    skip_closed: bool = True
    cutoff_minutes: int = 15


class AutoSubmitRequest(SubmitRequest):
    minutes_before_start: int = 20


def _ensure_path(path: Path, label: str) -> None:
    if not path.exists():
        raise HTTPException(status_code=400, detail=f"{label} 경로를 찾을 수 없습니다: {path}")


def _script(name: str) -> str:
    path = CONFIG.project_dir / name
    _ensure_path(path, name)
    return str(path)


def _manifest_path(override: str | None = None) -> Path:
    if override:
        path = Path(override)
        if not path.is_absolute():
            path = (CONFIG.project_dir / path).resolve()
        return path
    return CONFIG.manifest_path


def _scenario_manifest_path(scenario: str | None, override: str | None = None) -> Path:
    if override:
        return _manifest_path(override)
    if scenario:
        return CONFIG.data_dir / "model_outputs" / scenario / "enhanced_manifest.json"
    return CONFIG.manifest_path


def _read_manifest(path: Path) -> dict[str, object]:
    _ensure_path(path, "manifest")
    return json.loads(path.read_text(encoding="utf-8"))


def _best_model_path(manifest_path: Path) -> Path:
    manifest = _read_manifest(manifest_path)
    raw_path = manifest.get("best_model_path")
    if not raw_path:
        raise HTTPException(status_code=400, detail="manifest에 best_model_path가 없습니다.")
    path = Path(raw_path)
    if path.is_absolute():
        return path
    candidates = [
        (CONFIG.project_dir / path).resolve(),
        (manifest_path.parent / path).resolve(),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _metric_summary(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    try:
        import pandas as pd

        frame = pd.read_csv(path)
        if frame.empty:
            return {}
        row = frame.iloc[0].to_dict()
        return {
            "top_model": row.get("model"),
            "top_candidate": row.get("candidate"),
            "mean_accuracy": row.get("mean_accuracy"),
            "mean_logloss": row.get("mean_logloss"),
            "mean_brier": row.get("mean_brier"),
            "mean_roc_auc": row.get("mean_roc_auc"),
        }
    except Exception:
        return {}


def _base_command(script_name: str, sleep_seconds: float | None) -> list[str]:
    _ensure_path(CONFIG.conda_python, "conda python")
    return [
        str(CONFIG.conda_python),
        _script(script_name),
    ]


def _submit_command(request: SubmitRequest, submission_path: Path) -> list[str]:
    sleep = str(request.sleep_seconds if request.sleep_seconds is not None else CONFIG.sleep_seconds)
    command = _base_command("submit_predictions.py", request.sleep_seconds) + [
        "--date",
        request.predict_target_date,
        "--predictions-path",
        str(submission_path),
        "--data-dir",
        str(CONFIG.data_dir),
        "--credentials-path",
        str(CONFIG.credentials_path),
        "--sleep-seconds",
        sleep,
        "--submit",
        "--cutoff-minutes",
        str(request.cutoff_minutes),
    ]
    if request.skip_closed:
        command.append("--skip-closed")
    if request.allow_equal_50:
        command.append("--allow-equal-50")
    return command


@app.get("/", response_class=HTMLResponse)
def root() -> str:
    return """
    <!doctype html>
    <html lang="ko">
      <head>
        <meta charset="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <title>KBO Statiz Prediction Dashboard API</title>
        <style>
          body {
            margin: 0;
            font-family: "Malgun Gothic", "Apple SD Gothic Neo", Arial, sans-serif;
            background: #f6f8fb;
            color: #172033;
          }
          main {
            max-width: 760px;
            margin: 72px auto;
            padding: 0 24px;
          }
          section {
            background: #fff;
            border: 1px solid #dfe5ee;
            border-radius: 8px;
            padding: 28px;
            box-shadow: 0 12px 30px rgba(22, 34, 51, 0.08);
          }
          h1 {
            margin: 0 0 12px;
            font-size: 28px;
          }
          h2 {
            margin: 22px 0 10px;
            font-size: 20px;
          }
          p {
            line-height: 1.65;
          }
          a {
            color: #155eef;
            font-weight: 700;
          }
          code {
            background: #eef3fb;
            border-radius: 6px;
            padding: 2px 6px;
          }
          hr {
            margin: 24px 0 18px;
            border: 0;
            border-top: 1px solid #dfe5ee;
          }
          .grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 12px;
            margin: 14px 0;
          }
          label {
            display: grid;
            gap: 6px;
            color: #344054;
            font-weight: 700;
          }
          input {
            height: 38px;
            border: 1px solid #cfd9e6;
            border-radius: 7px;
            padding: 0 10px;
            font: inherit;
          }
          .actions {
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
          }
          button {
            min-height: 40px;
            border: 0;
            border-radius: 7px;
            padding: 0 14px;
            background: #176b9a;
            color: #fff;
            font: inherit;
            font-weight: 800;
            cursor: pointer;
          }
          pre {
            min-height: 120px;
            overflow: auto;
            margin: 14px 0 0;
            padding: 12px;
            border-radius: 8px;
            background: #111827;
            color: #d1fae5;
            white-space: pre-wrap;
          }
          @media (max-width: 720px) {
            .grid {
              grid-template-columns: 1fr;
            }
          }
        </style>
      </head>
      <body>
        <main>
          <section>
            <h1>KBO Statiz Prediction Dashboard API</h1>
            <p>FastAPI 서버는 정상 실행 중입니다. 이 주소는 백엔드 API 주소라서 React 대시보드는 별도 프론트엔드 서버에서 열어야 합니다.</p>
            <p>API 상태 확인: <a href="/api/health">/api/health</a></p>
            <p>API 문서 확인: <a href="/docs">/docs</a></p>
            <p>React 대시보드 주소: <code>http://127.0.0.1:5173/</code></p>
            <hr />
            <h2>POST 실행 테스트</h2>
            <p>아래 버튼은 실제로 <code>POST /api/collect</code>, <code>POST /api/predict</code>를 호출합니다. 실행하면 작업 ID가 생성되고, 로그는 React 대시보드나 <code>/api/jobs/{job_id}</code>에서 확인할 수 있습니다.</p>
            <div class="grid">
              <label>
                최근 데이터 기준일
                <input id="recentDate" type="date" value="2026-05-01" />
              </label>
              <label>
                예측 타겟 날짜
                <input id="predictDate" type="date" value="2026-05-01" />
              </label>
            </div>
            <div class="actions">
              <button type="button" onclick="postRecentCollect()">최근 데이터 갱신 POST</button>
              <button type="button" onclick="postPredict()">예측 실행 POST</button>
              <button type="button" onclick="postSubmit()">API 제출 POST</button>
            </div>
            <pre id="result">POST 실행 결과가 여기에 표시됩니다.</pre>
          </section>
        </main>
        <script>
          async function postJson(path, body) {
            const result = document.getElementById("result");
            result.textContent = "요청 중...";
            try {
              const response = await fetch(path, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(body),
              });
              const data = await response.json();
              result.textContent = JSON.stringify(data, null, 2);
            } catch (error) {
              result.textContent = error.message;
            }
          }

          function postRecentCollect() {
            postJson("/api/collect", {
              collect_type: "recent",
              recent_target_date: document.getElementById("recentDate").value,
              lookback_days: 30,
            });
          }

          function postPredict() {
            postJson("/api/predict", {
              predict_target_date: document.getElementById("predictDate").value,
              ensemble_average: true,
            });
          }

          function postSubmit() {
            postJson("/api/submit", {
              predict_target_date: document.getElementById("predictDate").value,
              allow_equal_50: false,
            });
          }
        </script>
      </body>
    </html>
    """


@app.get("/api/health")
def health() -> dict[str, object]:
    return {
        "ok": True,
        "project_dir": str(CONFIG.project_dir),
        "data_dir": str(CONFIG.data_dir),
        "conda_python": str(CONFIG.conda_python),
        "conda_python_exists": CONFIG.conda_python.exists(),
        "credentials_path": str(CONFIG.credentials_path),
        "credentials_exists": CONFIG.credentials_path.exists(),
        "manifest_path": str(CONFIG.manifest_path),
        "manifest_exists": CONFIG.manifest_path.exists(),
    }


@app.get("/api/scenarios")
def scenarios() -> dict[str, object]:
    output_root = CONFIG.data_dir / "model_outputs"
    items: list[dict[str, object]] = []
    if output_root.exists():
        for manifest_path in sorted(output_root.glob("*/enhanced_manifest.json")):
            try:
                manifest = _read_manifest(manifest_path)
            except Exception:
                continue
            scenario_name = str(manifest.get("scenario") or manifest_path.parent.name)
            feature_selection = manifest.get("feature_selection") or {}
            metrics = _metric_summary(manifest_path.parent / "enhanced_metrics_summary.csv")
            items.append(
                {
                    "scenario": scenario_name,
                    "manifest_path": str(manifest_path),
                    "best_model": manifest.get("best_model"),
                    "best_candidate": manifest.get("best_candidate"),
                    "feature_selection": feature_selection,
                    "training_rows": manifest.get("training_rows"),
                    "training_columns_before_encoding": manifest.get("training_columns_before_encoding"),
                    "is_default": manifest_path.resolve() == CONFIG.manifest_path.resolve(),
                    **metrics,
                }
            )
    items.sort(key=lambda item: (not bool(item.get("is_default")), str(item.get("scenario"))))
    return {"scenarios": items}


@app.post("/api/collect")
def collect(request: CollectRequest) -> dict[str, object]:
    sleep = str(request.sleep_seconds if request.sleep_seconds is not None else CONFIG.sleep_seconds)
    if request.collect_type == "full":
        if not request.collect_start_date or not request.collect_end_date:
            raise HTTPException(status_code=400, detail="전체 수집에는 collect_start_date와 collect_end_date가 필요합니다.")
        command = _base_command("collect_raw_data.py", request.sleep_seconds) + [
            "--start-date",
            request.collect_start_date,
            "--end-date",
            request.collect_end_date,
            "--data-dir",
            str(CONFIG.data_dir),
            "--credentials-path",
            str(CONFIG.credentials_path),
            "--sleep-seconds",
            sleep,
        ]
    else:
        if not request.recent_target_date:
            raise HTTPException(status_code=400, detail="최근 데이터 갱신에는 recent_target_date가 필요합니다.")
        command = _base_command("collect_recent_prediction_window.py", request.sleep_seconds) + [
            "--target-date",
            request.recent_target_date,
            "--lookback-days",
            str(request.lookback_days),
            "--data-dir",
            str(CONFIG.data_dir),
            "--credentials-path",
            str(CONFIG.credentials_path),
            "--sleep-seconds",
            sleep,
        ]

    job = JOBS.start("collect", command, CONFIG.project_dir)
    return {"job_id": job.id, "status": job.status, "command": command}


@app.post("/api/predict")
def predict(request: PredictRequest) -> dict[str, object]:
    sleep = str(request.sleep_seconds if request.sleep_seconds is not None else CONFIG.sleep_seconds)
    manifest_path = _scenario_manifest_path(request.scenario, request.manifest_path)
    manifest = _read_manifest(manifest_path)
    scenario = str(manifest.get("scenario") or manifest_path.parent.name)

    command = _base_command("run_dashboard_prediction.py", request.sleep_seconds) + [
        "--date",
        request.predict_target_date,
        "--manifest-path",
        str(manifest_path),
        "--data-dir",
        str(CONFIG.data_dir),
        "--credentials-path",
        str(CONFIG.credentials_path),
        "--sleep-seconds",
        sleep,
        "--quiet",
    ]
    if request.history_lookback_days is not None:
        command.extend(["--history-lookback-days", str(request.history_lookback_days)])
    if request.ensemble_average:
        command.append("--ensemble-average")

    job = JOBS.start("predict", command, CONFIG.project_dir)
    return {"job_id": job.id, "status": job.status, "command": command, "scenario": scenario}


@app.post("/api/submit")
def submit(request: SubmitRequest) -> dict[str, object]:
    submission_path = prediction_paths(CONFIG.data_dir, request.predict_target_date, request.scenario)[1]
    _ensure_path(submission_path, "submission csv")

    command = _submit_command(request, submission_path)

    job = JOBS.start("submit", command, CONFIG.project_dir)
    return {"job_id": job.id, "status": job.status, "command": command, "scenario": request.scenario}


@app.post("/api/auto-submit")
def schedule_auto_submit(request: AutoSubmitRequest) -> dict[str, object]:
    if request.minutes_before_start <= request.cutoff_minutes:
        raise HTTPException(status_code=400, detail="자동 제출 시간은 제출 마감보다 앞서야 합니다.")

    submission_path = prediction_paths(CONFIG.data_dir, request.predict_target_date, request.scenario)[1]
    _ensure_path(submission_path, "submission csv")
    try:
        run_at = calculate_auto_submit_time(
            data_dir=CONFIG.data_dir,
            submission_path=submission_path,
            minutes_before_start=request.minutes_before_start,
            cutoff_minutes=request.cutoff_minutes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    command = _submit_command(request, submission_path)
    task = AUTO_SUBMIT.schedule(
        target_date=request.predict_target_date,
        scenario=request.scenario,
        run_at=run_at,
        minutes_before_start=request.minutes_before_start,
        cutoff_minutes=request.cutoff_minutes,
        command=command,
        cwd=CONFIG.project_dir,
    )
    return {"auto_submit": task.to_dict(), "command": command}


@app.get("/api/auto-submit")
def list_auto_submit() -> dict[str, object]:
    return {"auto_submits": AUTO_SUBMIT.list_recent()}


@app.delete("/api/auto-submit/{task_id}")
def cancel_auto_submit(task_id: str) -> dict[str, object]:
    task = AUTO_SUBMIT.cancel(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="자동 제출 예약을 찾을 수 없습니다.")
    return {"auto_submit": task.to_dict()}


@app.get("/api/jobs")
def list_jobs() -> dict[str, object]:
    return {"jobs": [job.to_dict() for job in JOBS.list_recent()]}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, object]:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="작업을 찾을 수 없습니다.")
    return job.to_dict()


@app.get("/api/predictions")
def predictions(
    date: str = Query(..., description="YYYY-MM-DD"),
    scenario: str | None = Query(None),
) -> dict[str, object]:
    return load_predictions(CONFIG.data_dir, date, scenario)


@app.get("/api/submission-file")
def submission_file(
    date: str = Query(..., description="YYYY-MM-DD"),
    scenario: str | None = Query(None),
) -> FileResponse:
    _, submission_path = prediction_paths(CONFIG.data_dir, date, scenario)
    if not submission_path.exists():
        raise HTTPException(status_code=404, detail=f"제출 파일이 없습니다: {submission_path}")
    return FileResponse(
        path=str(submission_path),
        filename=submission_path.name,
        media_type="text/csv",
    )
