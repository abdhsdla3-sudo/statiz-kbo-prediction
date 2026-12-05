from __future__ import annotations

from pathlib import Path
import re

import pandas as pd


def format_bullpen_availability(item: dict[str, object]) -> str:
    away_count = pd.to_numeric(item.get("away_excluded_reliever_count"), errors="coerce")
    home_count = pd.to_numeric(item.get("home_excluded_reliever_count"), errors="coerce")
    away_count = int(away_count) if pd.notna(away_count) else 0
    home_count = int(home_count) if pd.notna(home_count) else 0
    away_ids = str(item.get("away_excluded_relievers") or "").strip()
    home_ids = str(item.get("home_excluded_relievers") or "").strip()
    away_text = f"원정 {away_count}명" + (f" ({away_ids})" if away_ids and away_ids.lower() != "nan" else "")
    home_text = f"홈 {home_count}명" + (f" ({home_ids})" if home_ids and home_ids.lower() != "nan" else "")
    return f"{away_text} / {home_text}"


TEAM_PICK_MAP = {"home": "홈", "away": "원정"}


def scenario_file_suffix(name: str | None) -> str:
    if not name:
        return ""
    return re.sub(r"[^0-9A-Za-z_-]+", "_", name)


def prediction_paths(data_dir: Path, target_date: str, scenario: str | None = None) -> tuple[Path, Path]:
    suffix = scenario_file_suffix(scenario)
    if suffix:
        prediction_path = data_dir / "predictions" / f"predictions_{target_date}_{suffix}.csv"
        submission_path = data_dir / "predictions" / f"submission_ready_{target_date}_{suffix}.csv"
        return prediction_path, submission_path
    prediction_path = data_dir / "predictions" / f"predictions_{target_date}.csv"
    submission_path = data_dir / "predictions" / f"submission_ready_{target_date}.csv"
    return prediction_path, submission_path


def submission_log_candidates(data_dir: Path, target_date: str, scenario: str | None = None) -> list[Path]:
    suffix = scenario_file_suffix(scenario)
    paths: list[Path] = []
    if suffix:
        paths.append(data_dir / "predictions" / f"submission_api_log_{target_date}_{suffix}_submitted.csv")
    paths.append(data_dir / "predictions" / f"submission_api_log_{target_date}_submitted.csv")
    return paths


def normalize_submitted(value: object) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"true", "1", "yes", "y"}


def row_submission_state(row: pd.Series | None) -> tuple[str, str]:
    if row is None:
        return "not_submitted", "미제출"

    response_code = str(row.get("response_code") or "").strip()
    if normalize_submitted(row.get("submitted")):
        return "submitted", "제출 완료"
    if response_code.startswith("SKIPPED"):
        return "skipped", "마감 제외"
    if response_code == "ERROR":
        return "failed", "제출 실패"
    return "not_submitted", "미제출"


def load_submission_status(data_dir: Path, target_date: str, scenario: str | None, expected_snos: list[object]) -> dict[str, object]:
    log_path = next((path for path in submission_log_candidates(data_dir, target_date, scenario) if path.exists()), None)
    expected_ids = [
        int(s_no)
        for s_no in pd.to_numeric(pd.Series(expected_snos), errors="coerce").dropna().astype(int).tolist()
    ]
    status_by_sno: dict[int, dict[str, object]] = {}

    if log_path is not None:
        log_frame = pd.read_csv(log_path, encoding="utf-8-sig")
        if "s_no" in log_frame.columns:
            log_frame["s_no"] = pd.to_numeric(log_frame["s_no"], errors="coerce")
            log_frame = log_frame.dropna(subset=["s_no"]).copy()
            log_frame["s_no"] = log_frame["s_no"].astype(int)
            log_frame = log_frame.drop_duplicates("s_no", keep="last")
            for item in log_frame.to_dict(orient="records"):
                state, label = row_submission_state(pd.Series(item))
                status_by_sno[int(item["s_no"])] = {
                    "state": state,
                    "label": label,
                    "submitted": state == "submitted",
                    "response_code": item.get("response_code"),
                    "result_msg": item.get("result_msg"),
                    "percent": item.get("percent"),
                }

    for s_no in expected_ids:
        status_by_sno.setdefault(
            s_no,
            {
                "state": "not_submitted",
                "label": "미제출",
                "submitted": False,
                "response_code": None,
                "result_msg": None,
                "percent": None,
            },
        )

    states = [status_by_sno[s_no]["state"] for s_no in expected_ids if s_no in status_by_sno]
    submitted_count = states.count("submitted")
    skipped_count = states.count("skipped")
    failed_count = states.count("failed")
    not_submitted_count = states.count("not_submitted")
    total = len(expected_ids)

    if total == 0:
        state = "empty"
        label = "경기 없음"
    elif submitted_count == total:
        state = "submitted"
        label = "전체 제출 완료"
    elif submitted_count > 0:
        state = "partial"
        label = "일부 제출"
    elif failed_count > 0:
        state = "failed"
        label = "제출 실패 확인"
    elif skipped_count > 0:
        state = "skipped"
        label = "마감 제외"
    else:
        state = "not_submitted"
        label = "미제출"

    return {
        "exists": log_path is not None,
        "log_path": str(log_path) if log_path else None,
        "last_updated": pd.Timestamp.fromtimestamp(log_path.stat().st_mtime).isoformat() if log_path else None,
        "state": state,
        "label": label,
        "total_games": total,
        "submitted_games": submitted_count,
        "skipped_games": skipped_count,
        "failed_games": failed_count,
        "not_submitted_games": not_submitted_count,
        "by_sno": status_by_sno,
    }


def _number_or_none(value: object) -> float | None:
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return None
    return float(number)


def load_predictions(data_dir: Path, target_date: str, scenario: str | None = None) -> dict[str, object]:
    prediction_path, submission_path = prediction_paths(data_dir, target_date, scenario)
    submission_status = load_submission_status(data_dir, target_date, scenario, [])
    if not prediction_path.exists():
        return {
            "exists": False,
            "message": f"예측 결과 파일이 없습니다: {prediction_path}",
            "rows": [],
            "summary": {"total_games": 0, "home_pick_ratio": 0.0, "average_home_win_pct": 0.0},
            "prediction_path": str(prediction_path),
            "submission_path": str(submission_path),
            "submission_exists": submission_path.exists(),
            "submission_status": {key: value for key, value in submission_status.items() if key != "by_sno"},
        }

    frame = pd.read_csv(prediction_path, encoding="utf-8-sig")
    frame = frame.sort_values("s_no", key=lambda values: pd.to_numeric(values, errors="coerce")).reset_index(drop=True)
    submission_status = load_submission_status(data_dir, target_date, scenario, frame["s_no"].tolist())
    status_by_sno = submission_status.get("by_sno", {})
    rows: list[dict[str, object]] = []
    for item in frame.to_dict(orient="records"):
        s_no = pd.to_numeric(item.get("s_no"), errors="coerce")
        submission = status_by_sno.get(int(s_no), {}) if pd.notna(s_no) else {}
        pick = str(item.get("pick", ""))
        home_team = item.get("homeTeamName") or item.get("homeTeam")
        away_team = item.get("awayTeamName") or item.get("awayTeam")
        predicted_team = home_team if pick == "home" else away_team
        rows.append(
            {
                "s_no": item.get("s_no"),
                "game_date": item.get("game_date"),
                "home_team": home_team,
                "away_team": away_team,
                "home_sp": item.get("homeSPName"),
                "away_sp": item.get("awaySPName"),
                "home_win_pct": item.get("pred_home_win_pct"),
                "pick": pick,
                "pick_label": TEAM_PICK_MAP.get(pick, pick),
                "predicted_team": predicted_team,
                "away_lineup_status": item.get("away_lineup_status"),
                "home_lineup_status": item.get("home_lineup_status"),
                "away_excluded_reliever_count": item.get("away_excluded_reliever_count"),
                "away_excluded_relievers": item.get("away_excluded_relievers"),
                "home_excluded_reliever_count": item.get("home_excluded_reliever_count"),
                "home_excluded_relievers": item.get("home_excluded_relievers"),
                "bullpen_availability": format_bullpen_availability(item),
                "prediction_mode": item.get("prediction_mode"),
                "ensemble_model_count": item.get("ensemble_model_count"),
                "away_current_loss_streak": _number_or_none(item.get("away_current_loss_streak_before")),
                "home_current_loss_streak": _number_or_none(item.get("home_current_loss_streak_before")),
                "away_win_count_last14d": _number_or_none(item.get("away_win_count_last14d")),
                "home_win_count_last14d": _number_or_none(item.get("home_win_count_last14d")),
                "away_loss_count_last14d": _number_or_none(item.get("away_loss_count_last14d")),
                "home_loss_count_last14d": _number_or_none(item.get("home_loss_count_last14d")),
                "away_win_pct_last14d": _number_or_none(item.get("away_win_pct_last14d")),
                "home_win_pct_last14d": _number_or_none(item.get("home_win_pct_last14d")),
                "away_max_loss_streak_last14d": _number_or_none(item.get("away_max_loss_streak_last14d")),
                "home_max_loss_streak_last14d": _number_or_none(item.get("home_max_loss_streak_last14d")),
                "away_loss_pressure_last14d": _number_or_none(item.get("away_loss_pressure_last14d")),
                "home_loss_pressure_last14d": _number_or_none(item.get("home_loss_pressure_last14d")),
                "away_run_diff_avg_last14d": _number_or_none(item.get("away_run_diff_avg_last14d")),
                "home_run_diff_avg_last14d": _number_or_none(item.get("home_run_diff_avg_last14d")),
                "submission_state": submission.get("state", "not_submitted"),
                "submission_label": submission.get("label", "미제출"),
                "submission_response_code": submission.get("response_code"),
                "submission_result_msg": submission.get("result_msg"),
            }
        )

    total = len(rows)
    home_picks = sum(1 for row in rows if row.get("pick") == "home")
    pct_values = pd.to_numeric(frame.get("pred_home_win_pct"), errors="coerce")
    summary = {
        "total_games": total,
        "home_pick_ratio": round(home_picks / total * 100, 2) if total else 0.0,
        "average_home_win_pct": round(float(pct_values.mean()), 2) if pct_values.notna().any() else 0.0,
    }
    return {
        "exists": True,
        "message": "ok",
        "rows": rows,
        "summary": summary,
        "prediction_path": str(prediction_path),
        "submission_path": str(submission_path),
        "submission_exists": submission_path.exists(),
        "submission_status": {key: value for key, value in submission_status.items() if key != "by_sno"},
    }
