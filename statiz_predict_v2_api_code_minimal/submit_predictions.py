from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from statiz_api_client import DEFAULT_CREDENTIALS_PATH, StatizApiClient, load_credentials, repair_mojibake


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
DEFAULT_NOTEBOOK = SCRIPT_DIR.parent / "Codex코드" / "api코드만.ipynb"


PERCENT_CANDIDATE_COLUMNS = [
    "percent",
    "homeWinPct",
    "pred_home_win_pct",
    "pred_home_win_percent",
]

KST = ZoneInfo("Asia/Seoul")


def resolve_prediction_path(data_dir: Path, target_date: str | None, predictions_path: Path | None) -> Path:
    if predictions_path is not None:
        return predictions_path
    if not target_date:
        raise ValueError("--date is required when --predictions-path is not provided.")

    preferred = data_dir / "predictions" / f"submission_ready_{target_date}.csv"
    if preferred.exists():
        return preferred

    fallback = data_dir / "predictions" / f"predictions_{target_date}.csv"
    if fallback.exists():
        return fallback

    raise FileNotFoundError(
        f"No prediction file found for {target_date}: {preferred} or {fallback}"
    )


def find_percent_column(frame: pd.DataFrame) -> str:
    for col in PERCENT_CANDIDATE_COLUMNS:
        if col in frame.columns:
            return col
    raise ValueError(
        "Prediction file must contain one of these columns: "
        + ", ".join(PERCENT_CANDIDATE_COLUMNS)
    )


def infer_companion_prediction_path(path: Path) -> Path | None:
    name = path.name
    if not name.startswith("submission_ready_"):
        return None
    return path.with_name(name.replace("submission_ready_", "predictions_", 1))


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


def load_submission_rows(path: Path, allow_equal_50: bool = False) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    if "s_no" not in frame.columns:
        raise ValueError(f"Prediction file does not contain s_no column: {path}")

    percent_col = find_percent_column(frame)
    output = frame[["s_no", percent_col]].rename(columns={percent_col: "percent"}).copy()
    output["s_no"] = pd.to_numeric(output["s_no"], errors="coerce")
    output["percent"] = pd.to_numeric(output["percent"], errors="coerce").round(2)
    output = output.dropna(subset=["s_no", "percent"]).copy()
    output["s_no"] = output["s_no"].astype(int)
    output = output.sort_values("s_no").drop_duplicates("s_no", keep="last").reset_index(drop=True)

    invalid_percent = output.loc[~output["percent"].between(0.01, 99.99)]
    if not invalid_percent.empty:
        raise ValueError(
            "percent must be between 0.01 and 99.99. Invalid rows: "
            + invalid_percent.to_dict(orient="records").__repr__()
        )

    equal_50 = output.loc[output["percent"] == 50.00]
    if not allow_equal_50 and not equal_50.empty:
        raise ValueError(
            "percent=50.00 is treated as failed prediction by contest rules. "
            "Adjust the values or pass --allow-equal-50 if you really want to submit them. "
            f"Rows: {equal_50.to_dict(orient='records')}"
        )

    return output


def apply_submission_deadline_filter(
    rows: pd.DataFrame,
    data_dir: Path,
    prediction_path: Path,
    skip_closed: bool,
    cutoff_minutes: int,
    now: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not skip_closed:
        return rows, pd.DataFrame(columns=["s_no", "percent", "submitted", "response_code", "result_msg", "raw_response"])

    schedule = load_schedule_times(data_dir, prediction_path)
    if schedule.empty:
        print("deadline_filter=enabled schedule_times=missing action=submit_all", flush=True)
        return rows, pd.DataFrame(columns=["s_no", "percent", "submitted", "response_code", "result_msg", "raw_response"])

    current = now if now is not None else pd.Timestamp.now(tz=KST)
    enriched = rows.merge(schedule, on="s_no", how="left")
    enriched["submission_deadline_at"] = enriched["game_start_at"] - pd.Timedelta(minutes=cutoff_minutes)
    missing_time = enriched["game_start_at"].isna()
    open_mask = missing_time | (current < enriched["submission_deadline_at"])

    skipped_source = enriched.loc[~open_mask].copy()
    submit_rows_frame = enriched.loc[open_mask, ["s_no", "percent"]].copy()
    skipped_rows: list[dict[str, Any]] = []
    for item in skipped_source.itertuples(index=False):
        message = (
            f"Skipped because submission deadline passed. "
            f"game_start_at={item.game_start_at} deadline={item.submission_deadline_at} now={current}"
        )
        skipped_rows.append(
            {
                "s_no": int(item.s_no),
                "percent": round(float(item.percent), 2),
                "submitted": False,
                "response_code": "SKIPPED_CLOSED",
                "result_msg": message,
                "raw_response": "",
            }
        )
        print(f"SKIP_CLOSED s_no={int(item.s_no)} percent={float(item.percent):.2f} {message}", flush=True)

    print(
        f"deadline_filter=enabled now={current} cutoff_minutes={cutoff_minutes} "
        f"submit_count={len(submit_rows_frame)} skipped_closed={len(skipped_rows)}",
        flush=True,
    )
    return submit_rows_frame.reset_index(drop=True), pd.DataFrame(skipped_rows)


def normalize_response(response: dict[str, Any]) -> dict[str, Any]:
    return {
        "response_code": response.get("code", response.get("cdoe")),
        "result_msg": response.get("result_msg", response.get("message", response.get("msg"))),
        "raw_response": json.dumps(response, ensure_ascii=False),
    }


def is_deadline_error(message: str) -> bool:
    repaired = repair_mojibake(message)
    deadline_markers = [
        "입력 마감",
        "제출 마감",
        "경기 시작 15분",
    ]
    return any(marker in repaired or marker in message for marker in deadline_markers)


def submit_rows(
    rows: pd.DataFrame,
    client: StatizApiClient | None,
    submit: bool,
) -> pd.DataFrame:
    result_rows: list[dict[str, Any]] = []
    for item in rows.itertuples(index=False):
        s_no = int(item.s_no)
        percent = float(item.percent)
        params = {"s_no": s_no, "percent": f"{percent:.2f}"}
        if submit:
            if client is None:
                raise ValueError("client is required when submit=True")
            try:
                response = client.request_json(
                    "prediction/savePrediction",
                    params,
                    method="POST",
                )
                normalized = normalize_response(response)
                submitted = True
            except Exception as exc:
                message = repair_mojibake(str(exc))
                closed_by_api = is_deadline_error(message)
                normalized = {
                    "response_code": "SKIPPED_API_CLOSED" if closed_by_api else "ERROR",
                    "result_msg": message,
                    "raw_response": message,
                }
                submitted = False
        else:
            normalized = {
                "response_code": "DRY_RUN",
                "result_msg": "Not submitted. Pass --submit to send to API.",
                "raw_response": "",
            }
            submitted = False
        result_rows.append(
            {
                "s_no": s_no,
                "percent": round(percent, 2),
                "submitted": submitted,
                **normalized,
            }
        )
        print(
            f"{'SUBMIT' if submit else 'DRY_RUN'} s_no={s_no} percent={percent:.2f} "
            f"response_code={normalized['response_code']} result_msg={normalized['result_msg']}"
        )
        if submit and normalized["response_code"] == "SKIPPED_API_CLOSED":
            print("API deadline response received. Skipping this game and continuing.", flush=True)
            continue
        if submit and normalized["response_code"] == "ERROR":
            print("Stopping submission after the first API error to avoid repeated rejected calls.")
            break
    return pd.DataFrame(result_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Submit Statiz home-win prediction percentages through /prediction/savePrediction."
    )
    parser.add_argument("--date", help="Prediction date YYYY-MM-DD. Used to find prediction CSV automatically.")
    parser.add_argument("--predictions-path", type=Path, default=None, help="Prediction CSV path.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--credentials-path", type=Path, default=DEFAULT_CREDENTIALS_PATH)
    parser.add_argument("--notebook-path", type=Path, default=DEFAULT_NOTEBOOK)
    parser.add_argument("--sleep-seconds", type=float, default=0.5)
    parser.add_argument("--submit", action="store_true", help="Actually POST predictions to Statiz API.")
    parser.add_argument("--allow-equal-50", action="store_true", help="Allow percent=50.00 submissions.")
    parser.add_argument("--skip-closed", action="store_true", help="Skip games whose submission deadline has passed.")
    parser.add_argument("--cutoff-minutes", type=int, default=15, help="Submission deadline minutes before first pitch.")
    parser.add_argument("--now", default=None, help="Override current KST time for testing, e.g. 2026-05-02T16:00:00.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prediction_path = resolve_prediction_path(args.data_dir, args.date, args.predictions_path)
    rows = load_submission_rows(prediction_path, allow_equal_50=args.allow_equal_50)
    now = None
    if args.now:
        now = pd.Timestamp(args.now)
        if now.tzinfo is None:
            now = now.tz_localize(KST)
        else:
            now = now.tz_convert(KST)
    rows, skipped = apply_submission_deadline_filter(
        rows=rows,
        data_dir=args.data_dir,
        prediction_path=prediction_path,
        skip_closed=args.skip_closed,
        cutoff_minutes=args.cutoff_minutes,
        now=now,
    )
    if rows.empty:
        print(f"No open submission rows found in {prediction_path}")

    print(f"prediction_path={prediction_path}")
    print(f"mode={'SUBMIT' if args.submit else 'DRY_RUN'}")
    if not rows.empty:
        print(rows.to_string(index=False))

    client = None
    if args.submit and not rows.empty:
        api_key, secret = load_credentials(args.notebook_path, credentials_path=args.credentials_path)
        client = StatizApiClient(api_key=api_key, secret=secret, sleep_seconds=args.sleep_seconds)
    submitted_result = submit_rows(rows, client, submit=args.submit) if not rows.empty else pd.DataFrame()
    result = pd.concat([skipped, submitted_result], ignore_index=True, sort=False)

    output_dir = args.data_dir / "predictions"
    output_dir.mkdir(parents=True, exist_ok=True)
    date_key = prediction_path.stem
    for prefix in ("submission_ready_", "predictions_"):
        if date_key.startswith(prefix):
            date_key = date_key[len(prefix):]
            break
    suffix = "submitted" if args.submit else "dry_run"
    log_path = output_dir / f"submission_api_log_{date_key}_{suffix}.csv"
    result.to_csv(log_path, index=False, encoding="utf-8-sig")
    print(f"saved_log={log_path}")
    if not result.empty and (result["response_code"] == "ERROR").any():
        first_error = result.loc[result["response_code"] == "ERROR", "result_msg"].iat[0]
        raise RuntimeError(f"Submission failed. See saved_log for details. First error: {first_error}")


if __name__ == "__main__":
    main()
