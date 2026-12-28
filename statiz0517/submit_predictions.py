from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from statiz_api_client import DEFAULT_CREDENTIALS_PATH, StatizApiClient, load_credentials


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
DEFAULT_NOTEBOOK = SCRIPT_DIR.parent / "Codex코드" / "api코드만.ipynb"


PERCENT_CANDIDATE_COLUMNS = [
    "percent",
    "homeWinPct",
    "pred_home_win_pct",
    "pred_home_win_percent",
]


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


def normalize_response(response: dict[str, Any]) -> dict[str, Any]:
    return {
        "response_code": response.get("code", response.get("cdoe")),
        "result_msg": response.get("result_msg", response.get("message", response.get("msg"))),
        "raw_response": json.dumps(response, ensure_ascii=False),
    }


def submit_rows(
    rows: pd.DataFrame,
    client: StatizApiClient,
    submit: bool,
) -> pd.DataFrame:
    result_rows: list[dict[str, Any]] = []
    for item in rows.itertuples(index=False):
        s_no = int(item.s_no)
        percent = float(item.percent)
        params = {"s_no": s_no, "percent": f"{percent:.2f}"}
        if submit:
            response = client.request_json(
                "prediction/savePrediction",
                params,
                method="POST",
            )
            normalized = normalize_response(response)
        else:
            normalized = {
                "response_code": "DRY_RUN",
                "result_msg": "Not submitted. Pass --submit to send to API.",
                "raw_response": "",
            }
        result_rows.append(
            {
                "s_no": s_no,
                "percent": round(percent, 2),
                "submitted": bool(submit),
                **normalized,
            }
        )
        print(
            f"{'SUBMIT' if submit else 'DRY_RUN'} s_no={s_no} percent={percent:.2f} "
            f"response_code={normalized['response_code']} result_msg={normalized['result_msg']}"
        )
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prediction_path = resolve_prediction_path(args.data_dir, args.date, args.predictions_path)
    rows = load_submission_rows(prediction_path, allow_equal_50=args.allow_equal_50)
    if rows.empty:
        raise RuntimeError(f"No valid submission rows found in {prediction_path}")

    print(f"prediction_path={prediction_path}")
    print(f"mode={'SUBMIT' if args.submit else 'DRY_RUN'}")
    print(rows.to_string(index=False))

    api_key, secret = load_credentials(args.notebook_path, credentials_path=args.credentials_path)
    client = StatizApiClient(api_key=api_key, secret=secret, sleep_seconds=args.sleep_seconds)
    result = submit_rows(rows, client, submit=args.submit)

    output_dir = args.data_dir / "predictions"
    output_dir.mkdir(parents=True, exist_ok=True)
    date_key = args.date or prediction_path.stem
    suffix = "submitted" if args.submit else "dry_run"
    log_path = output_dir / f"submission_api_log_{date_key}_{suffix}.csv"
    result.to_csv(log_path, index=False, encoding="utf-8-sig")
    print(f"saved_log={log_path}")


if __name__ == "__main__":
    main()
