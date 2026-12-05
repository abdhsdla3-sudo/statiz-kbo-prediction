from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_path(path: Path, base_dir: Path) -> Path:
    return path if path.is_absolute() else (base_dir / path).resolve()


def scenario_file_suffix(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run prediction and preserve scenario-specific dashboard outputs.")
    parser.add_argument("--date", required=True)
    parser.add_argument("--manifest-path", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--credentials-path", type=Path, required=True)
    parser.add_argument("--sleep-seconds", type=float, default=0.5)
    parser.add_argument("--history-lookback-days", type=int, default=None)
    parser.add_argument("--ensemble-average", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = resolve_path(args.manifest_path, SCRIPT_DIR)
    data_dir = resolve_path(args.data_dir, SCRIPT_DIR)
    credentials_path = resolve_path(args.credentials_path, SCRIPT_DIR)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scenario = manifest.get("scenario") or manifest_path.parent.name
    model_path = Path(manifest["best_model_path"])
    if not model_path.is_absolute():
        model_path = (manifest_path.parent / model_path).resolve()

    command = [
        sys.executable,
        str(SCRIPT_DIR / "predict_game_day.py"),
        "--date",
        args.date,
        "--model-path",
        str(model_path),
        "--manifest-path",
        str(manifest_path),
        "--data-dir",
        str(data_dir),
        "--credentials-path",
        str(credentials_path),
        "--sleep-seconds",
        str(args.sleep_seconds),
    ]
    if args.history_lookback_days is not None:
        command.extend(["--history-lookback-days", str(args.history_lookback_days)])
    if args.quiet:
        command.append("--quiet")
    if args.ensemble_average:
        command.append("--ensemble-average")

    print("scenario=", scenario, flush=True)
    print("manifest_path=", manifest_path, flush=True)
    print("model_path=", model_path, flush=True)
    print("running=", " ".join(command), flush=True)
    subprocess.run(command, cwd=SCRIPT_DIR, check=True)

    suffix = scenario_file_suffix(str(scenario))
    prediction_dir = data_dir / "predictions"
    standard_prediction = prediction_dir / f"predictions_{args.date}.csv"
    standard_submission = prediction_dir / f"submission_ready_{args.date}.csv"
    scenario_prediction = prediction_dir / f"predictions_{args.date}_{suffix}.csv"
    scenario_submission = prediction_dir / f"submission_ready_{args.date}_{suffix}.csv"

    if standard_prediction.exists():
        shutil.copy2(standard_prediction, scenario_prediction)
        print("saved_scenario_prediction=", scenario_prediction, flush=True)
    if standard_submission.exists():
        shutil.copy2(standard_submission, scenario_submission)
        print("saved_scenario_submission=", scenario_submission, flush=True)


if __name__ == "__main__":
    main()
