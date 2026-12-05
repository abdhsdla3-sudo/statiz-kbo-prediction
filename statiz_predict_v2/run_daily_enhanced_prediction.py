from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from statiz_api_client import DEFAULT_CREDENTIALS_PATH


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
DEFAULT_NOTEBOOK = SCRIPT_DIR.parent / "Codex\ucf54\ub4dc" / "api\ucf54\ub4dc\ub9cc.ipynb"




def run_step(command: list[str]) -> None:
    print("running:", " ".join(str(part) for part in command))
    subprocess.run(command, check=True, cwd=SCRIPT_DIR)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect recent data, rebuild features, train enhanced models, and predict target-date games."
    )
    parser.add_argument("--target-date", required=True, help="Prediction date in YYYY-MM-DD format.")
    parser.add_argument("--lookback-days", type=int, default=None)
    parser.add_argument("--lookback-games", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Recent prediction-window data directory.")
    parser.add_argument("--training-data-dir", type=Path, default=DATA_DIR, help="Data directory used only when --train-model is set.")
    parser.add_argument("--notebook-path", type=Path, default=DEFAULT_NOTEBOOK)
    parser.add_argument("--credentials-path", type=Path, default=DEFAULT_CREDENTIALS_PATH)
    parser.add_argument("--scenario-name", default="enhanced_v1")
    parser.add_argument("--calibration-method", choices=["sigmoid", "isotonic", "none"], default="sigmoid")
    parser.add_argument("--feature-selection", choices=["none", "filter", "mutual-info"], default="none")
    parser.add_argument("--max-missing-rate", type=float, default=0.70)
    parser.add_argument("--max-features", type=int, default=350)
    parser.add_argument("--best-metric", choices=["accuracy", "logloss", "brier", "roc_auc"], default="logloss")
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--manifest-path", type=Path, default=None)
    parser.add_argument("--sleep-seconds", type=float, default=0.1)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-sleep-seconds", type=float, default=5.0)
    parser.add_argument(
        "--collect-player-situation",
        action="store_true",
        help="Also collect selected playerSituation splits after the default window collection.",
    )
    parser.add_argument(
        "--situation-codes",
        default="2,5",
        help="Comma-separated playerSituation si codes used with --collect-player-situation.",
    )
    parser.add_argument("--skip-collection", action="store_true")
    parser.add_argument("--build-recent-training-base", action="store_true")
    parser.add_argument("--train-model", action="store_true", help="Retrain enhanced models before prediction.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    lookback_days = args.lookback_days if args.lookback_days is not None else args.lookback_games
    if lookback_days is None:
        lookback_days = 30
    if lookback_days <= 0:
        raise ValueError("--lookback-days must be positive.")

    data_dir = args.data_dir.resolve()
    training_data_dir = args.training_data_dir.resolve()
    notebook_path = args.notebook_path.resolve()
    credentials_path = args.credentials_path.resolve()

    if not args.skip_collection:
        run_step(
            [
                sys.executable,
                "collect_recent_prediction_window.py",
                "--target-date",
                args.target_date,
                "--lookback-days",
                str(lookback_days),
                "--data-dir",
                str(data_dir),
                "--notebook-path",
                str(notebook_path),
                "--credentials-path",
                str(credentials_path),
                "--sleep-seconds",
                str(args.sleep_seconds),
                "--max-retries",
                str(args.max_retries),
                "--retry-sleep-seconds",
                str(args.retry_sleep_seconds),
            ]
        )
        if args.collect_player_situation:
            run_step(
                [
                    sys.executable,
                    "collect_recent_prediction_window.py",
                    "--target-date",
                    args.target_date,
                    "--lookback-days",
                    str(lookback_days),
                    "--phase",
                    "player-situation",
                    "--situation-codes",
                    args.situation_codes,
                    "--data-dir",
                    str(data_dir),
                    "--notebook-path",
                    str(notebook_path),
                    "--credentials-path",
                    str(credentials_path),
                    "--sleep-seconds",
                    str(args.sleep_seconds),
                    "--max-retries",
                    str(args.max_retries),
                    "--retry-sleep-seconds",
                    str(args.retry_sleep_seconds),
                ]
            )

    if args.build_recent_training_base:
        run_step([sys.executable, "build_training_base.py", "--data-dir", str(data_dir)])

    manifest_path = args.manifest_path
    model_path = args.model_path
    if args.train_model:
        run_step([sys.executable, "build_training_base.py", "--data-dir", str(training_data_dir)])
        run_step(
            [
                sys.executable,
                "train_enhanced_models.py",
                "--data-dir",
                str(training_data_dir),
                "--scenario-name",
                args.scenario_name,
                "--calibration-method",
                args.calibration_method,
                "--feature-selection",
                args.feature_selection,
                "--max-missing-rate",
                str(args.max_missing_rate),
                "--max-features",
                str(args.max_features),
                "--best-metric",
                args.best_metric,
            ]
        )
        manifest_path = training_data_dir / "model_outputs" / args.scenario_name / "enhanced_manifest.json"

    if manifest_path is None:
        manifest_path = training_data_dir / "model_outputs" / args.scenario_name / "enhanced_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if model_path is None:
        model_path = Path(manifest["best_model_path"])
    if not model_path.is_absolute():
        model_path = (SCRIPT_DIR / model_path).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Best model path does not exist: {model_path}")

    run_step(
        [
            sys.executable,
            "predict_game_day.py",
            "--date",
            args.target_date,
            "--model-path",
            str(model_path),
            "--manifest-path",
            str(manifest_path),
            "--data-dir",
            str(data_dir),
            "--notebook-path",
            str(notebook_path),
            "--credentials-path",
            str(credentials_path),
            "--sleep-seconds",
            str(args.sleep_seconds),
        ]
    )


if __name__ == "__main__":
    main()
