from __future__ import annotations

import argparse
import json
import shutil
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from build_training_base import (
    add_difference_columns,
    build_batter_pre_game_features,
    build_bullpen_features,
    build_lineup_group_features,
    build_pitcher_pre_game_features,
    build_regular_games,
    build_team_features,
    merge_side_features,
)
from collect_raw_data import collect_lineups, collect_player_days, collect_schedules
from expand_roster_pool import collect_missing_player_days, collect_rosters
from statiz_api_client import StatizApiClient, load_credentials
from train_baseline_models import (
    evaluate_models,
    fit_and_save_final_models,
    load_training_base,
    prepare_model_frame,
    save_feature_importances,
    summarize_metrics,
)
from train_selected_baseline import SCENARIOS


SCRIPT_DIR = Path(__file__).resolve().parent
SOURCE_DATA_DIR = SCRIPT_DIR / "data"
DEFAULT_NOTEBOOK = SCRIPT_DIR / "api코드만.ipynb"
DEFAULT_PARENT_DIR = SCRIPT_DIR.parent
DEFAULT_OUTPUT_ROOT = DEFAULT_PARENT_DIR / "재학습 모델"

SNAPSHOT_FILES = [
    "raw_games.csv",
    "raw_lineups.csv",
    "raw_batter_day.csv",
    "raw_pitcher_day.csv",
    "raw_rosters.csv",
    "_schedule_fetch_log.csv",
    "_lineup_fetch_log.csv",
    "_batter_day_fetch_log.csv",
    "_pitcher_day_fetch_log.csv",
    "_roster_fetch_log.csv",
    "_roster_player_day_fetch_log.csv",
]


def iso_now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def parse_args() -> argparse.Namespace:
    today = date.today()
    parser = argparse.ArgumentParser(
        description="Create a retrained Statiz model snapshot in a dated output folder.",
    )
    parser.add_argument(
        "--snapshot-date",
        type=str,
        default=today.isoformat(),
        help="Folder date label in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--refresh-year",
        type=int,
        default=today.year,
        help="Season year to refresh before retraining.",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default=today.isoformat(),
        help="Latest schedule date to collect in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Parent directory where the dated retraining snapshot will be saved.",
    )
    parser.add_argument("--sleep-seconds", type=float, default=1.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-sleep-seconds", type=float, default=5.0)
    parser.add_argument("--notebook-path", type=Path, default=DEFAULT_NOTEBOOK)
    return parser.parse_args()


def copy_snapshot_files(source_dir: Path, snapshot_data_dir: Path) -> list[str]:
    copied: list[str] = []
    snapshot_data_dir.mkdir(parents=True, exist_ok=True)
    for name in SNAPSHOT_FILES:
        source_path = source_dir / name
        if not source_path.exists():
            continue
        shutil.copy2(source_path, snapshot_data_dir / name)
        copied.append(name)
    return copied


def filter_frame(path: Path, predicate) -> int:
    if not path.exists():
        return 0
    frame = pd.read_csv(path, encoding="utf-8-sig")
    before = len(frame)
    filtered = frame.loc[predicate(frame)].copy()
    filtered.to_csv(path, index=False, encoding="utf-8-sig")
    return before - len(filtered)


def reset_refresh_year(snapshot_data_dir: Path, refresh_year: int) -> dict[str, int]:
    prefix = f"{refresh_year}:"
    year_prefix = f"{refresh_year}-"
    removed: dict[str, int] = {}

    removed["raw_batter_day"] = filter_frame(
        snapshot_data_dir / "raw_batter_day.csv",
        lambda df: pd.to_numeric(df.get("source_year"), errors="coerce") != refresh_year,
    )
    removed["_batter_day_fetch_log"] = filter_frame(
        snapshot_data_dir / "_batter_day_fetch_log.csv",
        lambda df: ~df.get("fetch_key", pd.Series(dtype=str)).astype(str).str.startswith(prefix),
    )
    removed["raw_pitcher_day"] = filter_frame(
        snapshot_data_dir / "raw_pitcher_day.csv",
        lambda df: pd.to_numeric(df.get("source_year"), errors="coerce") != refresh_year,
    )
    removed["_pitcher_day_fetch_log"] = filter_frame(
        snapshot_data_dir / "_pitcher_day_fetch_log.csv",
        lambda df: ~df.get("fetch_key", pd.Series(dtype=str)).astype(str).str.startswith(prefix),
    )
    removed["raw_rosters"] = filter_frame(
        snapshot_data_dir / "raw_rosters.csv",
        lambda df: pd.to_datetime(df.get("query_date"), errors="coerce").dt.year != refresh_year,
    )
    removed["_roster_fetch_log"] = filter_frame(
        snapshot_data_dir / "_roster_fetch_log.csv",
        lambda df: ~df.get("fetch_key", pd.Series(dtype=str)).astype(str).str.startswith(year_prefix),
    )
    removed["_roster_player_day_fetch_log"] = filter_frame(
        snapshot_data_dir / "_roster_player_day_fetch_log.csv",
        lambda df: ~df.get("fetch_key", pd.Series(dtype=str)).astype(str).str.startswith(prefix),
    )
    return removed


def dedupe_csv(snapshot_data_dir: Path) -> dict[str, int]:
    stats: dict[str, int] = {}

    dedupe_specs = {
        "raw_games.csv": ["s_no"],
        "raw_lineups.csv": ["source_s_no", "t_code", "p_no", "battingOrder", "position"],
        "raw_batter_day.csv": ["source_year", "record_id"],
        "raw_pitcher_day.csv": ["source_year", "record_id"],
        "raw_rosters.csv": ["query_date", "p_no", "t_code"],
        "_schedule_fetch_log.csv": ["fetch_key"],
        "_lineup_fetch_log.csv": ["fetch_key"],
        "_batter_day_fetch_log.csv": ["fetch_key"],
        "_pitcher_day_fetch_log.csv": ["fetch_key"],
        "_roster_fetch_log.csv": ["fetch_key"],
        "_roster_player_day_fetch_log.csv": ["fetch_key"],
    }

    for filename, subset in dedupe_specs.items():
        path = snapshot_data_dir / filename
        if not path.exists():
            continue
        frame = pd.read_csv(path, encoding="utf-8-sig")
        usable_subset = [col for col in subset if col in frame.columns]
        if not usable_subset:
            stats[filename] = 0
            continue
        before = len(frame)
        frame = frame.drop_duplicates(subset=usable_subset, keep="last").copy()
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        stats[filename] = before - len(frame)

    return stats


def resolve_schedule_start_date(snapshot_data_dir: Path, refresh_year: int) -> date:
    log_path = snapshot_data_dir / "_schedule_fetch_log.csv"
    if log_path.exists():
        log_frame = pd.read_csv(log_path, usecols=["fetch_key"], encoding="utf-8-sig")
        log_dates = pd.to_datetime(log_frame["fetch_key"], errors="coerce").dropna()
        refresh_dates = log_dates[log_dates.dt.year == refresh_year]
        if not refresh_dates.empty:
            return (refresh_dates.max() + pd.Timedelta(days=1)).date()

    fallback = date(refresh_year, 1, 1)
    return fallback


def update_snapshot_data(
    snapshot_data_dir: Path,
    refresh_year: int,
    end_day: date,
    client: StatizApiClient,
    max_retries: int,
    retry_sleep_seconds: float,
) -> dict[str, object]:
    schedule_start = resolve_schedule_start_date(snapshot_data_dir, refresh_year)
    if schedule_start <= end_day:
        collect_schedules(
            client,
            snapshot_data_dir,
            schedule_start,
            end_day,
            max_retries=max_retries,
            retry_sleep_seconds=retry_sleep_seconds,
            limit=None,
        )

    collect_lineups(
        client,
        snapshot_data_dir,
        max_retries=max_retries,
        retry_sleep_seconds=retry_sleep_seconds,
        limit=None,
    )
    collect_player_days(
        client,
        snapshot_data_dir,
        "batter",
        max_retries=max_retries,
        retry_sleep_seconds=retry_sleep_seconds,
        limit=None,
    )
    collect_player_days(
        client,
        snapshot_data_dir,
        "pitcher",
        max_retries=max_retries,
        retry_sleep_seconds=retry_sleep_seconds,
        limit=None,
    )
    collect_rosters(
        client,
        snapshot_data_dir,
        max_retries=max_retries,
        retry_sleep_seconds=retry_sleep_seconds,
        limit=None,
    )
    collect_missing_player_days(
        client,
        snapshot_data_dir,
        max_retries=max_retries,
        retry_sleep_seconds=retry_sleep_seconds,
        limit=None,
    )

    dedupe_stats = dedupe_csv(snapshot_data_dir)
    return {
        "schedule_start": schedule_start.isoformat(),
        "schedule_end": end_day.isoformat(),
        "dedupe_stats": dedupe_stats,
    }


def build_training_base_snapshot(snapshot_data_dir: Path) -> Path:
    games = build_regular_games(snapshot_data_dir)
    team_features = build_team_features(games)
    pitcher_features = build_pitcher_pre_game_features(snapshot_data_dir)
    bullpen_features = build_bullpen_features(games, snapshot_data_dir)
    batter_features = build_batter_pre_game_features(snapshot_data_dir)
    lineups = pd.read_csv(snapshot_data_dir / "raw_lineups.csv", encoding="utf-8-sig")
    lineup_features = build_lineup_group_features(games, lineups, batter_features)

    training = merge_side_features(games, team_features, pitcher_features, bullpen_features)
    training = training.merge(lineup_features, on="s_no", how="left")
    training = add_difference_columns(training)
    training["feature_version"] = "v3"

    output_path = snapshot_data_dir / "training_base.csv"
    training.to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path


def filter_scenario_columns(columns: list[str], banned_patterns: list[str]) -> list[str]:
    return [col for col in columns if not any(pattern in col for pattern in banned_patterns)]


def train_snapshot_model(snapshot_data_dir: Path, output_dir: Path, scenario_name: str) -> dict[str, object]:
    full_df = load_training_base(snapshot_data_dir)
    X, y, numeric_columns, categorical_columns = prepare_model_frame(full_df)
    banned_patterns = SCENARIOS[scenario_name]
    feature_columns = filter_scenario_columns(list(X.columns), banned_patterns)
    X = X[feature_columns].copy()
    numeric_columns = [col for col in numeric_columns if col in feature_columns]
    categorical_columns = [col for col in categorical_columns if col in feature_columns]

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics, predictions = evaluate_models(
        full_df=full_df,
        X=X,
        y=y,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )
    summary = summarize_metrics(metrics)
    metrics.to_csv(output_dir / "baseline_metrics_by_fold.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(output_dir / "baseline_validation_predictions.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "baseline_metrics_summary.csv", index=False, encoding="utf-8-sig")

    model_paths = fit_and_save_final_models(
        X=X,
        y=y,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        output_dir=output_dir,
    )
    save_feature_importances(
        X=X,
        y=y,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        output_dir=output_dir,
    )

    manifest = {
        "scenario": scenario_name,
        "training_rows": int(len(X)),
        "training_columns_before_encoding": int(len(X.columns)),
        "numeric_columns": len(numeric_columns),
        "categorical_columns": len(categorical_columns),
        "categorical_feature_names": categorical_columns,
        "best_model": summary.iloc[0]["model"] if not summary.empty else None,
        "output_dir": str(output_dir),
        "model_paths": {name: str(path) for name, path in model_paths.items()},
    }
    (output_dir / "baseline_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "manifest": manifest,
        "summary": summary,
    }


def write_run_summary(
    snapshot_root: Path,
    copied_files: list[str],
    removed_counts: dict[str, int],
    update_meta: dict[str, object],
    training_base_path: Path,
    train_result: dict[str, object],
) -> Path:
    summary_path = snapshot_root / "retrain_run_summary.json"
    payload = {
        "generated_at": iso_now(),
        "snapshot_root": str(snapshot_root),
        "copied_files": copied_files,
        "removed_counts": removed_counts,
        "update_meta": update_meta,
        "training_base_path": str(training_base_path),
        "manifest": train_result["manifest"],
        "metric_summary": train_result["summary"].to_dict("records"),
    }
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_path


def main() -> None:
    args = parse_args()
    snapshot_day = date.fromisoformat(args.snapshot_date)
    end_day = date.fromisoformat(args.end_date)

    snapshot_root = args.output_root / snapshot_day.isoformat()
    snapshot_data_dir = snapshot_root / "data_snapshot"
    output_dir = snapshot_root / "model_outputs" / "minus_recent_days"

    copied_files = copy_snapshot_files(SOURCE_DATA_DIR, snapshot_data_dir)
    removed_counts = reset_refresh_year(snapshot_data_dir, args.refresh_year)

    api_key, secret = load_credentials(args.notebook_path)
    client = StatizApiClient(
        api_key=api_key,
        secret=secret,
        sleep_seconds=args.sleep_seconds,
    )
    update_meta = update_snapshot_data(
        snapshot_data_dir=snapshot_data_dir,
        refresh_year=args.refresh_year,
        end_day=end_day,
        client=client,
        max_retries=args.max_retries,
        retry_sleep_seconds=args.retry_sleep_seconds,
    )
    training_base_path = build_training_base_snapshot(snapshot_data_dir)
    train_result = train_snapshot_model(snapshot_data_dir, output_dir, "minus_recent_days")
    summary_path = write_run_summary(
        snapshot_root=snapshot_root,
        copied_files=copied_files,
        removed_counts=removed_counts,
        update_meta=update_meta,
        training_base_path=training_base_path,
        train_result=train_result,
    )

    print(f"snapshot_root={snapshot_root}")
    print(f"training_base={training_base_path}")
    print(f"summary_json={summary_path}")
    print(train_result["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
