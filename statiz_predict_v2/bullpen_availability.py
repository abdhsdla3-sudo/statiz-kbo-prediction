from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd


PITCHER_NUMERIC_COLS = [
    "record_id",
    "source_year",
    "p_no",
    "t_code",
    "GS",
    "IP",
    "ER",
    "TBF",
    "AB",
    "H",
    "BB",
    "HP",
    "SO",
    "HR",
    "TB",
    "NP",
]

RELIEF_SUM_COLS = {
    "outs": "outs",
    "ER": "er",
    "H": "hits",
    "BB": "walks",
    "HP": "hbp",
    "AB": "at_bats",
    "TB": "total_bases",
    "TBF": "batters_faced",
    "SO": "strikeouts",
    "HR": "home_runs",
    "NP": "np",
}


def ip_to_outs(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").fillna(0.0)
    whole = np.floor(values).astype(int)
    remainder = np.round((values - whole) * 10).astype(int)
    return pd.Series(whole * 3 + remainder, index=series.index, dtype="float64")


def load_pitcher_day(data_dir: Path | str) -> pd.DataFrame:
    data_dir = Path(data_dir)
    pitcher = pd.read_csv(data_dir / "raw_pitcher_day.csv", encoding="utf-8-sig")
    return prepare_pitcher_day(pitcher)


def prepare_pitcher_day(pitcher: pd.DataFrame) -> pd.DataFrame:
    output = pitcher.copy()
    for col in PITCHER_NUMERIC_COLS:
        if col in output.columns:
            output[col] = pd.to_numeric(output[col], errors="coerce")

    output["s_no"] = output["record_id"].astype("Int64")
    output["game_date"] = pd.to_datetime(
        output["source_year"].astype("Int64").astype(str) + "-" + output["gameDate"].astype(str),
        format="%Y-%m-%d",
        errors="coerce",
    )
    output["outs"] = ip_to_outs(output["IP"])
    output["GS"] = output["GS"].fillna(0)
    return output.sort_values(["source_year", "t_code", "p_no", "game_date", "s_no"]).copy()


def build_relief_appearances(pitcher_day: pd.DataFrame) -> pd.DataFrame:
    pitcher = prepare_pitcher_day(pitcher_day) if "game_date" not in pitcher_day.columns else pitcher_day.copy()
    relief = pitcher.loc[pd.to_numeric(pitcher["GS"], errors="coerce").fillna(0) != 1].copy()
    if relief.empty:
        return pd.DataFrame(
            columns=[
                "year",
                "team_code",
                "p_no",
                "game_date",
                "s_no",
                "appearances",
                *[f"relief_{suffix}" for suffix in RELIEF_SUM_COLS.values()],
            ]
        )

    agg = {
        source: (source, "sum")
        for source in RELIEF_SUM_COLS
        if source in relief.columns
    }
    grouped = relief.groupby(["source_year", "t_code", "p_no", "game_date"], as_index=False).agg(
        s_no=("s_no", "max"),
        appearances=("p_no", "size"),
        **agg,
    )
    grouped = grouped.rename(columns={"source_year": "year", "t_code": "team_code"})
    grouped = grouped.rename(columns={source: f"relief_{suffix}" for source, suffix in RELIEF_SUM_COLS.items()})
    return grouped.sort_values(["year", "team_code", "p_no", "game_date", "s_no"]).copy()


def _consecutive_streak_dates(appearance_dates: pd.Series, target_day: pd.Timestamp) -> list[pd.Timestamp]:
    dates = (
        pd.to_datetime(appearance_dates, errors="coerce")
        .dropna()
        .dt.normalize()
        .drop_duplicates()
        .sort_values()
        .tolist()
    )
    dates = [day for day in dates if day < target_day]
    if not dates or dates[-1] != target_day - pd.Timedelta(days=1):
        return []

    streak = [dates[-1]]
    for day in reversed(dates[:-1]):
        if streak[-1] - day == pd.Timedelta(days=1):
            streak.append(day)
            continue
        break
    return sorted(streak)


def classify_bullpen_availability_for_date(
    pitcher_day: pd.DataFrame,
    target_date: str | date | pd.Timestamp,
    team_codes: list[int] | None = None,
    min_consecutive_days: int = 2,
) -> pd.DataFrame:
    target_day = pd.Timestamp(target_date).normalize()
    appearances = build_relief_appearances(pitcher_day)
    if appearances.empty:
        return pd.DataFrame(
            columns=[
                "target_date",
                "year",
                "team_code",
                "p_no",
                "latest_relief_date",
                "days_since_last_relief",
                "consecutive_relief_days",
                "appearances_in_streak",
                "np_in_streak",
                "outs_in_streak",
                "is_available",
                "availability_reason",
            ]
        )

    target_year = int(target_day.year)
    candidates = appearances.loc[
        (appearances["year"] == target_year) & (appearances["game_date"] < target_day)
    ].copy()
    if team_codes is not None:
        candidates = candidates.loc[candidates["team_code"].isin(team_codes)].copy()

    rows: list[dict[str, object]] = []
    for (year, team_code, p_no), group in candidates.groupby(["year", "team_code", "p_no"], sort=False):
        group = group.sort_values(["game_date", "s_no"])
        streak_dates = _consecutive_streak_dates(group["game_date"], target_day)
        latest_date = pd.to_datetime(group["game_date"]).max().normalize()
        streak = group.loc[group["game_date"].dt.normalize().isin(streak_dates)]
        consecutive_days = len(streak_dates)
        is_overworked = consecutive_days >= min_consecutive_days
        rows.append(
            {
                "target_date": target_day.date().isoformat(),
                "year": int(year),
                "team_code": int(team_code),
                "p_no": int(p_no),
                "latest_relief_date": latest_date.date().isoformat(),
                "days_since_last_relief": int((target_day - latest_date).days),
                "consecutive_relief_days": consecutive_days,
                "appearances_in_streak": int(streak["appearances"].sum()) if not streak.empty else 0,
                "np_in_streak": float(streak.get("relief_np", pd.Series(dtype=float)).sum()) if not streak.empty else 0.0,
                "outs_in_streak": float(streak.get("relief_outs", pd.Series(dtype=float)).sum()) if not streak.empty else 0.0,
                "is_available": not is_overworked,
                "availability_reason": (
                    f"exclude_{consecutive_days}d_consecutive_relief"
                    if is_overworked
                    else "available_or_rest_reset"
                ),
            }
        )

    return pd.DataFrame(rows).sort_values(["team_code", "is_available", "consecutive_relief_days", "p_no"]).copy()


def classify_target_game_bullpen_availability(
    games: pd.DataFrame,
    pitcher_day: pd.DataFrame,
    min_consecutive_days: int = 2,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for _, game in games.iterrows():
        target_day = pd.Timestamp(game["game_date"]).normalize()
        team_codes = [
            int(code)
            for code in pd.to_numeric(pd.Series([game.get("awayTeam"), game.get("homeTeam")]), errors="coerce").dropna()
        ]
        availability = classify_bullpen_availability_for_date(
            pitcher_day,
            target_day,
            team_codes=team_codes,
            min_consecutive_days=min_consecutive_days,
        )
        if availability.empty:
            continue
        availability.insert(0, "s_no", int(game["s_no"]))
        frames.append(availability)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify available relievers by calendar-day consecutive usage.")
    parser.add_argument("--data-dir", default="data", help="Directory containing raw_pitcher_day.csv.")
    parser.add_argument("--target-date", required=True, help="Prediction date, for example 2026-05-26.")
    parser.add_argument("--team-code", action="append", type=int, dest="team_codes", help="Filter to one team code. Can be repeated.")
    parser.add_argument("--min-consecutive-days", type=int, default=2, help="Exclude relievers with at least this many consecutive relief days.")
    parser.add_argument("--output", help="Optional CSV output path.")
    args = parser.parse_args()

    pitcher_day = load_pitcher_day(args.data_dir)
    availability = classify_bullpen_availability_for_date(
        pitcher_day,
        args.target_date,
        team_codes=args.team_codes,
        min_consecutive_days=args.min_consecutive_days,
    )

    excluded = availability.loc[~availability["is_available"]]
    print(f"target_date={args.target_date}")
    print(f"candidate_relievers={len(availability)}")
    print(f"excluded_relievers={len(excluded)}")
    if not excluded.empty:
        print(excluded[["team_code", "p_no", "latest_relief_date", "consecutive_relief_days", "np_in_streak"]].to_string(index=False))

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        availability.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"saved={output_path}")


if __name__ == "__main__":
    main()
