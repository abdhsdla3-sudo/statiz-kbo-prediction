from __future__ import annotations

"""Standalone preseason baseline predictor built from local roster CSV files.

This module is useful when you want a quick matchup estimate without rebuilding the full
historical Statiz training dataset. It ranks hitters and pitchers from local roster exports,
creates projected lineups, and then calls the shared matchup model.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from kbo_matchup_model import batter_strength_score, pitcher_suppression_score, predict_game


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_ROOT = BASE_DIR / "Player_data"

TEAM_ALIASES: dict[str, set[str]] = {
    "LG": {"lg", "\uc5d8\uc9c0", "lgtwins"},
    "KT": {"kt", "\ucf00\uc774\ud2f0", "ktwiz"},
    "NC": {"nc", "ncdinos"},
    "SSG": {"ssg", "sk", "ssglanders"},
    "KIA": {"kia", "\uae30\uc544", "kiatigers"},
    "DOOSAN": {"doosan", "\ub450\uc0b0", "doosanbears"},
    "LOTTE": {"lotte", "\ub86f\ub370", "lottegiants"},
    "SAMSUNG": {"samsung", "\uc0bc\uc131", "samsunglions"},
    "KIWOOM": {"kiwoom", "\ud0a4\uc6c0", "kiwoomheroes"},
    "HANWHA": {"hanwha", "\ud55c\ud654", "hanwhaeagles"},
}

TEAM_FOLDERS: dict[str, str] = {
    "LG": "LG",
    "KT": "KT",
    "NC": "NC",
    "SSG": "SSG",
    "KIA": "\uae30\uc544",
    "DOOSAN": "\ub450\uc0b0",
    "LOTTE": "\ub86f\ub370",
    "SAMSUNG": "\uc0bc\uc131",
    "KIWOOM": "\ud0a4\uc6c0",
    "HANWHA": "\ud55c\ud654",
}


def normalize_team_name(team_name: str) -> str:
    """Map user-entered team names/aliases to one canonical team key."""
    cleaned = team_name.strip().lower().replace(" ", "")
    for canonical, aliases in TEAM_ALIASES.items():
        if cleaned == canonical.lower() or cleaned in aliases:
            return canonical
    raise ValueError(f"Unknown team name: {team_name}")


def find_team_folder(data_root: Path, team_name: str) -> Path:
    """Resolve the folder that stores one team's preseason CSV files."""
    canonical = normalize_team_name(team_name)
    folder = data_root / TEAM_FOLDERS[canonical]
    if folder.exists():
        return folder
    raise FileNotFoundError(f"Team folder not found: {folder}")


def find_single_csv(folder: Path, pattern: str) -> Path:
    """Find exactly one CSV by glob pattern, raising a clear error when missing."""
    matches = sorted(folder.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No file matched {pattern} in {folder}")
    return matches[0]


def load_team_tables(data_root: Path, team_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the batter and pitcher tables for one team from the local data root."""
    canonical = normalize_team_name(team_name)
    folder_name = TEAM_FOLDERS[canonical]
    folder = data_root / folder_name

    if folder.exists():
        batter_path = find_single_csv(folder, "*_Batting_Roster_final.csv")
        pitcher_path = find_single_csv(folder, "*_pitchers_Roster_final.csv")
    else:
        batter_path = data_root / f"{folder_name}_Batting_Roster_final.csv"
        pitcher_path = data_root / f"{folder_name}_pitchers_Roster_final.csv"
        if not batter_path.exists() or not pitcher_path.exists():
            raise FileNotFoundError(
                f"Could not find team CSV files for {team_name} in {folder} or {data_root}"
            )

    batters = pd.read_csv(batter_path)
    pitchers = pd.read_csv(pitcher_path)

    batters["team_name"] = canonical
    pitchers["team_name"] = canonical
    return batters, pitchers


def _normalize_text(value: Any) -> str:
    """Normalize free-text values for tolerant name matching."""
    return str(value).strip().lower().replace(" ", "")


def _match_one_player(df: pd.DataFrame, player_name: str) -> pd.Series:
    """Find one player row by name, preferring exact normalized matches."""
    if "p_name" not in df.columns:
        raise KeyError("Expected column p_name")

    target = _normalize_text(player_name)
    exact = df[df["p_name"].map(_normalize_text) == target]
    if len(exact) == 1:
        return exact.iloc[0]
    if len(exact) > 1:
        raise ValueError(f"Ambiguous player name: {player_name}")

    contains = df[df["p_name"].astype(str).str.contains(player_name, case=False, regex=False)]
    if len(contains) == 1:
        return contains.iloc[0]
    if len(contains) > 1:
        names = ", ".join(contains["p_name"].astype(str).tolist())
        raise ValueError(f"Ambiguous player name: {player_name} -> {names}")
    raise ValueError(f"Player not found: {player_name}")


def _scaled(series: pd.Series) -> pd.Series:
    """Min-max scale a series so lineup selection heuristics share a common range."""
    if series.empty:
        return pd.Series(dtype=float)
    s_min = float(series.min())
    s_max = float(series.max())
    if s_max == s_min:
        return pd.Series([0.5] * len(series), index=series.index, dtype=float)
    return (series - s_min) / (s_max - s_min)


def score_batters(batters: pd.DataFrame) -> pd.DataFrame:
    """Attach reusable hitter ranking columns used for lineup selection."""
    df = batters.copy()
    df["model_batter_score"] = df.apply(batter_strength_score, axis=1)
    df["obp_score"] = _scaled(df["OBP"].fillna(df["OBP"].median()))
    df["slg_score"] = _scaled(df["SLG"].fillna(df["SLG"].median()))
    df["ops_score"] = _scaled(df["OPS"].fillna(df["OPS"].median()))
    df["wrc_score"] = _scaled(df["wRCplus"].fillna(df["wRCplus"].median()))
    df["pa_score"] = _scaled(df["PA"].fillna(0.0))
    return df


def score_pitchers(pitchers: pd.DataFrame) -> pd.DataFrame:
    """Attach starter-selection scores built from workload and run-prevention quality."""
    df = pitchers.copy()
    df["model_pitcher_score"] = df.apply(pitcher_suppression_score, axis=1)
    df["starter_value"] = (
        df["GS"].fillna(0.0) * 1.6
        + df["IP"].fillna(0.0) * 0.25
        + df["model_pitcher_score"] * 0.35
    )
    return df


def auto_select_pitcher(pitchers: pd.DataFrame, pitcher_name: str | None = None) -> pd.Series:
    """Pick a starter automatically, or resolve the user-specified pitcher by name."""
    scored = score_pitchers(pitchers)
    if pitcher_name:
        return _match_one_player(scored, pitcher_name)

    starters = scored[scored["GS"].fillna(0) > 0].copy()
    if starters.empty:
        starters = scored.copy()
    starters = starters.sort_values(
        by=["starter_value", "GS", "IP", "model_pitcher_score"],
        ascending=False,
    )
    return starters.iloc[0]


def _remove_selected(df: pd.DataFrame, picked: list[int]) -> pd.DataFrame:
    """Drop players already assigned to a lineup slot."""
    if not picked:
        return df
    return df.loc[~df.index.isin(picked)].copy()


def auto_project_lineup(
    batters: pd.DataFrame,
    lineup_names: list[str] | None = None,
    top_n: int = 9,
) -> pd.DataFrame:
    """Create a projected 1-9 lineup from either explicit names or ranking heuristics."""
    scored = score_batters(batters)

    if lineup_names:
        rows = []
        for idx, player_name in enumerate(lineup_names[:top_n], start=1):
            row = _match_one_player(scored, player_name)
            rows.append(
                {
                    "p_no": row["p_no"],
                    "p_name": row["p_name"],
                    "batting_order": idx,
                    "projected_score": row["model_batter_score"],
                }
            )
        lineup = pd.DataFrame(rows)
        if len(lineup) < top_n:
            raise ValueError("Need at least 9 lineup names")
        return lineup

    pool = scored.copy()
    pool["selection_score"] = (
        pool["model_batter_score"] * 0.55
        + pool["pa_score"] * 20.0
        + pool["wrc_score"] * 15.0
        + pool["ops_score"] * 10.0
    )
    selected = pool.sort_values(
        by=["selection_score", "PA", "wRCplus", "OPS"],
        ascending=False,
    ).head(top_n).copy()

    selected["lead_score"] = (
        selected["obp_score"] * 0.50
        + selected["pa_score"] * 0.20
        + selected["ops_score"] * 0.15
        + selected["wrc_score"] * 0.15
    )
    selected["contact_score"] = (
        selected["obp_score"] * 0.45
        + selected["ops_score"] * 0.25
        + selected["pa_score"] * 0.15
        + selected["wrc_score"] * 0.15
    )
    selected["overall_score"] = (
        selected["model_batter_score"] * 0.70
        + selected["wrc_score"] * 20.0
        + selected["ops_score"] * 10.0
    )
    selected["power_score"] = (
        selected["slg_score"] * 0.50
        + selected["ops_score"] * 0.20
        + selected["wrc_score"] * 0.15
        + _scaled(selected["HR"].fillna(0.0)) * 0.15
    )

    picked: list[int] = []
    lineup_rows: list[dict[str, Any]] = []

    def choose(order: int, score_col: str) -> None:
        nonlocal picked, lineup_rows
        remain = _remove_selected(selected, picked)
        row = remain.sort_values(by=[score_col, "selection_score"], ascending=False).iloc[0]
        picked.append(int(row.name))
        lineup_rows.append(
            {
                "p_no": row["p_no"],
                "p_name": row["p_name"],
                "batting_order": order,
                "projected_score": row["model_batter_score"],
            }
        )

    choose(1, "lead_score")
    choose(2, "contact_score")
    choose(3, "overall_score")
    choose(4, "power_score")
    choose(5, "overall_score")

    remain = _remove_selected(selected, picked).sort_values(
        by=["overall_score", "selection_score"],
        ascending=False,
    )
    for order, (_, row) in enumerate(remain.iterrows(), start=6):
        lineup_rows.append(
            {
                "p_no": row["p_no"],
                "p_name": row["p_name"],
                "batting_order": order,
                "projected_score": row["model_batter_score"],
            }
        )

    return pd.DataFrame(lineup_rows).sort_values("batting_order").reset_index(drop=True)


def format_submission_percent(probability: float) -> float:
    """Match the Statiz submission convention that avoids an exact 50.00% value."""
    percent = round(probability * 100.0, 2)
    if percent == 50.00:
        percent = 50.01 if probability >= 0.5 else 49.99
    return float(f"{percent:.2f}")


def build_preseason_prediction(
    home_team: str,
    away_team: str,
    home_pitcher: str | None = None,
    away_pitcher: str | None = None,
    home_lineup: list[str] | None = None,
    away_lineup: list[str] | None = None,
    data_root: Path = DEFAULT_DATA_ROOT,
    stadium: str | None = None,
) -> dict[str, Any]:
    """Build one end-to-end preseason prediction from local CSV assets."""
    home_batters, home_pitchers = load_team_tables(data_root, home_team)
    away_batters, away_pitchers = load_team_tables(data_root, away_team)

    home_pitcher_row = auto_select_pitcher(home_pitchers, home_pitcher)
    away_pitcher_row = auto_select_pitcher(away_pitchers, away_pitcher)

    home_lineup_df = auto_project_lineup(home_batters, home_lineup)
    away_lineup_df = auto_project_lineup(away_batters, away_lineup)
    batter_pool = pd.concat([home_batters, away_batters], ignore_index=True)

    result = predict_game(
        home_lineup_df=home_lineup_df[["p_no", "batting_order"]],
        away_lineup_df=away_lineup_df[["p_no", "batting_order"]],
        batter_season_df=batter_pool,
        home_pitcher_row=home_pitcher_row,
        away_pitcher_row=away_pitcher_row,
        stadium=stadium,
    )

    result["home_team"] = normalize_team_name(home_team)
    result["away_team"] = normalize_team_name(away_team)
    result["home_pitcher"] = str(home_pitcher_row["p_name"])
    result["away_pitcher"] = str(away_pitcher_row["p_name"])
    result["home_lineup"] = home_lineup_df[["batting_order", "p_name", "projected_score"]].to_dict("records")
    result["away_lineup"] = away_lineup_df[["batting_order", "p_name", "projected_score"]].to_dict("records")
    result["submission_percent"] = format_submission_percent(result["home_win_probability"])
    return to_builtin(result)


def parse_lineup_arg(value: str | None) -> list[str] | None:
    """Parse a comma-separated lineup string into batting-order names."""
    if not value:
        return None
    names = [name.strip() for name in value.split(",") if name.strip()]
    return names or None


def to_builtin(value: Any) -> Any:
    """Convert pandas / numpy objects into plain Python types for JSON-friendly output."""
    if isinstance(value, pd.DataFrame):
        return value.to_dict("records")
    if isinstance(value, pd.Series):
        return value.to_dict()
    if isinstance(value, dict):
        return {key: to_builtin(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_builtin(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return value
    return value


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the preseason baseline script."""
    parser = argparse.ArgumentParser(
        description="Preseason KBO baseline predictor using 2025 season CSV files."
    )
    parser.add_argument("--home", required=True, help="Home team name, for example LG or LOTTE")
    parser.add_argument("--away", required=True, help="Away team name, for example DOOSAN or HANWHA")
    parser.add_argument("--home-pitcher", help="Projected home starting pitcher name")
    parser.add_argument("--away-pitcher", help="Projected away starting pitcher name")
    parser.add_argument("--home-lineup", help="Comma-separated lineup names in batting order")
    parser.add_argument("--away-lineup", help="Comma-separated lineup names in batting order")
    parser.add_argument("--stadium", help="Optional stadium label for output")
    parser.add_argument(
        "--data-root",
        default=str(DEFAULT_DATA_ROOT),
        help="Player_data root path",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON only")
    return parser


def main() -> None:
    """CLI entry point for generating and printing a preseason prediction."""
    parser = build_parser()
    args = parser.parse_args()

    result = build_preseason_prediction(
        home_team=args.home,
        away_team=args.away,
        home_pitcher=args.home_pitcher,
        away_pitcher=args.away_pitcher,
        home_lineup=parse_lineup_arg(args.home_lineup),
        away_lineup=parse_lineup_arg(args.away_lineup),
        data_root=Path(args.data_root),
        stadium=args.stadium,
    )

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    print(f"{result['away_team']} @ {result['home_team']}")
    print(f"Predicted score: {result['predicted_score']}")
    print(
        f"Home win probability: {result['home_win_probability']:.4f}"
        f" ({result['submission_percent']:.2f}%)"
    )
    print(f"Home starter: {result['home_pitcher']}")
    print(f"Away starter: {result['away_pitcher']}")
    print("")
    print("[Home lineup]")
    for row in result["home_lineup"]:
        print(f"{row['batting_order']}. {row['p_name']} ({row['projected_score']:.2f})")
    print("")
    print("[Away lineup]")
    for row in result["away_lineup"]:
        print(f"{row['batting_order']}. {row['p_name']} ({row['projected_score']:.2f})")


if __name__ == "__main__":
    main()
