from __future__ import annotations

"""Core matchup scoring utilities shared by the local baseline and live Statiz pipelines.

The model is intentionally modular:
- batter / pitcher functions turn raw stat rows into comparable scores
- context functions combine season, recent, and split information
- game functions roll those player scores into expected runs and win probability
"""

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
import pandas as pd


@dataclass
class LeagueContext:
    """League-average baselines used to shrink sparse player samples toward a stable prior.

    The requested 2025-style reference values are reflected here so batter/pitcher context
    scores compare each player against the same baseline during training and inference.
    """
    runs_per_team: float = 4.7
    home_field_runs: float = 0.18
    ops: float = 0.720
    obp: float = 0.340
    slg: float = 0.390
    wrc_plus: float = 100.0
    era: float = 4.30
    fip: float = 4.20
    whip: float = 1.38
    kbb: float = 2.20
    hr9: float = 0.95


@dataclass
class ModelConfig:
    """Hyperparameters controlling shrinkage, weighting, and score-to-run conversion."""
    league: LeagueContext = field(default_factory=LeagueContext)
    batter_weights: dict[str, float] = field(
        default_factory=lambda: {"season": 0.55, "recent5": 0.30, "vs_hand": 0.15}
    )
    pitcher_weights: dict[str, float] = field(
        default_factory=lambda: {"season": 0.55, "stadium": 0.25, "daynight": 0.20}
    )
    batter_pa_stabilization: float = 120.0
    batter_recent_pa_stabilization: float = 25.0
    pitcher_ip_stabilization: float = 60.0
    pitcher_split_ip_stabilization: float = 20.0
    h2h_pa_stabilization: float = 20.0
    matchup_scale: float = 170.0
    logistic_scale: float = 1.10


DEFAULT_CONFIG = ModelConfig()


COLUMN_ALIASES: dict[str, list[str]] = {
    "player_id": ["p_no", "player_id", "batter_id", "pitcher_id", "선수코드"],
    "pitcher_id": ["pitcher_id", "p_no", "선수코드"],
    "player_name": ["p_name", "player_name", "name", "선수이름"],
    "batting_order": ["batting_order", "battingOrder", "타순"],
    "hand": ["hand", "throw_hand", "p_throw", "투구손", "pitcher_hand"],
    "stadium": ["stadium", "stadiumKey", "구장"],
    "day_night": ["day_night", "day", "dayKey", "time_slot", "주야"],
    "game_date": ["game_date", "gday", "date", "gameDate", "경기일자"],
    "PA": ["PA", "pa", "plate_appearances"],
    "AB": ["AB", "ab", "at_bats"],
    "H": ["H", "h", "hits"],
    "2B": ["2B", "2b", "doubles"],
    "3B": ["3B", "3b", "triples"],
    "HR": ["HR", "hr", "home_runs"],
    "BB": ["BB", "bb", "walks"],
    "HP": ["HP", "HBP", "hp", "hbp", "hit_by_pitch"],
    "SF": ["SF", "sf", "sac_fly"],
    "OPS": ["OPS", "ops"],
    "OBP": ["OBP", "obp"],
    "SLG": ["SLG", "slg"],
    "wRCplus": ["wRCplus", "wRC+", "wrc_plus"],
    "ERA": ["ERA", "era"],
    "FIP": ["FIP", "fip"],
    "WHIP": ["WHIP", "whip"],
    "KBB": ["KBB", "K/BB", "kbb"],
    "HR9": ["HR9", "HR/9", "hr9"],
    "IP": ["IP", "ip", "innings_pitched"],
    "vs_hand": ["vs_hand", "pitcher_hand", "상대손잡이"],
    "matchup_pa": ["matchup_pa", "PA", "pa"],
}


BATTING_ORDER_WEIGHTS = {
    1: 1.12,
    2: 1.10,
    3: 1.08,
    4: 1.05,
    5: 1.03,
    6: 0.98,
    7: 0.94,
    8: 0.90,
    9: 0.88,
}


def _to_dict(row: pd.Series | dict[str, Any] | None) -> dict[str, Any]:
    """Accept either pandas rows or plain dicts and normalize to a dictionary."""
    if row is None:
        return {}
    if isinstance(row, dict):
        return row
    return row.to_dict()


def _first_value(data: dict[str, Any], keys: Iterable[str], default: Any = np.nan) -> Any:
    """Return the first non-null alias match from a row-like dictionary."""
    for key in keys:
        if key in data and pd.notna(data[key]):
            return data[key]
    return default


def _get(row: pd.Series | dict[str, Any] | None, field_name: str, default: Any = np.nan) -> Any:
    """Fetch one logical field using the alias table defined above."""
    data = _to_dict(row)
    aliases = COLUMN_ALIASES.get(field_name, [field_name])
    return _first_value(data, aliases, default)


def _num(row: pd.Series | dict[str, Any] | None, field_name: str, default: float = np.nan) -> float:
    """Fetch a logical field and coerce it to float."""
    value = _get(row, field_name, default)
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _clip(value: float, lower: float, upper: float) -> float:
    """Clamp a value to a safe modeling range."""
    return float(np.clip(value, lower, upper))


def _safe_ratio(numerator: float, denominator: float, default: float) -> float:
    """Divide safely, returning a fallback when the ratio cannot be computed."""
    if denominator is None or denominator == 0 or pd.isna(denominator):
        return default
    if numerator is None or pd.isna(numerator):
        return default
    return float(numerator) / float(denominator)


def _shrink(value: float, sample_size: float, baseline: float, stabilization: float) -> float:
    """Empirical-Bayes style shrinkage toward a baseline for small samples."""
    if pd.isna(value):
        return baseline
    if pd.isna(sample_size):
        sample_size = 0.0
    weight = max(sample_size, 0.0) / (max(sample_size, 0.0) + max(stabilization, 1.0))
    return (weight * float(value)) + ((1.0 - weight) * float(baseline))


def compute_batting_rates(row: pd.Series | dict[str, Any] | None) -> dict[str, float]:
    """Extract or reconstruct the hitter rate stats required by the matchup model."""
    ops = _num(row, "OPS")
    obp = _num(row, "OBP")
    slg = _num(row, "SLG")
    pa = _num(row, "PA", 0.0)

    ab = _num(row, "AB", 0.0)
    hits = _num(row, "H", 0.0)
    doubles = _num(row, "2B", 0.0)
    triples = _num(row, "3B", 0.0)
    homers = _num(row, "HR", 0.0)
    walks = _num(row, "BB", 0.0)
    hbp = _num(row, "HP", 0.0)
    sf = _num(row, "SF", 0.0)

    if pd.isna(obp):
        obp = _safe_ratio(hits + walks + hbp, ab + walks + hbp + sf, np.nan)

    if pd.isna(slg):
        singles = max(hits - doubles - triples - homers, 0.0)
        total_bases = singles + (2.0 * doubles) + (3.0 * triples) + (4.0 * homers)
        slg = _safe_ratio(total_bases, ab, np.nan)

    if pd.isna(ops) and pd.notna(obp) and pd.notna(slg):
        ops = obp + slg

    wrc_plus = _num(row, "wRCplus", np.nan)

    return {
        "PA": pa,
        "OPS": ops,
        "OBP": obp,
        "SLG": slg,
        "wRCplus": wrc_plus,
    }


def compute_pitching_rates(row: pd.Series | dict[str, Any] | None) -> dict[str, float]:
    """Extract the pitcher rate stats required by the matchup model."""
    return {
        "IP": _num(row, "IP", 0.0),
        "ERA": _num(row, "ERA", np.nan),
        "FIP": _num(row, "FIP", np.nan),
        "WHIP": _num(row, "WHIP", np.nan),
        "KBB": _num(row, "KBB", np.nan),
        "HR9": _num(row, "HR9", np.nan),
    }


def batter_strength_score(
    row: pd.Series | dict[str, Any] | None,
    config: ModelConfig = DEFAULT_CONFIG,
    stabilization: float | None = None,
) -> float:
    """Turn one batter stat row into a stabilized offensive strength score centered near 100."""
    league = config.league
    rates = compute_batting_rates(row)
    pa = rates["PA"]
    stabilization = stabilization or config.batter_pa_stabilization

    ops_component = _clip(_safe_ratio(rates["OPS"], league.ops, 1.0), 0.55, 1.60)
    obp_component = _clip(_safe_ratio(rates["OBP"], league.obp, 1.0), 0.60, 1.45)
    slg_component = _clip(_safe_ratio(rates["SLG"], league.slg, 1.0), 0.55, 1.60)
    wrc_component = _clip(_safe_ratio(rates["wRCplus"], league.wrc_plus, 1.0), 0.40, 1.80)

    raw_score = 100.0 * (
        (0.35 * ops_component)
        + (0.20 * obp_component)
        + (0.20 * slg_component)
        + (0.25 * wrc_component)
    )
    return _shrink(raw_score, pa, 100.0, stabilization)


def pitcher_suppression_score(
    row: pd.Series | dict[str, Any] | None,
    config: ModelConfig = DEFAULT_CONFIG,
    stabilization: float | None = None,
) -> float:
    """Turn one pitcher stat row into a stabilized run-suppression score centered near 100."""
    league = config.league
    rates = compute_pitching_rates(row)
    ip = rates["IP"]
    stabilization = stabilization or config.pitcher_ip_stabilization

    era_component = _clip(_safe_ratio(league.era, rates["ERA"], 1.0), 0.45, 1.80)
    fip_component = _clip(_safe_ratio(league.fip, rates["FIP"], 1.0), 0.45, 1.80)
    whip_component = _clip(_safe_ratio(league.whip, rates["WHIP"], 1.0), 0.55, 1.65)
    kbb_component = _clip(_safe_ratio(rates["KBB"], league.kbb, 1.0), 0.30, 1.80)
    hr9_component = _clip(_safe_ratio(league.hr9, rates["HR9"], 1.0), 0.35, 1.70)

    raw_score = 100.0 * (
        (0.32 * era_component)
        + (0.23 * fip_component)
        + (0.20 * whip_component)
        + (0.15 * kbb_component)
        + (0.10 * hr9_component)
    )
    return _shrink(raw_score, ip, 100.0, stabilization)


def summarize_recent_batting_games(
    game_logs: pd.DataFrame,
    player_id_col: str = "p_no",
    game_date_col: str = "game_date",
    last_n: int = 5,
) -> pd.DataFrame:
    """Aggregate each hitter's last N games into one recent-form row."""
    if game_logs.empty:
        return pd.DataFrame()

    required = [player_id_col, game_date_col]
    missing = [col for col in required if col not in game_logs.columns]
    if missing:
        raise KeyError(f"Missing required game log columns: {missing}")

    logs = game_logs.copy()
    logs[game_date_col] = pd.to_datetime(logs[game_date_col])
    logs = logs.sort_values([player_id_col, game_date_col])

    recent = logs.groupby(player_id_col, group_keys=False).tail(last_n).copy()

    agg = (
        recent.groupby(player_id_col, as_index=False)
        .agg(
            {
                col: "sum"
                for col in ["PA", "AB", "H", "2B", "3B", "HR", "BB", "HP", "SF"]
                if col in recent.columns
            }
        )
        .rename(columns={player_id_col: "player_id"})
    )
    agg["recent_games"] = recent.groupby(player_id_col).size().values

    metrics = agg.apply(compute_batting_rates, axis=1, result_type="expand")
    return pd.concat([agg, metrics[["OPS", "OBP", "SLG"]]], axis=1)


def select_split_row(
    splits_df: pd.DataFrame | None,
    player_id: Any,
    filters: dict[str, Any] | None = None,
    player_field: str = "player_id",
) -> pd.Series | None:
    """Select one split row (stadium, day/night, handedness, etc.) for a player."""
    if splits_df is None or splits_df.empty:
        return None

    df = splits_df.copy()
    player_candidates = COLUMN_ALIASES.get(player_field, [player_field])
    player_col = next((col for col in player_candidates if col in df.columns), None)
    if player_col is None:
        return None

    df = df[df[player_col].astype(str) == str(player_id)]

    if filters:
        for logical_name, expected_value in filters.items():
            if expected_value is None:
                continue
            alias_candidates = COLUMN_ALIASES.get(logical_name, [logical_name])
            split_col = next((col for col in alias_candidates if col in df.columns), None)
            if split_col is None:
                continue
            df = df[df[split_col].astype(str) == str(expected_value)]

    if df.empty:
        return None
    return df.iloc[0]


def compute_pitcher_context_score(
    season_row: pd.Series | dict[str, Any],
    stadium_split_row: pd.Series | dict[str, Any] | None = None,
    daynight_split_row: pd.Series | dict[str, Any] | None = None,
    config: ModelConfig = DEFAULT_CONFIG,
) -> dict[str, float]:
    """Blend season and optional split data into one pitcher context score."""
    scores = {
        "season": pitcher_suppression_score(
            season_row,
            config=config,
            stabilization=config.pitcher_ip_stabilization,
        )
    }

    if stadium_split_row is not None:
        scores["stadium"] = pitcher_suppression_score(
            stadium_split_row,
            config=config,
            stabilization=config.pitcher_split_ip_stabilization,
        )
    if daynight_split_row is not None:
        scores["daynight"] = pitcher_suppression_score(
            daynight_split_row,
            config=config,
            stabilization=config.pitcher_split_ip_stabilization,
        )

    weights = config.pitcher_weights.copy()
    valid_weights = {k: weights[k] for k in scores if k in weights}
    total_weight = sum(valid_weights.values())
    normalized = {k: v / total_weight for k, v in valid_weights.items()}

    final_score = sum(scores[k] * normalized[k] for k in normalized)
    return {**scores, "final": final_score}


def compute_batter_context_score(
    season_row: pd.Series | dict[str, Any],
    recent5_row: pd.Series | dict[str, Any] | None = None,
    vs_hand_row: pd.Series | dict[str, Any] | None = None,
    config: ModelConfig = DEFAULT_CONFIG,
) -> dict[str, float]:
    """Blend season, recent, and handedness splits into one batter context score."""
    scores = {
        "season": batter_strength_score(
            season_row,
            config=config,
            stabilization=config.batter_pa_stabilization,
        )
    }

    if recent5_row is not None:
        scores["recent5"] = batter_strength_score(
            recent5_row,
            config=config,
            stabilization=config.batter_recent_pa_stabilization,
        )
    if vs_hand_row is not None:
        scores["vs_hand"] = batter_strength_score(
            vs_hand_row,
            config=config,
            stabilization=config.batter_recent_pa_stabilization,
        )

    weights = config.batter_weights.copy()
    valid_weights = {k: weights[k] for k in scores if k in weights}
    total_weight = sum(valid_weights.values())
    normalized = {k: v / total_weight for k, v in valid_weights.items()}

    final_score = sum(scores[k] * normalized[k] for k in normalized)
    return {**scores, "final": final_score}


def compute_h2h_adjustment(
    h2h_row: pd.Series | dict[str, Any] | None,
    config: ModelConfig = DEFAULT_CONFIG,
) -> float:
    """Convert batter-vs-pitcher head-to-head stats into a small additive adjustment."""
    if h2h_row is None:
        return 0.0

    ops = _num(h2h_row, "OPS", np.nan)
    obp = _num(h2h_row, "OBP", np.nan)
    slg = _num(h2h_row, "SLG", np.nan)
    pa = _num(h2h_row, "matchup_pa", _num(h2h_row, "PA", 0.0))
    league = config.league

    if pd.isna(ops):
        temp_rates = compute_batting_rates(h2h_row)
        ops = temp_rates["OPS"]
        obp = temp_rates["OBP"]
        slg = temp_rates["SLG"]

    ops_component = _safe_ratio(ops, league.ops, 1.0)
    obp_component = _safe_ratio(obp, league.obp, 1.0)
    slg_component = _safe_ratio(slg, league.slg, 1.0)

    raw = 100.0 * (
        (0.45 * ops_component) + (0.25 * obp_component) + (0.30 * slg_component)
    )
    shrunk = _shrink(raw, pa, 100.0, config.h2h_pa_stabilization)
    return _clip((shrunk - 100.0) * 0.35, -8.0, 8.0)


def _get_batter_row(df: pd.DataFrame, batter_id: Any) -> pd.Series | None:
    if df is None or df.empty:
        return None
    possible_cols = COLUMN_ALIASES["player_id"]
    player_col = next((col for col in possible_cols if col in df.columns), None)
    if player_col is None:
        return None
    matched = df[df[player_col].astype(str) == str(batter_id)]
    if matched.empty:
        return None
    return matched.iloc[0]


def _get_h2h_row(
    h2h_df: pd.DataFrame | None,
    batter_id: Any,
    pitcher_id: Any,
) -> pd.Series | None:
    if h2h_df is None or h2h_df.empty:
        return None

    batter_candidates = ["batter_id", "p_no", "player_id", "타자코드"]
    pitcher_candidates = ["pitcher_id", "opp_pitcher_id", "상대투수코드"]
    batter_col = next((col for col in batter_candidates if col in h2h_df.columns), None)
    pitcher_col = next((col for col in pitcher_candidates if col in h2h_df.columns), None)

    if batter_col is None or pitcher_col is None:
        return None

    matched = h2h_df[
        (h2h_df[batter_col].astype(str) == str(batter_id))
        & (h2h_df[pitcher_col].astype(str) == str(pitcher_id))
    ]
    if matched.empty:
        return None
    return matched.iloc[0]


def predict_team_runs(
    lineup_df: pd.DataFrame,
    batter_season_df: pd.DataFrame,
    pitcher_season_row: pd.Series | dict[str, Any],
    batter_recent5_df: pd.DataFrame | None = None,
    batter_vs_hand_df: pd.DataFrame | None = None,
    pitcher_stadium_splits_df: pd.DataFrame | None = None,
    pitcher_daynight_splits_df: pd.DataFrame | None = None,
    h2h_df: pd.DataFrame | None = None,
    stadium: str | None = None,
    day_night: str | None = None,
    pitcher_hand: str | None = None,
    is_home: bool = False,
    config: ModelConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Estimate one team's runs from lineup quality versus the opposing starter context."""
    if lineup_df.empty:
        raise ValueError("lineup_df is empty")

    pitcher_id = _get(pitcher_season_row, "pitcher_id", _get(pitcher_season_row, "player_id"))
    stadium_row = select_split_row(
        pitcher_stadium_splits_df,
        pitcher_id,
        filters={"stadium": stadium},
        player_field="pitcher_id",
    )
    daynight_row = select_split_row(
        pitcher_daynight_splits_df,
        pitcher_id,
        filters={"day_night": day_night},
        player_field="pitcher_id",
    )
    pitcher_scores = compute_pitcher_context_score(
        pitcher_season_row,
        stadium_split_row=stadium_row,
        daynight_split_row=daynight_row,
        config=config,
    )

    lineup = lineup_df.copy()
    order_col = next(
        (col for col in COLUMN_ALIASES["batting_order"] if col in lineup.columns),
        None,
    )
    player_col = next((col for col in COLUMN_ALIASES["player_id"] if col in lineup.columns), None)
    if player_col is None:
        raise KeyError("lineup_df must include a batter id column such as p_no or player_id")

    if order_col is None:
        lineup["_batting_order"] = range(1, len(lineup) + 1)
        order_col = "_batting_order"

    batter_rows = []
    for _, batter in lineup.sort_values(order_col).iterrows():
        batter_id = batter[player_col]
        order = int(batter[order_col])

        season_row = _get_batter_row(batter_season_df, batter_id)
        if season_row is None:
            continue

        recent_row = _get_batter_row(batter_recent5_df, batter_id) if batter_recent5_df is not None else None
        vs_hand_row = None
        if batter_vs_hand_df is not None:
            vs_hand_row = select_split_row(
                batter_vs_hand_df,
                batter_id,
                filters={"vs_hand": pitcher_hand},
            )
        h2h_row = _get_h2h_row(h2h_df, batter_id, pitcher_id)

        batter_scores = compute_batter_context_score(
            season_row,
            recent5_row=recent_row,
            vs_hand_row=vs_hand_row,
            config=config,
        )
        h2h_adjustment = compute_h2h_adjustment(h2h_row, config=config)
        matchup_score = batter_scores["final"] - pitcher_scores["final"] + h2h_adjustment

        slot_weight = BATTING_ORDER_WEIGHTS.get(order, 0.90)
        run_factor = np.exp(_clip(matchup_score / config.matchup_scale, -0.35, 0.35)) * slot_weight

        batter_rows.append(
            {
                "batter_id": batter_id,
                "batting_order": order,
                "batter_name": _get(batter, "player_name", _get(season_row, "player_name", str(batter_id))),
                "batter_score": round(batter_scores["final"], 3),
                "pitcher_score": round(pitcher_scores["final"], 3),
                "h2h_adjustment": round(h2h_adjustment, 3),
                "matchup_score": round(matchup_score, 3),
                "slot_weight": slot_weight,
                "run_factor": round(float(run_factor), 4),
            }
        )

    details = pd.DataFrame(batter_rows)
    if details.empty:
        raise ValueError("No batter in lineup matched batter_season_df")

    baseline_slot_sum = sum(BATTING_ORDER_WEIGHTS.get(int(x), 0.90) for x in details["batting_order"])
    lineup_factor = details["run_factor"].sum() / baseline_slot_sum

    # Park factor was intentionally removed so expected runs depend only on the learned
    # matchup context plus the fixed home-field adjustment.
    expected_runs = config.league.runs_per_team * lineup_factor
    if is_home:
        expected_runs += config.league.home_field_runs

    return {
        "expected_runs": round(float(expected_runs), 3),
        "lineup_factor": round(float(lineup_factor), 4),
        "pitcher_score": round(pitcher_scores["final"], 3),
        "pitcher_components": {k: round(v, 3) for k, v in pitcher_scores.items()},
        "batter_details": details.sort_values("batting_order").reset_index(drop=True),
    }


def logistic_win_probability(run_diff: float, scale: float = DEFAULT_CONFIG.logistic_scale) -> float:
    """Map expected run differential to win probability."""
    return float(1.0 / (1.0 + np.exp(-scale * run_diff)))


def predict_game(
    home_lineup_df: pd.DataFrame,
    away_lineup_df: pd.DataFrame,
    batter_season_df: pd.DataFrame,
    home_pitcher_row: pd.Series | dict[str, Any],
    away_pitcher_row: pd.Series | dict[str, Any],
    batter_recent5_df: pd.DataFrame | None = None,
    batter_vs_hand_df: pd.DataFrame | None = None,
    pitcher_stadium_splits_df: pd.DataFrame | None = None,
    pitcher_daynight_splits_df: pd.DataFrame | None = None,
    h2h_df: pd.DataFrame | None = None,
    stadium: str | None = None,
    day_night: str | None = None,
    config: ModelConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Run the full matchup model for one game and return expected runs plus win odds."""
    away_pitcher_hand = _get(away_pitcher_row, "hand", None)
    home_pitcher_hand = _get(home_pitcher_row, "hand", None)

    home_offense = predict_team_runs(
        lineup_df=home_lineup_df,
        batter_season_df=batter_season_df,
        pitcher_season_row=away_pitcher_row,
        batter_recent5_df=batter_recent5_df,
        batter_vs_hand_df=batter_vs_hand_df,
        pitcher_stadium_splits_df=pitcher_stadium_splits_df,
        pitcher_daynight_splits_df=pitcher_daynight_splits_df,
        h2h_df=h2h_df,
        stadium=stadium,
        day_night=day_night,
        pitcher_hand=away_pitcher_hand,
        is_home=True,
        config=config,
    )
    away_offense = predict_team_runs(
        lineup_df=away_lineup_df,
        batter_season_df=batter_season_df,
        pitcher_season_row=home_pitcher_row,
        batter_recent5_df=batter_recent5_df,
        batter_vs_hand_df=batter_vs_hand_df,
        pitcher_stadium_splits_df=pitcher_stadium_splits_df,
        pitcher_daynight_splits_df=pitcher_daynight_splits_df,
        h2h_df=h2h_df,
        stadium=stadium,
        day_night=day_night,
        pitcher_hand=home_pitcher_hand,
        is_home=False,
        config=config,
    )

    home_runs = float(home_offense["expected_runs"])
    away_runs = float(away_offense["expected_runs"])
    run_diff = home_runs - away_runs
    home_win_prob = logistic_win_probability(run_diff, scale=config.logistic_scale)

    return {
        "stadium": stadium,
        "day_night": day_night,
        "home_expected_runs": round(home_runs, 3),
        "away_expected_runs": round(away_runs, 3),
        "predicted_score": f"{round(home_runs):.0f}-{round(away_runs):.0f}",
        "run_diff": round(run_diff, 3),
        "home_win_probability": round(home_win_prob, 4),
        "away_win_probability": round(1.0 - home_win_prob, 4),
        "home_offense_detail": home_offense,
        "away_offense_detail": away_offense,
    }


def example_usage() -> str:
    """Return a short schema guide for the inputs expected by this module."""
    return """
Minimal input tables
- batter_season_df: p_no, p_name, PA, OBP, SLG, OPS, wRCplus
- batter_recent5_df: player_id, PA, OBP, SLG, OPS
- pitcher rows: p_no, p_name, IP, ERA, WHIP, KBB, HR9, p_throw
- pitcher_stadium_splits_df: pitcher_id/p_no, stadium, IP, ERA, WHIP, KBB, HR9
- pitcher_daynight_splits_df: pitcher_id/p_no, day_night, IP, ERA, WHIP, KBB, HR9
- h2h_df: batter_id, pitcher_id, PA, OBP, SLG, OPS
- lineup_df: p_no, batting_order

Core idea
1. Batter score = season baseline + recent 5 games + optional vs-hand split
2. Pitcher score = season baseline + stadium split + day/night split
3. H2H is a small adjustment only
4. Team runs come from the sum of lineup matchup factors
5. Win probability comes from the expected run difference
"""
