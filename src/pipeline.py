"""
Weekly live pipeline.

Pulls the current season's schedule, builds features for upcoming games
(using the final model trained on all historical data), and outputs a
bet sheet CSV ranked by model edge.

Usage:
    python run_weekly.py [--season 2024] [--week 12] [--min-edge 0.03]
"""

import pandas as pd
import numpy as np
from src.features import (
    build_all_features, add_ats_result, add_implied_prob,
    add_spread_features, add_context_features, add_rest_features,
    add_epa_features, add_qb_features, FEATURE_COLS,
)


def build_upcoming_features(
    schedule_all: pd.DataFrame,
    pbp_all: pd.DataFrame,
    target_season: int,
    target_week: int,
) -> pd.DataFrame:
    """
    Build features for games in (target_season, target_week).
    EPA/CPOE features use all historical data up to (but not including) that week.
    """
    # Historical data for rolling EPA (all completed games before target week)
    hist_sched = schedule_all[
        (schedule_all["season"] < target_season) |
        ((schedule_all["season"] == target_season) & (schedule_all["week"] < target_week))
    ].copy()

    # Build historical EPA lookup from PBP
    upcoming = schedule_all[
        (schedule_all["season"] == target_season) &
        (schedule_all["week"] == target_week)
    ].copy()

    # Games must have spread data; scores may be missing (future games)
    upcoming = upcoming[upcoming["spread_line"].notna()]

    if upcoming.empty:
        print(f"No games found for Season {target_season} Week {target_week}")
        return pd.DataFrame()

    # Apply non-target features
    upcoming = add_implied_prob(upcoming)
    upcoming = add_spread_features(upcoming)
    upcoming = add_context_features(upcoming)
    upcoming = add_rest_features(upcoming)
    upcoming = add_epa_features(upcoming, pbp_all)
    upcoming = add_qb_features(upcoming, pbp_all)

    # Momentum: carry forward from historical data
    # Build team cover history from completed games
    hist_ats = add_ats_result(hist_sched)
    team_cover_history: dict[str, list[int]] = {}
    for _, row in hist_ats.sort_values(["season", "week"]).iterrows():
        home, away = row["home_team"], row["away_team"]
        result = int(row["ats_home_cover"])
        if home not in team_cover_history:
            team_cover_history[home] = []
        if away not in team_cover_history:
            team_cover_history[away] = []
        team_cover_history[home].append(result)
        team_cover_history[away].append(1 - result)

    def get_prev(team):
        h = team_cover_history.get(team, [])
        return h[-1] if h else np.nan

    def get_l3(team):
        h = team_cover_history.get(team, [])
        return np.mean(h[-3:]) if h else np.nan

    upcoming["home_prev_cover"]    = upcoming["home_team"].apply(get_prev)
    upcoming["away_prev_cover"]    = upcoming["away_team"].apply(get_prev)
    upcoming["home_cover_rate_l3"] = upcoming["home_team"].apply(get_l3)
    upcoming["away_cover_rate_l3"] = upcoming["away_team"].apply(get_l3)

    upcoming["home_prev_cover"]    = upcoming["home_prev_cover"].fillna(0.5).round().astype(int)
    upcoming["away_prev_cover"]    = upcoming["away_prev_cover"].fillna(0.5).round().astype(int)
    upcoming["home_cover_rate_l3"] = upcoming["home_cover_rate_l3"].fillna(0.5)
    upcoming["away_cover_rate_l3"] = upcoming["away_cover_rate_l3"].fillna(0.5)
    upcoming["cover_momentum_diff"] = upcoming["home_cover_rate_l3"] - upcoming["away_cover_rate_l3"]

    upcoming[FEATURE_COLS] = upcoming[FEATURE_COLS].fillna(0)
    return upcoming


def generate_bet_sheet(
    model,
    upcoming: pd.DataFrame,
    min_edge: float = 0.03,
    output_path: str = "bet_sheet.csv",
) -> pd.DataFrame:
    """
    Run the model on upcoming games and output a ranked bet sheet.
    """
    if upcoming.empty:
        print("No upcoming games to predict.")
        return pd.DataFrame()

    probs = model.predict_proba(upcoming[FEATURE_COLS])[:, 1]
    upcoming = upcoming.copy()
    upcoming["pred_prob_home"]  = probs
    upcoming["pred_prob_away"]  = 1 - probs
    upcoming["edge"]            = probs - upcoming.get("implied_prob_home", 0.5238)

    upcoming["bet_side"] = upcoming.apply(
        lambda r: f"{r['home_team']} (home cover)"
        if r["pred_prob_home"] >= 0.5
        else f"{r['away_team']} (away cover)",
        axis=1,
    )
    upcoming["bet_edge_pct"] = (upcoming["edge"].abs() * 100).round(1)

    # Only output +EV bets above threshold
    bets = upcoming[upcoming["edge"].abs() >= min_edge].copy()
    bets = bets.sort_values("edge", key=abs, ascending=False)

    cols = [
        "gameday", "home_team", "away_team", "spread_line",
        "pred_prob_home", "implied_prob_home", "edge",
        "bet_side", "bet_edge_pct",
        "home_off_epa", "away_off_epa",
        "home_def_epa", "away_def_epa",
        "qb_cpoe_diff",
    ]
    cols = [c for c in cols if c in bets.columns]
    sheet = bets[cols].reset_index(drop=True)
    sheet.index = range(1, len(sheet) + 1)

    sheet.to_csv(output_path, index=True, index_label="rank")
    print(f"\nBet sheet saved → {output_path}  ({len(sheet)} bets above {min_edge*100:.0f}% edge)")
    return sheet
