"""
Weekly live bet sheet generator.

Loads the saved model (models/final_model.joblib) and generates predictions
for the target season/week. Outputs bet_sheet.csv with ranked +EV bets.

Usage:
    python run_weekly.py --season 2024 --week 12
    python run_weekly.py --season 2024 --week 12 --min-edge 0.04
    python run_weekly.py --season 2024 --week 12 --retrain   # force re-train

If --week is omitted, uses the next unplayed week in the target season.
If no saved model exists, trains automatically (same as --retrain).
"""

import warnings
warnings.filterwarnings("ignore")

import argparse
import pandas as pd
from src.data_loader import load_schedules, load_pbp
from src.features import build_all_features
from src.model import train_final_model, save_model, load_model
from src.pipeline import build_upcoming_features, generate_bet_sheet

HISTORY_YEARS = list(range(2015, 2024))
DEFAULT_WINDOW = 4


def main():
    parser = argparse.ArgumentParser(description="NFL ATS Weekly Bet Sheet")
    parser.add_argument("--season",   type=int,   default=2024)
    parser.add_argument("--week",     type=int,   default=None)
    parser.add_argument("--min-edge", type=float, default=0.03)
    parser.add_argument("--retrain",  action="store_true",
                        help="Force re-train even if a saved model exists")
    args = parser.parse_args()

    target_season = args.season
    min_edge      = args.min_edge

    all_years = sorted(set(HISTORY_YEARS) | {target_season})

    print(f"Loading schedule data ({all_years[0]}–{all_years[-1]})...")
    schedule_all = load_schedules(all_years)
    pbp_all      = load_pbp(HISTORY_YEARS)

    # ── Determine target week ──────────────────────────────────────
    if args.week is not None:
        target_week = args.week
    else:
        season_sched = schedule_all[
            (schedule_all["season"] == target_season) &
            (schedule_all["game_type"] == "REG")
        ]
        unplayed = season_sched[season_sched["home_score"].isna()]
        if unplayed.empty:
            print("All games have scores — season may be complete.")
            target_week = int(season_sched["week"].max())
        else:
            target_week = int(unplayed["week"].min())

    print(f"Target: Season {target_season}, Week {target_week}")
    print(f"Min edge: {min_edge*100:.0f}%\n")

    # ── Load or train model ────────────────────────────────────────
    model = None if args.retrain else load_model()

    if model is not None:
        print("Loaded saved model from models/final_model.joblib")
    else:
        print("Training model on historical data...")
        hist_years = [y for y in HISTORY_YEARS if y < target_season]
        hist_sched = schedule_all[schedule_all["season"].isin(hist_years)]
        hist_pbp   = pbp_all[pbp_all["season"].isin(hist_years)]

        df_hist = build_all_features(hist_sched, hist_pbp)
        print(f"  {len(df_hist)} games, {DEFAULT_WINDOW} most recent seasons used")

        model, importances = train_final_model(df_hist, max_train_seasons=DEFAULT_WINDOW)
        save_model(model)
        print(f"  Top features: {', '.join(importances.head(5).index.tolist())}")
        print("  Saved model → models/final_model.joblib")

    # ── Build features for upcoming games ─────────────────────────
    print(f"\nBuilding features for Week {target_week}...")
    upcoming = build_upcoming_features(
        schedule_all, pbp_all, target_season, target_week
    )

    if upcoming.empty:
        print("No games with spread data found for this week.")
        return

    # ── Generate bet sheet ─────────────────────────────────────────
    sheet = generate_bet_sheet(model, upcoming, min_edge=min_edge)

    if not sheet.empty:
        print("\nBet Sheet:")
        display_cols = [
            "gameday", "home_team", "away_team", "spread_line",
            "bet_side", "bet_edge_pct", "pred_prob_home", "implied_prob_home",
        ]
        display_cols = [c for c in display_cols if c in sheet.columns]
        print(sheet[display_cols].to_string())
    else:
        print(f"\nNo bets found above {min_edge*100:.0f}% edge this week.")


if __name__ == "__main__":
    main()
