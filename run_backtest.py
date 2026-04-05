"""
Full backtest entry point.

Steps:
  1. Load schedule + play-by-play data (2015–2023)
  2. Build all features (EPA, QB CPOE, rest, momentum, weather, spread)
  3. Compare rolling training windows (3, 4, 5, all seasons)
  4. Run walk-forward evaluation with best window (default: 4 seasons)
  5. Sweep edge thresholds to find optimal betting cutoff
  6. Compute ROI/win-rate for flat, EV-filtered, and Kelly strategies
  7. Save walk-forward predictions, season breakdown, feature importances
  8. Save trained model to models/final_model.joblib
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
from src.data_loader import load_schedules, load_pbp
from src.features import build_all_features
from src.model import run_walk_forward, train_final_model, compare_training_windows, save_model
from src.backtest import run_backtest, season_breakdown, print_backtest_summary, optimize_edge_threshold

YEARS = list(range(2015, 2024))
DEFAULT_WINDOW = 4    # seasons of training data to use
DEFAULT_MIN_EDGE = 0.03


def main():
    print("=" * 65)
    print("NFL ATS BACKTEST — Walk-Forward Evaluation (v2)")
    print("=" * 65)

    # ── 1. Load data ──────────────────────────────────────────────
    print("\n[1/6] Loading data...")
    schedules = load_schedules(YEARS)
    pbp       = load_pbp(YEARS)

    # ── 2. Feature engineering ────────────────────────────────────
    print("\n[2/6] Engineering features...")
    df = build_all_features(schedules, pbp)
    print(f"  Dataset: {len(df)} games × {df.shape[1]} columns")
    print(f"  Seasons: {sorted(df['season'].unique())}")
    print(f"  Home cover rate: {df['ats_home_cover'].mean():.3f}")

    # ── 3. Training window comparison ─────────────────────────────
    print("\n[3/6] Comparing training window sizes...")
    window_comparison = compare_training_windows(df, windows=[3, 4, 5, None])
    print("\n" + "=" * 65)
    print("TRAINING WINDOW COMPARISON (EV-filtered flat @ 3% edge)")
    print("=" * 65)
    print(window_comparison.to_string(index=False))
    print("=" * 65)
    window_comparison.to_csv("window_comparison.csv", index=False)
    print("  Saved window_comparison.csv")

    # ── 4. Walk-forward predictions ───────────────────────────────
    print(f"\n[4/6] Running walk-forward (window={DEFAULT_WINDOW} seasons, ensemble model)...")
    results = run_walk_forward(df, min_train_seasons=3, max_train_seasons=DEFAULT_WINDOW)
    results.to_csv("wf_predictions.csv", index=False)
    print(f"  Saved wf_predictions.csv ({len(results)} test-set predictions)")

    # ── 5. Edge threshold sweep ───────────────────────────────────
    print("\n[5/6] Sweeping edge thresholds...")
    sweep = optimize_edge_threshold(results)
    print("\n" + "=" * 65)
    print("EDGE THRESHOLD SWEEP (EV-flat, min 50 bets)")
    print("=" * 65)
    print(sweep.to_string(index=False))
    if not sweep.empty:
        best = sweep.iloc[0]
        print(f"\n  Optimal threshold: {best['min_edge_pct']:.0f}%  "
              f"(Sharpe={best['sharpe']:.3f}, ROI={best['roi_pct']:.1f}%, n={best['n_bets']:.0f})")
    sweep.to_csv("edge_threshold_sweep.csv", index=False)
    print("  Saved edge_threshold_sweep.csv")

    # Use optimal threshold if found, else default
    opt_edge = DEFAULT_MIN_EDGE
    if not sweep.empty:
        opt_edge = sweep.iloc[0]["min_edge_pct"] / 100

    # ── 6. Backtest strategies ────────────────────────────────────
    print(f"\n[6/6] Backtesting strategies (min_edge={opt_edge*100:.0f}%)...")
    strategies = run_backtest(results, min_edge=opt_edge)
    print_backtest_summary(strategies)

    print(f"\nPer-season breakdown (EV-filtered flat, edge≥{opt_edge*100:.0f}%):")
    sb = season_breakdown(results, min_edge=opt_edge)
    print(sb[["n_bets", "win_rate", "total_units", "roi_pct", "sharpe"]].to_string())
    sb.to_csv("season_breakdown.csv")
    print("\n  Saved season_breakdown.csv")

    # ── Final model + importances ─────────────────────────────────
    print("\n[+] Training final model on most recent 4 seasons...")
    model, importances = train_final_model(df, max_train_seasons=DEFAULT_WINDOW)
    print("\nTop 15 feature importances:")
    print(importances.head(15).to_string())
    importances.to_csv("feature_importances.csv", header=["importance"])
    print("\n  Saved feature_importances.csv")

    model_path = save_model(model)
    print(f"  Saved model → {model_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
