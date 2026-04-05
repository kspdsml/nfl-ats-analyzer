"""
Backtesting engine.

Simulates flat-bet and EV-threshold betting strategies on walk-forward predictions.
Tracks: ROI, win rate, max drawdown, units won/lost, Sharpe ratio.

Bet sizing:
  - Flat:  always bet 1 unit
  - EV:    bet when model edge > min_edge threshold (default 3%)
  - Kelly: bet Kelly fraction of current bankroll
"""

import numpy as np
import pandas as pd


# ── Odds helpers ──────────────────────────────────────────────────────────────

def _payout(odds: float = -110) -> float:
    """Return profit per unit staked at given American odds."""
    if odds < 0:
        return 100 / (-odds)
    else:
        return odds / 100


def _breakeven(odds: float = -110) -> float:
    """Win rate required to break even at given American odds."""
    p = _payout(odds)
    return 1 / (1 + p)   # 0.5238 for -110


# ── Single-strategy backtester ────────────────────────────────────────────────

def _run_strategy(
    results: pd.DataFrame,
    bet_mask: pd.Series,
    bet_on_home: pd.Series,
    stake: pd.Series,
    odds: float = -110,
) -> dict:
    """
    Core backtesting loop.

    bet_mask    : boolean Series — which games to bet
    bet_on_home : boolean Series — True = bet home covers, False = bet away covers
    stake       : float Series  — how many units to stake per game
    """
    payout = _payout(odds)
    bankroll = [1000.0]
    unit_results = []

    sub = results[bet_mask].copy()
    sub_home  = bet_on_home[bet_mask]
    sub_stake = stake[bet_mask]

    for idx, row in sub.iterrows():
        s     = sub_stake[idx]
        home  = sub_home[idx]
        cover = row["ats_home_cover"]

        won = (home and cover == 1) or (not home and cover == 0)
        pnl = s * payout if won else -s
        unit_results.append(pnl)
        bankroll.append(bankroll[-1] + pnl * 100)  # scale to $100/unit

    n     = len(unit_results)
    wins  = sum(1 for r in unit_results if r > 0)
    total_staked  = sub_stake.sum() if n > 0 else 0
    total_pnl     = sum(unit_results)
    roi           = (total_pnl / total_staked * 100) if total_staked > 0 else 0

    # Max drawdown
    peak = bankroll[0]
    max_dd = 0.0
    for b in bankroll:
        peak = max(peak, b)
        max_dd = min(max_dd, b - peak)

    # Sharpe (annualised; assume ~16 games/week × 18 weeks = 272/season)
    if n > 1:
        r = np.array(unit_results)
        sharpe = (r.mean() / r.std()) * np.sqrt(272) if r.std() > 0 else 0
    else:
        sharpe = 0.0

    return {
        "n_bets":       n,
        "wins":         wins,
        "win_rate":     wins / n if n > 0 else 0,
        "total_units":  round(total_pnl, 2),
        "roi_pct":      round(roi, 2),
        "max_drawdown": round(max_dd, 2),
        "sharpe":       round(sharpe, 3),
        "breakeven_wr": round(_breakeven(odds), 4),
    }


# ── Kelly criterion stake ─────────────────────────────────────────────────────

def kelly_stake(pred_prob: float, odds: float = -110, fraction: float = 0.25) -> float:
    """
    Kelly criterion bet size (fractional Kelly for safety).
    Returns fraction of bankroll to stake (capped at 5 units).
    """
    p = _payout(odds)
    q = 1 - pred_prob
    kelly = (pred_prob * p - q) / p
    return min(max(kelly * fraction, 0), 0.05)  # 0–5% of bankroll


# ── Full backtest ─────────────────────────────────────────────────────────────

def run_backtest(
    results: pd.DataFrame,
    min_edge: float = 0.03,
    odds: float = -110,
) -> dict:
    """
    Run three strategies on walk-forward results:
      1. Flat: bet every game on whichever side the model favors
      2. EV:   bet only when |edge| > min_edge
      3. Kelly: EV-filtered games with Kelly stakes

    Returns dict of strategy → stats dict.
    """
    res = results.copy().reset_index(drop=True)

    # Which side does the model favor?
    home_side  = res["pred_prob_home"] >= 0.5
    # Edge direction
    ev_home    = res["edge"] >= min_edge        # model favors home more than market
    ev_away    = res["edge"] <= -min_edge       # model favors away more than market
    ev_mask    = ev_home | ev_away

    flat_stake = pd.Series(1.0, index=res.index)

    # Kelly stakes (always positive; direction handled by bet_on_home)
    kelly_stakes = res["pred_prob_home"].apply(lambda p: kelly_stake(p, odds))

    strategies = {}

    # 1. Flat — bet every game
    strategies["flat_all"] = _run_strategy(
        res,
        bet_mask   = pd.Series(True, index=res.index),
        bet_on_home= home_side,
        stake      = flat_stake,
        odds       = odds,
    )

    # 2. EV filtered — flat stake
    strategies["ev_flat"] = _run_strategy(
        res,
        bet_mask   = ev_mask,
        bet_on_home= ev_home,   # True when betting home, False when betting away
        stake      = flat_stake,
        odds       = odds,
    )

    # 3. EV filtered — Kelly stake
    strategies["ev_kelly"] = _run_strategy(
        res,
        bet_mask   = ev_mask,
        bet_on_home= ev_home,
        stake      = kelly_stakes,
        odds       = odds,
    )

    return strategies


# ── Season-by-season breakdown ────────────────────────────────────────────────

def season_breakdown(results: pd.DataFrame, min_edge: float = 0.03, odds: float = -110) -> pd.DataFrame:
    """Return per-season stats for the EV flat strategy."""
    rows = []
    for season, grp in results.groupby("season"):
        grp = grp.reset_index(drop=True)
        ev_home = grp["edge"] >= min_edge
        ev_away = grp["edge"] <= -min_edge
        ev_mask = ev_home | ev_away
        flat_stake = pd.Series(1.0, index=grp.index)

        stats = _run_strategy(grp, ev_mask, ev_home, flat_stake, odds)
        stats["season"] = season
        rows.append(stats)
    return pd.DataFrame(rows).set_index("season").sort_index()


# ── Edge threshold sweep ─────────────────────────────────────────────────────

def optimize_edge_threshold(
    results: pd.DataFrame,
    thresholds: list[float] | None = None,
    min_bets: int = 50,
    odds: float = -110,
) -> pd.DataFrame:
    """
    Sweep min_edge values and compute EV-flat stats at each threshold.
    Returns a DataFrame sorted by Sharpe ratio.
    The "optimal" threshold is the one with the best Sharpe that has >= min_bets.
    """
    if thresholds is None:
        thresholds = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10]

    res = results.copy().reset_index(drop=True)
    flat_stake = pd.Series(1.0, index=res.index)
    rows = []

    for t in thresholds:
        ev_home = res["edge"] >= t
        ev_away = res["edge"] <= -t
        ev_mask = ev_home | ev_away

        stats = _run_strategy(res, ev_mask, ev_home, flat_stake, odds)
        if stats["n_bets"] >= min_bets:
            rows.append({
                "min_edge_pct": round(t * 100, 0),
                "n_bets":       stats["n_bets"],
                "win_rate_pct": round(stats["win_rate"] * 100, 1),
                "roi_pct":      stats["roi_pct"],
                "sharpe":       stats["sharpe"],
                "max_drawdown": stats["max_drawdown"],
            })

    df_sweep = pd.DataFrame(rows)
    if not df_sweep.empty:
        df_sweep = df_sweep.sort_values("sharpe", ascending=False).reset_index(drop=True)
    return df_sweep


# ── Pretty print ──────────────────────────────────────────────────────────────

def print_backtest_summary(strategies: dict) -> None:
    labels = {
        "flat_all":  "Flat (all games)",
        "ev_flat":   f"EV-filtered flat",
        "ev_kelly":  f"EV-filtered Kelly",
    }
    header = f"{'Strategy':<25} {'Bets':>6} {'Win%':>7} {'Units':>8} {'ROI%':>7} {'MaxDD':>8} {'Sharpe':>8}"
    print("\n" + "=" * 70)
    print("BACKTEST RESULTS")
    print("=" * 70)
    print(header)
    print("-" * 70)
    for key, stats in strategies.items():
        label = labels.get(key, key)
        print(
            f"{label:<25} {stats['n_bets']:>6} "
            f"{stats['win_rate']*100:>6.1f}% "
            f"{stats['total_units']:>8.2f} "
            f"{stats['roi_pct']:>6.1f}% "
            f"{stats['max_drawdown']:>8.1f} "
            f"{stats['sharpe']:>8.3f}"
        )
    print(f"\n  Break-even win rate at -110: {_breakeven(-110)*100:.1f}%")
    print("=" * 70)
