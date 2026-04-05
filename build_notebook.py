"""
Generates nfl_ats_v2.ipynb — analysis notebook that loads pre-computed
walk-forward results rather than re-running training (which takes several minutes).

Run backtest first:  python run_backtest.py
Then build notebook: python build_notebook.py
"""

import nbformat as nbf

nb  = nbf.v4.new_notebook()
cells = []

def md(text):   return nbf.v4.new_markdown_cell(text)
def code(src):  return nbf.v4.new_code_cell(src)


# ── Title ─────────────────────────────────────────────────────────────────────
cells.append(md("""\
# NFL ATS Analyzer v2 — Walk-Forward Backtest Results

**Seasons:** 2015–2023  |  **Validation:** Walk-forward (no data leakage)  |  **Model:** RF + GB soft ensemble

This notebook loads pre-computed results from `run_backtest.py`. All charts and
tables reflect out-of-sample predictions only — the model never saw the test season
during training.

---
"""))

# ── 1. Setup ──────────────────────────────────────────────────────────────────
cells.append(md("## 1. Setup"))
cells.append(code("""\
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

pd.set_option("display.float_format", "{:.3f}".format)
pd.set_option("display.max_columns", 30)

# Load pre-computed outputs
wf      = pd.read_csv("wf_predictions.csv")
sb      = pd.read_csv("season_breakdown.csv", index_col="season")
imp     = pd.read_csv("feature_importances.csv", index_col=0, names=["feature","importance"], header=0)
sweep   = pd.read_csv("edge_threshold_sweep.csv")
windows = pd.read_csv("window_comparison.csv")

print(f"Walk-forward predictions: {len(wf)} games ({wf['season'].min()}–{wf['season'].max()})")
print(f"Overall home cover rate: {wf['ats_home_cover'].mean():.3f}")
print(f"Model edge distribution: mean={wf['edge'].mean():.3f}, std={wf['edge'].std():.3f}")
"""))

# ── 2. Training window ────────────────────────────────────────────────────────
cells.append(md("""\
## 2. Training Window Comparison

Should we use all historical seasons or a rolling recent window?
Markets evolve — older data may introduce stale patterns.
"""))
cells.append(code("""\
print("Training Window Comparison (EV-filtered flat @ 3% edge):")
print(windows.to_string(index=False))
print()
print("→ Best window by Sharpe ratio:")
best = windows.sort_values("ev_flat_sharpe", ascending=False).iloc[0]
print(f"  {best['training_window']}: Sharpe={best['ev_flat_sharpe']:.3f}, ROI={best['ev_flat_roi']:.1f}%")
"""))

# ── 3. Edge threshold sweep ───────────────────────────────────────────────────
cells.append(md("""\
## 3. Edge Threshold Sweep

The edge threshold controls which games we bet: only bet when
`|model probability − market implied probability| ≥ threshold`.

Higher threshold = fewer bets, higher required confidence.
"""))
cells.append(code("""\
print("Edge Threshold Sweep (EV-flat, min 50 bets):")
print(sweep.to_string(index=False))
print()
if len(sweep) > 0:
    best = sweep.iloc[0]
    print(f"Optimal threshold: {best['min_edge_pct']:.0f}%")
    print(f"  Win rate: {best['win_rate_pct']:.1f}%  |  ROI: {best['roi_pct']:.1f}%  |  Sharpe: {best['sharpe']:.3f}")
    print(f"  Break-even win rate at -110: 52.4%")
"""))

# ── 4. Season breakdown ───────────────────────────────────────────────────────
cells.append(md("""\
## 4. Season-by-Season Performance

Each season is fully out-of-sample. The model trained on prior seasons only.
"""))
cells.append(code("""\
display_cols = ["n_bets", "win_rate", "total_units", "roi_pct", "sharpe"]
sb_display = sb[display_cols].copy()
sb_display["win_rate"] = (sb_display["win_rate"] * 100).round(1)
sb_display.columns = ["N Bets", "Win%", "Units P/L", "ROI%", "Sharpe"]
print(sb_display.to_string())
print(f"\\nBreak-even win rate at -110: 52.4%")
print(f"Cumulative units P/L: {sb['total_units'].sum():.2f}")
"""))

# ── 5. Cumulative P&L chart ───────────────────────────────────────────────────
cells.append(md("""\
## 5. Cumulative P&L (EV-Filtered Flat Betting)

Simulates flat 1-unit bets on all games where the model's edge exceeds the threshold.
"""))
cells.append(code("""\
try:
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    # Reconstruct bet-level P&L from wf_predictions
    opt_edge = sweep.iloc[0]["min_edge_pct"] / 100 if len(sweep) > 0 else 0.03
    ROI_WIN  = 100 / 110   # profit per unit at -110

    res = wf.copy().sort_values(["season", "week"]).reset_index(drop=True)
    ev_home = res["edge"] >= opt_edge
    ev_away = res["edge"] <= -opt_edge
    ev_mask = ev_home | ev_away
    bets = res[ev_mask].copy()

    bet_on_home = ev_home[ev_mask]
    wins = ((bet_on_home) & (bets["ats_home_cover"] == 1)) | \
           ((~bet_on_home) & (bets["ats_home_cover"] == 0))
    pnl = wins.astype(float) * ROI_WIN - (~wins).astype(float)
    cumulative = pnl.cumsum()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Cumulative P&L
    axes[0].plot(cumulative.values, color="steelblue", linewidth=1.5)
    axes[0].axhline(0, color="black", linewidth=0.8, linestyle="--")
    axes[0].set_title("Cumulative Units P&L (EV-Filtered Flat)", fontsize=13)
    axes[0].set_xlabel("Bet number")
    axes[0].set_ylabel("Units")
    axes[0].grid(alpha=0.3)

    # Season ROI bar chart
    colors = ["green" if v > 0 else "tomato" for v in sb["roi_pct"]]
    axes[1].bar(sb.index.astype(str), sb["roi_pct"], color=colors, edgecolor="black", linewidth=0.5)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].axhline(-4.55, color="gray", linewidth=0.8, linestyle=":")   # break-even approx
    axes[1].set_title("ROI% by Season (EV-Filtered Flat)", fontsize=13)
    axes[1].set_xlabel("Season")
    axes[1].set_ylabel("ROI %")
    axes[1].grid(alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("backtest_charts.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved backtest_charts.png")
except ImportError:
    print("matplotlib not installed — install with: pip install matplotlib")
"""))

# ── 6. Feature importances ────────────────────────────────────────────────────
cells.append(md("""\
## 6. Feature Importances

Averaged from the Random Forest component of the ensemble.
Higher = more influence on the model's predictions.
"""))
cells.append(code("""\
top = imp.head(20).copy()
top["importance_pct"] = (top["importance"] / top["importance"].sum() * 100).round(1)
print("Top 20 Features:")
print(top[["importance","importance_pct"]].to_string())
print()
print("Feature groups:")
groups = {
    "EPA (raw)":      [f for f in imp.index if "epa" in f and "adj" not in f and "matchup" not in f],
    "EPA (adjusted)": [f for f in imp.index if "adj" in f or "matchup" in f],
    "QB (CPOE)":      [f for f in imp.index if "cpoe" in f],
    "Rest/Schedule":  [f for f in imp.index if any(k in f for k in ["rest","week","season","div","wind","temp"])],
    "Market":         [f for f in imp.index if any(k in f for k in ["favorite","spread","implied"])],
    "Momentum":       [f for f in imp.index if "cover" in f],
}
for grp, feats in groups.items():
    total = imp.loc[[f for f in feats if f in imp.index], "importance"].sum()
    print(f"  {grp:<20}: {total*100:.1f}%")
"""))

# ── 7. Edge distribution ──────────────────────────────────────────────────────
cells.append(md("""\
## 7. Model Edge Distribution

`edge = model probability − market implied probability`

Games where `edge > 0` → model thinks home team is more likely to cover than the market implies.
Games where `edge < 0` → model thinks away team is more likely to cover.
"""))
cells.append(code("""\
print(f"Edge statistics:")
print(f"  Mean:   {wf['edge'].mean():.3f}")
print(f"  Std:    {wf['edge'].std():.3f}")
print(f"  Min:    {wf['edge'].min():.3f}")
print(f"  Max:    {wf['edge'].max():.3f}")
print()
opt_edge = sweep.iloc[0]["min_edge_pct"] / 100 if len(sweep) > 0 else 0.03
n_bets = (wf["edge"].abs() >= opt_edge).sum()
pct    = n_bets / len(wf) * 100
print(f"Games above optimal threshold ({opt_edge*100:.0f}%): {n_bets} ({pct:.0f}% of games)")

# Win rate by edge bucket
buckets = pd.cut(wf["edge"], bins=[-1, -0.05, -0.03, 0, 0.03, 0.05, 1])
wr = wf.groupby(buckets, observed=True)["ats_home_cover"].agg(["mean","count"])
wr.columns = ["home_cover_rate", "n_games"]
wr["home_cover_rate"] = (wr["home_cover_rate"] * 100).round(1)
print()
print("Home cover rate by model edge bucket:")
print(wr.to_string())
"""))

# ── 8. Caveats ────────────────────────────────────────────────────────────────
cells.append(md("""\
## 8. Interpreting the Results

### What the model captures
- **Team quality (EPA)**: How efficiently a team moves the ball vs. how well they stop the opponent
- **QB performance (CPOE)**: Completion rate above/below expectation — a strong signal for passing game quality
- **Matchup-adjusted EPA**: Whether a team's offense outperforms what the opponent's defense normally allows
- **Market-implied probability**: The model compares its own probability estimate to the sportsbook's

### Honest limitations
| Limitation | Impact |
|---|---|
| 6 test seasons (2018–2023) | Too small to make strong statistical claims |
| No injury data | Missing QB changes, key starters out — large effect on outcomes |
| No line movement | Opening vs. closing line (sharp money signal) not included |
| Market efficiency | Spreads are set professionally; edges above 3–4% are rare |

### What a "good" result looks like
- Sustained **>52.4% win rate** (break-even at -110) across 3+ seasons
- **Positive Sharpe ratio** (>0.3) indicating risk-adjusted profit
- **Consistent** season-to-season, not driven by one outlier year (2021)

> **Bottom line:** Use this as a research tool and starting point. Any season showing strong ROI should be scrutinized — one good year in 6 may be luck, not edge.
"""))

# ── Assemble & write ───────────────────────────────────────────────────────────
nb.cells = cells
nb.metadata = {
    "kernelspec": {"display_name": "NFL ATS (venv)", "language": "python", "name": "nfl-ats"},
    "language_info": {"name": "python", "version": "3.13.0"},
}

path = "nfl_ats_v2.ipynb"
with open(path, "w") as f:
    nbf.write(nb, f)

print(f"Notebook written → {path}")
print("Open with: jupyter notebook nfl_ats_v2.ipynb")
