"""
Generate portfolio charts from backtest output files.

Outputs (saved to charts/):
  1. equity_curve.png       — Cumulative P&L: flat-all vs EV-filtered flat vs Kelly
  2. feature_importance.png — Top 15 features by importance
  3. season_breakdown.png   — Win rate and ROI per season

Run after run_backtest.py has produced:
  wf_predictions.csv, feature_importances.csv, season_breakdown.csv
"""

import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

CHARTS_DIR = "charts"
os.makedirs(CHARTS_DIR, exist_ok=True)

# ── Shared style ──────────────────────────────────────────────────────────────
DARK_BG   = "#0f1117"
CARD_BG   = "#1a1d27"
GREEN     = "#00d46a"
RED       = "#ff4d4d"
BLUE      = "#4fa3e0"
GOLD      = "#f5a623"
GRAY      = "#8b8fa8"
TEXT      = "#e8eaf0"
GRID      = "#2a2d3e"

def set_style(ax, title, xlabel="", ylabel=""):
    ax.set_facecolor(CARD_BG)
    ax.figure.patch.set_facecolor(DARK_BG)
    ax.set_title(title, color=TEXT, fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel(xlabel, color=GRAY, fontsize=10)
    ax.set_ylabel(ylabel, color=GRAY, fontsize=10)
    ax.tick_params(colors=GRAY, labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.6, linestyle="--")
    ax.set_axisbelow(True)


# ── Chart 1: Equity Curve ─────────────────────────────────────────────────────

def make_equity_curve():
    df = pd.read_csv("wf_predictions.csv")
    df = df.sort_values(["season", "week"]).reset_index(drop=True)

    MIN_EDGE = 0.07
    JUICE    = -110
    payout   = 100 / abs(JUICE)  # 0.909 units profit per 1 unit risked

    def kelly_fraction(edge, f=0.25):
        """Fractional Kelly: f * edge / payout"""
        return np.clip(f * edge / payout, 0, 0.1)

    # Flat all
    df["flat_all_result"] = df["ats_home_cover"].apply(
        lambda x: payout if x == 1 else -1.0
    )

    # EV-filtered flat
    ev_mask = df["edge"] >= MIN_EDGE
    df["ev_flat_result"] = 0.0
    df.loc[ev_mask, "ev_flat_result"] = df.loc[ev_mask, "ats_home_cover"].apply(
        lambda x: payout if x == 1 else -1.0
    )

    # EV-filtered Kelly
    df["kelly_stake"] = df["edge"].apply(lambda e: kelly_fraction(e) if e >= MIN_EDGE else 0.0)
    df["kelly_result"] = df.apply(
        lambda r: r["kelly_stake"] * payout if r["ats_home_cover"] == 1 else -r["kelly_stake"],
        axis=1
    )

    # Cumulative P&L in units
    n = len(df)
    flat_cum  = df["flat_all_result"].cumsum()
    ev_cum    = df["ev_flat_result"].cumsum()
    kelly_cum = df["kelly_result"].cumsum()

    fig, ax = plt.subplots(figsize=(11, 5))
    set_style(ax, "Cumulative P&L — Walk-Forward Backtest (2018–2023)", ylabel="Units")

    x = np.arange(n)
    ax.plot(x, flat_cum,  color=GRAY,  linewidth=1.2, label="Flat all games",         alpha=0.7)
    ax.plot(x, ev_cum,    color=BLUE,  linewidth=1.6, label=f"EV-filtered flat (≥{int(MIN_EDGE*100)}% edge)")
    ax.plot(x, kelly_cum, color=GREEN, linewidth=2.0, label=f"EV-filtered Kelly (≥{int(MIN_EDGE*100)}% edge)")
    ax.axhline(0, color=GRAY, linewidth=0.8, linestyle="--", alpha=0.5)

    # Season dividers
    season_starts = df.groupby("season").apply(lambda g: g.index[0]).sort_values()
    for season, idx in season_starts.items():
        ax.axvline(idx, color=GRID, linewidth=0.8, linestyle=":")
        ax.text(idx + 5, ax.get_ylim()[0] * 0.95, str(season),
                color=GRAY, fontsize=8, va="bottom")

    ax.legend(framealpha=0, labelcolor=TEXT, fontsize=9, loc="upper left")
    ax.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.0f u"))

    # Annotate final values
    for cum, color, label in [(flat_cum, GRAY, "flat"), (ev_cum, BLUE, "ev"), (kelly_cum, GREEN, "kelly")]:
        val = cum.iloc[-1]
        sign = "+" if val >= 0 else ""
        ax.annotate(f"{sign}{val:.1f}u", xy=(n - 1, val),
                    color=color, fontsize=8, fontweight="bold",
                    xytext=(8, 0), textcoords="offset points")

    plt.tight_layout()
    out = os.path.join(CHARTS_DIR, "equity_curve.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"  Saved {out}")


# ── Chart 2: Feature Importance ───────────────────────────────────────────────

def make_feature_importance():
    imp = pd.read_csv("feature_importances.csv", index_col=0)
    imp.index.name = "feature"
    imp.columns = ["importance"]
    imp = imp.reset_index().sort_values("importance", ascending=False).head(15).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    set_style(ax, "Top 15 Feature Importances (Averaged RF Ensemble)", xlabel="Importance")

    colors = [GREEN if "epa" in f.lower() else BLUE if "qb" in f.lower() or "cpoe" in f.lower()
              else GOLD for f in imp["feature"]]

    bars = ax.barh(imp["feature"][::-1], imp["importance"][::-1], color=colors[::-1],
                   height=0.65, edgecolor="none")

    ax.set_xlim(0, imp["importance"].max() * 1.25)

    for bar, val in zip(bars, imp["importance"][::-1]):
        ax.text(val + 0.0005, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", color=TEXT, fontsize=8)

    # Legend
    from matplotlib.patches import Patch
    legend_els = [
        Patch(facecolor=GREEN, label="EPA-based"),
        Patch(facecolor=BLUE,  label="QB / CPOE"),
        Patch(facecolor=GOLD,  label="Other"),
    ]
    ax.legend(handles=legend_els, framealpha=0, labelcolor=TEXT, fontsize=8, loc="lower right")

    plt.tight_layout()
    out = os.path.join(CHARTS_DIR, "feature_importance.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"  Saved {out}")


# ── Chart 3: Season Breakdown ─────────────────────────────────────────────────

def make_season_breakdown():
    sb = pd.read_csv("season_breakdown.csv")
    # Column may be named differently; normalize
    if "Unnamed: 0" in sb.columns:
        sb = sb.rename(columns={"Unnamed: 0": "season"})

    seasons  = sb["season"].astype(str).tolist()
    roi      = sb["roi_pct"].tolist()
    win_rate = (sb["win_rate"] * 100).tolist()

    x = np.arange(len(seasons))
    width = 0.38

    fig, ax1 = plt.subplots(figsize=(10, 5))
    set_style(ax1, "Season-by-Season Breakdown (EV-Filtered Flat, ≥7% Edge)",
              xlabel="Season", ylabel="ROI %")

    # ROI bars
    bar_colors = [GREEN if r >= 0 else RED for r in roi]
    bars = ax1.bar(x - width / 2, roi, width, color=bar_colors, alpha=0.85, label="ROI %", edgecolor="none")
    ax1.axhline(0, color=GRAY, linewidth=0.8, linestyle="--", alpha=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(seasons)
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter())

    for bar, val in zip(bars, roi):
        sign = "+" if val >= 0 else ""
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + (0.4 if val >= 0 else -1.2),
                 f"{sign}{val:.1f}%", ha="center", color=TEXT, fontsize=8, fontweight="bold")

    # Win rate line on secondary axis
    ax2 = ax1.twinx()
    ax2.set_facecolor(CARD_BG)
    ax2.plot(x + width / 2, win_rate, color=GOLD, linewidth=2.0, marker="o",
             markersize=6, label="Win Rate %", zorder=5)
    ax2.axhline(52.4, color=RED, linewidth=1.0, linestyle=":", alpha=0.7)
    ax2.text(len(seasons) - 0.5, 52.9, "break-even", color=RED, fontsize=8, ha="right")
    ax2.set_ylabel("Win Rate %", color=GRAY, fontsize=10)
    ax2.tick_params(colors=GRAY, labelsize=9)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.set_ylim(35, 75)
    for spine in ax2.spines.values():
        spine.set_edgecolor(GRID)

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, framealpha=0,
               labelcolor=TEXT, fontsize=9, loc="upper left")

    plt.tight_layout()
    out = os.path.join(CHARTS_DIR, "season_breakdown.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"  Saved {out}")


# ── Run all ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating charts...")

    errors = []
    for name, fn in [
        ("Equity curve",       make_equity_curve),
        ("Feature importance", make_feature_importance),
        ("Season breakdown",   make_season_breakdown),
    ]:
        try:
            fn()
        except Exception as e:
            errors.append((name, e))
            print(f"  ERROR in {name}: {e}")

    if not errors:
        print(f"\nAll charts saved to {CHARTS_DIR}/")
        print("  equity_curve.png")
        print("  feature_importance.png")
        print("  season_breakdown.png")
    else:
        print(f"\n{len(errors)} chart(s) failed. Check that run_backtest.py has been run first.")
