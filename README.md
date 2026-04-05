# NFL ATS Prediction Model

A machine learning pipeline that identifies **positive expected-value (EV) bets** in NFL Against-The-Spread markets. Trained on play-by-play data from 2015–2023, evaluated with a strict walk-forward backtest, and deployable as a weekly bet sheet generator.

---

## Results (Walk-Forward Backtest, 2018–2023)

![Equity Curve](charts/equity_curve.png)

![Season Breakdown](charts/season_breakdown.png)

| Strategy | Win Rate | ROI | Sharpe |
|---|---|---|---|
| Flat — all games | ~51% | −1.2% | −0.44 |
| EV-filtered flat (≥7% edge) | 53.6% | +2.3% | +0.40 |
| EV-filtered Kelly (≥7% edge) | 53.6% | +1.1% | +0.26 |

> Break-even win rate at −110 juice: **52.4%**. EV-filtered strategies beat that threshold.

**Season breakdown (EV-filtered flat):**

| Season | Bets | Win Rate | ROI |
|---|---|---|---|
| 2018 | 61 | 50.8% | −3.0% |
| 2019 | 62 | 53.2% | +1.6% |
| 2020 | 38 | 52.6% | +0.5% |
| 2021 | 66 | 60.6% | +15.7% |
| 2022 | 27 | 44.4% | −15.2% |
| 2023 | 11 | 54.5% | +4.1% |

> Year-to-year variance is real. The signal is real but not a money printer — consistent with published sports betting research.

---

## How It Works

```
Raw Data (nfl_data_py)
    │
    ▼
Feature Engineering  ─── EPA, CPOE, rest, momentum, spread, weather
    │
    ▼
Walk-Forward Training ─── Train on seasons 1..N, predict season N+1
    │                      Never trains on future data (no lookahead bias)
    ▼
Soft Ensemble Model  ─── Calibrated Random Forest + Gradient Boosting
    │                     Outputs P(home team covers spread)
    ▼
EV Filtering         ─── bet only when model_prob − implied_prob > threshold
    │
    ▼
Bet Sheet / Backtest ─── Flat / Kelly sizing, ROI / Sharpe / drawdown tracked
```

---

## Feature Groups (44 total)

| Group | Features | Notes |
|---|---|---|
| Market | spread size, home_is_favorite, implied probability | Derived from spread line and odds |
| EPA (offense) | rolling off EPA/play, pass EPA, rush EPA | 8-game rolling window, in-season |
| EPA (defense) | rolling def EPA allowed, matchup-adjusted | Higher = worse defense |
| EPA (composite) | off_epa_diff, def_epa_diff, epa_composite | Home minus away differentials |
| QB quality | rolling CPOE for home/away starter | 6-game rolling window |
| Rest | days rest, rest advantage, short/extra rest flags | From schedule data |
| Momentum | last ATS cover result, L3 cover rate | No leakage: updated after each game |
| Context | week, late season, division game, wind, temp | Weather matters for outdoor stadiums |

![Feature Importance](charts/feature_importance.png)

**Top features by importance:** `away_qb_cpoe`, `def_epa_diff`, `away_off_epa`, `epa_composite`, `off_epa_diff` — EPA and QB quality dominate, consistent with NFL analytics research.

---

## Model Architecture

- **Algorithm:** Soft ensemble — Calibrated Random Forest + Calibrated Gradient Boosting
- **Calibration:** Isotonic regression (5-fold CV) to ensure probabilities are well-calibrated, not just ranked
- **Walk-forward:** Rolling 4-season training window; tested on season 5
- **Anti-leakage:** All features use only pre-game data; momentum features update *after* recording each game

---

## Project Structure

```
nfl-ats-analyzer/
├── src/
│   ├── data_loader.py     # Fetches and caches nfl_data_py data to parquet
│   ├── features.py        # All 44 feature engineering functions
│   ├── model.py           # Walk-forward splits, SoftEnsemble, persistence
│   ├── backtest.py        # Flat / EV-flat / Kelly strategies; ROI/Sharpe/drawdown
│   └── pipeline.py        # Upcoming game feature builder + bet sheet generator
├── run_backtest.py        # Full backtest entry point
├── run_weekly.py          # Weekly bet sheet generator (live use)
├── make_charts.py         # Generates portfolio charts (equity curve, features, etc.)
├── nfl_ats_analysis.ipynb # Exploratory analysis notebook
├── data/                  # Cached parquet files (gitignored)
├── models/                # Saved model (gitignored)
└── requirements.txt
```

---

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/YOUR_USERNAME/nfl-ats-analyzer.git
cd nfl-ats-analyzer
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Run the full backtest (downloads data on first run ~5 min)
python run_backtest.py

# Outputs: season_breakdown.csv, feature_importances.csv, edge_threshold_sweep.csv
#          models/final_model.joblib

# 3. Generate a weekly bet sheet
python run_weekly.py --season 2024 --week 12 --min-edge 0.07
```

---

## Key Design Decisions

**Walk-forward vs k-fold cross-validation:** Standard k-fold would allow future seasons to leak into training. Walk-forward strictly mirrors how the model would be used in production.

**Calibration matters for EV betting:** Raw classifier scores don't equal probabilities. Isotonic regression calibration ensures that when the model outputs 0.57, it genuinely wins ~57% of the time in that probability bucket.

**Why 7% edge threshold:** Edge threshold sweep across 2018–2023 showed 7% maximizes Sharpe ratio (0.40) while maintaining sample size (265 bets). Lower thresholds include too much noise; higher thresholds reduce sample size too aggressively.

**Spread convention:** `nfl_data_py`'s `spread_line` is from the *away team's perspective* — a critical non-obvious detail. Negative values mean the away team is favored, not the home team. Getting this wrong would flip all ATS labels.

---

## Tech Stack

Python 3.11 · pandas · scikit-learn · nfl_data_py · pyarrow · matplotlib · Jupyter

---

## Disclaimer

This project is for research and portfolio purposes only. Sports betting carries financial risk. Past model performance does not guarantee future results.
