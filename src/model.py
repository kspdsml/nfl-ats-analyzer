"""
Walk-forward model training and prediction.

Walk-forward logic:
  - Minimum 3 seasons for initial training window
  - Optional rolling window (max_train_seasons) — only use most recent N seasons
  - Train on data through season K, predict season K+1
  - Never trains on future data → no leakage

Model:
  - Soft ensemble: calibrated Random Forest + calibrated Gradient Boosting
  - Outputs P(home_cover) as average of both model probabilities
  - EV = model_prob - implied_prob_home

Persistence:
  - save_model / load_model via joblib
"""

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

from src.features import FEATURE_COLS, TARGET_COL

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODELS_DIR, exist_ok=True)


# ── Walk-forward split generator ──────────────────────────────────────────────

def walk_forward_splits(
    df: pd.DataFrame,
    min_train_seasons: int = 3,
    max_train_seasons: int | None = None,
):
    """
    Yield (train_df, test_df, test_season) triples.

    min_train_seasons : earliest we start testing (need at least this many seasons of training data)
    max_train_seasons : rolling window — only use the most recent N seasons for training.
                        None = use all available history (expanding window).
    """
    seasons = sorted(df["season"].unique())
    for i in range(min_train_seasons, len(seasons)):
        test_season   = seasons[i]
        train_seasons = seasons[:i]

        if max_train_seasons is not None:
            train_seasons = train_seasons[-max_train_seasons:]

        train_df = df[df["season"].isin(train_seasons)].copy()
        test_df  = df[df["season"] == test_season].copy()
        yield train_df, test_df, test_season


# ── Model factories ───────────────────────────────────────────────────────────

def _make_rf() -> CalibratedClassifierCV:
    rf = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=20,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    return CalibratedClassifierCV(rf, method="isotonic", cv=5)


def _make_gb() -> CalibratedClassifierCV:
    gb = GradientBoostingClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        min_samples_leaf=20,
        subsample=0.8,
        random_state=42,
    )
    return CalibratedClassifierCV(gb, method="isotonic", cv=5)


# ── Soft ensemble ─────────────────────────────────────────────────────────────

class SoftEnsemble:
    """
    Averages predict_proba output from two calibrated models.
    Exposes the same interface as sklearn estimators.
    """
    def __init__(self):
        self.rf = _make_rf()
        self.gb = _make_gb()

    def fit(self, X, y):
        self.rf.fit(X, y)
        self.gb.fit(X, y)
        return self

    def predict_proba(self, X):
        p_rf = self.rf.predict_proba(X)
        p_gb = self.gb.predict_proba(X)
        return (p_rf + p_gb) / 2

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)

    @property
    def feature_importances_(self):
        """Average RF importances (GB importances also available via self.gb)."""
        rf_imps = np.zeros(len(FEATURE_COLS))
        for cal in self.rf.calibrated_classifiers_:
            rf_imps += cal.estimator.feature_importances_
        rf_imps /= len(self.rf.calibrated_classifiers_)
        return rf_imps


# ── Walk-forward evaluation ───────────────────────────────────────────────────

def run_walk_forward(
    df: pd.DataFrame,
    min_train_seasons: int = 3,
    max_train_seasons: int | None = 4,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Run the full walk-forward evaluation using the soft ensemble.

    Returns test-set rows with added columns:
      - pred_prob_home : P(home covers)
      - pred_cover     : binary prediction
      - edge           : pred_prob_home - implied_prob_home
    """
    all_results = []

    for train_df, test_df, test_season in walk_forward_splits(
        df, min_train_seasons, max_train_seasons
    ):
        X_train = train_df[FEATURE_COLS]
        y_train = train_df[TARGET_COL]
        X_test  = test_df[FEATURE_COLS]
        y_test  = test_df[TARGET_COL]

        model = SoftEnsemble()
        model.fit(X_train, y_train)

        probs = model.predict_proba(X_test)[:, 1]
        preds = (probs > 0.5).astype(int)

        if verbose:
            acc   = accuracy_score(y_test, preds)
            brier = brier_score_loss(y_test, probs)
            auc   = roc_auc_score(y_test, probs)
            n_train = len(train_df)
            seasons_used = sorted(train_df["season"].unique())
            print(
                f"  Season {test_season} | train={n_train} ({seasons_used[0]}–{seasons_used[-1]}) | "
                f"acc={acc:.3f} | brier={brier:.3f} | AUC={auc:.3f}"
            )

        result = test_df.copy()
        result["pred_prob_home"] = probs
        result["pred_cover"]     = preds
        result["edge"]           = probs - result.get("implied_prob_home", 0.5238)
        all_results.append(result)

    return pd.concat(all_results, ignore_index=True)


# ── Rolling window comparison ─────────────────────────────────────────────────

def compare_training_windows(
    df: pd.DataFrame,
    windows: list[int | None] = [3, 4, 5, None],
    min_train_seasons: int = 3,
) -> pd.DataFrame:
    """
    Run walk-forward with different training window sizes and compare aggregate stats.
    Returns a summary DataFrame.
    """
    from src.backtest import run_backtest

    rows = []
    for w in windows:
        label = f"window={w}" if w is not None else "window=all"
        results = run_walk_forward(df, min_train_seasons, w, verbose=False)
        strats  = run_backtest(results, min_edge=0.03)
        ev      = strats["ev_flat"]
        kelly   = strats["ev_kelly"]
        rows.append({
            "training_window": label,
            "n_test_games":    len(results),
            "ev_flat_bets":    ev["n_bets"],
            "ev_flat_win_pct": round(ev["win_rate"] * 100, 1),
            "ev_flat_roi":     ev["roi_pct"],
            "ev_flat_sharpe":  ev["sharpe"],
            "kelly_roi":       kelly["roi_pct"],
            "kelly_sharpe":    kelly["sharpe"],
        })
    return pd.DataFrame(rows)


# ── Final model (all data) ────────────────────────────────────────────────────

def train_final_model(
    df: pd.DataFrame,
    max_train_seasons: int | None = 4,
) -> tuple[SoftEnsemble, pd.Series]:
    """
    Train on the most recent max_train_seasons seasons (or all data if None).
    Used for weekly live predictions.
    """
    if max_train_seasons is not None:
        seasons = sorted(df["season"].unique())[-max_train_seasons:]
        df = df[df["season"].isin(seasons)]

    model = SoftEnsemble()
    model.fit(df[FEATURE_COLS], df[TARGET_COL])

    imp = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    return model, imp


# ── Persistence ───────────────────────────────────────────────────────────────

def save_model(model: SoftEnsemble, path: str | None = None) -> str:
    if path is None:
        path = os.path.join(MODELS_DIR, "final_model.joblib")
    joblib.dump(model, path)
    return path


def load_model(path: str | None = None) -> SoftEnsemble | None:
    if path is None:
        path = os.path.join(MODELS_DIR, "final_model.joblib")
    if not os.path.exists(path):
        return None
    return joblib.load(path)
