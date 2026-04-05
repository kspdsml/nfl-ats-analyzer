"""
NFL ATS Analyzer
Pulls game data 2015-2023, engineers features, trains Random Forest,
extracts top 10 interpretable trend rules, exports trends.csv.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import nfl_data_py as nfl
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import _tree
import itertools

# ── 1. Pull Data ──────────────────────────────────────────────────────────────

def load_schedules(years=range(2015, 2024)):
    print("Fetching NFL schedule data 2015-2023...")
    df = nfl.import_schedules(list(years))
    print(f"  Raw rows: {len(df)}")
    return df


# ── 2. ATS Result ─────────────────────────────────────────────────────────────

def add_ats_result(df):
    """
    In nfl_data_py, spread_line is from the AWAY team's perspective.
    Negative spread_line → away team is favored (e.g. -3 = away -3).
    Positive spread_line → home team is favored (e.g. +3 = away +3, home -3).

    Home team ATS margin = home_margin - spread_line
    Home covers when: home_margin - spread_line > 0
    """
    df = df.copy()

    # Keep only regular season games with complete results and spread
    df = df[df["game_type"] == "REG"].copy()
    df = df.dropna(subset=["home_score", "away_score", "spread_line"])
    df = df[df["home_score"] + df["away_score"] > 0]  # exclude 0-0 (postponed/etc.)

    df["home_margin"] = df["home_score"] - df["away_score"]
    # spread_line is away-team perspective → subtract to get home ATS margin
    df["home_ats_margin"] = df["home_margin"] - df["spread_line"]

    # Exclude pushes (exact ties ATS)
    df = df[df["home_ats_margin"] != 0]

    # 1 = home team covered, 0 = away team covered
    df["ats_home_cover"] = (df["home_ats_margin"] > 0).astype(int)

    print(f"  Games after filtering: {len(df)}")
    return df


# ── 3. Feature Engineering ────────────────────────────────────────────────────

def build_features(df):
    df = df.copy()
    df["gameday"] = pd.to_datetime(df["gameday"])
    df = df.sort_values(["season", "week"]).reset_index(drop=True)

    # --- Spread features ---
    # spread_line > 0 → home team is favorite (away-team perspective convention)
    df["home_is_favorite"] = (df["spread_line"] > 0).astype(int)
    df["spread_size"] = df["spread_line"].abs()
    df["large_spread"] = (df["spread_size"] >= 7).astype(int)

    # Favorite/underdog perspective (aligned with ats_home_cover)
    # favorite_covered = 1 if the favorite covered
    df["favorite_covered"] = np.where(
        df["home_is_favorite"] == 1,
        df["ats_home_cover"],
        1 - df["ats_home_cover"],
    ).astype(int)

    # --- Rest days ---
    # Build a per-team last-game-date lookup rolling through the schedule
    records = []
    team_last_game = {}

    for _, row in df.iterrows():
        home = row["home_team"]
        away = row["away_team"]
        gd = row["gameday"]

        home_rest = (gd - team_last_game[home]).days if home in team_last_game else np.nan
        away_rest = (gd - team_last_game[away]).days if away in team_last_game else np.nan

        records.append({"home_rest_days": home_rest, "away_rest_days": away_rest})
        team_last_game[home] = gd
        team_last_game[away] = gd

    rest_df = pd.DataFrame(records, index=df.index)
    df = pd.concat([df, rest_df], axis=1)

    # Fill first-game NaN with 7 (typical opening week rest)
    df["home_rest_days"] = df["home_rest_days"].fillna(7)
    df["away_rest_days"] = df["away_rest_days"].fillna(7)
    df["rest_advantage"] = df["home_rest_days"] - df["away_rest_days"]
    df["home_short_rest"] = (df["home_rest_days"] <= 6).astype(int)   # Thursday game
    df["away_short_rest"] = (df["away_rest_days"] <= 6).astype(int)

    # --- Previous game result (did team cover last week?) ---
    # We track whether the home team covered in their prior game
    team_prev_cover = {}
    prev_home_cover = []
    prev_away_cover = []

    for _, row in df.iterrows():
        home, away = row["home_team"], row["away_team"]
        prev_home_cover.append(team_prev_cover.get(home, np.nan))
        prev_away_cover.append(team_prev_cover.get(away, np.nan))
        # Update: from this game's perspective
        # home covered → home_team_prev = 1, away_team_prev = 0
        team_prev_cover[home] = row["ats_home_cover"]
        team_prev_cover[away] = 1 - row["ats_home_cover"]

    df["home_prev_covered"] = prev_home_cover
    df["away_prev_covered"] = prev_away_cover

    # Drop rows where we don't have prior game history
    df = df.dropna(subset=["home_prev_covered", "away_prev_covered"])
    df["home_prev_covered"] = df["home_prev_covered"].astype(int)
    df["away_prev_covered"] = df["away_prev_covered"].astype(int)

    # Momentum: both teams coming off a cover vs both coming off a loss
    df["both_teams_coming_off_cover"] = (
        (df["home_prev_covered"] == 1) & (df["away_prev_covered"] == 1)
    ).astype(int)

    # --- Week / season context ---
    df["week"] = df["week"].astype(int)
    df["late_season"] = (df["week"] >= 14).astype(int)

    print(f"  Feature rows: {len(df)}")
    return df


# ── 4. Train Random Forest ────────────────────────────────────────────────────

FEATURE_COLS = [
    "home_is_favorite",
    "spread_size",
    "large_spread",
    "home_rest_days",
    "away_rest_days",
    "rest_advantage",
    "home_short_rest",
    "away_short_rest",
    "home_prev_covered",
    "away_prev_covered",
    "both_teams_coming_off_cover",
    "late_season",
    "week",
]

def train_model(df):
    X = df[FEATURE_COLS]
    y = df["ats_home_cover"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=30,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    acc = accuracy_score(y_test, clf.predict(X_test))
    print(f"\nRandom Forest test accuracy: {acc:.3f}")

    importances = pd.Series(clf.feature_importances_, index=FEATURE_COLS)
    print("\nTop feature importances:")
    print(importances.sort_values(ascending=False).head(8).to_string())

    return clf


# ── 5. Extract Trend Rules ────────────────────────────────────────────────────

def extract_trends(df, min_samples=50, top_n=10):
    """
    Enumerate combinations of binary/bucketed conditions,
    compute sample size, win%, and ROI (assuming -110 lines).
    """
    # Define condition flags (all must be in df already as 0/1 columns)
    condition_cols = {
        "home_is_favorite": ("Home Favorite", 1),
        "home_is_underdog": ("Home Underdog", 0),   # derived below
        "home_short_rest": ("Home Short Rest", 1),
        "away_short_rest": ("Away Short Rest", 1),
        "home_prev_covered": ("Home Covered Last Game", 1),
        "away_prev_covered": ("Away Covered Last Game", 1),
        "home_prev_NOT_covered": ("Home Failed to Cover Last Game", 0),  # derived below
        "away_prev_NOT_covered": ("Away Failed to Cover Last Game", 0),  # derived below
        "large_spread": ("Large Spread (≥7)", 1),
        "late_season": ("Late Season (Week 14+)", 1),
        "both_teams_coming_off_cover": ("Both Teams Coming Off Cover", 1),
    }

    # Derived columns
    df = df.copy()
    df["home_is_underdog"] = 1 - df["home_is_favorite"]
    df["home_prev_NOT_covered"] = 1 - df["home_prev_covered"]
    df["away_prev_NOT_covered"] = 1 - df["away_prev_covered"]

    all_cols = [
        "home_is_favorite", "home_is_underdog",
        "home_short_rest", "away_short_rest",
        "home_prev_covered", "away_prev_covered",
        "home_prev_NOT_covered", "away_prev_NOT_covered",
        "large_spread", "late_season",
        "both_teams_coming_off_cover",
    ]

    labels = {
        "home_is_favorite": "Home Is Favorite",
        "home_is_underdog": "Home Is Underdog",
        "home_short_rest": "Home Has Short Rest (≤6 days)",
        "away_short_rest": "Away Has Short Rest (≤6 days)",
        "home_prev_covered": "Home Covered Last Game",
        "away_prev_covered": "Away Covered Last Game",
        "home_prev_NOT_covered": "Home Failed To Cover Last Game",
        "away_prev_NOT_covered": "Away Failed To Cover Last Game",
        "large_spread": "Spread ≥ 7 Points",
        "late_season": "Late Season (Week 14+)",
        "both_teams_coming_off_cover": "Both Teams Coming Off Cover",
    }

    ROI_WIN  =  90.91   # profit on $100 bet at -110
    ROI_LOSS = -100.00

    rows = []

    # Single conditions
    for col in all_cols:
        mask = df[col] == 1
        sub = df[mask]
        n = len(sub)
        if n < min_samples:
            continue
        wins = sub["ats_home_cover"].sum()
        win_pct = wins / n
        roi = (wins * ROI_WIN + (n - wins) * ROI_LOSS) / n
        rows.append({
            "conditions": labels[col],
            "n_games": n,
            "home_cover_pct": round(win_pct * 100, 1),
            "roi_per_100": round(roi, 2),
            "n_conditions": 1,
        })

    # Two-condition combos
    for c1, c2 in itertools.combinations(all_cols, 2):
        # Skip contradictory pairs
        contradictions = {
            ("home_is_favorite", "home_is_underdog"),
            ("home_prev_covered", "home_prev_NOT_covered"),
            ("away_prev_covered", "away_prev_NOT_covered"),
        }
        if (c1, c2) in contradictions or (c2, c1) in contradictions:
            continue

        mask = (df[c1] == 1) & (df[c2] == 1)
        sub = df[mask]
        n = len(sub)
        if n < min_samples:
            continue
        wins = sub["ats_home_cover"].sum()
        win_pct = wins / n
        roi = (wins * ROI_WIN + (n - wins) * ROI_LOSS) / n
        rows.append({
            "conditions": f"{labels[c1]} + {labels[c2]}",
            "n_games": n,
            "home_cover_pct": round(win_pct * 100, 1),
            "roi_per_100": round(roi, 2),
            "n_conditions": 2,
        })

    trends = pd.DataFrame(rows)

    # Rank by absolute deviation from 50% (strongest edge), break ties by ROI
    trends["edge"] = (trends["home_cover_pct"] - 50).abs()
    trends = trends.sort_values(["edge", "roi_per_100"], ascending=[False, False])
    trends = trends.drop(columns="edge").reset_index(drop=True)

    top = trends.head(top_n).copy()
    top.index = range(1, len(top) + 1)

    print(f"\nTop {top_n} ATS Trends (home-team perspective):")
    print(top.to_string())

    return top, trends


# ── 6. Export CSV ─────────────────────────────────────────────────────────────

def export_csv(trends, path="trends.csv"):
    trends.to_csv(path, index=True, index_label="rank")
    print(f"\nSaved {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    df_raw = load_schedules()
    df_ats = add_ats_result(df_raw)
    df_feat = build_features(df_ats)
    clf = train_model(df_feat)
    top_trends, all_trends = extract_trends(df_feat)
    export_csv(top_trends)
    return df_feat, clf, top_trends


if __name__ == "__main__":
    main()
