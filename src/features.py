"""
Feature engineering pipeline.

All features are constructed so that only information available
BEFORE the game is used (no data leakage).

Feature groups:
  - Spread / market:      spread_size, home_is_favorite, implied_prob_home
  - Game context:         div_game, week, late_season, roof, wind, temp
  - Rest:                 home_rest, away_rest, rest_advantage, short_rest flags
  - Momentum:             previous ATS cover result for each team
  - Team quality (EPA):   rolling in-season offense/defense EPA, prior-season fallback
  - QB quality (CPOE):    rolling in-season CPOE for starting QB
"""

import numpy as np
import pandas as pd


# ── ATS result ────────────────────────────────────────────────────────────────

def add_ats_result(df: pd.DataFrame) -> pd.DataFrame:
    """
    spread_line in nfl_data_py is from the AWAY team's perspective.
      Negative  → away team favored
      Positive  → home team favored

    home_ats_margin = home_margin - spread_line
    home covers when home_ats_margin > 0; pushes are dropped.
    """
    df = df[df["game_type"] == "REG"].copy()
    df = df.dropna(subset=["home_score", "away_score", "spread_line"])
    df = df[df["home_score"] + df["away_score"] > 0]

    df["home_margin"]     = df["home_score"] - df["away_score"]
    df["home_ats_margin"] = df["home_margin"] - df["spread_line"]
    df = df[df["home_ats_margin"] != 0]
    df["ats_home_cover"]  = (df["home_ats_margin"] > 0).astype(int)
    return df


# ── Implied probability from spread odds ──────────────────────────────────────

def _american_to_prob(odds: float) -> float:
    """Convert American moneyline odds to implied probability (no-vig)."""
    if pd.isna(odds):
        return np.nan
    if odds < 0:
        return (-odds) / (-odds + 100)
    else:
        return 100 / (odds + 100)


def add_implied_prob(df: pd.DataFrame) -> pd.DataFrame:
    """
    Use home_spread_odds to compute the market's implied probability
    that the home team covers. This is used later for EV calculation.
    """
    df = df.copy()
    if "home_spread_odds" in df.columns:
        df["implied_prob_home"] = df["home_spread_odds"].apply(_american_to_prob)
        # Remove vig: normalize so home + away sum to 1.0
        away_prob = df["away_spread_odds"].apply(_american_to_prob)
        total = df["implied_prob_home"] + away_prob
        df["implied_prob_home"] = df["implied_prob_home"] / total
    else:
        df["implied_prob_home"] = 0.5238  # standard -110 implied prob
    return df


# ── Market / spread features ──────────────────────────────────────────────────

def add_spread_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["home_is_favorite"] = (df["spread_line"] > 0).astype(int)
    df["spread_size"]      = df["spread_line"].abs()
    df["large_spread"]     = (df["spread_size"] >= 7).astype(int)
    df["pick_em"]          = (df["spread_size"] <= 1).astype(int)
    return df


# ── Game context features ─────────────────────────────────────────────────────

def add_context_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["gameday"]    = pd.to_datetime(df["gameday"])
    df["week"]       = df["week"].astype(int)
    df["late_season"] = (df["week"] >= 14).astype(int)
    df["early_season"] = (df["week"] <= 4).astype(int)

    # Roof: 1 = outdoor/open/retractable (weather matters), 0 = dome
    outdoor = {"outdoors", "open", "partial"}
    df["outdoor_stadium"] = df["roof"].str.lower().isin(outdoor).astype(int)

    # Weather (already in schedule; 0-fill for domes)
    df["wind"]  = df["wind"].fillna(0).clip(0, 50)
    df["temp"]  = df["temp"].fillna(65)   # indoor dome temp proxy
    df["high_wind"]  = (df["wind"] >= 15).astype(int)
    df["cold_game"]  = (df["temp"] <= 32).astype(int)

    # Division game (tighter, less predictable)
    df["div_game"] = df["div_game"].fillna(0).astype(int)

    # Thursday / Monday game (short week)
    df["weekday"] = pd.to_datetime(df["gameday"]).dt.day_name()
    df["thursday_game"] = (df["weekday"] == "Thursday").astype(int)
    return df


# ── Rest features ─────────────────────────────────────────────────────────────

def add_rest_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    nfl_data_py provides home_rest and away_rest (days since last game).
    Week 1 is typically 7 for both teams.
    """
    df = df.copy()
    df["home_rest"] = df["home_rest"].fillna(7).clip(4, 21)
    df["away_rest"] = df["away_rest"].fillna(7).clip(4, 21)
    df["rest_advantage"]   = df["home_rest"] - df["away_rest"]
    df["home_short_rest"]  = (df["home_rest"] <= 6).astype(int)
    df["away_short_rest"]  = (df["away_rest"] <= 6).astype(int)
    df["home_extra_rest"]  = (df["home_rest"] >= 10).astype(int)
    df["away_extra_rest"]  = (df["away_rest"] >= 10).astype(int)
    return df


# ── Previous ATS cover (momentum) ────────────────────────────────────────────

def add_momentum_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Track rolling ATS cover rate for each team over their last N games.
    Uses only games played BEFORE the current game.
    """
    df = df.copy().sort_values(["season", "week"]).reset_index(drop=True)

    team_cover_history: dict[str, list[int]] = {}

    home_prev_cover   = []
    away_prev_cover   = []
    home_cover_l3     = []
    away_cover_l3     = []

    for _, row in df.iterrows():
        home, away = row["home_team"], row["away_team"]

        # Last result
        home_prev_cover.append(team_cover_history.get(home, [np.nan])[-1])
        away_prev_cover.append(team_cover_history.get(away, [np.nan])[-1])

        # Last 3 cover rate
        h_hist = team_cover_history.get(home, [])
        a_hist = team_cover_history.get(away, [])
        home_cover_l3.append(np.mean(h_hist[-3:]) if h_hist else np.nan)
        away_cover_l3.append(np.mean(a_hist[-3:]) if a_hist else np.nan)

        # Update history after recording (prevents leakage)
        home_result = int(row["ats_home_cover"])
        away_result = 1 - home_result
        if home not in team_cover_history:
            team_cover_history[home] = []
        if away not in team_cover_history:
            team_cover_history[away] = []
        team_cover_history[home].append(home_result)
        team_cover_history[away].append(away_result)

    df["home_prev_cover"]  = home_prev_cover
    df["away_prev_cover"]  = away_prev_cover
    df["home_cover_rate_l3"] = home_cover_l3
    df["away_cover_rate_l3"] = away_cover_l3

    # Drop games where we have no prior history (first game each team plays)
    df = df.dropna(subset=["home_prev_cover", "away_prev_cover"])
    df["home_prev_cover"]    = df["home_prev_cover"].astype(int)
    df["away_prev_cover"]    = df["away_prev_cover"].astype(int)
    df["home_cover_rate_l3"] = df["home_cover_rate_l3"].fillna(0.5)
    df["away_cover_rate_l3"] = df["away_cover_rate_l3"].fillna(0.5)

    df["cover_momentum_diff"] = df["home_cover_rate_l3"] - df["away_cover_rate_l3"]
    return df


# ── EPA features from play-by-play ────────────────────────────────────────────

def build_team_epa(pbp: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate play-by-play into per-game team EPA stats.
    Returns a DataFrame indexed by (season, week, team) with:
      - off_epa_pg   : offensive EPA per play
      - def_epa_pg   : defensive EPA per play allowed
      - pass_epa_pg  : passing EPA per play (offense)
      - rush_epa_pg  : rushing EPA per play (offense)
      - success_rate : offensive success rate
    """
    # Keep only scrimmage plays with valid EPA
    plays = pbp[
        pbp["play_type"].isin(["pass", "run"]) &
        pbp["epa"].notna() &
        pbp["posteam"].notna()
    ].copy()

    # Offensive aggregation
    off = (
        plays.groupby(["season", "week", "posteam"])
        .agg(
            off_epa_pg   = ("epa",     "mean"),
            pass_epa_pg  = ("epa",     lambda x: x[plays.loc[x.index, "pass"] == 1].mean() if (plays.loc[x.index, "pass"] == 1).any() else np.nan),
            rush_epa_pg  = ("epa",     lambda x: x[plays.loc[x.index, "rush"] == 1].mean() if (plays.loc[x.index, "rush"] == 1).any() else np.nan),
            success_rate = ("success", "mean"),
        )
        .reset_index()
        .rename(columns={"posteam": "team"})
    )

    # Defensive aggregation (EPA allowed = bad for defense → higher = worse)
    def_ = (
        plays.groupby(["season", "week", "defteam"])
        .agg(def_epa_pg = ("epa", "mean"))
        .reset_index()
        .rename(columns={"defteam": "team"})
    )

    team_game = off.merge(def_, on=["season", "week", "team"], how="outer")
    return team_game


def _rolling_team_epa(team_game: pd.DataFrame, window: int = 8) -> pd.DataFrame:
    """
    For each (season, team, week), compute the rolling mean of EPA stats
    over the previous `window` games within the season.
    Also computes prior-season full-season average as a fallback for Week 1.
    """
    epa_cols = ["off_epa_pg", "def_epa_pg", "pass_epa_pg", "rush_epa_pg", "success_rate"]

    team_game = team_game.sort_values(["team", "season", "week"]).copy()

    # Prior-season full average (used as week-1 prior)
    season_avg = (
        team_game.groupby(["team", "season"])[epa_cols]
        .mean()
        .reset_index()
        .rename(columns={"season": "prior_season"})
    )
    season_avg["season"] = season_avg["prior_season"] + 1  # applies to the NEXT season

    records = []
    for (team, season), grp in team_game.groupby(["team", "season"]):
        grp = grp.sort_values("week").reset_index(drop=True)

        # Prior season average for this team
        prior = season_avg[
            (season_avg["team"] == team) & (season_avg["season"] == season)
        ]
        prior_vals = prior[epa_cols].iloc[0].to_dict() if len(prior) > 0 else {c: np.nan for c in epa_cols}

        for i, row in grp.iterrows():
            # Games strictly before this one in current season
            prev = grp.loc[:i - 1, epa_cols] if i > 0 else pd.DataFrame(columns=epa_cols)
            prev_window = prev.tail(window)

            if len(prev_window) == 0:
                # No current-season history → use prior season
                rolling = {f"rolling_{c}": prior_vals[c] for c in epa_cols}
            else:
                rolling = {f"rolling_{c}": prev_window[c].mean() for c in epa_cols}

            rolling["team"]   = team
            rolling["season"] = season
            rolling["week"]   = row["week"]
            records.append(rolling)

    return pd.DataFrame(records)


def add_epa_features(df: pd.DataFrame, pbp: pd.DataFrame) -> pd.DataFrame:
    """
    Join rolling team EPA features onto the game schedule DataFrame.
    All values are pre-game (computed from games played before each game).
    """
    if pbp.empty:
        print("  WARNING: PBP data empty, skipping EPA features")
        for col in ["home_off_epa", "home_def_epa", "away_off_epa", "away_def_epa",
                    "home_pass_epa", "home_rush_epa", "away_pass_epa", "away_rush_epa",
                    "off_epa_diff", "def_epa_diff", "epa_composite"]:
            df[col] = 0.0
        return df

    team_game = build_team_epa(pbp)
    rolling   = _rolling_team_epa(team_game)

    df = df.copy()

    # Merge home team stats
    home_epa = rolling.rename(columns={
        "rolling_off_epa_pg":  "home_off_epa",
        "rolling_def_epa_pg":  "home_def_epa",
        "rolling_pass_epa_pg": "home_pass_epa",
        "rolling_rush_epa_pg": "home_rush_epa",
        "rolling_success_rate":"home_success_rate",
    })
    df = df.merge(
        home_epa[["team","season","week","home_off_epa","home_def_epa",
                  "home_pass_epa","home_rush_epa","home_success_rate"]],
        left_on=["home_team","season","week"],
        right_on=["team","season","week"],
        how="left",
    ).drop(columns="team")

    # Merge away team stats
    away_epa = rolling.rename(columns={
        "rolling_off_epa_pg":  "away_off_epa",
        "rolling_def_epa_pg":  "away_def_epa",
        "rolling_pass_epa_pg": "away_pass_epa",
        "rolling_rush_epa_pg": "away_rush_epa",
        "rolling_success_rate":"away_success_rate",
    })
    df = df.merge(
        away_epa[["team","season","week","away_off_epa","away_def_epa",
                  "away_pass_epa","away_rush_epa","away_success_rate"]],
        left_on=["away_team","season","week"],
        right_on=["team","season","week"],
        how="left",
    ).drop(columns="team")

    # Differential features (home - away)
    df["off_epa_diff"]  = df["home_off_epa"]  - df["away_off_epa"]
    df["def_epa_diff"]  = df["away_def_epa"]  - df["home_def_epa"]   # positive = home defense better
    df["epa_composite"] = df["off_epa_diff"]  + df["def_epa_diff"]

    # Matchup-adjusted EPA
    # home_off_epa_adj: how much does home offense outperform what away defense allows?
    # Positive = home offense > away defense quality
    df["home_off_epa_adj"] = df["home_off_epa"] - df["away_def_epa"]
    df["away_off_epa_adj"] = df["away_off_epa"] - df["home_def_epa"]
    # home_def_epa_adj: how much better is home defense vs what away offense normally achieves?
    # Positive = home defense suppresses better than away offense produces
    df["home_def_epa_adj"] = df["away_off_epa"] - df["home_def_epa"]
    df["away_def_epa_adj"] = df["home_off_epa"] - df["away_def_epa"]
    df["off_epa_adj_diff"] = df["home_off_epa_adj"] - df["away_off_epa_adj"]
    df["def_epa_adj_diff"] = df["home_def_epa_adj"] - df["away_def_epa_adj"]
    df["epa_matchup"]      = df["off_epa_adj_diff"] + df["def_epa_adj_diff"]

    # Fill remaining NaN (e.g., expansion teams, missing data)
    epa_fill_cols = [
        "home_off_epa","home_def_epa","home_pass_epa","home_rush_epa","home_success_rate",
        "away_off_epa","away_def_epa","away_pass_epa","away_rush_epa","away_success_rate",
        "off_epa_diff","def_epa_diff","epa_composite",
        "home_off_epa_adj","away_off_epa_adj","home_def_epa_adj","away_def_epa_adj",
        "off_epa_adj_diff","def_epa_adj_diff","epa_matchup",
    ]
    for col in epa_fill_cols:
        df[col] = df[col].fillna(0.0)

    return df


# ── QB CPOE features ──────────────────────────────────────────────────────────

def build_qb_cpoe(pbp: pd.DataFrame, window: int = 6) -> pd.DataFrame:
    """
    Rolling CPOE (completion % over expected) per QB per game.
    Returns DataFrame with (passer_player_id, season, week, rolling_cpoe).
    """
    pass_plays = pbp[
        (pbp["play_type"] == "pass") &
        pbp["cpoe"].notna() &
        pbp["passer_player_id"].notna()
    ].copy()

    if pass_plays.empty:
        return pd.DataFrame(columns=["passer_player_id", "season", "week", "rolling_cpoe"])

    qb_game = (
        pass_plays.groupby(["passer_player_id", "season", "week"])
        ["cpoe"].mean()
        .reset_index()
        .rename(columns={"cpoe": "game_cpoe"})
    )

    records = []
    for (qb_id, season), grp in qb_game.groupby(["passer_player_id", "season"]):
        grp = grp.sort_values("week").reset_index(drop=True)
        for i, row in grp.iterrows():
            prev = grp.loc[:i - 1, "game_cpoe"].tail(window) if i > 0 else pd.Series(dtype=float)
            rolling_cpoe = prev.mean() if len(prev) > 0 else np.nan
            records.append({
                "passer_player_id": qb_id,
                "season": season,
                "week": row["week"],
                "rolling_cpoe": rolling_cpoe,
            })

    return pd.DataFrame(records)


def add_qb_features(df: pd.DataFrame, pbp: pd.DataFrame) -> pd.DataFrame:
    """
    Join rolling QB CPOE for both home and away starting QBs.
    The schedule provides home_qb_id / away_qb_id.
    """
    if pbp.empty or "home_qb_id" not in df.columns:
        df["home_qb_cpoe"] = 0.0
        df["away_qb_cpoe"] = 0.0
        df["qb_cpoe_diff"] = 0.0
        return df

    qb_cpoe = build_qb_cpoe(pbp)
    if qb_cpoe.empty:
        df["home_qb_cpoe"] = 0.0
        df["away_qb_cpoe"] = 0.0
        df["qb_cpoe_diff"] = 0.0
        return df

    df = df.copy()

    # Home QB
    home_qb = qb_cpoe.rename(columns={"rolling_cpoe": "home_qb_cpoe", "passer_player_id": "home_qb_id"})
    df = df.merge(
        home_qb[["home_qb_id", "season", "week", "home_qb_cpoe"]],
        on=["home_qb_id", "season", "week"],
        how="left",
    )

    # Away QB
    away_qb = qb_cpoe.rename(columns={"rolling_cpoe": "away_qb_cpoe", "passer_player_id": "away_qb_id"})
    df = df.merge(
        away_qb[["away_qb_id", "season", "week", "away_qb_cpoe"]],
        on=["away_qb_id", "season", "week"],
        how="left",
    )

    df["home_qb_cpoe"] = df["home_qb_cpoe"].fillna(0.0)
    df["away_qb_cpoe"] = df["away_qb_cpoe"].fillna(0.0)
    df["qb_cpoe_diff"] = df["home_qb_cpoe"] - df["away_qb_cpoe"]

    return df


# ── Master feature builder ────────────────────────────────────────────────────

FEATURE_COLS = [
    # Market
    "home_is_favorite", "spread_size",
    # Context (pruned: removed thursday_game, cold_game, pick_em, outdoor_stadium,
    #          high_wind, large_spread — all importance < 0.003 in v1)
    "week", "late_season", "early_season", "div_game",
    "wind", "temp",
    # Rest (pruned: removed home/away_short_rest, home/away_extra_rest)
    "home_rest", "away_rest", "rest_advantage",
    # Momentum
    "home_prev_cover", "away_prev_cover",
    "home_cover_rate_l3", "away_cover_rate_l3", "cover_momentum_diff",
    # EPA (raw)
    "home_off_epa", "home_def_epa", "home_pass_epa", "home_rush_epa",
    "away_off_epa", "away_def_epa", "away_pass_epa", "away_rush_epa",
    "off_epa_diff", "def_epa_diff", "epa_composite",
    # EPA (matchup-adjusted) — new: captures how each team's EPA fares vs opponent's EPA
    "home_off_epa_adj", "away_off_epa_adj",
    "home_def_epa_adj", "away_def_epa_adj",
    "off_epa_adj_diff", "def_epa_adj_diff", "epa_matchup",
    # QB
    "home_qb_cpoe", "away_qb_cpoe", "qb_cpoe_diff",
]

TARGET_COL = "ats_home_cover"


def build_all_features(schedules: pd.DataFrame, pbp: pd.DataFrame) -> pd.DataFrame:
    df = add_ats_result(schedules)
    df = add_implied_prob(df)
    df = add_spread_features(df)
    df = add_context_features(df)
    df = add_rest_features(df)
    df = add_epa_features(df, pbp)
    df = add_qb_features(df, pbp)
    df = add_momentum_features(df)   # must come after ats_home_cover exists

    # Final cleanup
    df = df.dropna(subset=[TARGET_COL])
    df[FEATURE_COLS] = df[FEATURE_COLS].fillna(0)
    df = df.sort_values(["season", "week"]).reset_index(drop=True)
    return df
