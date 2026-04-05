"""
Data loading and caching layer.
All raw data is cached to data/ as parquet to avoid re-downloading.
"""

import os
import pandas as pd
import nfl_data_py as nfl

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)

PBP_COLS = [
    "game_id", "season", "week", "posteam", "defteam",
    "home_team", "away_team", "play_type",
    "epa", "success", "pass", "rush",
    "passer_player_id", "passer_player_name", "cpoe", "qb_epa",
]


def _cache_path(name: str) -> str:
    return os.path.join(DATA_DIR, f"{name}.parquet")


def load_schedules(years: list[int], force_refresh: bool = False) -> pd.DataFrame:
    path = _cache_path("schedules")
    if not force_refresh and os.path.exists(path):
        df = pd.read_parquet(path)
        cached_years = set(df["season"].unique())
        if set(years).issubset(cached_years):
            print(f"Loaded schedules from cache ({len(df)} rows)")
            return df[df["season"].isin(years)].copy()

    print(f"Downloading schedules for {years} ...")
    df = nfl.import_schedules(years)
    df.to_parquet(path, index=False)
    print(f"  Cached {len(df)} rows → {path}")
    return df


def load_pbp(years: list[int], force_refresh: bool = False) -> pd.DataFrame:
    """
    Download and cache play-by-play data.
    Only keeps columns needed for EPA/CPOE aggregation.
    """
    frames = []
    for year in years:
        path = _cache_path(f"pbp_{year}")
        if not force_refresh and os.path.exists(path):
            frames.append(pd.read_parquet(path))
            print(f"  PBP {year}: loaded from cache")
            continue

        print(f"  PBP {year}: downloading...")
        try:
            df = nfl.import_pbp_data([year], columns=PBP_COLS)
            df.to_parquet(path, index=False)
            frames.append(df)
            print(f"    {len(df)} plays cached")
        except Exception as e:
            print(f"    WARNING: failed to load PBP {year}: {e}")

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
