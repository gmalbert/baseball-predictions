"""Pre-compute all aggregated datasets for the Streamlit app.

Run this script once after updating the retrosheet Parquet source files:

    python scripts/precompute_data.py

Saves ready-to-display DataFrames to data_files/processed/ so the
Streamlit app never needs to run expensive aggregations at runtime.
Users see instant page loads — all computation happens here, offline.
"""

import datetime
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROCESSED = ROOT / "data_files" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

from retrosheet import (
    season_batting_leaders,
    season_pitching_leaders,
    season_standings,
    season_team_batting,
    season_team_pitching,
)

MIN_YEAR = 2000
MAX_YEAR = datetime.date.today().year


def _save(df, name: str) -> None:
    path = PROCESSED / f"{name}.parquet"
    df.to_parquet(path, index=False)
    print(f"    -> {len(df):,} rows  ({path.stat().st_size / 1e6:.1f} MB)")


def run() -> None:

    print(f"Pre-computing data for {MIN_YEAR}–{MAX_YEAR}…\n")

    print("  Standings…")
    _save(season_standings(MIN_YEAR, MAX_YEAR), "standings")

    print("  Team batting…")
    _save(season_team_batting(MIN_YEAR, MAX_YEAR), "team_batting")

    print("  Team pitching…")
    _save(season_team_pitching(MIN_YEAR, MAX_YEAR), "team_pitching")

    print("  Batting leaders…")
    # min_pa=1 so the current in-season year is never filtered to empty;
    # the display layer (Stats page, Pick 6) applies its own PA/IP filters.
    _save(season_batting_leaders(MIN_YEAR, MAX_YEAR, min_pa=1), "batting_leaders")

    print("  Pitching leaders…")
    _save(season_pitching_leaders(MIN_YEAR, MAX_YEAR, min_ip=1), "pitching_leaders")

    print("\nDescriptive statistics updated.")
    print(
        "Model evaluation requires timestamped archives; run scripts/run_evaluation.py separately."
    )


if __name__ == "__main__":
    run()
