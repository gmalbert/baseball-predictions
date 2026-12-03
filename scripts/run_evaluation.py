"""Evaluate archive-backed challengers with four chronological roles.

Writes research evidence; does not promote a model or report wager ROI.
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.forward import evaluate_archive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive-root", type=Path, default=ROOT / "data" / "archives" / "point_in_time"
    )
    parser.add_argument("--output-root", type=Path, default=ROOT / "data" / "evaluation")
    parser.add_argument(
        "--source-commit", required=True, help="Exact source revision for the experiment"
    )
    parser.add_argument("--min-year", type=int, default=2020)
    parser.add_argument("--max-year", type=int, default=datetime.now(UTC).year)
    args = parser.parse_args()
    try:
        release = evaluate_archive(**vars(args))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Evaluation unavailable: {error}\n")
    print(f"Research evaluation release: {release.directory}")
    print("Model promotion and wager profitability await their separate gates.")


if __name__ == "__main__":
    main()
