"""Run-line pricing uses the posted handicap, never odds-sign favorite inference."""

import numpy as np
import pytest

from src.models.market_variants import price_full_game
from src.models.score_distribution import ScoreDistribution


@pytest.mark.parametrize(
    "away,home,home_point,home_cover,away_cover",
    [
        (5, 3, 1.5, 0, 1),  # away -1.5 wins by two
        (4, 3, 1.5, 1, 0),  # away -1.5 loses despite winning the game
        (3, 5, -1.5, 1, 0),  # home -1.5 wins by two
        (3, 4, -1.5, 0, 1),  # home -1.5 loses despite winning the game
        (4, 3, 1.0, 0, 0),  # integer handicap pushes
    ],
)
def test_actual_score_margin_prices_exact_posted_point(
    away, home, home_point, home_cover, away_cover
):
    matrix = np.zeros((7, 7))
    matrix[away, home] = 1
    priced = price_full_game(ScoreDistribution(matrix, final_game=True), run_line=home_point)
    run_line = priced["run_line_full_game"]
    assert (run_line.home, run_line.away) == (home_cover, away_cover)
    assert run_line.push == 1 - home_cover - away_cover
