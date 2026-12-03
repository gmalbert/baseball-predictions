import numpy as np
import pandas as pd
import pytest

from src.evaluation.backtester import walk_forward_backtest


def evaluate(frame, **kwargs):
    observed = []

    def fit(x, y):
        observed.append(x.columns.tolist())
        return None

    result = walk_forward_backtest(
        frame,
        train_fn=fit,
        predict_fn=lambda model, x: np.full(len(x), 0.4),
        target_col="home_win",
        odds_col=kwargs.pop("odds_col", "home_ml"),
        pick_type="moneyline",
        model_name="fixture",
        train_window_games=4,
        test_window_games=4,
        step_size=2,
        **kwargs,
    )
    return result, observed


def frame():
    return pd.DataFrame(
        {
            "game_id": [f"g{i}" for i in range(13)],
            "date": pd.date_range("2026-04-01", periods=13),
            "home_win": [0] * 13,
            "went_over": [1] * 13,
            "feature": [0.1] * 13,
            "home_ml": [200] * 13,
        }
    )


def test_overlapping_windows_do_not_repeat_decisions_and_last_partial_window_is_scored():
    result, designs = evaluate(frame())
    assert len(result.bets) == 9
    assert len({b.game_id for b in result.bets}) == 9
    assert all(b.result == "loss" for b in result.bets)
    assert all(b.profit_units == -1 for b in result.bets)
    # A .4 positive selection at +200 has positive EV; actual positive=0
    # loses. The old complementary-selection rule incorrectly marked a win.
    assert all(columns == ["feature"] for columns in designs)


def test_points_are_not_prices_and_missing_prices_are_not_fabricated():
    with pytest.raises(ValueError, match="not an executable"):
        evaluate(frame(), odds_col="total_line")
    data = frame()
    data["home_ml"] = np.nan
    result, _ = evaluate(data)
    assert result.bets == []
