from datetime import UTC, datetime
from decimal import Decimal

import pytest

from src.contracts.domain import Prediction, Quote, Selection
from src.decisions.policy import Policy, evaluate

NOW = datetime(2026, 4, 1, 17, tzinfo=UTC)


def prediction():
    return Prediction(
        prediction_id="p",
        snapshot_id="s",
        game_id="g",
        model_run_id="m",
        market_id="total_full_game",
        selection=Selection.OVER,
        point=Decimal("9"),
        probability_raw=0.5,
        probability=0.5,
        push_probability=0.2,
        predicted_at=NOW,
        feature_row_hash="f",
    )


def quote():
    return Quote(
        quote_id="q",
        game_id="g",
        bookmaker_id="b",
        market_id="total_full_game",
        selection=Selection.OVER,
        point=Decimal("9"),
        price_decimal=Decimal("1.91"),
        observed_at=NOW,
    )


def test_push_aware_ev_and_break_even_use_the_same_selection():
    d = evaluate(prediction(), quote(), bankroll=Decimal(1000), decided_at=NOW, policy=Policy())
    assert d.expected_value == pytest.approx(0.5 * 0.91 - 0.3)
    assert d.break_even_probability == pytest.approx(0.8 / 1.91)
    assert d.action == "bet" and d.recommended_stake > 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("point", Decimal("9.5")),
        ("participant_id", "p1"),
        ("ruleset_id", "other"),
    ],
)
def test_different_contract_cannot_reuse_same_probability(field, value):
    q = quote().model_copy(update={field: value})
    with pytest.raises(ValueError, match="point, participant or ruleset"):
        evaluate(prediction(), q, bankroll=Decimal(1000), decided_at=NOW, policy=Policy())
