from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pandas as pd
import pytest

from src.api.decision_view import DecisionView, contract_table
from src.api.repository import ReleaseRepository
from src.api.service import ReadOnlyService
from src.contracts.domain import GameSnapshot, Prediction, Quote, Selection
from src.decisions.policy import Policy, evaluate
from src.pipelines.releases import publish_release

NOW = datetime(2026, 8, 10, 16, tzinfo=UTC)


def fixture_release(root):
    snapshot = GameSnapshot(
        snapshot_id="s",
        game_id="g",
        as_of_time=NOW - timedelta(minutes=1),
        snapshot_type="confirmed_lineup",
        feature_set_version="v1",
        features={"team_form": 0.3},
        source_watermarks={"team_form": NOW - timedelta(days=1)},
        row_hash="h",
    )
    prediction = Prediction(
        prediction_id="p",
        game_id="g",
        snapshot_id="s",
        model_run_id="m",
        market_id="moneyline_full_game",
        selection=Selection.AWAY,
        probability=0.62,
        probability_raw=0.62,
        probability_low=0.58,
        probability_high=0.66,
        predicted_at=NOW,
        feature_row_hash="h",
    )
    quote = Quote(
        quote_id="q",
        game_id="g",
        bookmaker_id="b",
        market_id="moneyline_full_game",
        selection=Selection.AWAY,
        price_decimal=Decimal("2.1"),
        observed_at=NOW,
    )
    decision = evaluate(prediction, quote, bankroll=Decimal(1000), decided_at=NOW, policy=Policy())
    return publish_release(
        root,
        {
            "games.parquet": pd.DataFrame(
                [{"game_id": "g", "home_team_id": "H", "away_team_id": "A"}]
            ),
            "snapshots.parquet": contract_table([snapshot], "snapshot_id"),
            "predictions.parquet": contract_table([prediction], "prediction_id"),
            "quotes.parquet": contract_table([quote], "quote_id"),
            "decisions.parquet": contract_table([decision], "decision_id"),
            "game_distributions.parquet": pd.DataFrame([{"game_id": "g", "status": "fixture"}]),
        },
        metadata={"target_date": NOW.date().isoformat(), "as_of_time": NOW.isoformat()},
    )


def test_page_api_export_and_receipt_share_exact_identity_and_action(tmp_path):
    view = DecisionView(fixture_release(tmp_path))
    exported = view.export_frame().iloc[0]
    displayed = view.opportunities(as_of=NOW).iloc[0]
    api = ReadOnlyService(ReleaseRepository(view, as_of=NOW)).get(
        "opportunities", target_date=NOW.date()
    )["data"][0]
    for field in (
        "game_id",
        "decision_id",
        "prediction_id",
        "selection",
        "point",
        "action",
        "model_run_id",
        "snapshot_id",
    ):
        assert exported[field] == displayed[field] == api[field]
    receipt = view.receipt(exported.decision_id)
    assert receipt["decision"]["decision_id"] == exported.decision_id
    assert receipt["prediction"]["probability"] == exported.probability
    assert len(receipt["receipt_sha256"]) == 64
    assert view.receipt(exported.decision_id) == receipt


def test_current_eligibility_changes_with_age_without_rewriting_published_decision(tmp_path):
    view = DecisionView(fixture_release(tmp_path))
    fresh = view.opportunities(as_of=NOW).iloc[0]
    old = view.opportunities(as_of=NOW + timedelta(minutes=5)).iloc[0]
    assert fresh.currently_actionable
    assert not old.currently_actionable and old.current_status == "Stale quote"
    assert fresh.action == old.action == "bet"
    assert not view.opportunities(as_of=NOW - timedelta(seconds=1)).currently_actionable.iloc[0]


def test_inconsistent_snapshot_hash_is_rejected(tmp_path):
    view = DecisionView(fixture_release(tmp_path))
    view.predictions[0] = view.predictions[0].model_copy(update={"feature_row_hash": "wrong"})
    with pytest.raises(ValueError, match="feature hash"):
        view.validate_graph()
