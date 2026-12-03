"""Release fixtures shared by browserless UI and service journeys."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pandas as pd
import pytest

from src.api.decision_view import contract_table
from src.contracts.domain import GameSnapshot, Prediction, Quote, Selection
from src.decisions.policy import Policy, evaluate
from src.pipelines.releases import publish_release
from src.ui.components import baseball_date


@pytest.fixture
def decision_release_factory():
    def build(root, *, now=None):
        now = now or datetime.now(UTC)
        snapshot = GameSnapshot(
            snapshot_id="s",
            game_id="g",
            as_of_time=now - timedelta(minutes=1),
            snapshot_type="confirmed_lineup",
            feature_set_version="fixture_v1",
            features={},
            source_watermarks={},
            row_hash="h",
        )
        predictions = [
            Prediction(
                prediction_id=ident,
                game_id="g",
                snapshot_id="s",
                model_run_id="fixture_model",
                market_id="moneyline_full_game",
                selection=selection,
                probability=probability,
                probability_raw=probability,
                probability_low=probability - 0.04,
                probability_high=probability + 0.04,
                predicted_at=now,
                feature_row_hash="h",
            )
            for ident, selection, probability in (
                ("p_away", Selection.AWAY, 0.62),
                ("p_home", Selection.HOME, 0.38),
            )
        ]
        quotes = [
            Quote(
                quote_id=ident,
                game_id="g",
                bookmaker_id=book,
                market_id="moneyline_full_game",
                selection=selection,
                price_decimal=Decimal(price),
                observed_at=now - timedelta(seconds=age),
            )
            for ident, book, selection, price, age in (
                ("q_alpha", "Alpha", Selection.AWAY, "2.1", 0),
                ("q_beta", "Beta", Selection.AWAY, "2.0", 0),
                ("q_pass", "Beta", Selection.HOME, "1.8", 0),
                ("q_stale", "Alpha", Selection.AWAY, "2.2", 600),
            )
        ]
        by_selection = {p.selection: p for p in predictions}
        decisions = [
            evaluate(
                by_selection[q.selection],
                q,
                bankroll=Decimal("1000"),
                decided_at=now,
                policy=Policy(),
            )
            for q in quotes
        ]
        return publish_release(
            root,
            {
                "games.parquet": pd.DataFrame(
                    [{"game_id": "g", "home_team_id": "H", "away_team_id": "A"}]
                ),
                "snapshots.parquet": contract_table([snapshot], "snapshot_id"),
                "predictions.parquet": contract_table(predictions, "prediction_id"),
                "quotes.parquet": contract_table(quotes, "quote_id"),
                "decisions.parquet": contract_table(decisions, "decision_id"),
                "game_distributions.parquet": pd.DataFrame([{"game_id": "g", "status": "fixture"}]),
            },
            metadata={"target_date": baseball_date(now).isoformat(), "as_of_time": now.isoformat()},
        )

    return build
