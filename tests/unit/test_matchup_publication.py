from datetime import timedelta

import numpy as np
import pytest
from test_gold_publisher import GAMES, NOW, _observations

from src.features.snapshots import build_game_snapshot_rows
from src.models.game_simulator import GameRoster, GameRules, PitcherStint
from src.models.plate_appearance import PaOutcome
from src.pipelines.gold_publisher import MatchupForecastInput, publish_gold_artifacts
from src.pipelines.releases import current_release


class PlayerModel:
    def __init__(self, home_hr):
        self.home_hr = home_hr

    def outcome_probabilities(self, batter_id, pitcher_id, state):
        values = np.zeros(8)
        hr = self.home_hr if batter_id.startswith("h") else 0.01
        values[list(PaOutcome).index(PaOutcome.HOME_RUN)] = hr
        values[list(PaOutcome).index(PaOutcome.OUT)] = 1 - hr
        return values


def inputs(home_hr=0.2):
    snapshot = build_game_snapshot_rows(GAMES, _observations(), as_of=NOW)[0]
    return MatchupForecastInput(
        model=PlayerModel(home_hr),
        roster=GameRoster(
            tuple(f"a{i}" for i in range(9)),
            tuple(f"h{i}" for i in range(9)),
            (PitcherStint("asp"),),
            (PitcherStint("hsp"),),
        ),
        rules=GameRules(),
        model_run_id="pa-test",
        snapshot_id=snapshot.snapshot_id,
        feature_row_hash=snapshot.row_hash,
        feature_max_available_at=NOW - timedelta(minutes=1),
        model_training_end=NOW - timedelta(days=1),
    )


def test_real_identity_inputs_change_forecast_and_preserve_final_market_mass(tmp_path):
    probabilities = []
    for hr in (0.02, 0.2):
        publish_gold_artifacts(
            games=GAMES,
            observations=_observations(),
            gold_root=tmp_path,
            as_of=NOW,
            model_inputs={"g1": inputs(hr)},
            n_simulations=150,
        )
        row = current_release(tmp_path).read_table("game_distributions.parquet").iloc[0]
        assert row["model_run_id"] == "pa-test"
        assert row["snapshot_id"] == inputs().snapshot_id
        assert bool(row["research_only"])
        assert row["status"] == "research"
        assert row.home_moneyline + row.away_moneyline == pytest.approx(1)
        assert row.tie_probability == 0
        assert (
            row.over_probability_9 + row.under_probability_9 + row.push_probability_9
            == pytest.approx(1)
        )
        probabilities.append(row.home_moneyline)
    assert probabilities[1] > probabilities[0] + 0.2


def test_future_forecast_input_does_not_activate_a_release(tmp_path):
    from dataclasses import replace

    forecast = replace(inputs(), feature_max_available_at=NOW + timedelta(seconds=1))
    with pytest.raises(ValueError, match="Future"):
        publish_gold_artifacts(
            games=GAMES,
            observations=_observations(),
            gold_root=tmp_path,
            as_of=NOW,
            model_inputs={"g1": forecast},
            n_simulations=1,
        )
    assert not (tmp_path / "current.json").exists()


def test_forecast_cannot_claim_a_different_snapshot(tmp_path):
    from dataclasses import replace

    forecast = replace(inputs(), snapshot_id="unrelated")
    with pytest.raises(ValueError, match="snapshot identity"):
        publish_gold_artifacts(
            games=GAMES,
            observations=_observations(),
            gold_root=tmp_path,
            as_of=NOW,
            model_inputs={"g1": forecast},
            n_simulations=1,
        )
    assert not (tmp_path / "current.json").exists()
