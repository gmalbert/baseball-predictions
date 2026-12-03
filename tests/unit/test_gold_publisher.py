"""Tests for the gold artifact publisher."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from src.contracts.domain import Decision, Prediction, Quote, Selection
from src.decisions.policy import Policy, evaluate
from src.features.snapshots import build_game_snapshot_rows
from src.pipelines.gold_publisher import publish_gold_artifacts
from src.pipelines.releases import current_release


def read_gold(root: Path, name: str) -> pd.DataFrame:
    return current_release(root).read_table(name)


NOW = datetime(2026, 8, 10, 16, tzinfo=UTC)

GAMES = pd.DataFrame(
    [
        {
            "game_id": "g1",
            "home_team_id": "H",
            "away_team_id": "A",
            "scheduled_start_utc": "2026-08-10T23:00:00Z",
        }
    ]
)


def _lineup() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "game_id": "g1",
                "team_id": "H",
                "player_id": "p1",
                "batting_order": 1,
                "defensive_position": "3B",
                "lineup_status": "confirmed",
                "observed_at": "2026-08-10T15:00:00Z",
                "projected_pa": 4.5,
                "talent_mean": 0.30,
                "talent_sd": 0.04,
                "availability_probability": 1.0,
            }
        ]
    )


def _pitcher() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "game_id": "g1",
                "team_id": "H",
                "player_id": "sp1",
                "event_time": "2026-08-08T23:00:00Z",
                "observed_at": "2026-08-09T03:00:00Z",
                "pitches": 98,
                "outs_recorded": 18,
                "role": "starter",
            },
            {
                "game_id": "g1",
                "team_id": "H",
                "player_id": "rp1",
                "event_time": "2026-08-09T23:00:00Z",
                "observed_at": "2026-08-10T03:00:00Z",
                "pitches": 22,
                "outs_recorded": 3,
                "role": "reliever",
            },
        ]
    )


def _reliever() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "game_id": "g1",
                "team_id": "H",
                "player_id": "rp1",
                "observed_at": "2026-08-10T03:00:00Z",
                "pitches_last_3d": 22,
                "consecutive_days": 1,
                "quality": 0.6,
                "leverage_weight": 1.0,
            }
        ]
    )


def _observations() -> dict[str, pd.DataFrame]:
    return {
        "lineup_snapshot": _lineup(),
        "pitcher_pitch": _pitcher(),
        "reliever_usage": _reliever(),
    }


def _prediction() -> Prediction:
    snapshot = build_game_snapshot_rows(GAMES, _observations(), as_of=NOW)[0]
    return Prediction(
        prediction_id="pred-1",
        snapshot_id=snapshot.snapshot_id,
        game_id="g1",
        model_run_id="m1",
        market_id="moneyline_full_game",
        selection=Selection.AWAY,
        probability_raw=0.62,
        probability=0.62,
        probability_low=0.58,
        probability_high=0.66,
        predicted_at=NOW,
        feature_row_hash=snapshot.row_hash,
    )


def _quote() -> Quote:
    return Quote(
        quote_id="q1",
        game_id="g1",
        bookmaker_id="book",
        market_id="moneyline_full_game",
        selection=Selection.AWAY,
        price_decimal=Decimal("1.91"),
        observed_at=NOW,
    )


def _decision() -> Decision:
    return evaluate(
        _prediction(), _quote(), bankroll=Decimal("1000"), decided_at=NOW, policy=Policy(min_ev=1.0)
    )


def test_publish_writes_all_four_artifacts(tmp_path: Path) -> None:
    result = publish_gold_artifacts(
        games=GAMES,
        observations=_observations(),
        gold_root=tmp_path,
        as_of=NOW,
    )
    assert result.status == "published"
    assert result.distributions == 1
    release = current_release(tmp_path)
    assert result.release_id == release.release_id
    release.verify()
    assert len(release.manifest["files"]) == 9

    distributions = read_gold(tmp_path, "game_distributions.parquet")
    assert len(distributions) == 1
    row = distributions.iloc[0]
    # Missing matchup inputs no longer fabricate league-average forecasts.
    assert row["status"] == "blocked"
    assert row["reason_codes"] == "missing_matchup_model"
    assert bool(row["research_only"])
    assert "home_moneyline" not in distributions

    bullpen = read_gold(tmp_path, "bullpen_availability.parquet")
    assert not bullpen.empty
    assert "team_id" in bullpen

    lineups = read_gold(tmp_path, "lineup_scenarios.parquet")
    assert len(lineups) == 1
    assert lineups.iloc[0]["lineup_status"] == "confirmed"


def test_publish_eligibility_includes_abstention_reasons(tmp_path: Path) -> None:
    result = publish_gold_artifacts(
        games=GAMES,
        observations=_observations(),
        gold_root=tmp_path,
        as_of=NOW,
        predictions=[_prediction()],
        quotes=[_quote()],
        decisions=[_decision()],
    )
    assert result.eligibility == 1
    eligibility = read_gold(tmp_path, "eligibility.parquet")
    assert bool(eligibility.iloc[0]["eligible"]) is False
    assert "ev_below_minimum" in eligibility.iloc[0]["reason_codes"]


def test_publish_blocks_on_no_games(tmp_path: Path) -> None:
    result = publish_gold_artifacts(
        games=pd.DataFrame(columns=["game_id", "home_team_id", "away_team_id"]),
        observations=_observations(),
        gold_root=tmp_path,
        as_of=NOW,
    )
    assert result.status == "blocked"
    assert result.reason == "no_games"


def test_publish_fails_closed_on_missing_observations(tmp_path: Path) -> None:
    with pytest.raises(KeyError, match="pitcher_pitch"):
        publish_gold_artifacts(
            games=GAMES,
            observations={"lineup_snapshot": _lineup(), "reliever_usage": _reliever()},
            gold_root=tmp_path,
            as_of=NOW,
        )


def test_publish_is_deterministic(tmp_path: Path) -> None:
    first = publish_gold_artifacts(
        games=GAMES, observations=_observations(), gold_root=tmp_path / "a", as_of=NOW
    )
    second = publish_gold_artifacts(
        games=GAMES, observations=_observations(), gold_root=tmp_path / "b", as_of=NOW
    )
    assert first.status == second.status == "published"
    a = read_gold(tmp_path / "a", "game_distributions.parquet")
    b = read_gold(tmp_path / "b", "game_distributions.parquet")
    pd.testing.assert_frame_equal(a, b)


def test_publish_writes_run_manifest(tmp_path: Path) -> None:
    result = publish_gold_artifacts(
        games=GAMES,
        observations=_observations(),
        gold_root=tmp_path,
        as_of=NOW,
    )
    assert result.status == "published"
    manifest = current_release(tmp_path).metadata
    assert manifest["status"] == "published"
    assert manifest["target_date"] == "2026-08-10"
    assert manifest["stage"] == "gold_publish"
    assert manifest["games"] == 1
    assert manifest["distributions"] == 1
    assert manifest["bullpen"] >= 1
    assert manifest["lineups"] == 1
    sources = {row["source"] for row in manifest["sources"]}
    assert {
        "lineup_snapshot",
        "bullpen_availability",
        "game_distributions",
        "eligibility",
    } <= sources
    for row in manifest["sources"]:
        assert row["available"] is True or row["rows"] == 0


@pytest.mark.parametrize("invalid", ["snapshot", "economics", "future_quote", "duplicate"])
def test_invalid_contract_graph_preserves_previous_release(tmp_path, invalid):
    first = publish_gold_artifacts(
        games=GAMES, observations=_observations(), gold_root=tmp_path, as_of=NOW
    )
    prediction, quote, decision = _prediction(), _quote(), _decision()
    predictions = [prediction]
    if invalid == "snapshot":
        predictions = [prediction.model_copy(update={"feature_row_hash": "wrong"})]
    elif invalid == "economics":
        decision = decision.model_copy(update={"expected_value": 10.0})
    elif invalid == "future_quote":
        from datetime import timedelta

        quote = quote.model_copy(update={"observed_at": NOW + timedelta(seconds=1)})
    else:
        predictions.append(prediction)
    with pytest.raises(ValueError):
        publish_gold_artifacts(
            games=GAMES,
            observations=_observations(),
            gold_root=tmp_path,
            as_of=NOW,
            predictions=predictions,
            quotes=[quote],
            decisions=[decision],
        )
    assert current_release(tmp_path).release_id == first.release_id


def test_publisher_uses_baseball_day_and_accepts_explicit_schedule_date(tmp_path):
    instant = datetime(2026, 8, 11, 1, tzinfo=UTC)
    publish_gold_artifacts(
        games=GAMES, observations=_observations(), gold_root=tmp_path, as_of=instant
    )
    assert current_release(tmp_path).metadata["target_date"] == "2026-08-10"
    publish_gold_artifacts(
        games=GAMES,
        observations=_observations(),
        gold_root=tmp_path,
        as_of=instant,
        target_date=date(2026, 8, 11),
    )
    assert current_release(tmp_path).metadata["target_date"] == "2026-08-11"


def test_snapshot_identity_changes_when_same_cutoff_content_is_corrected():
    original = build_game_snapshot_rows(GAMES, _observations(), as_of=NOW)[0]
    observations = _observations()
    observations["lineup_snapshot"]["talent_mean"] = 0.45
    revised = build_game_snapshot_rows(GAMES, observations, as_of=NOW)[0]
    assert original.features != revised.features
    assert original.row_hash != revised.row_hash
    assert original.snapshot_id != revised.snapshot_id
    assert build_game_snapshot_rows(GAMES, _observations(), as_of=NOW)[0] == original
