from datetime import UTC, datetime
from decimal import Decimal

import pandas as pd
import pytest

from src.contracts.domain import Quote, Selection
from src.features.training_matrix import TEAM_FORM_FEATURES
from src.models.features import build_model_features


def archive():
    games = pd.DataFrame(
        [
            {
                "game_id": "g",
                "home_team_id": "H",
                "away_team_id": "A",
                "decided_at": "2026-04-03T16:00:00Z",
                "temp": 100,
                "full_season_WPct": 0.99,
            }
        ]
    )
    results = pd.DataFrame(
        [
            {
                "game_id": "past",
                "team_id": "H",
                "event_time": "2026-04-01T23:00Z",
                "available_at": "2026-04-02T02:00Z",
                "runs_for": 5,
                "runs_against": 1,
            },
            {
                "game_id": "past",
                "team_id": "H",
                "event_time": "2026-04-01T23:00Z",
                "available_at": "2026-04-04T02:00Z",
                "runs_for": 4,
                "runs_against": 1,
            },
        ]
    )
    outcomes = pd.DataFrame(
        [{"game_id": "g", "home_runs": 4, "away_runs": 5, "completed_at": "2026-04-04T01:00Z"}]
    )
    return games, results, outcomes


def build(games, results, outcomes, **kwargs):
    return build_model_features(
        2026, 2026, games=games, result_facts=results, outcomes=outcomes, **kwargs
    )


def quote(market, selection, point, *, ident="q", observed_at=None):
    return Quote(
        quote_id=ident,
        game_id="g",
        bookmaker_id="book",
        market_id=market,
        selection=selection,
        point=Decimal(str(point)),
        price_decimal=Decimal("1.91"),
        price_american=-110,
        observed_at=observed_at or datetime(2026, 4, 3, 16, tzinfo=UTC),
    )


def test_active_builder_ignores_future_results_context_and_same_season_summaries():
    games, results, outcomes = archive()
    original = build(games, results, outcomes)
    results.loc[1, "runs_for"] = 500
    outcomes.loc[0, "home_runs"] = 50
    games["temp"] = 0
    games["full_season_WPct"] = 0.1
    altered = build(games, results, outcomes)
    columns = TEAM_FORM_FEATURES + [
        "feature_row_hash",
        "feature_lineage",
        "feature_max_available_at",
    ]
    pd.testing.assert_frame_equal(original[columns], altered[columns])
    assert "temp" not in original and "full_season_WPct" not in original
    assert original.home_win.iloc[0] == 0 and altered.home_win.iloc[0] == 1
    assert original.went_over.isna().all() and original.home_cover.isna().all()
    assert original.over_price.isna().all()


def test_real_posted_points_control_targets_and_integer_totals_preserve_pushes():
    games, results, outcomes = archive()
    frame = build(
        games,
        results,
        outcomes,
        quotes=[
            quote("total_full_game", Selection.OVER, 9),
            quote("run_line_full_game", Selection.HOME, 1.5, ident="q_run"),
        ],
    )
    row = frame.iloc[0]
    assert row.total_result == "push" and pd.isna(row.went_over)
    assert row.home_cover == 1 and row.home_point == 1.5
    assert row.over_price == -110 and row.total_line == 9
    assert row.total_quote_id == "q"
    frame = build(games, results, outcomes, quotes=[quote("total_full_game", Selection.OVER, 8.5)])
    assert frame.went_over.iloc[0] == 1


@pytest.mark.parametrize(
    "observed_at",
    [
        datetime(2026, 4, 3, 16, 1, tzinfo=UTC),
        datetime(2026, 4, 3, 15, tzinfo=UTC),
    ],
)
def test_future_and_stale_posted_lines_do_not_create_targets(observed_at):
    frame = build(
        *archive(), quotes=[quote("total_full_game", Selection.OVER, 8.5, observed_at=observed_at)]
    )
    assert frame.went_over.isna().all() and frame.total_quote_id.isna().all()


def test_missing_archive_never_falls_back_to_full_season_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.models.features.load_gameinfo", lambda *args: pytest.fail("Hindsight loader called")
    )
    with pytest.raises(FileNotFoundError, match="Point-in-time archives"):
        build_model_features(2026, 2026, archive_root=tmp_path)


def test_invalid_runs_in_result_history_fail_closed():
    games, results, outcomes = archive()
    results.loc[0, "runs_for"] = float("inf")
    with pytest.raises(ValueError, match="finite nonnegative integers"):
        build(games, results, outcomes)
