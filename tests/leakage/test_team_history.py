import pandas as pd
import pytest

from src.features.team_history import point_in_time_team_form


def fixtures():
    games = pd.DataFrame(
        [
            {
                "game_id": "target",
                "home_team_id": "H",
                "away_team_id": "A",
                "decided_at": "2026-04-03T16:00:00Z",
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
            {
                "game_id": "future",
                "team_id": "H",
                "event_time": "2026-04-05T23:00Z",
                "available_at": "2026-04-06T02:00Z",
                "runs_for": 99,
                "runs_against": 0,
            },
        ]
    )
    return games, results


def test_future_result_or_late_revision_cannot_change_earlier_features():
    games, results = fixtures()
    before = point_in_time_team_form(games, results)
    changed = results.copy()
    changed.loc[1:, "runs_for"] = 500
    after = point_in_time_team_form(games, changed)
    pd.testing.assert_frame_equal(before, after)
    assert before.home_history_games.iloc[0] == 1
    assert before.away_history_status.iloc[0] == "fixed_prior_only"
    assert before.home_RS_G.iloc[0] == pytest.approx(50 / 11)


def test_correction_becomes_visible_after_its_actual_availability():
    games, results = fixtures()
    games.loc[0, "decided_at"] = "2026-04-04T16:00Z"
    row = point_in_time_team_form(games, results).iloc[0]
    assert row.home_history_games == 1
    assert row.home_RS_G == pytest.approx(49 / 11)
    assert row.feature_max_available_at == pd.Timestamp("2026-04-04T02:00Z")


def test_naive_missing_and_ambiguous_source_times_fail_closed():
    games, results = fixtures()
    results.loc[0, "available_at"] = "2026-04-02"
    with pytest.raises(ValueError, match="timezone-aware"):
        point_in_time_team_form(games, results)
    games, results = fixtures()
    with pytest.raises(ValueError, match="Ambiguous"):
        point_in_time_team_form(games, pd.concat([results, results.iloc[:1]]))
