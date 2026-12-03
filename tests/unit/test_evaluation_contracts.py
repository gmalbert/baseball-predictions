import pandas as pd
import pytest

from src.evaluation.contracts import posted_total_targets, validate_evaluated_decisions


def test_posted_targets_preserve_pushes_and_do_not_substitute_expected_runs():
    frame = pd.DataFrame(
        {
            "total_runs": [9, 8, 10, 9],
            "total_line": [9, 9, 9, None],
            "exp_total": [7] * 4,
            "quote_observed_at": ["2026-04-03T15:00Z"] * 4,
            "decided_at": ["2026-04-03T16:00Z"] * 4,
        }
    )
    targets = posted_total_targets(frame)
    assert targets.total_result.tolist() == ["push", "under", "over", "unavailable"]
    assert targets.went_over.iloc[1] == 0
    assert targets.went_over.iloc[2] == 1
    assert pd.isna(targets.went_over.iloc[0]) and pd.isna(targets.went_over.iloc[3])
    frame.loc[0, "quote_observed_at"] = "2026-04-03T17:00Z"
    with pytest.raises(ValueError, match="Future"):
        posted_total_targets(frame)


def decision():
    return pd.DataFrame(
        [
            {
                "decision_id": "d1",
                "game_id": "g1",
                "market_id": "total_full_game",
                "selection": "over",
                "point": 9,
                "ruleset_id": "full_game",
                "quote_id": "q1",
                "price_decimal": 1.91,
                "quote_observed_at": "2026-04-03T15:00Z",
                "decided_at": "2026-04-03T16:00Z",
                "feature_max_available_at": "2026-04-03T14:00Z",
                "model_training_end": "2026-04-02T16:00Z",
                "feature_lineage_verified": True,
            }
        ]
    )


def test_gate_requires_real_provenance_not_just_nonnull_prices():
    valid = decision()
    validate_evaluated_decisions(valid)
    with pytest.raises(ValueError, match="Repeated"):
        validate_evaluated_decisions(pd.concat([valid, valid]))
    for field, value in [
        ("feature_max_available_at", "2026-04-03T17:00Z"),
        ("model_training_end", "2026-04-03T16:00Z"),
        ("feature_lineage_verified", False),
        ("price_decimal", float("nan")),
    ]:
        bad = valid.copy()
        bad.loc[0, field] = value
        with pytest.raises(ValueError):
            validate_evaluated_decisions(bad)
