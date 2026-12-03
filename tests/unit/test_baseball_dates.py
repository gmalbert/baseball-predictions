from datetime import UTC, date, datetime

import pytest

from src.ui.components import baseball_date, freshness_label, local_time


@pytest.mark.parametrize(
    "instant, expected",
    [
        (datetime(2026, 8, 11, 1, tzinfo=UTC), date(2026, 8, 10)),
        (datetime(2026, 1, 11, 4, tzinfo=UTC), date(2026, 1, 10)),
        (datetime(2026, 3, 8, 7, tzinfo=UTC), date(2026, 3, 8)),
    ],
)
def test_baseball_day_uses_local_calendar_at_midnight_and_dst(instant, expected):
    assert baseball_date(instant) == expected


def test_dst_labels_follow_zone_rules_and_naive_input_is_rejected():
    assert local_time(datetime(2026, 3, 8, 6, 30, tzinfo=UTC)).endswith("01:30 AM EST")
    assert local_time(datetime(2026, 3, 8, 7, 30, tzinfo=UTC)).endswith("03:30 AM EDT")
    with pytest.raises(ValueError, match="timezone aware"):
        baseball_date(datetime(2026, 8, 10))


def test_nonfinite_and_future_observation_age_is_never_fresh():
    for value in (None, float("nan"), float("inf"), -1):
        label, color = freshness_label(value)
        assert color == "red" and label != "Fresh"
