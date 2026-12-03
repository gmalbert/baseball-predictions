from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss

from src.models.calibration import fit_calibration_candidates
from src.models.training import chronological_partition


def test_candidate_metrics_use_selection_labels_not_fit_labels():
    p = np.linspace(0.05, 0.95, 80)
    y_fit = (p > 0.5).astype(int)
    y_select = 1 - y_fit
    candidates = fit_calibration_candidates(
        p,
        y_fit,
        selection_probabilities=p,
        selection_targets=y_select,
    )
    for candidate in candidates:
        c = candidate.calibrator
        pred = (
            c.predict_proba(p.reshape(-1, 1))[:, 1] if candidate.name == "platt" else c.predict(p)
        )
        assert candidate.log_loss == pytest.approx(log_loss(y_select, pred, labels=[0, 1]))
    assert candidates[0].name == "identity"


def test_chronology_keeps_entire_days_in_separate_roles_with_embargo():
    days = pd.date_range("2024-01-01", periods=180, tz="UTC")
    frame = pd.DataFrame({"date": np.repeat(days, 4)})
    partition = chronological_partition(frame, date_col="date")
    roles = [
        partition.train,
        partition.calibration,
        partition.calibration_selection,
        partition.final_test,
    ]
    dates = [set(frame.loc[index, "date"]) for index in roles]
    for i, left in enumerate(dates):
        for right in dates[i + 1 :]:
            assert left.isdisjoint(right)
    for left, right in zip(dates, dates[1:]):
        assert max(left).to_pydatetime() + timedelta(days=1) < min(right).to_pydatetime()


def test_invalid_samples_and_insufficient_grouped_windows_fail():
    with pytest.raises(ValueError, match="both target"):
        fit_calibration_candidates(
            np.array([0.2, 0.4]),
            np.zeros(2),
            selection_probabilities=np.array([0.3]),
            selection_targets=np.array([1]),
        )
    with pytest.raises(ValueError, match="empty"):
        chronological_partition(pd.DataFrame({"date": ["2024-01-01"] * 100}), date_col="date")
