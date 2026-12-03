"""Chronological out-of-fold probability calibration and diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss


class BetaCalibrator:
    def __init__(self) -> None:
        self.model = LogisticRegression(C=1_000, max_iter=2_000)

    def fit(self, probabilities: np.ndarray, targets: np.ndarray) -> BetaCalibrator:
        clipped = np.clip(np.asarray(probabilities), 1e-6, 1 - 1e-6)
        design = np.column_stack([np.log(clipped), -np.log1p(-clipped)])
        self.model.fit(design, targets)
        return self

    def predict(self, probabilities: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(probabilities), 1e-6, 1 - 1e-6)
        design = np.column_stack([np.log(clipped), -np.log1p(-clipped)])
        return self.model.predict_proba(design)[:, 1]


class TemperatureCalibrator:
    def __init__(self) -> None:
        self.temperature = 1.0

    def fit(self, probabilities: np.ndarray, targets: np.ndarray) -> TemperatureCalibrator:
        clipped = np.clip(np.asarray(probabilities), 1e-6, 1 - 1e-6)
        logits = np.log(clipped / (1 - clipped))
        y = np.asarray(targets)
        result = minimize(
            lambda x: log_loss(y, expit(logits / np.exp(x[0])), labels=[0, 1]),
            x0=np.array([0.0]),
            method="L-BFGS-B",
            bounds=[(-5, 5)],
        )
        if not result.success or not np.isfinite(result.fun):
            raise ValueError("Temperature calibration fit failed")
        self.temperature = float(np.exp(result.x[0]))
        return self

    def predict(self, probabilities: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(probabilities), 1e-6, 1 - 1e-6)
        logits = np.log(clipped / (1 - clipped))
        return expit(logits / self.temperature)


@dataclass(frozen=True)
class CalibrationCandidate:
    name: str
    calibrator: object
    brier: float
    log_loss: float


class IdentityCalibrator:
    """Unmodified probabilities are always a candidate on the selection window."""

    def predict(self, probabilities: np.ndarray) -> np.ndarray:
        return np.asarray(probabilities, dtype=float).copy()


def _validate_sample(
    probabilities: np.ndarray, targets: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    p, y = np.asarray(probabilities, dtype=float), np.asarray(targets)
    if (
        p.ndim != 1
        or y.ndim != 1
        or len(p) != len(y)
        or len(p) == 0
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Calibration requires finite probabilities and binary aligned targets")
    return p, y.astype(int)


def fit_calibration_candidates(
    probabilities: np.ndarray,
    targets: np.ndarray,
    *,
    selection_probabilities: np.ndarray,
    selection_targets: np.ndarray,
) -> list[CalibrationCandidate]:
    """Fit on one period, rank on a later independent selection period.

    The training workflow enforces chronology/date groups. Callers outside
    it must enforce those roles themselves; array values cannot prove time.
    Reported candidate metrics refer only to the selection sample.
    """
    probabilities, targets = _validate_sample(probabilities, targets)
    p_select, y_select = _validate_sample(selection_probabilities, selection_targets)
    if len(np.unique(targets)) != 2:
        raise ValueError("Calibration fit requires both target classes")
    candidates: list[tuple[str, object]] = [("identity", IdentityCalibrator())]
    platt = LogisticRegression(C=1_000, max_iter=2_000).fit(probabilities.reshape(-1, 1), targets)
    candidates.append(("platt", platt))
    candidates.append(("beta", BetaCalibrator().fit(probabilities, targets)))
    candidates.append(
        ("isotonic", IsotonicRegression(out_of_bounds="clip").fit(probabilities, targets))
    )
    candidates.append(("temperature", TemperatureCalibrator().fit(probabilities, targets)))
    results = []
    for name, calibrator in candidates:
        if name == "platt":
            calibrated = calibrator.predict_proba(p_select.reshape(-1, 1))[:, 1]
        else:
            calibrated = calibrator.predict(p_select)
        results.append(
            CalibrationCandidate(
                name=name,
                calibrator=calibrator,
                brier=float(brier_score_loss(y_select, calibrated)),
                log_loss=float(log_loss(y_select, calibrated, labels=[0, 1])),
            )
        )
    return sorted(results, key=lambda candidate: (candidate.log_loss, candidate.brier))
