"""Point-in-time evaluation gates and exact posted-total targets."""

from __future__ import annotations

import numpy as np
import pandas as pd


def validate_evaluated_decisions(frame: pd.DataFrame) -> None:
    required = {
        "decision_id",
        "game_id",
        "market_id",
        "selection",
        "point",
        "ruleset_id",
        "quote_id",
        "price_decimal",
        "quote_observed_at",
        "decided_at",
        "feature_max_available_at",
        "model_training_end",
        "feature_lineage_verified",
    }
    if missing := required - set(frame):
        raise ValueError(f"Evaluation lacks provenance: {sorted(missing)}")
    if frame.decision_id.isna().any() or frame.decision_id.duplicated().any():
        raise ValueError("Repeated or missing decision ID")
    for name in ("quote_id", "game_id", "market_id", "selection", "ruleset_id"):
        if frame[name].isna().any() or frame[name].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing {name}")
    prices = pd.to_numeric(frame.price_decimal, errors="raise")
    if not np.isfinite(prices).all() or (prices <= 1).any():
        raise ValueError("Invalid executable price")
    times = {}
    for name in (
        "quote_observed_at",
        "decided_at",
        "feature_max_available_at",
        "model_training_end",
    ):
        if any(pd.isna(value) or pd.Timestamp(value).tzinfo is None for value in frame[name]):
            raise ValueError(f"Missing or naive evaluation timestamp: {name}")
        times[name] = pd.to_datetime(frame[name], utc=True)
    for name in ("quote_observed_at", "feature_max_available_at"):
        if (times[name] > times["decided_at"]).any():
            raise ValueError(f"Future information: {name}")
    if (times["model_training_end"] >= times["decided_at"]).any():
        raise ValueError("Future model information")
    if not frame.feature_lineage_verified.eq(True).all():
        raise ValueError("Per-feature lineage has not been verified")
    # A repeated target may be valid at a different snapshot; its policy
    # exposure and timing must be evaluated from the distinct decision IDs.


def posted_total_targets(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep pushes separate; missing posted lines never become expected-run labels."""
    required = {"total_runs", "total_line", "quote_observed_at", "decided_at"}
    if missing := required - set(frame):
        raise KeyError(f"Missing posted-total fields: {sorted(missing)}")
    result = frame.copy()
    for name in ("quote_observed_at", "decided_at"):
        if any(pd.isna(v) or pd.Timestamp(v).tzinfo is None for v in result[name]):
            raise ValueError("Posted-total timestamps must be timezone aware")
    if (
        pd.to_datetime(result.quote_observed_at, utc=True)
        > pd.to_datetime(result.decided_at, utc=True)
    ).any():
        raise ValueError("Future posted total")
    totals = pd.to_numeric(result.total_runs, errors="raise")
    lines = pd.to_numeric(result.total_line, errors="raise")
    valid = np.isfinite(totals) & np.isfinite(lines) & (totals >= 0) & (lines >= 0)
    pushes = valid & np.isclose(totals, lines, rtol=0, atol=1e-10)
    result["total_result"] = np.where(
        ~valid,
        "unavailable",
        np.where(pushes, "push", np.where(totals > lines, "over", "under")),
    )
    result["went_over"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
    settled = valid & ~pushes
    result.loc[settled, "went_over"] = (totals[settled] > lines[settled]).astype(int)
    result["total_target_basis"] = "posted_full_game_line"
    return result
