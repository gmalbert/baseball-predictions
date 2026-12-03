"""One pinned, validated decision graph for pages, API and exports."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from typing import TypeVar

import pandas as pd
from pydantic import BaseModel

from src.api.exports import EXPORT_COLUMNS, validate_export
from src.contracts.domain import Decision, GameSnapshot, Prediction, Quote
from src.pipelines.releases import Release

T = TypeVar("T", bound=BaseModel)


def contract_table(records: list[BaseModel], id_field: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "record_id": getattr(record, id_field),
                "game_id": getattr(record, "game_id"),
                "payload": record.model_dump_json(),
            }
            for record in records
        ],
        columns=["record_id", "game_id", "payload"],
    )


def _records(release: Release, table: str, model: type[T], id_field: str) -> list[T]:
    frame = release.read_table(table)
    records = []
    seen = set()
    for row in frame.to_dict("records"):
        record = model.model_validate_json(row["payload"])
        ident = getattr(record, id_field)
        if (
            ident in seen
            or row["record_id"] != ident
            or row["game_id"] != getattr(record, "game_id")
        ):
            raise ValueError(f"Invalid or repeated contract identity in {table}")
        seen.add(ident)
        records.append(record)
    return records


def validate_contract_graph(
    games: pd.DataFrame,
    snapshots: list[GameSnapshot],
    predictions: list[Prediction],
    quotes: list[Quote],
    decisions: list[Decision],
    *,
    cutoff: datetime | None = None,
) -> None:
    """Validate before activation and again on read, without recomputing policy."""
    if "game_id" not in games:
        raise ValueError("Schedule needs game identities")
    game_ids = set(games.game_id.astype(str))
    if games.game_id.isna().any() or games.game_id.astype(str).duplicated().any():
        raise ValueError("Invalid schedule identities")
    if cutoff is not None and cutoff.utcoffset() is None:
        raise ValueError("Release cutoff must be timezone aware")
    for records, id_field, time_field in (
        (snapshots, "snapshot_id", "as_of_time"),
        (predictions, "prediction_id", "predicted_at"),
        (quotes, "quote_id", "observed_at"),
        (decisions, "decision_id", "decided_at"),
    ):
        identifiers = [getattr(record, id_field) for record in records]
        if len(set(identifiers)) != len(identifiers) or any(
            not str(ident).strip() for ident in identifiers
        ):
            raise ValueError(f"Invalid or repeated {id_field}")
        for record in records:
            if record.game_id not in game_ids:
                raise ValueError("Contract references an unscheduled game")
            if cutoff is not None and getattr(record, time_field) > cutoff:
                raise ValueError("Contract is from after the release cutoff")
    snapshot_by_id = {row.snapshot_id: row for row in snapshots}
    prediction_by_id = {row.prediction_id: row for row in predictions}
    quote_by_id = {row.quote_id: row for row in quotes}
    for prediction in predictions:
        snapshot = snapshot_by_id.get(prediction.snapshot_id)
        if snapshot is None or snapshot.game_id != prediction.game_id:
            raise ValueError("Prediction snapshot is unavailable or mismatched")
        if prediction.predicted_at < snapshot.as_of_time:
            raise ValueError("Prediction is not derived from an available scheduled snapshot")
        if prediction.feature_row_hash != snapshot.row_hash:
            raise ValueError("Prediction feature hash differs from its snapshot")
    for decision in decisions:
        prediction = prediction_by_id.get(decision.prediction_id)
        quote = quote_by_id.get(decision.quote_id)
        if prediction is None or quote is None:
            raise ValueError("Decision references an unavailable prediction or quote")
        grain = (
            prediction.game_id,
            prediction.market_id,
            prediction.selection,
            prediction.point,
            prediction.participant_id,
            prediction.ruleset_id,
        )
        quote_grain = (
            quote.game_id,
            quote.market_id,
            quote.selection,
            quote.point,
            quote.participant_id,
            quote.ruleset_id,
        )
        if grain != quote_grain or grain[:3] != (
            decision.game_id,
            decision.market_id,
            decision.selection,
        ):
            raise ValueError("Decision/quote/prediction contract mismatch")
        if decision.fair_probability != prediction.probability:
            raise ValueError("Decision probability differs from its published prediction")
        price, push, probability = (
            float(quote.price_decimal),
            prediction.push_probability,
            prediction.probability,
        )
        break_even = (1 - push) / price
        expected = (price - 1) * probability - (1 - probability - push)
        if not all(
            math.isclose(actual, required, rel_tol=1e-9, abs_tol=1e-10)
            for actual, required in (
                (decision.break_even_probability, break_even),
                (decision.edge, probability - break_even),
                (decision.expected_value, expected),
            )
        ):
            raise ValueError("Decision economics differ from its exact prediction/quote")
        if decision.action not in {"bet", "abstain"}:
            raise ValueError("Unsupported decision action")
        if decision.action == "abstain" and decision.recommended_stake != 0:
            raise ValueError("Passed decisions cannot recommend a stake")
        if decision.action == "bet":
            snapshot = snapshot_by_id[prediction.snapshot_id]
            if (
                decision.recommended_stake <= 0
                or decision.reason_codes
                or prediction.predicted_at > decision.decided_at
                or quote.observed_at > decision.decided_at
                or quote.is_suspended
                or not quote.is_actionable
                or snapshot.quality_status != "passed"
            ):
                raise ValueError("Executable decision has unavailable inputs or exclusion reasons")


class DecisionView:
    def __init__(self, release: Release) -> None:
        self.release = release
        self.games = release.read_table("games.parquet")
        self.predictions = _records(release, "predictions.parquet", Prediction, "prediction_id")
        self.quotes = _records(release, "quotes.parquet", Quote, "quote_id")
        self.decisions = _records(release, "decisions.parquet", Decision, "decision_id")
        self.snapshots = _records(release, "snapshots.parquet", GameSnapshot, "snapshot_id")
        self.prediction_by_id = {row.prediction_id: row for row in self.predictions}
        self.quote_by_id = {row.quote_id: row for row in self.quotes}
        self.snapshot_by_id = {row.snapshot_id: row for row in self.snapshots}
        self.validate_graph()

    @property
    def target_date(self) -> str:
        return str(self.release.metadata["target_date"])

    def validate_graph(self) -> None:
        published_at = self.release.metadata.get("as_of_time")
        validate_contract_graph(
            self.games,
            self.snapshots,
            self.predictions,
            self.quotes,
            self.decisions,
            cutoff=datetime.fromisoformat(published_at) if published_at else None,
        )

    def export_frame(self) -> pd.DataFrame:
        rows = []
        for decision in self.decisions:
            p = self.prediction_by_id[decision.prediction_id]
            q = self.quote_by_id[decision.quote_id]
            snapshot = self.snapshot_by_id[p.snapshot_id]
            rows.append(
                {
                    "prediction_id": p.prediction_id,
                    "quote_id": q.quote_id,
                    "decision_id": decision.decision_id,
                    "game_id": decision.game_id,
                    "game_date": self.target_date,
                    "market_id": decision.market_id,
                    "selection": decision.selection.value,
                    "bookmaker_id": q.bookmaker_id,
                    "point": q.point,
                    "participant_id": q.participant_id,
                    "ruleset_id": q.ruleset_id,
                    "price_decimal": float(q.price_decimal),
                    "price_american": q.price_american,
                    "quote_time": q.observed_at.isoformat(),
                    "probability": p.probability,
                    "push_probability": p.push_probability,
                    "probability_low": p.probability_low,
                    "probability_high": p.probability_high,
                    "break_even_probability": decision.break_even_probability,
                    "edge": decision.edge,
                    "expected_value": decision.expected_value,
                    "recommended_stake": float(decision.recommended_stake),
                    "action": decision.action,
                    "reason_codes": ", ".join(decision.reason_codes),
                    "snapshot_id": p.snapshot_id,
                    "model_run_id": p.model_run_id,
                    "policy_version": decision.policy_version,
                    "quality_status": snapshot.quality_status,
                }
            )
        return validate_export(pd.DataFrame(rows, columns=EXPORT_COLUMNS))

    def opportunities(self, *, as_of: datetime, max_quote_age_seconds: int = 180) -> pd.DataFrame:
        if as_of.tzinfo is None:
            raise ValueError("Read-view time must be timezone aware")
        frame = self.export_frame()
        ages, current, statuses = [], [], []
        for decision in self.decisions:
            q = self.quote_by_id[decision.quote_id]
            age = (as_of - q.observed_at).total_seconds()
            eligible = (
                decision.action == "bet"
                and 0 <= age <= max_quote_age_seconds
                and not q.is_suspended
                and q.is_actionable
                and decision.decided_at <= as_of
            )
            ages.append(age)
            current.append(eligible)
            statuses.append(
                "Eligible"
                if eligible
                else "Future quote"
                if age < 0
                else "Stale quote"
                if age > max_quote_age_seconds
                else "Passed"
            )
        frame["quote_age_seconds"] = ages
        frame["currently_actionable"] = current
        frame["current_status"] = statuses
        return frame

    def receipt(self, decision_id: str) -> dict:
        d = next((row for row in self.decisions if row.decision_id == decision_id), None)
        if d is None:
            raise KeyError(decision_id)
        p = self.prediction_by_id[d.prediction_id]
        q = self.quote_by_id[d.quote_id]
        snapshot = self.snapshot_by_id[p.snapshot_id]
        payload = {
            "format_version": 1,
            "release_id": self.release.release_id,
            "release_content_sha256": self.release.manifest["content_sha256"],
            "decision": d.model_dump(mode="json"),
            "prediction": p.model_dump(mode="json"),
            "quote": q.model_dump(mode="json"),
            "snapshot": snapshot.model_dump(mode="json"),
        }
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        return {**payload, "receipt_sha256": hashlib.sha256(encoded).hexdigest()}
