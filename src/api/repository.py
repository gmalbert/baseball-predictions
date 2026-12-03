"""Read-only API facade over the same pinned decision view used by pages."""

from __future__ import annotations

from datetime import UTC, date, datetime

from src.api.decision_view import DecisionView


class ReleaseRepository:
    def __init__(self, view: DecisionView, *, as_of: datetime | None = None) -> None:
        self.view = view
        self.as_of = as_of or datetime.now(UTC)

    def _matches(self, target_date: date) -> bool:
        return target_date.isoformat() == self.view.target_date

    def schedule(self, target_date: date) -> list[dict]:
        return self.view.games.to_dict("records") if self._matches(target_date) else []

    def snapshots(self, target_date: date) -> list[dict]:
        return (
            [row.model_dump(mode="json") for row in self.view.snapshots]
            if self._matches(target_date)
            else []
        )

    def predictions(self, target_date: date) -> list[dict]:
        return (
            [row.model_dump(mode="json") for row in self.view.predictions]
            if self._matches(target_date)
            else []
        )

    def decisions(self, target_date: date) -> list[dict]:
        return (
            [row.model_dump(mode="json") for row in self.view.decisions]
            if self._matches(target_date)
            else []
        )

    def opportunities(self, target_date: date) -> list[dict]:
        if not self._matches(target_date):
            return []
        return self.view.opportunities(as_of=self.as_of).to_dict("records")

    def performance(self) -> list[dict]:
        # No research backtest is implicitly relabeled as an execution ledger.
        return []

    def health(self) -> dict:
        distributions = self.view.release.read_table("game_distributions.parquet")
        statuses = sorted(distributions.status.unique().tolist()) if not distributions.empty else []
        return {
            "release_id": self.view.release.release_id,
            "target_date": self.view.target_date,
            "forecast_states": statuses,
            "performance_status": "execution_ledger_unavailable",
        }
