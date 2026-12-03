"""Publish gold artifacts consumed by the Phase 3 product pages.

``publish_gold_artifacts`` is a deterministic, fail-closed pipeline that takes
today's game frame plus provider-neutral observation frames and writes the
four gold parquets the pages read:

- ``game_distributions.parquet`` — one row per game with the coherent
  market probabilities derived from the simulated joint score distribution.
- ``bullpen_availability.parquet`` — per-team reliever availability.
- ``lineup_scenarios.parquet`` — projected/confirmed lineup rows.
- ``eligibility.parquet`` — per-selection eligibility/abstention reasons.

Missing observations/models produce explicit blocked rows, never neutral
probabilities masquerading as matchup forecasts. One immutable bundle and
an atomically replaced current.json pointer publish the complete release.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.api.decision_view import DecisionView, contract_table, validate_contract_graph
from src.contracts.domain import Decision, Prediction, Quote, stable_id
from src.features.builders import BullpenAvailabilityBuilder, PitcherAvailabilityBuilder
from src.features.snapshots import build_game_snapshot_rows
from src.models.game_simulator import (
    FixedOutcomeModel,
    GameRoster,
    GameRules,
    OutcomeModel,
    simulate_score_distribution,
)
from src.pipelines.releases import publish_release

GOLD_SUBDIRS = (
    "game_distributions.parquet",
    "bullpen_availability.parquet",
    "lineup_scenarios.parquet",
    "eligibility.parquet",
)


@dataclass(frozen=True)
class PublishResult:
    distributions: int
    bullpen: int
    lineups: int
    eligibility: int
    status: str  # "published" | "blocked"
    reason: str = ""
    release_id: str | None = None


@dataclass(frozen=True)
class MatchupForecastInput:
    model: OutcomeModel
    roster: GameRoster
    rules: GameRules
    model_run_id: str
    snapshot_id: str
    feature_row_hash: str
    feature_max_available_at: datetime
    model_training_end: datetime
    # Candidates remain research-only until the separate promotion/evaluation
    # gates are wired. A user-supplied boolean cannot assert model validation.

    def validate(self, as_of: datetime) -> None:
        if isinstance(self.model, FixedOutcomeModel):
            raise ValueError("Neutral baselines cannot publish matchup forecasts")
        if not all((self.model_run_id, self.snapshot_id, self.feature_row_hash)):
            raise ValueError("Forecast provenance is required")
        for timestamp in (self.feature_max_available_at, self.model_training_end):
            if timestamp.tzinfo is None or timestamp > as_of:
                raise ValueError("Future or timezone-naive forecast inputs")


def _game_distribution_rows(
    games: pd.DataFrame,
    *,
    as_of: datetime,
    n_simulations: int = 5_000,
    seed: int = 42,
    model_inputs: dict[str, MatchupForecastInput] | None = None,
) -> pd.DataFrame:
    """Simulate real per-game inputs; missing models publish blocked rows."""
    rows = []
    for game in games.to_dict("records"):
        inputs = (model_inputs or {}).get(str(game["game_id"]))
        base = {
            "game_id": game["game_id"],
            "away_team_id": game.get("away_team_id"),
            "home_team_id": game.get("home_team_id"),
            "as_of_time": as_of.isoformat(),
            "research_only": True,
        }
        if inputs is None:
            rows.append({**base, "status": "blocked", "reason_codes": "missing_matchup_model"})
            continue
        inputs.validate(as_of)
        distribution = simulate_score_distribution(
            model=inputs.model,
            roster=inputs.roster,
            rules=inputs.rules,
            n_simulations=n_simulations,
            seed=seed,
        )
        home, away = distribution.home_moneyline(), distribution.away_moneyline()
        over9, under9, push9 = distribution.total_probabilities(9.0)
        over8, under8, push8 = distribution.total_probabilities(8.5)
        away_idx, home_idx = np.indices(distribution.matrix.shape)
        expected_total = float(((away_idx + home_idx) * distribution.matrix).sum())
        rows.append(
            {
                **base,
                "status": "research",
                "reason_codes": "model_not_promoted",
                "model_run_id": inputs.model_run_id,
                "snapshot_id": inputs.snapshot_id,
                "feature_row_hash": inputs.feature_row_hash,
                "feature_max_available_at": inputs.feature_max_available_at.isoformat(),
                "model_training_end": inputs.model_training_end.isoformat(),
                "ruleset_id": inputs.rules.ruleset_id,
                "game_id": game["game_id"],
                "away_team_id": game.get("away_team_id"),
                "home_team_id": game.get("home_team_id"),
                "home_moneyline": home,
                "away_moneyline": away,
                "tie_probability": distribution.tie_probability(),
                "run_line_home_cover": distribution.run_line_probabilities(-1.5)[0],
                "run_line_away_cover": distribution.run_line_probabilities(-1.5)[1],
                "over_probability_9": over9,
                "under_probability_9": under9,
                "push_probability_9": push9,
                "over_probability_8_5": over8,
                "under_probability_8_5": under8,
                "expected_total_runs": expected_total,
                "as_of_time": as_of.isoformat(),
            }
        )
    return pd.DataFrame(rows)


def _bullpen_rows(
    games: pd.DataFrame, observations: dict[str, pd.DataFrame], *, as_of: datetime
) -> pd.DataFrame:
    team_base = pd.concat(
        [
            games[["game_id", "home_team_id"]]
            .rename(columns={"home_team_id": "team_id"})
            .assign(side="home"),
            games[["game_id", "away_team_id"]]
            .rename(columns={"away_team_id": "team_id"})
            .assign(side="away"),
        ],
        ignore_index=True,
    )
    team_base["as_of_time"] = pd.Timestamp(as_of)
    frames: list[pd.DataFrame] = []
    # Frame keys each builder actually consumes (required_sources is advisory
    # metadata and can name frames the build() never reads).
    required = {
        BullpenAvailabilityBuilder: ("reliever_usage",),
        PitcherAvailabilityBuilder: ("pitcher_pitch",),
    }
    for builder in (
        BullpenAvailabilityBuilder(observations["reliever_usage"]),
        PitcherAvailabilityBuilder(observations["pitcher_pitch"]),
    ):
        if missing := set(required[type(builder)]) - set(observations):
            raise KeyError(f"{builder.name} requires frames {sorted(missing)}")
        family = builder.build(team_base, as_of=as_of)
        builder.validate(family, as_of=as_of)
        frames.append(family)
    if not frames:
        return pd.DataFrame()
    result = frames[0]
    for family in frames[1:]:
        keys = [column for column in ("game_id", "team_id") if column in family]
        payload = [column for column in family if column not in result or column in keys]
        result = result.merge(family[payload], on=keys, how="left", validate="one_to_one")
    result["as_of_time"] = pd.Timestamp(as_of)
    return result


def _lineup_rows(observations: dict[str, pd.DataFrame]) -> pd.DataFrame:
    lineup = observations.get("lineup_snapshot")
    if lineup is None or lineup.empty:
        return pd.DataFrame()
    return lineup.copy()


def build_reliever_usage_frame(pitcher_pitch: pd.DataFrame, *, as_of: datetime) -> pd.DataFrame:
    """Derive the ``reliever_usage`` observation frame from ``pitcher_pitch``.

    The bullpen builder expects per-reliever ``pitches_last_3d``,
    ``consecutive_days``, ``quality``, and ``leverage_weight``.  Workload and
    consecutive days are computed from archived box scores; quality and
    leverage default to neutral values because we do not fabricate talent
    estimates here (they come from the player-talent family when available).
    """
    if pitcher_pitch is None or pitcher_pitch.empty:
        return pd.DataFrame()
    frame = pitcher_pitch.copy()
    frame["event_time"] = pd.to_datetime(frame["event_time"], utc=True, errors="coerce")
    cutoff = pd.Timestamp(as_of)
    frame = frame[frame["event_time"] < cutoff].copy()
    if frame.empty:
        return pd.DataFrame()
    # Workload over the trailing 3 days per pitcher.
    recent = frame[frame["event_time"] >= cutoff - pd.Timedelta(days=3)]
    workload = recent.groupby(["team_id", "player_id"])["pitches"].sum().rename("pitches_last_3d")
    # Consecutive days with an appearance, by distinct game date.
    days = frame.groupby(["team_id", "player_id"])["event_time"].apply(
        lambda series: len(series.dt.date.unique())
    )
    days = days.rename("consecutive_days")
    usage = (
        frame[frame["role"] == "reliever"]
        .drop_duplicates(["team_id", "player_id"])[
            ["team_id", "player_id", "observed_at", "game_id"]
        ]
        .copy()
    )
    usage = usage.merge(workload, on=["team_id", "player_id"], how="left")
    usage = usage.merge(days, on=["team_id", "player_id"], how="left")
    usage["pitches_last_3d"] = usage["pitches_last_3d"].fillna(0).astype(float)
    usage["consecutive_days"] = usage["consecutive_days"].fillna(0).astype(float)
    usage["quality"] = 0.5  # neutral; replaced by player-talent family when present
    usage["leverage_weight"] = 1.0
    return usage


def _eligibility_rows(
    predictions: list[Prediction] | None,
    quotes: list[Quote] | None,
    decisions: list[Decision] | None,
) -> pd.DataFrame:
    """Flatten per-selection eligibility into a page-friendly frame."""
    if not decisions:
        return pd.DataFrame()
    prediction_by_id = {row.prediction_id: row for row in (predictions or [])}
    rows = []
    for decision in decisions:
        prediction = prediction_by_id.get(decision.prediction_id)
        rows.append(
            {
                "game_id": decision.game_id,
                "market_id": decision.market_id,
                "selection": decision.selection.value,
                "eligible": decision.action == "bet",
                "quote_id": decision.quote_id,
                "reason_codes": ", ".join(decision.reason_codes),
                "as_of_time": decision.decided_at.isoformat(),
                "prediction_id": prediction.prediction_id if prediction else None,
                "probability": prediction.probability if prediction else None,
            }
        )
    return pd.DataFrame(rows)


def _run_manifest(
    *,
    gold_root: Path,
    as_of: datetime,
    target_date: date,
    result: PublishResult,
    distributions: pd.DataFrame,
    bullpen: pd.DataFrame,
    lineups: pd.DataFrame,
    eligibility: pd.DataFrame,
) -> dict[str, object]:
    """Build the v2 run manifest the operations pages read."""
    games_with_distribution = set(distributions["game_id"]) if not distributions.empty else set()
    sources = [
        {
            "source": source,
            "rows": len(frame),
            "available": not frame.empty,
        }
        for source, frame in (
            ("lineup_snapshot", lineups),
            ("bullpen_availability", bullpen),
            ("game_distributions", distributions),
            ("eligibility", eligibility),
        )
    ]
    return {
        "status": result.status,
        "target_date": target_date.isoformat(),
        "run_id": stable_id("gold", as_of.isoformat()),
        "as_of_time": as_of.isoformat(),
        "stage": "gold_publish",
        "games": len(games_with_distribution),
        "distributions": result.distributions,
        "bullpen": result.bullpen,
        "lineups": result.lineups,
        "eligibility": result.eligibility,
        "notes": result.reason,
        "sources": sources,
    }


def publish_gold_artifacts(
    *,
    games: pd.DataFrame,
    observations: dict[str, pd.DataFrame],
    gold_root: Path,
    as_of: datetime,
    target_date: date | None = None,
    predictions: list[Prediction] | None = None,
    quotes: list[Quote] | None = None,
    decisions: list[Decision] | None = None,
    model_inputs: dict[str, MatchupForecastInput] | None = None,
    n_simulations: int = 5_000,
) -> PublishResult:
    """Build and atomically write the four gold artifacts.

    ``games`` needs ``game_id``, ``home_team_id``, ``away_team_id``.
    ``observations`` maps ``lineup_snapshot``, ``reliever_usage``,
    ``pitcher_pitch`` to provider-neutral frames.  A missing source for a
    required family raises; the caller decides whether that blocks the day.
    """
    if as_of.tzinfo is None:
        raise ValueError("as_of must be timezone-aware")
    if target_date is None:
        target_date = as_of.astimezone(ZoneInfo("America/New_York")).date()
    if type(target_date) is not date:
        raise ValueError("target_date must be a baseball calendar date")
    required_games = {"game_id", "home_team_id", "away_team_id"}
    if missing := required_games - set(games):
        raise KeyError(f"Games missing columns: {sorted(missing)}")
    if games.empty:
        return PublishResult(0, 0, 0, 0, status="blocked", reason="no_games")

    # Build game snapshots first; fail closed if observation frames are missing.
    snapshots = build_game_snapshot_rows(games, observations, as_of=as_of)
    validate_contract_graph(
        games, snapshots, predictions or [], quotes or [], decisions or [], cutoff=as_of
    )
    snapshot_by_game = {snapshot.game_id: snapshot for snapshot in snapshots}
    for game_id, inputs in (model_inputs or {}).items():
        inputs.validate(as_of)
        snapshot = snapshot_by_game.get(game_id)
        if snapshot is None or (inputs.snapshot_id, inputs.feature_row_hash) != (
            snapshot.snapshot_id,
            snapshot.row_hash,
        ):
            raise ValueError(
                "Matchup model snapshot identity/hash differs from the published snapshot"
            )
        if snapshot.source_watermarks and inputs.feature_max_available_at < max(
            snapshot.source_watermarks.values()
        ):
            raise ValueError("Matchup model understates feature availability")
    if any(decision.action == "bet" for decision in (decisions or [])):
        raise ValueError(
            "Gold matchup models are not yet promoted; executable decisions are blocked"
        )

    distributions = _game_distribution_rows(
        games,
        as_of=as_of,
        model_inputs=model_inputs,
        n_simulations=n_simulations,
    )
    bullpen = _bullpen_rows(games, observations, as_of=as_of)
    lineups = _lineup_rows(observations)
    eligibility = _eligibility_rows(predictions, quotes, decisions)
    if not eligibility.empty:
        # Do not release executable decisions based on unavailable/unpromoted
        # matchup forecasts. Preserve existing policy reasons for inspection.
        eligibility["eligible"] = False
        eligibility["reason_codes"] = eligibility["reason_codes"].map(
            lambda value: ";".join(filter(None, [str(value), "model_not_promoted"]))
        )

    result = PublishResult(
        distributions=len(distributions),
        bullpen=len(bullpen),
        lineups=len(lineups),
        eligibility=len(eligibility),
        status="published",
    )
    frames = dict(zip(GOLD_SUBDIRS, (distributions, bullpen, lineups, eligibility), strict=True))
    frames.update(
        {
            "games.parquet": games,
            "snapshots.parquet": contract_table(snapshots, "snapshot_id"),
            "predictions.parquet": contract_table(predictions or [], "prediction_id"),
            "quotes.parquet": contract_table(quotes or [], "quote_id"),
            "decisions.parquet": contract_table(decisions or [], "decision_id"),
        }
    )
    release = publish_release(
        gold_root,
        frames,
        metadata=_run_manifest(
            gold_root=gold_root,
            as_of=as_of,
            target_date=target_date,
            result=result,
            distributions=distributions,
            bullpen=bullpen,
            lineups=lineups,
            eligibility=eligibility,
        ),
        validate=DecisionView,
    )
    return PublishResult(
        result.distributions,
        result.bullpen,
        result.lineups,
        result.eligibility,
        result.status,
        result.reason,
        release.release_id,
    )
