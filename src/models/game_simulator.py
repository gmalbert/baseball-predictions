"""Roster-aware PA simulation with explicit regulation and completed-game rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from src.models.plate_appearance import (
    MAX_RUNS,
    PaOutcome,
    PaState,
    RunnerAdvancement,
    SimpleRunnerAdvancement,
    advance,
)
from src.models.score_distribution import ScoreDistribution

_OUTCOMES = list(PaOutcome)
LEAGUE_AVERAGE_MIX = {
    PaOutcome.OUT: 0.624762,
    PaOutcome.STRIKEOUT: 0.071429,
    PaOutcome.WALK: 0.080952,
    PaOutcome.HBP: 0.009524,
    PaOutcome.SINGLE: 0.140952,
    PaOutcome.DOUBLE: 0.040000,
    PaOutcome.TRIPLE: 0.003810,
    PaOutcome.HOME_RUN: 0.028571,
}


class OutcomeModel(Protocol):
    def outcome_probabilities(self, batter_id: str, pitcher_id: str, state: PaState) -> np.ndarray:
        """Return an eight-outcome vector; state differential is batting-side lead."""
        ...


class FixedOutcomeModel:
    """Neutral research/test baseline, never an actionable matchup forecast."""

    def __init__(self, mix: dict[PaOutcome, float] | None = None) -> None:
        selected = mix or {}
        self.mix = np.array([selected.get(outcome, 0.0) for outcome in _OUTCOMES], dtype=float)
        if (
            not np.isfinite(self.mix).all()
            or np.any(self.mix < 0)
            or not np.isclose(self.mix.sum(), 1.0)
        ):
            raise ValueError("Outcome mix must be nonnegative and sum to one")

    def outcome_probabilities(self, batter_id: str, pitcher_id: str, state: PaState) -> np.ndarray:
        return self.mix


@dataclass(frozen=True)
class GameRules:
    regulation_innings: int = 9
    automatic_runner: bool = True
    max_extra_innings: int = 100
    max_pa_per_half: int = 200
    ruleset_id: str = "mlb_regular_2026"

    def __post_init__(self) -> None:
        if min(self.regulation_innings, self.max_pa_per_half) < 1 or self.max_extra_innings < 0:
            raise ValueError("Invalid inning or PA limits")
        if not self.ruleset_id:
            raise ValueError("An explicit ruleset is required")


@dataclass(frozen=True)
class PitcherStint:
    pitcher_id: str
    # None is the unlimited last stint. Plans are hypothetical snapshot inputs.
    max_batters: int | None = None

    def __post_init__(self) -> None:
        if not self.pitcher_id or (self.max_batters is not None and self.max_batters < 1):
            raise ValueError("Invalid pitcher stint")


@dataclass(frozen=True)
class GameRoster:
    away_lineup: tuple[str, ...]
    home_lineup: tuple[str, ...]
    away_pitchers: tuple[PitcherStint, ...]
    home_pitchers: tuple[PitcherStint, ...]

    def __post_init__(self) -> None:
        for lineup in (self.away_lineup, self.home_lineup):
            if len(lineup) != 9 or len(set(lineup)) != 9 or any(not p for p in lineup):
                raise ValueError("Each lineup requires nine unique player IDs")
        for plan in (self.away_pitchers, self.home_pitchers):
            if not plan or plan[-1].max_batters is not None:
                raise ValueError("Pitching plans require an unlimited final stint")
            if any(stint.max_batters is None for stint in plan[:-1]):
                raise ValueError("Only the final pitching stint may be unlimited")

    def pitcher(self, *, home: bool, batters_faced: int) -> str:
        for stint in self.home_pitchers if home else self.away_pitchers:
            if stint.max_batters is None or batters_faced < stint.max_batters:
                return stint.pitcher_id
            batters_faced -= stint.max_batters
        raise ValueError("Pitching plan exhausted")


@dataclass(frozen=True)
class SimulatedGame:
    away_runs: int
    home_runs: int
    away_pa: int
    home_pa: int
    innings: int = 9
    final_game: bool = True


class SimulationLimitError(RuntimeError):
    """No completed result: do not silently discard this simulated game."""


def _sample_outcome(rng: np.random.Generator, probabilities: np.ndarray) -> PaOutcome:
    values = np.asarray(probabilities, dtype=float)
    if (
        values.shape != (len(_OUTCOMES),)
        or not np.isfinite(values).all()
        or np.any(values < 0)
        or not np.isclose(values.sum(), 1.0)
    ):
        raise ValueError("Invalid PA probability vector")
    return _OUTCOMES[int(rng.choice(len(_OUTCOMES), p=values / values.sum()))]


def _baseline_roster() -> GameRoster:
    return GameRoster(
        tuple(f"baseline-away-{i}" for i in range(9)),
        tuple(f"baseline-home-{i}" for i in range(9)),
        (PitcherStint("baseline-away-pitcher"),),
        (PitcherStint("baseline-home-pitcher"),),
    )


def _half_inning(
    *,
    rng: np.random.Generator,
    model: OutcomeModel,
    runner_advancement: RunnerAdvancement,
    roster: GameRoster,
    home: bool,
    inning: int,
    batting_index: int,
    score_diff: int,
    rules: GameRules,
    walkoff: bool,
    automatic_runner: bool,
) -> tuple[int, int]:
    """Return half-inning runs/PA; persist order, inning, pitcher and lead."""
    state = PaState(inning=inning, score_diff=score_diff, on_2b=automatic_runner)
    lineup = roster.home_lineup if home else roster.away_lineup
    runs, pa = 0, 0
    while state.outs < 3:
        if pa >= rules.max_pa_per_half:
            raise SimulationLimitError("Plate-appearance safety limit reached")
        batter_id = lineup[(batting_index + pa) % 9]
        pitcher_id = roster.pitcher(home=not home, batters_faced=batting_index + pa)
        outcome = _sample_outcome(rng, model.outcome_probabilities(batter_id, pitcher_id, state))
        distribution = advance(state, outcome, runner_advancement)
        states = list(distribution)
        weights = np.array([distribution[s] for s in states], dtype=float)
        next_state = states[int(rng.choice(len(states), p=weights))]
        scored = next_state.score_diff - state.score_diff
        pa += 1
        if walkoff and score_diff + runs + scored > 0:
            # OBR 7.01(g): non-HR games end at the winning run; homers count all runs.
            runs += scored if outcome == PaOutcome.HOME_RUN else 1 - (score_diff + runs)
            return runs, pa
        runs += scored
        state = next_state
    return runs, pa


def simulate_game(
    *,
    rng: np.random.Generator,
    model: OutcomeModel,
    runner_advancement: RunnerAdvancement | None = None,
    max_innings: int = 9,
    rules: GameRules | None = None,
    roster: GameRoster | None = None,
    final_game: bool = True,
) -> SimulatedGame:
    """Play final scores or a fixed regulation period, where ties are allowed.

    Explicit rules take precedence over the legacy regulation-length argument.
    Missing rosters are allowed only for the fixed research baseline.
    """
    rules = rules or GameRules(regulation_innings=max_innings)
    if roster is None:
        if not isinstance(model, FixedOutcomeModel):
            raise ValueError("A matchup outcome model requires a validated game roster")
        roster = _baseline_roster()
    advancement = runner_advancement or SimpleRunnerAdvancement()
    away_runs = home_runs = away_pa = home_pa = 0
    limit = rules.regulation_innings + (rules.max_extra_innings if final_game else 0)
    for inning in range(1, limit + 1):
        automatic = final_game and rules.automatic_runner and inning > rules.regulation_innings
        runs, pa = _half_inning(
            rng=rng,
            model=model,
            runner_advancement=advancement,
            roster=roster,
            home=False,
            inning=inning,
            batting_index=away_pa,
            score_diff=away_runs - home_runs,
            rules=rules,
            walkoff=False,
            automatic_runner=automatic,
        )
        away_runs += runs
        away_pa += pa
        if final_game and inning >= rules.regulation_innings and home_runs > away_runs:
            return SimulatedGame(away_runs, home_runs, away_pa, home_pa, inning, True)
        runs, pa = _half_inning(
            rng=rng,
            model=model,
            runner_advancement=advancement,
            roster=roster,
            home=True,
            inning=inning,
            batting_index=home_pa,
            score_diff=home_runs - away_runs,
            rules=rules,
            walkoff=final_game and inning >= rules.regulation_innings,
            automatic_runner=automatic,
        )
        home_runs += runs
        home_pa += pa
        if inning >= rules.regulation_innings and (not final_game or home_runs != away_runs):
            return SimulatedGame(away_runs, home_runs, away_pa, home_pa, inning, final_game)
    raise SimulationLimitError("Extra-inning safety limit reached without a final result")


def simulate_score_distribution(
    *,
    model: OutcomeModel,
    n_simulations: int = 20_000,
    runner_advancement: RunnerAdvancement | None = None,
    seed: int = 42,
    max_runs: int = MAX_RUNS,
    roster: GameRoster | None = None,
    rules: GameRules | None = None,
    final_game: bool = True,
) -> ScoreDistribution:
    """Retain actual sampled scores; no clipping, discarded ties or redistribution."""
    if n_simulations < 1 or max_runs < 1:
        raise ValueError("Simulation count and initial matrix size must be positive")
    rng = np.random.default_rng(seed)
    scores = [
        simulate_game(
            rng=rng,
            model=model,
            runner_advancement=runner_advancement,
            roster=roster,
            rules=rules,
            final_game=final_game,
        )
        for _ in range(n_simulations)
    ]
    size = max(max_runs, 1 + max(max(g.away_runs, g.home_runs) for g in scores))
    matrix = np.zeros((size, size), dtype=float)
    for game in scores:
        matrix[game.away_runs, game.home_runs] += 1
    return ScoreDistribution(matrix / n_simulations, final_game=final_game)


def outcome_mix_from_frame(frame: np.ndarray) -> dict[PaOutcome, float]:
    values = np.asarray(frame, dtype=float)
    if values.shape != (len(_OUTCOMES),) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Outcome vector must have eight finite nonnegative values")
    total = values.sum()
    if total <= 0:
        raise ValueError("Outcome mix cannot be empty")
    return {outcome: float(values[i] / total) for i, outcome in enumerate(_OUTCOMES)}
