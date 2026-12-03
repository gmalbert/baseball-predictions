from __future__ import annotations

import numpy as np
import pytest

from src.models.game_simulator import (
    FixedOutcomeModel,
    GameRoster,
    GameRules,
    PitcherStint,
    SimulationLimitError,
    simulate_game,
    simulate_score_distribution,
)
from src.models.market_variants import price_first_five, price_full_game
from src.models.plate_appearance import PaOutcome, PaState, advance, base_out_states
from src.models.score_distribution import ScoreDistribution


def roster() -> GameRoster:
    return GameRoster(
        tuple(f"a{i}" for i in range(9)),
        tuple(f"h{i}" for i in range(9)),
        (PitcherStint("asp", 3), PitcherStint("arp")),
        (PitcherStint("hsp", 3), PitcherStint("hrp")),
    )


class ScriptModel:
    def __init__(self, select):
        self.select = select
        self.calls = []

    def outcome_probabilities(self, batter_id, pitcher_id, state):
        self.calls.append((batter_id, pitcher_id, state))
        values = np.zeros(8)
        values[list(PaOutcome).index(self.select(batter_id, state, self.calls))] = 1
        return values


def run(model, **kwargs):
    return simulate_game(rng=np.random.default_rng(4), model=model, roster=roster(), **kwargs)


def test_skip_bottom_ninth_and_rotate_real_players_pitchers():
    model = ScriptModel(
        lambda b, s, calls: (
            PaOutcome.HOME_RUN if b == "h0" and s.inning == 1 and s.outs == 0 else PaOutcome.OUT
        )
    )
    game = run(model)
    assert (game.away_runs, game.home_runs, game.away_pa, game.home_pa) == (0, 1, 27, 25)
    away = [(b, p, s) for b, p, s in model.calls if b.startswith("a")]
    assert [b for b, _, _ in away[:12]] == [f"a{i % 9}" for i in range(12)]
    assert [p for _, p, _ in away[:4]] == ["hsp", "hsp", "hsp", "hrp"]
    assert away[3][2].inning == 2
    assert away[3][2].score_diff == -1


@pytest.mark.parametrize("winning_hit,expected", [(PaOutcome.TRIPLE, 1), (PaOutcome.HOME_RUN, 4)])
def test_walkoff_stops_at_winning_run_except_home_run(winning_hit, expected):
    def select(b, state, calls):
        if b.startswith("h") and state.inning == 9:
            home_calls = sum(x.startswith("h") and s.inning == 9 for x, _, s in calls)
            return PaOutcome.WALK if home_calls <= 3 else winning_hit
        return PaOutcome.OUT

    game = run(ScriptModel(select))
    assert (game.away_runs, game.home_runs, game.home_pa, game.innings) == (0, expected, 28, 9)


@pytest.mark.parametrize("automatic,score", [(True, 2), (False, 1)])
def test_extras_use_competition_rule(automatic, score):
    model = ScriptModel(
        lambda b, s, calls: (
            PaOutcome.HOME_RUN if b.startswith("h") and s.inning == 10 else PaOutcome.OUT
        )
    )
    game = run(model, rules=GameRules(automatic_runner=automatic, ruleset_id="fixture"))
    assert (game.away_runs, game.home_runs, game.innings) == (0, score, 10)
    assert [s.on_2b for b, _, s in model.calls if s.inning == 10 and s.outs == 0] == [
        automatic,
        automatic,
    ]


def test_regulation_ties_are_separate_from_completed_games():
    model = FixedOutcomeModel({PaOutcome.OUT: 1})
    game = simulate_game(rng=np.random.default_rng(1), model=model, max_innings=5, final_game=False)
    assert (game.away_runs, game.home_runs, game.away_pa, game.home_pa) == (0, 0, 15, 15)
    dist = ScoreDistribution(np.array([[1.0]]))
    assert price_first_five(dist)["moneyline_first_5"].push == 1
    with pytest.raises(ValueError, match="completed"):
        price_full_game(dist)
    with pytest.raises(ValueError, match="ties"):
        ScoreDistribution(np.array([[1.0]]), final_game=True)
    with pytest.raises(SimulationLimitError, match="Extra-inning"):
        simulate_game(
            rng=np.random.default_rng(1), model=model, rules=GameRules(max_extra_innings=1)
        )


def test_high_scores_preserve_margins_instead_of_saturating_tail():
    model = ScriptModel(
        lambda b, s, calls: (
            PaOutcome.HOME_RUN
            if b.startswith("h") and s.inning == 1 and s.score_diff < 25
            else PaOutcome.OUT
        )
    )
    dist = simulate_score_distribution(model=model, roster=roster(), n_simulations=1, max_runs=2)
    assert dist.matrix.shape == (26, 26)
    assert dist.exact_score(0, 25) == 1
    assert dist.tie_probability() == 0
    assert price_full_game(dist)["moneyline_full_game"].home == 1


def test_away_minus_one_half_orientation_and_integer_push_mass():
    matrix = np.zeros((6, 6))
    matrix[5, 3] = 1
    dist = ScoreDistribution(matrix, final_game=True)
    assert dist.run_line_probabilities(1.5) == (0, 1, 0)
    assert dist.run_line_probabilities(-1.5) == (0, 1, 0)
    assert dist.total_probabilities(8) == (0, 0, 1)


def test_walks_move_only_forced_runners_and_score_loaded_run():
    for state in base_out_states():
        next_state = next(iter(advance(state, PaOutcome.WALK)))
        assert next_state.on_1b
        assert next_state.on_2b == (state.on_1b or state.on_2b)
        assert next_state.on_3b == (state.on_3b or (state.on_1b and state.on_2b))
        assert next_state.score_diff == int(state.runners == 3)
    next_state = next(iter(advance(PaState(on_2b=True), PaOutcome.SINGLE)))
    assert next_state.score_diff == 1
    assert next_state.on_1b and not next_state.on_2b and not next_state.on_3b


def test_missing_roster_and_invalid_vectors_fail_before_forecast():
    model = ScriptModel(lambda *_: PaOutcome.OUT)
    with pytest.raises(ValueError, match="roster"):
        simulate_game(rng=np.random.default_rng(1), model=model)
    with pytest.raises(ValueError, match="nonnegative"):
        FixedOutcomeModel({PaOutcome.OUT: 2, PaOutcome.WALK: -1})
    with pytest.raises(ValueError, match="Invalid score"):
        ScoreDistribution(np.array([[np.nan]]))
