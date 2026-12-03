# 16 model enhancements

Recommended order: market correctness → actual matchup integration → unbiased evaluation → stronger statistical structure → expensive sequence research. The repository already contains several model families; the goal is to validate and connect them. Code is an independently adaptable kernel, not a trained model. All fitted parameters, scenario probabilities, and features must be learned from information available before prediction time.

## M01 — Correct market semantics and final-game simulation

**Priority P0 · Effort M/L · Repair Home, market variants, and simulator.** Use explicit handicap sign, preserve over/under/push mass, and distinguish regulation from final-game distributions. The simulator currently plays both halves of nine innings with placeholder IDs; it does not implement walk-offs or actual extra innings. A tie redistribution shortcut is not a substitute for simulating final scores, especially for totals/run lines.

```python
import numpy as np

def price_validated_final(dist, home_point, total_point):
    if dist.tie_probability() > 1e-10:
        raise ValueError("Full-game pricing requires resolved final scores")
    return {"home_ml": dist.home_moneyline(), "away_ml": dist.away_moneyline(),
            "run_line": dist.run_line_probabilities(home_point),
            "total": dist.total_probabilities(total_point)}

def unit_ev(p_win, p_loss, p_push, decimal_price):
    if min(p_win, p_loss, p_push) < 0 or decimal_price <= 1:
        raise ValueError("Invalid price or mass")
    if not np.isclose(p_win + p_loss + p_push, 1):
        raise ValueError("Outcome mass must sum to one")
    return p_win * (decimal_price - 1) - p_loss
```

**Integration:** away −1.5 uses `dist.run_line_probabilities(+1.5)[1]`; home −1.5 uses the first output at −1.5. Extend the state machine to skip bottom ninth when home leads, stop walk-offs correctly, and play extra innings under the applicable season/competition rules. Track unclipped scores for settlement; a saturated tail cell can distort margins or even create artificial ties.

**Acceptance:** asymmetric score fixtures; integer totals with pushes; no final-game tie mass; conservation of probability; proper extra-inning and walk-off outcomes. First-five tie rules remain independent.

## M02 — Matchup-specific, roster-aware PA forecasts

**Priority P0 · Effort L · Wire existing PA models and gold publisher.** Replace the publisher's constant league mix with validated per-game features. Passing a different model alone is insufficient: `_half_inning` currently requests `"batter"`/`"pitcher"` on every PA. Carry actual batting-order position, lineup identity, pitcher identity, inning, score, and pitcher changes through simulation.

```python
def matchup_pa_vector(model, lineup, next_batter_index, pitcher_id, state):
    if len(lineup) != 9 or len(set(lineup)) != 9 or not pitcher_id:
        raise ValueError("Validated lineup and pitcher required")
    batter_id = lineup[next_batter_index % 9]
    probabilities = model.outcome_probabilities(batter_id, pitcher_id, state)
    return batter_id, probabilities, next_batter_index + 1
```

**Integration:** call this kernel inside a revised inning simulator, persisting batting index across innings and handling substitutions separately. Use `FeaturePlateAppearanceOutcomeModel` as a candidate adapter; map real IDs to point-in-time rows. Gold output needs model run, snapshot, source status, and a `research_only` flag for neutral baselines.

**Acceptance:** changing one roster/starter changes the relevant probability through actual inputs, not only RNG seed. Unknown critical identities block actionable forecasts. Benchmark speed; preserve neutral models for deterministic tests only.

## M03 — Forward-held-out calibrator selection

**Priority P1 · Effort M · Repair `calibration.py`/training.** Keep model-fit, calibrator-fit, calibrator-selection, and final-test roles separate. Compare identity, temperature, beta, Platt, and isotonic on a later selection window, then evaluate the chosen pipeline once on untouched final data. This extends rather than replaces the existing calibrators.

```python
from sklearn.metrics import log_loss
from src.models.calibration import fit_calibration_candidates

def select_calibrator(p_fit, y_fit, p_select, y_select):
    candidates = fit_calibration_candidates(p_fit, y_fit)
    scored = [(log_loss(y_select, p_select, labels=[0, 1]), "identity", None)]
    for candidate in candidates:
        c = candidate.calibrator
        pred = (c.predict_proba(p_select.reshape(-1, 1))[:, 1]
                if candidate.name == "platt" else c.predict(p_select))
        scored.append((log_loss(y_select, pred, labels=[0, 1]), candidate.name, c))
    return min(scored, key=lambda result: result[0])
```

**Acceptance:** same-game/day groups do not cross roles; calibrator-fit has both classes; final test never chooses a method or threshold. Add date-based boundaries/embargo and minimum sample checks around this kernel. References: [Guo et al.](https://proceedings.mlr.press/v70/guo17a.html), [Kull et al.](https://proceedings.mlr.press/v54/kull17a.html). Neither paper guarantees the best MLB method in advance.

## M04 — A proper market-offset residual benchmark

**Priority P1 · Effort M · Extend `MarketResidualModel`.** Existing residual model adds a Ridge correction to probability. Compare a regularized logistic-offset model that starts from contemporaneous no-vig market probability and learns a small feature correction. Keep it as a strong benchmark/challenger, not an independent endorsement of the market.

```python
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

def fit_market_offset(X, y, market_p, penalty=10.0):
    offset = logit(np.clip(market_p, 1e-6, 1-1e-6))
    def objective(w):
        z = offset + X @ w
        return np.mean(np.logaddexp(0, z) - y*z) + penalty * np.sum(w*w)
    result = minimize(objective, np.zeros(X.shape[1]))
    if not result.success:
        raise ValueError("Offset fit failed")
    return result.x

def predict_market_offset(X, market_p, weights):
    return expit(logit(np.clip(market_p, 1e-6, 1-1e-6)) + X @ weights)
```

**Acceptance:** scale features on training data only; tune penalty forward; compare no-correction baseline. Use quotes available at the forecast snapshot, never future closing quotes as features. Preserve a market-free model for independent evidence.

## M05 — Recency-aware, hierarchically shrunk player talent

**Priority P1 · Effort M · Extend `PlayerTalentBuilder`.** Current talent builder already uses a Beta prior. Add learned age/role priors, exposure-weighted recency, and uncertainty so small samples do not create extreme lineup effects. Inspiration: Tom Tango's simple projection baseline and Jim Albert's Bayesian approach.

```python
import numpy as np

def weighted_beta_talent(successes, trials, ages_days, prior_rate,
                         prior_strength=100.0, half_life_days=180.0):
    if not 0 < prior_rate < 1 or prior_strength <= 0 or half_life_days <= 0:
        raise ValueError("Invalid prior")
    w = np.exp(-np.log(2) * np.asarray(ages_days) / half_life_days)
    s, n = np.sum(w * successes), np.sum(w * trials)
    if s < 0 or n < s:
        raise ValueError("Invalid weighted counts")
    alpha = prior_rate * prior_strength + s
    beta = (1-prior_rate) * prior_strength + n-s
    return alpha / (alpha+beta), alpha, beta
```

**Acceptance:** priors and half-life are tuned only on prior seasons; rookie/missing-history fallback is explicit. Fractional weighted counts form a useful pseudo-posterior, not automatic exact Bayesian coverage. Reference: [Tom Tango's Marcel explanation](https://www.tangotiger.net/archives/stud0214.shtml).

## M06 — Discrete, exposure-aware prop distributions

**Priority P1 · Effort L · Replace main normal prop heuristic.** Model pitcher strikeouts/hits/HR with count distributions or opportunity mixtures; use categorical/convolution distributions for total bases and survival for outs. A negative-binomial model is a candidate for overdispersed counts, not a universal prop solution. Keep DNP/void separate from under.

```python
import numpy as np
from scipy.stats import nbinom

def count_prop(mean_count, dispersion, line, available_probability=1.0):
    if mean_count <= 0 or dispersion <= 0 or not 0 <= available_probability <= 1:
        raise ValueError("Invalid count model")
    p = dispersion / (dispersion + mean_count)
    over = nbinom.sf(np.floor(line), dispersion, p)
    under = nbinom.cdf(np.ceil(line)-1, dispersion, p)
    push = nbinom.pmf(line, dispersion, p) if float(line).is_integer() else 0.0
    return {"over": available_probability * over,
            "under": available_probability * under,
            "push": available_probability * push,
            "void": 1-available_probability}
```

**Acceptance:** all four outcomes sum to one; integer/half lines settle correctly. Estimate expected opportunities and event rate separately, then integrate over opportunity uncertainty. Compare against empirical and existing Poisson prop baselines by held-out likelihood/calibration.

## M07 — Overdispersed joint run environments

**Priority P2 · Effort M · Extend shared-environment distribution.** Independent Poisson imposes variance equal to mean. Fit shared park/weather environments and team-specific dispersion, keeping all markets derived from one score outcome distribution. The existing lognormal-Poisson mixture is already a useful candidate.

```python
import numpy as np
from src.models.score_distribution import ScoreDistribution

def regulation_run_mixture(away_mean, home_mean, sigma, size=100_000, seed=42):
    rng = np.random.default_rng(seed)
    environment = rng.lognormal(-sigma*sigma/2, sigma, size)
    away = rng.poisson(away_mean * environment)
    home = rng.poisson(home_mean * environment)
    bound = int(max(away.max(), home.max())) + 1
    matrix = np.zeros((bound, bound))
    np.add.at(matrix, (away, home), 1)
    return ScoreDistribution(matrix / size)
```

**Acceptance:** estimate sigma rather than choosing it for better retrospective ROI; validate tails and score likelihood. This kernel produces **regulation** scores, including ties, and must not be sent to full-game M01 pricing without final-game simulation. Compare Poisson/NB/mixture candidates on common forward windows.

## M08 — Lineup uncertainty as a mixture of distributions

**Priority P1 · Effort L · Extend lineup scenarios/uncertainty.** Average over possible batting orders and substitutions before confirmation, instead of treating one guessed lineup as certain. Update weights when real information arrives. Avoid Cartesian combinations that produce impossible duplicate-player rosters.

```python
import numpy as np
from src.models.score_distribution import ScoreDistribution

def lineup_mixture(distributions, scenario_weights):
    weights = np.asarray(scenario_weights, dtype=float)
    if len(distributions) != len(weights) or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Invalid scenario weights")
    matrices = np.stack([d.matrix for d in distributions])
    weights = weights / weights.sum()
    return ScoreDistribution(np.tensordot(weights, matrices, axes=1))
```

**Acceptance:** all matrices share the same final-game support/semantics; scenario weights are timestamped, valid, and assessed forward. Report between-lineup variance separately from Monte Carlo sampling noise. Enables F04.

## M09 — A state-dependent bullpen sequencing model

**Priority P2 · Effort L · Extend sequencing/availability builders.** Forecast who enters based on availability, inning, leverage, handedness, recent workload, and manager usage patterns. Availability is only one input; a rested closer is not equally likely in every state.

```python
import numpy as np
from scipy.special import softmax

def reliever_entry_weights(utility, availability, roster_eligible):
    availability = np.asarray(availability, dtype=float)
    eligible = np.asarray(roster_eligible, dtype=bool)
    if not ((availability >= 0) & (availability <= 1)).all():
        raise ValueError("Invalid availability")
    weights = softmax(np.asarray(utility)) * availability * eligible
    if weights.sum() == 0:
        raise ValueError("No supported bullpen scenario")
    return weights / weights.sum()
```

**Acceptance:** train utility from pre-entry state; avoid using eventual pitch count as a pregame feature. This normalization is a first approximation to lineup scenarios, not a full joint availability model. Evaluate entry-choice likelihood and downstream late-inning calibration.

## M10 — Starter exit hazards and strikeout exposure

**Priority P1 · Effort L · Extend pitcher availability/starter features.** Model survival through batters faced with a discrete exit hazard. Include pitch count, times through order, score/leverage, rest, and known workload constraints. This provides more realistic strikeout/outs exposure than a fixed innings assumption.

```python
import numpy as np

def expected_batters_faced(exit_hazard):
    # h[k] = probability of exit before facing batter k+1, conditional on reaching k.
    h = np.asarray(exit_hazard, dtype=float)
    if not np.isfinite(h).all() or ((h < 0) | (h > 1)).any():
        raise ValueError("Invalid hazards")
    survival = np.cumprod(1-h)
    return float(survival.sum()), survival
```

**Acceptance:** handle censored starts, opener roles, injuries, and truncated support; validate survival by role. Learn hazards on historical observed state, then simulate unknown future state rather than reading future pitch count.

## M11 — Pitch repertoire versus hitter skill interactions

**Priority P2 · Effort L · Extend matchup compatibility builders.** Shrink hitter contact/power outcomes by pitch family, location, handedness, and movement, then weight by opponent repertoire. Avoid small-sample batter-versus-pitcher history as the primary signal.

```python
import numpy as np

def repertoire_matchup(pitch_mix, hitter_rates, sample_sizes, league_rates,
                        prior_strength=200):
    mix = np.asarray(pitch_mix, dtype=float)
    n = np.asarray(sample_sizes, dtype=float)
    if (mix < 0).any() or mix.sum() <= 0 or (n < 0).any():
        raise ValueError("Invalid repertoire inputs")
    shrunk = (n * np.asarray(hitter_rates) + prior_strength * np.asarray(league_rates)) \
        / (n + prior_strength)
    return float(np.dot(mix / mix.sum(), shrunk))
```

**Acceptance:** harmonize pitch-type definitions over time and learn priors from training data. Pitch-level rates are not automatically PA probabilities; use this as a feature or a pitch-state model input. Verify incremental gain after pitcher/hitter main effects.

## M12 — Context-adjusted bat-tracking skill changes

**Priority P2/P3 · Effort L · New Statcast feature family.** Detect changes in bat speed, contact quality, and swing path after controlling for count, pitch location/type, measurement era, and sample size. Show a skill-change signal in F12, but avoid labeling changes as injury diagnoses.

```python
import numpy as np

def skill_change_recent_residuals(observed_speed, expected_speed, window=100):
    residual = np.asarray(observed_speed) - np.asarray(expected_speed)
    if len(residual) < 2*window:
        return None
    recent, previous = residual[-window:], residual[-2*window:-window]
    return {"delta": float(recent.mean() - previous.mean()),
            "recent_sd": float(recent.std(ddof=1)), "swings": window}
```

**Acceptance:** expected speed comes from a model fitted only on prior data; require stable measurement definitions and false-alarm assessment. [Powers and Yurko](https://arxiv.org/abs/2507.01238) explain why swing metrics are context-confounded. This residual kernel is a predictive feature proposal, not their causal estimator.

## M13 — Chronological stacking with independent model families

**Priority P2 · Effort M · Operationalize existing `CalibratedStack`.** Stack market offset, dynamic Elo, player/team projections, and PA simulation only from chronological out-of-fold predictions. Track model correlation and compare against the best single candidate; more models are not automatically better.

```python
from src.models.stacking import CalibratedStack

def train_forward_stack(oof_frame, target, production_predictions):
    if oof_frame.index.has_duplicates:
        raise ValueError("Each outcome must appear once in stack training")
    stack = CalibratedStack.fit(oof_frame, target)
    return stack, stack.predict(production_predictions[list(stack.model_names)])
```

**Acceptance:** prove every OOF row was predicted by a model trained before that row's availability; base calibration and stack selection use separate forward roles. Final stack needs its own calibration/evaluation, and missing base-model support requires an explicit fallback policy.

## M14 — Separate parameter, scenario, and outcome uncertainty

**Priority P1 · Effort L · Extend uncertainty/decision policy.** Bootstrap by game/date blocks and combine with valid lineup/starter/roof scenarios. Report uncertainty in estimated probability separately from random game outcomes and finite simulation noise. Research adaptive conformal intervals for runs/counts, not imaginary coverage of the unobserved true win probability.

```python
import numpy as np

def uncertainty_components(bootstrap_scenario_probabilities):
    # Rows: parameter/model bootstrap draws; columns: equally weighted scenarios.
    p = np.asarray(bootstrap_scenario_probabilities, dtype=float)
    if p.ndim != 2 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid uncertainty samples")
    return {"mean": float(p.mean()),
            "parameter_variance": float(p.mean(axis=1).var()),
            "scenario_variance": float(p.var(axis=1).mean())}
```

**Acceptance:** use scenario weights when not equal; validate block construction and interval behavior forward. The decomposition applies to probability draws, not realized Bernoulli outcomes. [Zaffran et al.](https://proceedings.mlr.press/v162/zaffran22a.html) address time-series interval adaptation; baseball-specific coverage must be measured.

## M15 — An execution-realistic, complete-season evaluation gate

**Priority P0 for model/ROI claims; P1 for expanded diagnostics · Effort L · Extend evaluation/replay.** First replace the legacy builder's same-season summary joins with game-time rolling/expanding features. Chronological splitting does not remove hindsight already embedded in each row. Audit starting-pitcher, weather, and extra features for decision-time availability too; final recorded weather is not necessarily a pregame observation. Its `went_over` label uses expected team runs instead of a posted line: either keep that task explicitly as a research surrogate or rebuild targets from actual line/period/rules with pushes represented separately. Then join selection-matched historical observed prices and results, remove duplicate test appearances, and keep probability scores separate from wager returns. Current legacy evaluator has overlapping 200-game test windows with a 100-game step; the script also passes `total_line` as the totals odds column. These can invalidate aggregate betting results even though current core tests pass.

```python
def evaluation_contract(frame):
    key = ["game_id", "market_id", "selection", "point", "snapshot_type", "policy_version"]
    if frame.duplicated(key).any():
        raise ValueError("Repeated evaluated decision contract")
    if frame["quote_id"].isna().any() or frame["price_decimal"].isna().any():
        raise ValueError("ROI requires real selection-matched quotes")
    if (frame["quote_observed_at"] > frame["decided_at"]).any():
        raise ValueError("Future quote leakage")
    if frame["feature_max_available_at"].isna().any():
        raise ValueError("Missing feature availability lineage")
    if (frame["feature_max_available_at"] > frame["decided_at"]).any():
        raise ValueError("Future feature leakage")
    if (frame["model_training_end"] >= frame["decided_at"]).any():
        raise ValueError("Future model leakage")
    return frame
```

**Acceptance:** define an immutable decision ID, ruleset, quote freshness, execution latency, price changes, pushes/voids, and exposure policy; this kernel is only the first gate. `feature_max_available_at` is a new field computed from every feature's actual source availability, not assigned the game date. Verify underlying per-feature lineage and as-of joins; change a future game's result and assert an earlier game's feature row stays identical. Fit imputers, normalizers, selectors, and calibrators only within their permitted training windows. Validate original quote provenance, not just a nonnull ID. Score every forecast for log loss/Brier and every executable policy for ROI/CLV; use paired date-block intervals, include April–June, and label exploratory feature-search winners. Closing lines are evaluation comparators, not decision-time inputs.

## M16 — Pitch-sequence world-model research with legal-state masks

**Priority P3 · Effort XL · New research branch after P0/P1 evidence.** Explore a compact sequence encoder that models pitch choice, swing, contact, and PA transitions. Start with a smaller categorical/Markov baseline and frozen embeddings before training a large model. A 2026 preprint demonstrates sequence prediction, not betting profitability: [Neural Sabermetrics with World Model](https://arxiv.org/abs/2602.07030).

```python
import numpy as np
from scipy.special import softmax

def legal_event_probabilities(logits, legal_mask):
    logits = np.asarray(logits, dtype=float)
    legal = np.asarray(legal_mask, dtype=bool)
    if logits.shape != legal.shape or not legal.any():
        raise ValueError("No legal transition")
    return softmax(np.where(legal, logits, -np.inf))
```

**Acceptance:** mask invalid baseball states, enforce score/out/base invariants, and evaluate next-event likelihood plus complete-game calibration. Validate chronological seasons and postseason shift; define compute budget and abort criterion before training. No LLM-generated probability enters live picks without independent calibration and forward market evaluation.

## Common experiment contract

Every model experiment should record dataset revision, as-of policy, training/calibration/selection/test boundaries, features, parameters, source rights, seed, supported markets, and failure behavior. Promotion requires improvement over the active model and appropriate baselines on predeclared forward metrics, with enough paired samples to estimate uncertainty. Market usefulness is not established by a higher AUC alone.
