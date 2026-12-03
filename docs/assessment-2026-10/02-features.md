# 16 feature enhancements

These proposals change what users can accomplish. Companion design/backend/model proposals supply the underlying implementation. Inputs in examples are canonical, timestamped records or explicitly labeled scenario data; illustrative numbers are not forecasts for actual games. See [priority conventions](README.md) and [research](06-research-and-inspiration.md).

## F01 — One actionable opportunity board

**Priority P0 · Effort M · Extend existing selectors/presenters.** Replace the competing homepage heuristic with the same published predictions, quotes, and decisions used by exports. Show a market row even when blocked, with its reason, but only actionable rows qualify as opportunities. Integrate in `predictions.py`, `src/ui/presenters.py`, and `src/api/service.py`. Depends on B01–B03 and M01–M02.

```python
def opportunity_board(decisions, predictions, quotes):
    rows = decisions.merge(predictions, on="prediction_id", validate="many_to_one",
                           suffixes=("", "_forecast"))
    rows = rows.merge(quotes, on="quote_id", validate="many_to_one",
                      suffixes=("", "_quote"))
    return rows.assign(eligible=rows["action"].eq("bet")).sort_values(
        ["eligible", "expected_value"], ascending=[False, False])
```

**Acceptance:** Home/Today/API/export return identical prediction ID, quote ID, side, line, and decision. Suspended, stale, mismatched, or already-started pregame markets cannot appear actionable. The join is presentation logic; eligibility remains in canonical policy.

## F02 — Downloadable decision receipts

**Priority P1 · Effort S · New presentation over existing provenance.** Every pick opens a receipt with model run, feature snapshot, exact book/line/price, observation time, reasons, and uncertainty. Give users a JSON download and immutable reference. Integrate with exporter/domain contracts; receipt links need an authorized read endpoint, not an editable query-string payload.

```python
import hashlib
import json

def decision_receipt(decision, snapshot_id, model_run_id):
    payload = {"schema_version": "1", "decision": decision,
               "snapshot_id": snapshot_id, "model_run_id": model_run_id}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()
    return {"sha256": hashlib.sha256(blob).hexdigest(), "payload": payload}
```

**Acceptance:** reproduce a decision from its IDs; changing price or model version produces a different receipt. Serialize Decimal/datetime through canonical serializers before this helper. Reuse the same release ID on every page.

## F03 — Sportsbook comparison and attainable-price search

**Priority P1 · Effort M · Extend quote/consensus modules.** Let users select available books, compare identical contracts, and find the best current price. Inspiration: [OddsJam's tools hub](https://dev.oddsjam.com/betting-tools). This is an interface pattern, not evidence that price shopping guarantees profit. Requires B03/B06 and explicit jurisdiction/book configuration.

```python
def best_quotes(quotes, now, allowed_books):
    age = (now - quotes["observed_at"]).dt.total_seconds()
    valid = quotes.loc[age.between(0, 180) & quotes["is_actionable"]
                       & ~quotes["is_suspended"]
                       & quotes["book_id"].isin(allowed_books)]
    key = ["game_id", "market_id", "selection", "point", "ruleset_id"]
    return (valid.sort_values("price_decimal", ascending=False)
            .drop_duplicates(key))
```

**Acceptance:** never compare different totals, handicaps, pitcher rules, or settlement periods as the same contract. Display original observation time, limits, and book identity.

## F04 — Lineup what-if laboratory

**Priority P2 · Effort L · Extend lineup scenarios/diagnostics.** Swap a hitter, change batting order, or toggle projected/confirmed lineup and compare score distributions. A creative “replacement cost” view shows which roster uncertainty most affects the forecast. Integrate in Today; use FanGraphs depth-chart presentation as inspiration. Depends on M02/M08.

```python
def compare_lineup_scenarios(base_lineup, replacements, forecast):
    baseline = forecast(base_lineup)
    results = []
    for slot, player in replacements:
        changed = list(base_lineup)
        changed[slot] = player
        scenario = forecast(changed)
        results.append({"slot": slot, "player": player,
                        "delta_home_win": scenario - baseline})
    return results
```

**Acceptance:** scenarios are labeled hypothetical and do not overwrite published predictions. Use the same simulation seeds for comparisons; quantify Monte Carlo error before ranking tiny differences.

## F05 — Paper and executed decision journal

**Priority P1 · Effort M · Extend existing ledger.** Track why a user saved, skipped, or manually executed a recommendation, retaining the actual entered price and stake. Provide independent tabs for backtests, published decisions, paper tracking, and execution. Integrate in Performance with B09/B13; do not infer execution from clicking a pick.

```python
from decimal import Decimal

def journal_entry(receipt_id, mode, stake, execution_price=None):
    if mode not in {"paper", "executed", "skipped"}:
        raise ValueError("Unknown journal mode")
    amount = Decimal(str(stake))
    if amount < 0 or (mode == "executed" and execution_price is None):
        raise ValueError("Executed entries require valid stake and price")
    return {"receipt_id": receipt_id, "mode": mode, "stake": str(amount),
            "execution_price": execution_price}
```

**Acceptance:** edits append revisions, private entries are isolated per user, settlement follows the contract, and published/executed ROI are never merged silently.

## F06 — “What changed?” forecast timeline

**Priority P1 · Effort M · Extend afternoon refresh and snapshots.** Explain changes from morning to confirmed lineup to pregame: model probability, quote price, eligibility, and input availability. This is more informative than a generic line-movement alert. Pair with F02 and B07.

```python
def forecast_diff(before, after):
    fields = ("probability", "price_decimal", "lineup_status", "starter_id",
              "action", "reason_codes")
    return [{"field": key, "before": before.get(key), "after": after.get(key)}
            for key in fields if before.get(key) != after.get(key)]
```

**Acceptance:** separate model changes from price changes, name the two snapshots, and never claim a changed field caused the forecast move without controlled recomputation.

## F07 — Bullpen availability board

**Priority P1 · Effort M · Surface existing builder.** Show likely available relievers, workload, uncertainty, and late-inning exposure next to each matchup. Add an “if closer unavailable” scenario. Integrate `BullpenAvailabilityBuilder` with Today, rather than a new parallel dataset. Depends on B04/M09.

```python
def bullpen_board(relievers):
    required = {"team_id", "player_id", "availability_probability", "pitches_3d"}
    if not required <= set(relievers.columns):
        raise ValueError("Missing workload or availability fields")
    return relievers.sort_values(["team_id", "availability_probability"],
                                 ascending=[True, False]).assign(
        uncertainty=lambda x: 1 - abs(2 * x["availability_probability"] - 1))
```

**Acceptance:** distinguish observed workload from modeled availability; illness/injury is not inferred as a fact. Uncertainty here ranks ambiguous probabilities, not an estimated confidence interval.

## F08 — Weather and roof scenario explorer

**Priority P2 · Effort M · Extend weather/park context.** Show stadium-relative wind, temperature, roof observation time, and forecast uncertainty. Compare roof-open/closed or wind scenarios with a fitted environmental model. Weather coefficients must be learned, not invented in the UI.

```python
import numpy as np

def outfield_wind(speed_mph, wind_from_deg, home_to_center_deg):
    wind_to = (wind_from_deg + 180) % 360
    angle = np.deg2rad(wind_to - home_to_center_deg)
    return float(speed_mph * np.cos(angle))
```

**Acceptance:** verify bearings against stadium fixtures and meteorological “from” direction. No outdoor-weather adjustment for a confirmed closed roof. Integrate in Today and weather feature builders.

## F09 — First-five and first-inning market workspace

**Priority P2 · Effort L · Productize existing `market_variants.py`.** Present starter-focused F5 and lineup-focused NRFI/YRFI research beside full-game markets. Expose the different role of bullpen uncertainty. Independent quote, rules, and model validation are prerequisites; full-game rate × 5/9 is a labeled baseline.

```python
from src.models.market_variants import nrfi_yrfi_probability, price_first_five

def early_market_panel(first_five_dist, away_first_rate, home_first_rate):
    return {"first_five": price_first_five(first_five_dist),
            "first_inning": nrfi_yrfi_probability(away_first_rate, home_first_rate)}
```

**Acceptance:** F5 moneyline ties follow book-specific rules; no full-game quote reused for an early market. Evaluate first-inning lineups separately and label unsupported markets research-only.

## F10 — Correlation-aware Pick 6 explorer

**Priority P2 · Effort L · Extend existing simulation/optimization.** Let users inspect joint hit probabilities, payout tables, and why overlapping legs raise or reduce risk. A “diversify this ticket” action suggests alternatives without silently substituting players. Depends on joint simulated props and verified payout rules.

```python
import numpy as np

def ticket_distribution(leg_hits):
    hits = np.asarray(leg_hits, dtype=bool)
    if hits.ndim != 2 or hits.shape[1] != 6 or len(hits) == 0:
        raise ValueError("Expected simulations by six legs")
    return np.bincount(hits.sum(axis=1), minlength=7) / len(hits)
```

**Acceptance:** obtain rows from common game simulations, not independent per-leg sampling. Handle push, DNP, and void rules outside this binary kernel before calculating ticket payouts.

## F11 — User-controlled research watchlists

**Priority P2 · Effort M · New persistence/event interface.** Follow players, books, games, or market thresholds. Default to in-app notifications, deduplicate meaningful events, and let users choose channels later. Requires B07/B13; no notification is sent by this assessment.

```python
def watch_event(before, after, min_delta=0.02):
    if before["prediction_id"] == after["prediction_id"]:
        return None
    crossed = before["eligible"] != after["eligible"]
    moved = abs(after["probability"] - before["probability"]) >= min_delta
    return {"game_id": after["game_id"], "receipt_id": after["receipt_id"]} \
        if crossed or moved else None
```

**Acceptance:** thresholds are user preferences, repeated snapshots do not spam, and stale/non-actionable rows cannot create “bet now” alerts. Persist consent separately from the watch condition.

## F12 — Searchable baseball research workspace

**Priority P2 · Effort M · Extend Stats/Matchup.** Search one player/team across skill trends, splits, matchup context, props, and model inputs. Preserve stable player IDs through traded teams and name variants. Inspiration: [Baseball Savant expected-stat leaderboard](https://baseballsavant.mlb.com/leaderboard/expected_statistics).

```python
import unicodedata

def research_search(registry, query):
    def normalize(value):
        return "".join(c for c in unicodedata.normalize("NFKD", str(value))
                       if not unicodedata.combining(c)).casefold()
    q = normalize(query.strip())
    return registry.loc[registry["display_name"].map(normalize)
                        .str.contains(q, regex=False)] if q else registry.iloc[:0]
```

**Acceptance:** search returns candidate identities, never silently picks a same-name player. Add qualifiers, handedness, observed date, and stable IDs to results.

## F13 — Closing-line and execution-quality report

**Priority P1 · Effort M · Surface existing CLV/quotes modules.** Explain whether users obtained the shown price, whether it moved favorably, and whether the forecast beat a contemporaneous market baseline. Separate price quality, forecast quality, and realized outcome. Integrate in Performance.

```python
def same_contract_clv(entry_decimal, closing_decimal):
    if min(entry_decimal, closing_decimal) <= 1:
        raise ValueError("Decimal odds must exceed one")
    return {"price_return_advantage": entry_decimal / closing_decimal - 1,
            "break_even_move_pp": 100 * (1 / closing_decimal - 1 / entry_decimal)}
```

**Acceptance:** positive values indicate improved entry price under this explicit convention. Compare identical lines/rules; use de-vigged complete markets for forecast-baseline analysis. CLV alone does not prove a profitable model.

## F14 — Offline historical replay classroom

**Priority P2 · Effort M · Surface deterministic replay.** Pick an archived game and move an “as known then” clock through lineup and quote releases. Reveal the outcome only after recording a paper decision. Useful for debugging and teaching selection bias without hindsight leakage.

```python
def visible_at_clock(events, clock):
    eligible = events.loc[(events["available_at"] <= clock)
                          & (events["observed_at"] <= clock)]
    return (eligible.sort_values("observed_at")
            .drop_duplicates(["entity_id", "event_type"], keep="last"))
```

**Acceptance:** game outcomes remain hidden until their availability time, corrected data cannot travel backward, and replay uses fixed model versions. Integrate with `src/pipeline/replay.py` rather than live provider calls.

## F15 — Rotation-aware season and postseason outlook

**Priority P3 · Effort XL · Extend schedule outlook.** Offer a fan-facing projection beyond daily betting: expected wins, rotation scenarios, and postseason paths. Inspiration: [FanGraphs playoff odds guide](https://blogs.fangraphs.com/fangraphs-spotlight-use-our-playoff-odds-pages-like-a-pro/). Existing schedule simulation is a starting point, not a complete playoff qualification engine.

```python
from src.models.schedule_outlook import simulate_schedule_outlook

def wins_outlook(schedule, current_wins):
    projected = simulate_schedule_outlook(schedule, simulations=10_000, seed=42)
    return [{"team_id": r.team_id,
             "expected_final_wins": current_wins[r.team_id] + r.expected_wins,
             "low": current_wins[r.team_id] + r.win_low,
             "high": current_wins[r.team_id] + r.win_high}
            for r in projected]
```

**Acceptance:** verify remaining schedule and standings, model correlated roster/strength uncertainty, and implement official qualification/tiebreak rules before publishing playoff probabilities.

## F16 — “Why pass?” and decision-regret explorer

**Priority P1 · Effort M · New analysis over existing abstentions.** Make passing informative: missing price, uncertain lineup, marginal edge, or exposure cap. After settlement, compare predefined pass/bet policies across the entire opportunity universe; avoid cherry-picking missed winners. Integrate reasons in Home and policy research in Models.

```python
def reason_summary(decisions):
    rows = decisions[["decision_id", "action", "reason_codes"]].explode("reason_codes")
    return (rows.loc[rows["action"] == "abstain"]
            .groupby("reason_codes")["decision_id"].nunique()
            .rename("decisions").sort_values(ascending=False))
```

**Acceptance:** report all excluded opportunities with consistent quote availability, not only eventual winners. Any revised threshold must be tested on a later window before it changes live eligibility.
