# Prioritized delivery roadmap

## First ten investments

This ranks work packages across the four categories. A package groups related proposals; it is not an additional proposal count. Start with correctness and observable parity before investing in new markets.

| Rank | Work package | IDs | Why now | Release evidence |
|---|---|---|---|---|
| 1 | Correct side/point/tie/push/final-game semantics | M01, B03, B15 | Wrong contracts invalidate probability and EV | Deterministic score, walk-off, extra-inning, and settlement fixtures |
| 2 | One canonical prediction/quote/decision path | B01, F01 | Pages and exports currently draw from different engines | Same IDs/side/point/action on every surface |
| 3 | Replace neutral gold forecasts with actual matchups | M02 | Team/lineup context does not currently drive published gold distributions | Real roster/pitcher inputs change output; neutral baseline explicitly non-actionable |
| 4 | Remove hindsight features and rebuild defensible evaluation | M15, F13 | Same-season summaries, surrogate totals labels, overlapping windows, and price assumptions undermine model/ROI claims | Per-feature as-of lineage, actual market targets, quote provenance, unique decisions, complete forward periods, execution/rule matching |
| 5 | Publish complete immutable releases | B02, B11 | Readers need a coherent model/data/decision generation | Failure injection plus receipt replay/rollback |
| 6 | Forward calibrator selection | M03 | In-sample selection can overvalue a flexible map | Later-window selection, separate final test, identity baseline |
| 7 | Visible freshness, honest states, correct baseball date | B06, B12, D08, D13 | Deployed zero-game/unavailable/date state is ambiguous | Distinct failure/empty states and DST/midnight fixtures |
| 8 | Decision receipts and reasons for passing | F02, F16, D05, D07 | Makes predictions inspectable and uncertainty understandable | Receipt reproduces decision; policy exclusions remain visible |
| 9 | Compact board and coherent visual hierarchy | D01–D04, D06, D12 | Current broad KPI strips/table density obscure useful information | Browser task completion, 390px layout, warm rerun measurements |
| 10 | Discrete props with verified OCR review | M06, M10, D15 | Current normal heuristic and parsed identity are weak prop boundaries | Integer/push/void/exposure fixtures and reviewed registry mappings |

## Stage 0: correctness and trustworthy measurement

**Scope:** B01/B02/B03/B11/B15, F01, M01/M02/M15. Support with D02/D08/D13 and the minimum B06/B12 freshness integration.

**Planning window:** approximately 3–6 engineering weeks for a staged first pass; roster-aware final-game simulation may extend beyond that. Do not treat the sum of all individual estimates as an independent schedule: the same contracts/view/replay infrastructure serve several proposals. Split delivery so semantic guards and research labels can ship before fully learned simulation.

**Exit criteria:** no actionable neutral forecasts; actual selection/point/rules recorded; Home/Today/export parity; complete release consistency; nonactionable stale/missing sources; no unsupported claims of model quality or executed ROI. Earlier features remain unchanged when future results are perturbed; every feature has as-of lineage. Totals claims use actual posted targets, with surrogate research tasks separately labeled. Preserve prior releases and user edits. If historical quotes are unavailable, keep a forecast-only evaluation and clearly mark profit calculations unavailable.

## Stage 1: make the existing platform useful end to end

**Scope:** F02/F03/F05/F06/F07/F13/F16; D01–D08/D12/D13/D15; B05/B06/B08/B09/B10/B12/B13; M03/M04/M05/M06/M08/M10/M14.

**Suggested delivery order:** receipts and board → book comparison and change timeline → audited history/journal → lineup/bullpen scenarios → improved discrete props. Private identity/storage work must precede private journal/watchlist launch. Calibration, shrinkage, and uncertainty run as evaluated challengers before replacing active models.

**Exit criteria:** a user can choose a date/books, inspect an exact decision, compare quote/scenario changes, save a paper record, and review a correctly settled outcome. Active-model metrics refer to the actual model shown, and OCR-edited rows require re-review.

## Stage 2: distinctive research workflows

**Scope:** F04/F08/F09/F10/F11/F12/F14; D09/D10/D11/D14/D16; B04/B07/B14/B16; M07/M09/M11/M12/M13. Complete any deferred foundational pieces from Stage 1.

**Suggested delivery order:** replay classroom and player workspace → what-if lineup/roof views → independently validated early markets → correlation-aware Pick 6 → user-controlled watchlists. Matchup pitch features and skill-change signals require data availability audits and stable measurement definitions.

**Exit criteria:** every new market has its own supported model, quote source, ruleset, forward evaluation, and availability state. No unsupported feature is advertised active. Event replay is idempotent and notification consent is explicit. Hypothetical scenarios cannot overwrite published decisions.

## Stage 3: season and sequence research

**Scope:** F15/M16; any M12 causal/measurement extensions that exceed a predictive residual feature.

**Gate:** fund only after reliable inputs, honest calibration, and measurable daily-workflow adoption. Start with a scoped experiment and a predeclared stop criterion. The neural model must beat compact state/Markov/PA baselines on complete-game metrics, not just next-event accuracy. Season outlook must implement schedule/rotation uncertainty and official qualification logic before exposing playoff odds.

## Success measures and experiment policy

| Area | Measure | Proposed target or rule |
|---|---|---|
| Market correctness | Probability mass, side orientation, outcome settlement | All deterministic contract fixtures pass; zero unlabeled unsupported market outputs |
| Consumer consistency | Display/API/export disagreement | Zero disagreement in release fixtures |
| Data trust | Eligible stale/non-actionable quotes | Zero by policy; report quote age from provider observations |
| Publication | Mixed-generation reads | Zero during failure/concurrency tests |
| Reproducibility | Receipt replay | Identical contract/probability/policy result for archived release inputs within documented numerical tolerance |
| Forecast quality | Paired forward log loss/Brier; slice calibration | Improve predeclared primary score over active model and appropriate market/simple baselines with reported uncertainty |
| Betting evaluation | Selection-matched executions, price provenance, unique decisions | Required before publishing comparable ROI; CLV and realized P/L reported separately |
| Product usability | Time to find an eligible market and its supporting evidence | Establish baseline with 5–8 user sessions; then target a meaningful reduction, rather than inventing current timing |
| Interface performance | Warm rerun, cold load, source latency | Measure p50/p95; proposed warm filter goal <1 second on representative hardware/data |
| Accessibility | Keyboard journey, contrast, 390px overflow, chart alternatives | Explicit acceptance checks; no certification claimed from source inspection |
| Operational recovery | Restore a verified release and replay a receipt | Define RTO/RPO after a timed rehearsal; no unsupported production guarantee |

Use date/game-block resampling for correlated observations and paired comparisons on the same games. Predeclare model-selection metrics, policy thresholds, slices, and data exclusions. Record every tested feature family, including unsuccessful variants, so search volume does not disappear from the model story. Keep the final holdout untouched until the choice is fixed; after looking at it, it becomes historical evidence rather than a perpetual fresh test.

## Data, access, and operating-cost checklist

Before implementing new sources, record provider permissions, historical availability, IDs, observation timestamps, revisions, quotas, retention, redistribution restrictions, and estimated storage/compute. Quotes with no credible time or matching contract can support informational views but not replayed execution claims. Avoid buying a stack of services before measuring what the present adapters cannot provide.

Partition large PA/quote histories and read only relevant dates/columns. Estimate simulation cost from actual roster-aware runs; cache complete predictions by immutable snapshot/model ID. Keep analytical data inexpensive in Parquet/DuckDB. Add a durable operational store and notification worker only when user writes and delivery justify them.

## Deliberate exclusions from the near-term release

Do not prioritize autonomous wager placement, a full frontend rewrite, indiscriminate live markets, invented probabilities for missing features, LLM narratives unsupported by receipts, or a large sequence-training run. Each diverts effort from known correctness/integration gaps. An explanatory assistant may later summarize a verified receipt, but the receipt—not generated prose—remains the source of numerical claims.

## Proposal coverage

- Features: F01–F16, all placed in Stages 0–3.
- Design: D01–D16, all placed in Stages 0–2.
- Backend: B01–B16, all placed in Stages 0–2.
- Models: M01–M16, all placed in Stages 0–3.

Individual priorities/effort and acceptance details live in the category documents. This roadmap supersedes no existing issue or roadmap automatically; merge chosen proposals into current planning after their dependencies are confirmed.
