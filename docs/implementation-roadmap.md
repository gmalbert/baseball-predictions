# Roadmap implementation ledger

Objective: implement every proposal and acceptance gate in [the prioritized roadmap](assessment-2026-10/07-prioritized-roadmap.md). The full objective remains active. No stage is declared complete from unit coverage alone.

## Current checkpoint

The first implementation pass addresses baseball state transitions, exact market contracts, coherent publication, independent calibration selection, and evaluation safeguards. Existing uncommitted user edits are preserved. No deployment, commit, model promotion, data purchase, or large training job has occurred.

Gold bundles now live under `data/gold/releases/<release_id>/`, selected by `data/gold/current.json`. There is no per-file compatibility alias: readers must pin one verified release. Candidate matchup forecasts are research-only until promotion and genuine forward evidence are integrated. Missing models produce blocked rows.

## Requirement coverage

| ID | Proposal | State | Evidence / remaining work |
|---|---|---|---|
| F01 | One actionable opportunity board | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| F02 | Downloadable decision receipts | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| F03 | Sportsbook comparison and attainable-price search | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| F04 | Lineup what-if laboratory | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| F05 | Paper and executed decision journal | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| F06 | “What changed?” forecast timeline | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| F07 | Bullpen availability board | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| F08 | Weather and roof scenario explorer | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| F09 | First-five and first-inning market workspace | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| F10 | Correlation-aware Pick 6 explorer | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| F11 | User-controlled research watchlists | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| F12 | Searchable baseball research workspace | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| F13 | Closing-line and execution-quality report | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| F14 | Offline historical replay classroom | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| F15 | Rotation-aware season and postseason outlook | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| F16 | “Why pass?” and decision-regret explorer | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| D01 | A native, consistent visual theme | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| D02 | A trustworthy header instead of model-score trophies | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| D03 | Compact game cards that wrap naturally | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| D04 | A table view for serious slate scanning | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| D05 | Probability intervals next to break-even | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| D06 | Visible, consistent filter controls | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| D07 | Accessible, explicit status vocabulary | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| D08 | Honest empty, unavailable, and loading states | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| D09 | Navigation organized around user goals | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| D10 | Shareable, validated view state | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| D11 | Consistent team identity and scorebook rhythm | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| D12 | Progressive disclosure that also saves work | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| D13 | Correct local dates and explicit time labels | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| D14 | Comparisons with consistent scales and sample sizes | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| D15 | An OCR review screen before prop analysis | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| D16 | Explain terms at the moment of use | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| B01 | One canonical read model for every surface | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| B02 | Atomic publication of a whole release | In progress | Immutable bundle publisher and pinned reader implemented with failure/concurrency/rollback tests; all consumers need migration. |
| B03 | Canonical game and market identity | In progress | Prediction point/participant/rules/push fields and exact quote policy matching implemented; provider and UI joins remain. |
| B04 | Bitemporal facts and source revisions | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| B05 | Resilient provider adapters with bounded retry | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| B06 | Freshness-aware caching and revision invalidation | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| B07 | Durable change events and notification outbox | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| B08 | Typed, bounded, versioned API resources | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| B09 | Append-only decisions, execution, and settlement revisions | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| B10 | Explicit analytical versus operational database boundaries | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| B11 | Reproducible model and data manifests | In progress | Release checksums/verified activation implemented; trusted model manifests and registry controls remain. |
| B12 | Data and decision health that users can inspect | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| B13 | Private user data and server-side authorization | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| B14 | Structured operational traces and latency budgets | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| B15 | Behavioral CI and disaster-recovery rehearsals | In progress | Semantic, publication-failure/concurrency, correction and calibration fixtures added; UI/export parity and restore rehearsal remain. |
| B16 | An executable capability inventory | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| M01 | Correct market semantics and final-game simulation | In progress | Final-game simulation and regulation separation implemented; Home path still needs migration. |
| M02 | Matchup-specific, roster-aware PA forecasts | In progress | Real rosters/pitcher plans and per-game model injection implemented; trained adapter, promotion and live wiring remain. |
| M03 | Forward-held-out calibrator selection | Implemented; acceptance audit pending | Four chronological roles and identity candidate implemented; held-out selection tests pass. |
| M04 | A proper market-offset residual benchmark | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| M05 | Recency-aware, hierarchically shrunk player talent | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| M06 | Discrete, exposure-aware prop distributions | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| M07 | Overdispersed joint run environments | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| M08 | Lineup uncertainty as a mixture of distributions | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| M09 | A state-dependent bullpen sequencing model | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| M10 | Starter exit hazards and strikeout exposure | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| M11 | Pitch repertoire versus hitter skill interactions | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| M12 | Context-adjusted bat-tracking skill changes | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| M13 | Chronological stacking with independent model families | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| M14 | Separate parameter, scenario, and outcome uncertainty | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |
| M15 | An execution-realistic, complete-season evaluation gate | In progress | Bitemporal team-form builder, posted-line labels, strict evaluation gates and unique backtest decisions implemented; legacy season builder/artifacts still need replacement. |
| M16 | Pitch-sequence world-model research with legal-state masks | Not yet verified | Implement and verify the proposal and its full acceptance criteria. |

## Verification evidence

- Final-game simulator / PA transition selection: 25 tests passed.
- Release publication failure, pinned-read consistency, concurrency and rollback: 4 tests passed.
- Gold publication, real-input forecast sensitivity, calibration and bundle loading: 12 tests passed (35 warnings; to be inspected).
- Temporal result corrections and posted-total/evaluation gates: 5 tests passed.
- Legacy overlapping-window and positive-selection settlement: 2 tests passed.
- Broader contracts/leakage/replay/unit regression is running; do not infer a pass before completion.

## Open Stage 0 work

- Replace the active legacy feature builder and precomputed historical performance artifacts; do not promote retrospective season-summary results.
- Route Home, Today, API and exports through the same immutable decision release; remove price/side inference from name and odds sign.
- Connect trained, point-in-time PA adapters to roster inputs and registry/evaluation gates; candidates remain research-only.
- Migrate readers and operational run summaries to the pinned release interface.
- Verify freshness, baseball date handling, empty/error states, UI/export parity, and recovery on the actual application.

## Rules consulted

Final-game logic distinguishes [MLB designated-runner rules](https://www.mlb.com/glossary/rules/designated-runner) from [postseason extra-inning rules](https://www.mlb.com/amp/news/mlb-extra-innings-rules-for-playoffs-2024-automatic-runners-and-pitch-clock.html). The [official baseball rules](https://content.mlb.com/documents/2/2/4/305750224/2019_Official_Baseball_Rules_FINAL_.pdf) supply the walk-off home-run exception. Competition/season rules must be configured explicitly; simulation is still a simplified terminal-PA model, not a complete fielding/baserunning engine.
