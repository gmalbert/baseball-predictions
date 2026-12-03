# Current-site assessment

## Scope and evidence

Reviewed the entry point, all seven page files, shared utilities, v2 UI/service boundaries, model training/calibration, score distributions, PA models, market variants, gold publication, catalog, decision policy, configuration, CI, and representative tests. Read the existing roadmap to avoid presenting established capabilities as wholly new work. Code anchors below refer to the working tree at review time; line numbers may move.

The local page suite rendered all eight entry points successfully. The contract/leakage/replay/unit selection passed 77 tests. This assessment combines source review, these runtime checks, focused mathematical probes, and external primary sources. It is not a measured production performance benchmark, a penetration test, or a full mobile/accessibility certification.

## Architecture and what is working

The app has two overlapping generations. `predictions.py`, `page_utils.py`, and the page scripts supply the main Streamlit experience with direct data loading and provider calls. `src/` supplies typed game/quote/prediction/decision contracts, normalization, point-in-time snapshots, a DuckDB catalog over Parquet, model bundles and checksums, chronological evaluation, quote replay, settlement, risk limits, health reporting, and read-only service/presenter abstractions.

The strongest assets are the explicit contracts, temporal leakage tests, deterministic replay, selection-matched decision policy, and coherent joint score distribution. Existing modules already cover calibration, stacking, uncertainty, bullpen features, lineup scenarios, first-five/first-inning markets, prop coherence, Pick 6 optimization, drift monitoring, and schedule outlooks. Many recommendations below therefore focus on production wiring, measurement, and user access. These newer temporal safeguards do not establish that the separate legacy feature builder is free from leakage; A21 identifies that gap.

The seven-page scope is sensible: schedule, statistics, matchup analysis, model inspection, performance, props, and methodology. Native tables and existing Plotly charts provide a practical base. CI already includes formatting, linting, targeted typing, tests, replay, dependency auditing, and documentation-link checks.

## Verified findings and their implications

| ID | Severity | Evidence | Implication and recommended response |
|---|---|---|---|
| A01 | P0 | `predictions.py:39–80`, `:150–175`, `:337–346`; `src/decisions/policy.py` | Home creates a separate historical RS/RA Poisson forecast and labels BET by edge alone. It does not use the canonical decision's quote age, actionable flag, interval, stake, and reason codes. Route all pages and exports through one service (B01, F01). |
| A02 | P0 | `predictions.py:237`; score matrix axes in `src/models/score_distribution.py:14–46` | When away is favorite, the branch assigns the home −1.5 cover probability to the away −1.5 recommendation. The matrix axes have not changed. Use home +1.5, then take the away-side probability; add asymmetric score fixtures (M01). |
| A03 | P0 | `predictions.py:168–169`; `src/models/score_distribution.py:23–30`; `src/models/market_variants.py` | The homepage independent-Poisson matrix retains ties. Home and away moneyline probabilities sum to less than one, while ordinary completed full-game MLB moneylines resolve through extra innings. Define final-game versus regulation markets explicitly. Do not classify regulation ties as full-game pushes (M01). |
| A04 | P0 | `predictions.py:289–292` | Over and under are clamped independently to 20–80%, losing the relationship with push mass and the claimed joint distribution. For extreme totals, displayed side probabilities plus the omitted push can exceed one. Preserve the distribution and account for pushes in EV (M01). |
| A05 | P0 | `src/pipelines/gold_publisher.py:59–104`, `:299–311` | The publisher instantiates one `FixedOutcomeModel` with league-average rates before looping over games. Team IDs only identify output rows; lineup/pitcher features do not change this model. Differences primarily reflect seeded Monte Carlo noise. Inject validated per-game models and provenance; block actionable neutral forecasts (M02). |
| A06 | P1 | `src/models/calibration.py:60–90`; `src/models/training.py:109–112` | Calibrators are fitted and ranked on the same calibration probabilities/targets. Flexible candidates can win through in-sample fit. The final test is separate, which is good, but calibrator selection still needs its own forward validation (M03). |
| A07 | P1 | `src/pipelines/gold_publisher.py:52–56`, `:308–311` | Each individual Parquet is atomically replaced, but the four-file release is not a transaction. A crash or concurrent reader can see mixed generations. Fixed `.tmp` names also collide between simultaneous writers. Publish immutable bundles and switch a single pointer (B02). |
| A08 | P1 | `page_utils.py:627–704`; `config/baseball.yaml`; `src/decisions/policy.py` | Home odds use a 30-minute cache while canonical policy rejects quotes older than 180 seconds. Cached provider records do not provide the full quote contract. Last fetch time must not masquerade as quote observation time. Unify source timestamps and recommendation eligibility (B01, B06). |
| A09 | P1 | `predictions.py:403–407`, `:469–472`; `page_utils.py:39–61` | Home joins provider odds by a fragment of the home team's display name. This omits opponent, date, and doubleheader identity. Replace with canonical game/selection/line IDs (B03). |
| A10 | P1 | `pages/6_Pick_6.py:203–249` | The main player analysis uses a normal approximation on ten recent observations, with a fixed 70/30 blend and clipped probabilities. Integer counts, heavy tails, exposure, and explicit pushes need a discrete model; newer prop modules are a better destination (M06). |
| A11 | P1 | `predictions.py:410–423` versus `:150–175` | The hero displays saved moneyline-model AUC/accuracy alongside recommendations generated by a different heuristic. A user can reasonably assume those metrics validate the shown recommendations. Display metrics for the active model run and evaluation period (D02, F02). |
| A12 | P1 | `pages/5_Performance.py:54–80`; `page_utils.py:772` | History is assembled from saved evaluation backtest objects. Copy says live picks will appear automatically, but this path does not demonstrate a live ledger join. Separate research/backtest, published decision, and executed wager histories (F05, B09). |
| A13 | P2 | `src/evaluation/walk_forward.py:20–49` | Default folds start testing in July. This can omit April–June and early-season operating conditions from default forward evaluation. Add complete season-phase folds and snapshot/market cohorts (M15). |
| A14 | P2 | `predictions.py:458`; `src/ui/components.py:39` | Manual UTC minus four hours is wrong outside daylight-saving time; the existing `local_time` helper uses timezone information. Reuse it and derive the selected baseball day in the configured timezone (D13). |
| A15 | P2 | `page_utils.py:705–737`; Stats/Pick 6 cache decorators; page tab bodies | Home eagerly loads several large tables. Several caches have no version argument or TTL; collapsed tabs still compute by default. Measure load/rerun timing, load per page, and invalidate by bundle revision (B06, D12). |
| A16 | P2 | `predictions.py:89–100`, `:337–368`; `.streamlit/config.toml` | Hardcoded CSS and custom HTML duplicate design rules; status colors carry meaning, and five-column KPI strips plus nested market columns are likely dense on narrow screens. Native components, theme tokens, textual states, and responsive rows are suitable improvements (D01, D03, D07). This is a source-based judgment pending pixel review. |
| A17 | P2 | `src/api/service.py:47–63`; `src/catalog/database.py:15–31` | Optional API has a generic route, no response model/pagination/auth contract, and maps unknown resources to 400. Catalog connections default to write-capable. Clarify boundaries before multiple workers or private user features (B08, B10, B13). |
| A18 | P2 | README mentions `src/bankroll/kelly.py` and `src/data/`; current tree uses `src/backtesting` and `src/contracts` | Documentation describes paths and completion states that differ from the implementation. Treat roadmap status as intent until code and runtime evidence agree; generate capability inventory (B16). |
| A19 | P0 | `src/models/game_simulator.py:79–145` | Simulator requests literal batter/pitcher placeholders, plays both halves of nine innings, and returns unresolved ties. Its docstring mentions extra frames/walk-offs, but the loop does not implement them. Real lineup rotation, inning/score state, bottom-ninth skipping, walk-offs, and applicable extra-inning rules are necessary before final-game market use (M01/M02). |
| A20 | P0 for performance claims | `src/evaluation/backtester.py:126–127`, `:194`, `:221`; `scripts/run_evaluation.py:119–152` | Legacy evaluation uses overlapping 200-game test windows with a 100-game step, potentially repeating wagers in aggregate results. The script omits actual moneyline quotes and passes `total_line` as totals odds; current backtester correctly skips missing odds, so stale script comments about default −110 are no longer true. Rebuild audited price/selection-matched results; do not assume saved artifacts satisfy newer rules (M15). |
| A21 | P0 for model performance claims | `src/models/features.py:383–425` | The legacy builder joins whole-season standings, pitching, and batting summaries into games using season/team keys, with no game-time availability cutoff. Earlier games receive information accumulated later in that season. A chronological train/test split cannot repair features containing future information. Replace these with point-in-time rolling/expanding aggregates and audit every feature's availability before recomputing reported scores (M15). |
| A22 | P0 for sportsbook totals claims | `src/models/features.py:462–468` | The legacy `went_over` target is `total_runs > home_RS_G + away_RS_G`, not the posted total. It also inherits A21's season-summary hindsight. Predicting this surrogate is a distinct research task; it does not validate over/under at an offered sportsbook line. Use the decision-time actual line and explicit push/rules semantics, or label the model as a surrogate task (M01/M15). |
| A23 | P1 | `pages/7_Info.py:48–54`; deployed About view; actual Home model in `predictions.py:150–175` | About describes Home as a W%-based logistic model with a `win_prob^1.4` cover heuristic, while the current source uses independent Poisson scores. The same About table puts a +120 price requirement in a “Min Edge” column. Generate methodology from the active capability/model registry and distinguish price eligibility, probability edge, and stake sizing (B16/D02). |

## Page-by-page product review

| Page | Keep | Improve first | Distinctive next step |
|---|---|---|---|
| Home | Schedule overview and game drill-down | Canonical eligible opportunities, compact hierarchy, correct quote/market semantics | Decision receipts plus a “what changed” feed |
| Today | Rich weather, lineup, pitcher, park, and bullpen context | Label observed versus inferred context; carry one game/snapshot identity | Lineup and bullpen impact timelines |
| Stats | Current-season fallback and broad tables | Explicit sample sizes, qualifiers, searchable comparison, dataset age | Player skill-change radar linked to matchups |
| Matchup Analysis | H2H and rolling trends | Avoid overstating small H2H samples; show league/shrunk baselines | Pitch repertoire versus projected batting order |
| Models | Importances, calibration, research rankings | Active model/version and truly forward scores; mark feature search results exploratory | Champion/challenger results and slice diagnostics |
| Performance | History, curves, bankroll tools | Distinguish backtest, published, and executed; record pushes/voids and CLV | Decision journal and error attribution |
| Pick 6 | OCR-assisted entry, registry, optimizer | Confirm OCR identity/line, discrete probabilities, correlated outcomes | Editable exposure/payout scenarios |
| Info | Sources and methodology | Accurate active capability inventory and model cards | Transparent release/data change log |

## Design direction

Use a modern scorebook/workbench feel: navy ink, warm neutral background, restrained teal accents, clear tabular numerals, team identity for orientation, and data first. Show the decision, price, model probability, uncertainty, and freshness together. A compact slate should be the default; expose the full research context on demand. Use distinct words for “model probability,” “break-even probability,” “estimated EV,” and “prediction interval.” Probability is not confidence in the estimated probability.

Recommended primary flow: choose date/books → scan eligible markets → inspect decision receipt → compare scenario/price changes → save a paper or executed journal entry → review settled results. Secondary flow: research a player → compare skills and exposure → inspect matchup → evaluate a prop. A game detail view should retain the same game ID, snapshot, and model run through both flows.

## Deployment and visual-review limits

The repository's keep-alive workflow names [the deployed app](https://baseball-predictions.streamlit.app/). A public web fetch failed with a redirect loop, but the in-app browser successfully loaded it. Rendered page text was inspected across all eight top-level destinations; desktop screenshots were inspected for Home, Stats, Models, Matchup Analysis, Performance, and Pick 6. These are observations of those views, not proof that deployment matches the local working tree or that every subtab/user journey works.

Home displayed October 2, 2026; zero games, unavailable odds, AUC 0.6354, and 60.0% accuracy. The initial client date was October 1 and later updated to October 2 during the review, so the displayed date alone does not establish a timezone defect. The source's host-date/fixed-offset handling still warrants the explicit tests in D13. Its no-games message combined a valid empty schedule with provider failure, and the five-column odds-source value was visibly truncated. Stats displayed a 2026 30-team table without a visible dataset refresh timestamp in the inspected header; wide table columns extended beyond the visible table area. Performance displayed 18,059 backtest picks, +2,034.18 units, and 15.5% average edge, while the visible ledger sample used −110 for both moneyline and totals rows. Those are displayed artifact values, not verified returns or evidence that every stored price is synthetic. Missing provenance makes independent historical-price verification necessary.

Models displayed a feature matrix described as built from season-level statistics and a moneyline model described as using a chronological split with “no lookahead.” The local builder in A21 does not support that assurance. Its totals table labels the output as probability of exceeding an expected total, which is useful distinction, but sportsbook applicability still needs A22's target audit. Today displayed one message combining an empty schedule with an unreachable MLB Stats API; these should be separate states.

Matchup Analysis showed an understandable two-team selector and 99-game Angels/Astros history, with results connected across several seasons on a single runs chart. Add season separation or point-based displays and make historical description distinct from a current matchup projection. About exposed the stale methodology in A23. Neither the selected teams' displayed record nor provider-source descriptions were independently revalidated against raw external data.

Local AppTest renders provide script-level evidence across all eight entry points. Mobile overflow, complete keyboard navigation, measured color contrast, controlled cold-start timing, and deployed model/data revision parity still need a dedicated acceptance pass. No local web server was started for this assessment.

## Existing checks do not close these gaps

Passing smoke tests demonstrate absence of exceptions under their fixtures. They do not test an away favorite's handicap orientation, completed-game moneyline mass, display/export parity, mixed artifact generations, calibrator-selection optimism, neutral forecast attribution, or the legacy season-summary feature/target wiring. Add focused fixtures for those cases before broadening model scope. No probability/ROI performance claim is warranted from source inspection alone.

## Suggested architecture

```mermaid
flowchart LR
  A[Provider observations] --> B[Canonical IDs and observed times]
  B --> C[Point-in-time feature snapshot]
  C --> D[Validated matchup model]
  D --> E[Joint outcomes and market pricing]
  B --> Q[Actionable quotes]
  E --> P[Decision and exposure policy]
  Q --> P
  P --> R[Immutable release and receipt]
  R --> U[Home Today API exports]
  R --> L[Published and execution ledger]
  L --> V[Settlement CLV forward evaluation]
  V --> D
```

Retain Streamlit for the current research/decision experience. A separate web frontend becomes justified by measured navigation, mobile, public-search, or real-time constraints—not by the existence of newer frameworks. Retain DuckDB/Parquet for analytical snapshots; introduce an operational database only when concurrent durable user writes require it.

## Validation appendix

Baseline commands executed with the existing project environment:

```powershell
.venv/Scripts/python.exe -m pytest -q tests/ui/test_streamlit_pages.py --disable-warnings
.venv/Scripts/python.exe -m pytest -q tests/contracts tests/leakage tests/replay tests/unit --disable-warnings
```

Results: 8 page tests passed; 77 selected core tests passed, 28 warnings. The rest of the test tree, lint/type checks, and dependency audits were not rerun for this documentation-only change.

Focused probes extracted the existing homepage recommendation function without launching the UI and supplied deterministic score matrices. For an away favorite winning 5–3, displayed away −1.5 probability was **0**, while the correctly oriented contract probability was **1**. For exactly nine total runs at a line of nine, displayed clamped over + under + actual push mass was **1.4**. An all-tie regulation matrix produced home + away moneyline mass **0**, demonstrating the need for a final-game distribution. These probes establish concrete semantic problems; the artificial matrices are testing fixtures, not estimates for real games.

Documentation checks confirmed exactly 16 proposals in each category and code/priority/acceptance criteria in every section. All 61 Python proposal blocks compiled, and the single theme TOML parsed. Twenty-three representative kernels were executed against deterministic examples: receipt hashing, lineup comparison, snapshot diff, wind direction, ticket hit counts, CLV signs, interval plotting, market-key normalization, health age, handicap orientation, final-market EV, market offset fitting, talent shrinkage, count-prop mass, run/lineup mixtures, reliever weights, exit hazards, repertoire shrinkage, skill-change residuals, uncertainty decomposition, the evaluation gate, and legal-state masks. All passed. The revised evaluation gate accepted a valid row and rejected seven fixtures covering missing prices/lineage, future quotes/features/models, and repeated contracts. Runtime tests used synthetic fixtures solely to validate example behavior.

Repository Markdown-link validation passed. The two SQL proposal blocks were reviewed as schema/query examples but not executed against a provisioned PostgreSQL or deployed catalog. UI snippets were checked against installed Streamlit signatures and syntax, but were not integrated into the current pages; complete UI journeys, service adapters, authentication, publication durability, and learned-model quality remain implementation work.
