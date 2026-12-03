# Research, comparable sites, GitHub, and experts

Sources were checked during this assessment. Links below point to original product pages, project repositories, author work, official documentation, or paper publication pages. Repository README claims are not independent replications. Preprints are explicitly research leads; neither a paper nor a competitor's marketing establishes Betting Cleanup's expected returns. Proposed adaptations are our inferences from the sources, not endorsements by their authors.

## Product inspiration

| Source | Observed idea | Recommended adaptation | Limits |
|---|---|---|---|
| [FanGraphs playoff-odds guide](https://blogs.fangraphs.com/fangraphs-spotlight-use-our-playoff-odds-pages-like-a-pro/) | Links projected strength, player depth charts, and time-varying season odds | F04/F15: make roster scenarios and forecast timelines navigable | Distinct product objective; do not imply access to proprietary projections or reproduction of FanGraphs probabilities |
| [Baseball Savant expected-statistics leaderboard](https://baseballsavant.mlb.com/leaderboard/expected_statistics) | Actual and expected batting metrics in a sortable research view | F12/D14: compare process versus results with qualifiers and shared scales | Expected contact statistics are not by themselves complete game or wager probabilities |
| [Savant bat-tracking leaderboard](https://baseballsavant.mlb.com/leaderboard/bat-tracking) | Bat-speed and swing-quality measurements exposed as a research surface | M12/F12: context-adjusted skill changes linked to player matchups | Measurement context and availability change; feature access must be verified before implementation |
| [OddsJam betting-tools hub](https://dev.oddsjam.com/betting-tools) | Price comparison, EV-oriented views, and tracking workflows | F03/F05/D04: exact-contract book comparison and execution journal | Borrow the workflow, not promotional profitability language; no vendor pricing claim made here |
| [Betting Cleanup deployed site](https://baseball-predictions.streamlit.app/) | Existing schedule, stats, history, and Pick 6 experience | Preserve familiar destinations while connecting identity/provenance and reducing density | Browser observations are snapshot-specific and do not establish repository/deployment parity |

**Creative synthesis:** the most useful differentiator is a “forecast receipt + what changed + why pass” experience. Users can see exactly which inputs and price supported a decision, understand a later revision, and review both chosen and excluded opportunities. This follows transparency and workflow ideas above but is a product proposal for this site, not a copied product claim.

## GitHub projects reviewed

| Project | What was reviewed | Useful pattern | Recommendation |
|---|---|---|---|
| [jldbc/pybaseball](https://github.com/jldbc/pybaseball) | Public repository overview and caching guidance | Baseball data retrieval and reusable cached research data | Already a dependency: strengthen provider contracts, source timestamps, and B05/B06 rather than add a second extraction layer |
| [BillPetti/baseballr](https://github.com/BillPetti/baseballr) | Public repository overview/function ecosystem | Broad baseball-source coverage and domain-aware utilities | Use as a reference to audit Python source coverage/definitions; compare semantics before porting any transformation |
| [dgrifka/baseball_game_simulator](https://github.com/dgrifka/baseball_game_simulator) | Repository overview and simulator framing | Game simulation as an explainable analytics product | F14/M02: use replay and simulation inspection; independently validate baseball rules and lineup assumptions |
| [NATEBAGS/mlb-probabilistic-models](https://github.com/NATEBAGS/mlb-probabilistic-models) | README architecture, model inventory, and evaluation claims | Separate live/first-inning/total-base models, chronological splits, calibration and market comparisons | M06/M15/M16: useful experiment patterns. Reported numerical performance is author-reported and was not reproduced here |
| [mlflow/mlflow](https://github.com/mlflow/mlflow) | Project overview | Experiment tracking and model lifecycle interfaces | Optional B11 adapter once local manifests become hard to search; avoid adopting a large platform just to store a few models |
| [evidentlyai/evidently](https://github.com/evidentlyai/evidently) | Project overview | Automated data/model quality and drift reporting | B12/B14: compare monitoring capabilities against existing PSI/health modules; add only gaps that users/operators need |

No external source code was copied into the app or executed. Before adopting implementation code, inspect the relevant license, attribution obligations, dependency footprint, test coverage, and active maintenance. A repo's public existence is not permission to reuse its data or bypass a provider's access constraints.

## Papers and expert work

### R01 — Calibration as a measurable operating property

[Guo, Pleiss, Sun, and Weinberger, *On Calibration of Modern Neural Networks*, ICML 2017](https://proceedings.mlr.press/v70/guo17a.html) studies miscalibration and post-processing methods, including temperature scaling. The published experiments concern other classification domains, so the implication here is to measure calibration, not presume their best method transfers to MLB. **Apply to M03/M13:** include identity as a candidate and select methods on independent forward observations.

[Kull, Silva Filho, and Flach, *Beta calibration*, AISTATS 2017](https://proceedings.mlr.press/v54/kull17a.html) introduces a richer parametric map and discusses pitfalls of logistic calibration and isotonic fit in smaller samples. **Apply to M03:** existing beta calibration is worth retaining; its in-sample selection score is not sufficient evidence of superiority.

### R02 — Time-series uncertainty requires different assumptions

[Zaffran, Feron, Goude, Josse, and Dieuleveut, *Adaptive Conformal Predictions for Time Series*, ICML 2022](https://proceedings.mlr.press/v162/zaffran22a.html) investigates adaptive interval methods under temporal dependence/shift, including an electricity-price case study. **Apply to M14:** experiment with online interval coverage for runs/counts and report coverage by season phase. Do not equate a conformal interval for an observed target with an interval for an unobserved true win probability.

### R03 — Attribution is an explanation, not causal proof

[Lundberg and Lee, *A Unified Approach to Interpreting Model Predictions*, NeurIPS 2017](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html) supplies the SHAP framework for individual prediction attribution. **Apply to F02/F06:** optionally attach local feature contributions to a receipt. Correlated baseball features can make explanations sensitive to their reference distribution; a feature attribution does not establish that changing the feature would cause the predicted change.

### R04 — Simple projection baselines and shrinkage

[Tom Tango's Marcel explanation](https://www.tangotiger.net/archives/stud0214.shtml) describes recency weighting and regression toward a league baseline. **Apply to M05:** retain a simple projection benchmark that stronger models must beat. The age/weight constants in this historical explanation are not prescribed 2026 production parameters.

[Jim Albert's *Revisiting Efron and Morris's Baseball Study*](https://baseballwithr.wordpress.com/2016/02/15/revisiting-efron-and-morriss-baseball-study/) revisits a classic baseball shrinkage example using Bayesian random-effects/prediction. **Apply to M05/M11:** partial pooling helps prevent small recent or matchup samples from dominating. This supports the modeling principle, not a claim of the exact improvement for this dataset.

[Jim Albert, *Batting Average as the Product of Two Rates: Skill, Luck, and the Disappearance of the .400 Hitter*](https://arxiv.org/abs/2609.38693) is a recent preprint available at review time. It decomposes batting average into strikeout avoidance and finishing performance and studies shrinkage. **Optional follow-up for M05/M06:** compare a two-stage contact/finishing model to direct batting-average features; independently reproduce before adopting.

### R05 — Bat tracking needs contextual interpretation

[Scott Powers and Ronald Yurko, *Swinging, Fast and Slow*, 2025 preprint](https://arxiv.org/abs/2507.01238) addresses how count, pitch location, swing timing, and intent complicate bat-speed/length interpretation. It develops a hierarchical framework and a causal analysis with assumptions. **Apply to M12:** use adjusted residual trends and validate their predictive gain. The proposal's small residual helper is not an implementation of the paper's causal method.

### R06 — Sequence models are a longer-term research option

[Ahn, Du, Zhang, and Kang, *Neural Sabermetrics with World Model*, 2026 preprint](https://arxiv.org/abs/2602.07030) explores autoregressive baseball event prediction from pitch sequences and evaluates next-event behavior. **Apply to M16:** investigate constrained sequence encoders after dependable labels/state transitions exist. Its next-pitch/swing results do not establish calibrated final-game forecasts, attainable betting returns, or cost effectiveness for this project.

## Engineering and interface references

- [DuckDB LTS concurrency documentation](https://duckdb.org/docs/lts/connect/concurrency) supports the distinction between same-process read/write use and multiple read-only processes. **B10:** immutable analytical snapshots or an explicit operational store; a local thread lock cannot solve every deployment pattern.
- [FastAPI additional responses](https://fastapi.tiangolo.com/advanced/additional-responses/) describes response schemas/status documentation. **B08:** explicit resource contracts and unavailable/error states.
- [W3C WCAG 2.2 quick reference](https://www.w3.org/WAI/WCAG22/quickref/) supplies accessibility requirements and techniques. **D01/D07:** measured contrast, semantic labels, keyboard/focus behavior, and textual chart alternatives.
- [Streamlit API reference](https://docs.streamlit.io/develop/api-reference), plus locally installed Streamlit **1.61.1** reference files, informed native navigation, wrapping containers, dataframe configuration, caching, and conditional rendering examples. **D03/D04/D09/D12/B06:** use version-matched signatures rather than assuming an online latest example fits the deployed environment.

## What this research changes about priorities

It strengthens the case for provenance, calibration, sensible baselines, shrinkage, and temporal evaluation. It does not justify an immediate neural-model rewrite. Competitors' most reusable advantage is a coherent workflow: find, inspect, compare, record, and review. The current repository can support that with focused integration work, while lineup/roster-aware simulation becomes the next statistical differentiator.
