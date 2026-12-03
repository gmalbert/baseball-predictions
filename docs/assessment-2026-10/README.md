# Betting Cleanup: assessment and enhancement portfolio

Assessment dates: October 1–2, 2026 (America/New_York). Repository: the current local working tree, including pre-existing uncommitted edits. This is a proposal package; examples are not deployed changes.

## Recommendation

Make Betting Cleanup a transparent baseball decision workspace: every recommendation should connect a matchup-specific forecast, an executable quote, an uncertainty estimate, and an auditable outcome. The repository already contains many of the building blocks. Connecting and validating them will create more value than adding another isolated predictor.

Start by removing whole-season hindsight from the legacy features and replacing surrogate totals targets with actual decision-time market contracts. Recompute performance with unique decisions and observed prices. In parallel, establish one prediction path across Home, Today, exports, and Performance; correct market semantics; replace neutral gold forecasts; and evaluate calibration on observations that did not fit the calibrator. Then build a compact opportunity board, decision receipts, and lineup/price change explanations. Keep advanced pitch-sequence models in research until they beat simpler alternatives in forward evaluation.

## Contents

| Document | Purpose |
|---|---|
| [Current-site assessment](01-current-site-assessment.md) | Architecture, strengths, verified defects, page review, and limits |
| [Feature enhancements](02-features.md) | 16 user-facing proposals, each with code and priority |
| [Design enhancements](03-design.md) | 16 interface proposals, each with code and priority |
| [Backend enhancements](04-backend.md) | 16 engineering proposals, each with code and priority |
| [Model enhancements](05-models.md) | 16 statistical proposals, each with code and priority |
| [Research and inspiration](06-research-and-inspiration.md) | Primary-source websites, GitHub projects, papers, and experts |
| [Delivery roadmap](07-prioritized-roadmap.md) | Cross-category sequencing, dependencies, and success measures |

**64 proposals total: 16 in each requested category.** IDs F01–F16, D01–D16, B01–B16, and M01–M16 are stable references. Related proposals intentionally describe different layers of the same capability rather than recommending duplicate implementations.

## Priority and effort conventions

- **P0 — correctness:** address before presenting affected outputs as actionable recommendations.
- **P1 — next release:** high user value or a necessary foundation once P0 is resolved.
- **P2 — subsequent release:** useful differentiation with additional data or integration work.
- **P3 — research:** speculative, costly, or dependent on evidence that does not yet exist.

Effort is a planning estimate for an experienced contributor: **S** = approximately 1–3 focused days; **M** = 4–10 days; **L** = 2–4 weeks; **XL** = more than a month. These estimates exclude buying data, access approvals, ongoing operation, and collecting a sufficiently long evaluation sample. Priority does not imply a profitability guarantee.

## How to use the code

Every proposal includes Python, SQL, TOML, YAML, or an API integration kernel. Python examples contain their imports or explicitly describe injected inputs. Most are deliberately small functions that can be adapted into the named integration point. Streamlit examples target the locally installed **1.61.1** and use current native APIs. Optional dependencies and new input fields are identified in the relevant proposal.

The examples are design scaffolds, not a completed production implementation. Syntax validation is reported separately from execution and statistical validation. A named proposed file is an intended destination, not a claim that the file exists today. Do not run all examples concatenated: each block has its own input contract.

## Validation performed

- Existing page smoke suite: **8 passed in 24.11 seconds**.
- Existing contracts, leakage, replay, and unit suites: **77 passed in 90.08 seconds**, with 28 warnings.
- These results establish a useful baseline; they do not establish market correctness, complete journey coverage, profitability, or deployed availability.
- The public URL was located in the keep-alive workflow. Web fetching encountered a redirect loop, but browser access succeeded. Rendered page text was reviewed across all eight destinations, with desktop screenshot review on six; observations and visual-review limits are recorded in the assessment.
- All **61 Python proposal blocks** compiled; the theme TOML parsed; all 64 proposal sections contain code, priority, and acceptance criteria. **23 representative example kernels** passed runtime checks. Repository Markdown links passed validation. These checks do not constitute production integration or statistical validation of the proposed enhancements.

No application logic, existing working-tree edits, credentials, account settings, or deployments were changed for this review. No commit or push was requested.
