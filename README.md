<img src="https://raw.githubusercontent.com/gmalbert/baseball-predictions/main/data_files/logo.png" width="200" alt="Betting Cleanup logo">

# Betting Cleanup

MLB betting analytics platform for daily wagering insights, model backtesting, and live odds recommendations.

> **The site is now a pure static React app** (see `site/`) — no Streamlit, no runtime backend.
> It is hosted on **Cloudflare Pages** and its data is refreshed **nightly via GitHub Actions**.
> The Python code in this repo remains as the data pipeline that runs in CI.

## Architecture

- **Static React site (`site/`)** — Vite + React 19 + TypeScript SPA deployed to Cloudflare Pages.
  - `site/src/pages/` — the 8 routes (Home decision board, Today, Pick 6, Stats, Matchup, Models, Performance, About)
  - reads **only static JSON** from `site/public/data/` (fetched at runtime, no server)
  - charts render with plotly.js — the same engine the old Streamlit app used
  - Pick 6 screenshot OCR runs fully client-side via tesseract.js
- **Data export (`scripts/export_static_site_data.py`)** — freezes every runtime pull
  (MLB schedule, standings, ESPN odds, weather, umpires, IL, rest days, decision releases,
  Retrosheet game logs, Pick 6 player logs) into `site/public/data/`.
  Run it locally with `python scripts/export_static_site_data.py` (add `--skip-live` offline).
- **Nightly pipeline (`.github/workflows/`)**:
  - `ingestion.yml` (12:00 UTC) — Savant/current-season/reference refresh → precompute → models → picks
  - `site-deploy.yml` (13:30 UTC) — export static JSON → validate build → commit;
    the push triggers Cloudflare Pages (Git-connected) to pull from GitHub and publish
  - `weekly_mc.yml` (Mon 05:00 UTC) — in-season point-in-time model evaluation ([archive setup](#weekly-mlb-model-evaluation))
  - `ci.yml` — ruff/mypy/pytest plus a React `site` build job (data-only pushes excluded)
- **No Streamlit anywhere**: the retired Streamlit app (`predictions.py`, `pages/`,
  `page_utils.py`) and its dependency were removed; the data pipeline
  (`retrosheet.py`, `src/ingestion/live_context.py`) is plain pandas/requests.


## Feature Summary

### Daily Predictions
- `predictions.py` home:
  - Daily game schedule with lineups, SP matchup, status
  - Per-game recommendations (Moneyline, Run Line, Over/Under)
  - Odds harvest from ESPN live API (plus ESPN core event odds fallback)
  - Live Odds API multi-book feed via `ODDS_API_KEY` / `st.secrets` and auto fallback to saved CSV
  - Deep link button to game detail page on Today from main Home card
  - Edge-based bet signal (✅ BET, ➡ LEAN, ⛔ PASS)
  - Historical expected totals via Retrosheet `RS_per_G`
  - One-click page navigation tiles to deeper analysis

### Stats & Analysis
- Standings and team-level offensive/defensive boxscore trends
- Batting/pitching leaderboards with year filters and interactive charts
- Head-to-head series history and 30/60/90-day rolling records
- Game Context factors in Today detail view:
  - park factor, umpire park run environment, bullpen workload, platoon advantage, rest days, IL list
- Line movement, heavy favorite reactions, and situational splits

### ML Models and Backtest
- Underdog ML: upset moneyline model for +120 plus dogs
- Spread model: -1.5 / +1.5 win probability
- Totals model: over/under total, using ensemble blending and LightGBM/XGBoost
- Feature importance, calibration plots, confusion matrix, ROC-AUC
- Daily retrain pipeline via GitHub Actions + `scripts/train_models.py`

### Performance and Bankroll
- Backtests with trailing performance metrics (ROI, sharpe, max drawdown)
- Pick history and entry-level policies (confidence tiers: HIGH/MEDIUM/LOW)
- Kelly criterion calculator (`src/bankroll/kelly.py`) and bankroll growth simulation

### Recent updates
- Added live current-season support for 2026 team batting, team pitching, standings, and player leaderboards.
- Added early-season supplement handling for `batting_current.parquet`, `pitching_current.parquet`, `gameinfo_current.parquet`, and `teamstats_current.parquet`.
- Added reference-data ingestion for FanGraphs Guts! weights, FanGraphs park factors, and the Chadwick player registry.
- Added live fallback logic in Stats and Pick 6 pages so current-year data appears before a full precompute refresh.
- Updated nightly ingestion workflow and scheduler to refresh reference data automatically.

### Data Ingestion & Pipeline
- Custom ingestion scripts in `scripts/` and `src/ingestion/`:
  - `fetch_savant_leaderboards.py`, `build_parquet_data.py`, `precompute_data.py`
  - MLB Stats API, PyBaseball, Retrosheet, weather, odds sources
- Parquet conversion + schema validation in `src/data/` (future-proof type-safe schema)

## Models & Stats Roadmap (docs)

| Phase | Status | Focus |
|-------|--------|-------|
| 00-01 | done | dataset architecture + source catalog |
| 02-03 | done | ingestion pipeline, schema, preprocessing |
| 04    | done | model training (XGBoost, LightGBM, ensembles) |
| 05    | done | evaluation dashboards, calibration, error analysis |
| 06    | done | picks engine + daily betting recommendations |
| 07    | done | optional API support (`src/api/`), data queries |
| 08    | superseded | Streamlit UI replaced by the static React site (2026) |
| 09    | in progress | CI/CD, Docker, deployment hardening |
| 10    | in progress | risk management, bankroll optimization, live edge widener |

## Quick Start

### Static site (the product)

```bash
cd site
npm install
npm run dev        # local dev server
npm run build      # static bundle in site/dist/
```

The site needs the data bundle first: `python scripts/export_static_site_data.py`
(or `--skip-live` for an offline refresh from the committed parquets).

### Deploying to Cloudflare Pages (pulls from GitHub — no upload step)

Cloudflare Pages is connected to this repo via **Git integration**: every push
to `main` — including the nightly data-bundle commit from
`site-deploy.yml` — makes Cloudflare pull from GitHub, build the site, and
publish it. Nothing is uploaded from CI and no Cloudflare secrets are needed
in GitHub.

One-time setup (Cloudflare dashboard → Workers & Pages → Create → Pages →
**Connect to Git**):

1. Select the `gmalbert/baseball-predictions` repository.
2. Production branch: `main` (preview branches build automatically).
3. Build settings:
   - Framework preset: **Vite**
   - Root directory: `site`
   - Build command: `npm ci && npm run build`
   - Build output directory: `dist`
4. Node version: pinned to 22 via `site/.node-version` (picked up
   automatically; or set a `NODE_VERSION=22` project variable).

After that, deploys happen on their own: code pushes build immediately, and
the nightly workflow's data refresh commit (13:30 UTC) rebuilds the site with
fresh data every day during the season.

### Python data pipeline

```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/build_parquet_data.py       # one-off Retrosheet conversion
python scripts/precompute_data.py          # standings/leaders parquets
python scripts/export_static_site_data.py  # static JSON bundle
```

## Odds Behavior

- The nightly export pulls ESPN scoreboard + per-game odds
  (`sports.core.api.espn.com/v2/.../odds`) and freezes them into `today.json`
- The Odds API consensus (when `ODDS_API_KEY` is set) lands in `odds/latest.json` via the ingestion workflow
- If no odds are available, the game card shows `Unavailable` and the match remains in the schedule only

## Contributing

- Follow style and lint rules (ruff formatting) and type hints
- Add tests in `tests/` (mirrors `src/` structure)
- Model changes should include analysis notebook findings and updated contingency backtests

## Contact

For questions or feature requests, create an issue in GitHub with:
- Use case (model, market, UI)
- Sample game/date and your expected picker outcome
- Actual vs predicted output in the app


### Weekly MLB model evaluation

The weekly job runs only from MLB's regular-season opener through the last day
of the postseason, using the MLB calendar and the New York date. It will not
rebuild during spring training or the offseason. Legacy whole-season Savant
scripts are not scheduled: their same-season aggregates include information
not available before historical games.

To enable training, attach a **real timestamped** bundle named
`mlb-point-in-time.zip` to a release in this repository and set the Actions
repository variables `MLB_PIT_ARCHIVE_TAG` (release tag) and
`MLB_PIT_ARCHIVE_SHA256` (SHA-256 of the ZIP). The ZIP must contain
`games.parquet` (actual decision cutoffs), `result_facts.parquet` (completion and
availability timestamps), and `outcomes.parquet` (final labels) at its root.
Optional `quotes.parquet` supplies original observed offers for run-line and
totals evaluation. Without those offers those markets are reported unavailable.
Required field definitions are in `src/features/training_matrix.py` and
`src/features/team_history.py`. Do not substitute retrospective summaries or
guess timestamps. Use snapshots you are authorized to store in the repository's
release assets.

An unconfigured scheduled run reports a skip; an unconfigured in-season manual
run fails with the setup instructions. Invalid data or a bad checksum fails
closed. A valid run uploads research-only results and never replaces the
published models. Existing site data and other refreshes are unchanged.
