# Betting Cleanup — static React site

Pure client-side SPA (Vite + React 19 + TypeScript). No backend, no Streamlit:
every page reads static JSON from `public/data/`, which the nightly GitHub
Actions workflow (`scripts/export_static_site_data.py`) regenerates.

## Pages (feature parity with the retired Streamlit app)

| Route | Page | Data |
|---|---|---|
| `/` | Home — decision board | `decisions/*.json` |
| `/today` | Today — schedule + game drill-down | `today.json`, `gamelog/*.json`, `odds/latest.json`, `weather/venue_history.json` |
| `/pick6` | DraftKings Pick 6 (calculator, top picks, leaders, in-browser OCR) | `pick6/registry.json`, `pick6/{season}.json` |
| `/stats` | Stats — standings, team batting/pitching, leaders | `stats/*.json` |
| `/matchup` | Matchup analysis — H2H + rolling form | `gamelog/*.json` |
| `/models` | Models — betting features, ML models, evaluation, Savant research | `stats/standings/*.json`, `gamelog/*.json`, `models/*.json` |
| `/performance` | Performance — pick history, model performance, Kelly calculator | (live math; no data) |
| `/about` | About | static |

## Development

```bash
npm install
npm run dev
npm run lint
npm run build   # -> dist/
```

Regenerate the data bundle from the repo root:
`python scripts/export_static_site_data.py`
(`--skip-live` skips schedule/odds/weather network pulls).

## Deployment

Cloudflare Pages **Git integration** — the project is connected to the repo
(production branch `main`, root directory `site`, build command
`npm ci && npm run build`, output `dist`, Node pinned via `.node-version`).
Every push to `main`, including the nightly data refresh pushed by
`.github/workflows/site-deploy.yml` (13:30 UTC), is pulled from GitHub and
rebuilt automatically — no upload step, no Cloudflare secrets in CI.
