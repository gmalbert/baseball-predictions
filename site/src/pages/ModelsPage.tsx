import { useEffect, useMemo, useState } from 'react'
import { Alert, DataTable, DownloadButton, Expander, Metric, Select, Tabs, toCSV } from '../components/ui'
import Plot from '../components/Plot'
import { loadJSON } from '../lib/data'
import { correlationMatrix, loadSeasonRange, lowess } from '../lib/analytics'
import { useSeasonRange } from '../lib/seasonRange'
import type {
  ForwardReport,
  GameLogRow,
  McRankingRow,
  McTrialRow,
  SeasonsIndex,
  StandingsRow,
  SavantMetricRow,
  FeatureRow,
} from '../lib/types'

const CHART_FONT = { family: 'Source Sans 3, sans-serif', size: 13, color: '#12233D' }

const BASELINE_AUC: Record<string, number> = { moneyline: 0.6253, spread: 0.6304, totals: 0.6157 }

/* ── Betting Features tab ───────────────────────────────────────── */

const NUM_FEATS: (keyof FeatureRow)[] = [
  'home_wpct', 'away_wpct', 'wpct_diff', 'pyth_diff',
  'home_rsg', 'home_rag', 'away_rsg', 'away_rag',
  'rs_advantage', 'ra_advantage', 'home_win', 'total_runs',
]

const READABLE_FEATS = [
  'Home Win %', 'Visitor Win %', 'Win % Diff', 'Pyth W% Diff',
  'Home RS/G', 'Home RA/G', 'Visitor RS/G', 'Visitor RA/G',
  'RS Advantage', 'RA Advantage', 'Home Win?', 'Total Runs',
]

function BettingFeaturesTab({ seasons }: { seasons: number[] }) {
  const [season, setSeason] = useState<number>(0)
  const [features, setFeatures] = useState<FeatureRow[] | null>(null)
  const [hfa, setHfa] = useState<{ season: number; home_win_pct: number }[] | null>(null)
  const [tempData, setTempData] = useState<{ temp: number; total_runs: number }[] | null>(null)
  const { minYear, maxYear } = useSeasonRange()

  useEffect(() => {
    if (seasons.length && !season) setSeason(seasons[seasons.length - 1])
  }, [seasons, season])

  useEffect(() => {
    if (!season) return
    setFeatures(null)
    Promise.all([
      loadJSON<StandingsRow[]>(`stats/standings/${season}.json`).catch(() => [] as StandingsRow[]),
      loadSeasonRange(season, season),
    ]).then(([standings, games]) => {
      // parity: pages/4_Models.py runtime join of gameinfo with team-season standings
      const ts = new Map(standings.map((r) => [r.team, r]))
      const rows: FeatureRow[] = []
      for (const g of games) {
        const ht = ts.get(g.hometeam)
        const vt = ts.get(g.visteam)
        if (!ht || !vt) continue
        rows.push({
          date: g.date,
          home_team: g.hometeam,
          away_team: g.visteam,
          home_wpct: ht.WPct,
          away_wpct: vt.WPct,
          home_rsg: ht.RS_per_G,
          away_rsg: vt.RS_per_G,
          home_rag: ht.RA_per_G,
          away_rag: vt.RA_per_G,
          home_pyth: ht.PythWPct,
          away_pyth: vt.PythWPct,
          wpct_diff: ht.WPct - vt.WPct,
          pyth_diff: ht.PythWPct - vt.PythWPct,
          rs_advantage: ht.RS_per_G - vt.RS_per_G,
          ra_advantage: vt.RA_per_G - ht.RA_per_G,
          daynight: g.daynight ?? '',
          attendance: g.attendance,
          temp: g.temp,
          windspeed: g.windspeed,
          home_win: g.wteam === g.hometeam ? 1 : 0,
          total_runs: g.total_runs,
        })
      }
      setFeatures(rows)
    })
  }, [season])

  // HFA by season + temperature sample (from the season-range game logs)
  useEffect(() => {
    setHfa(null)
    setTempData(null)
    loadSeasonRange(Math.min(minYear, maxYear), Math.max(minYear, maxYear)).then((games: GameLogRow[]) => {
      const bySeason = new Map<number, { wins: number; games: number }>()
      for (const g of games) {
        const e = bySeason.get(g.season) ?? { wins: 0, games: 0 }
        if (g.wteam === g.hometeam) e.wins += 1
        e.games += 1
        bySeason.set(g.season, e)
      }
      setHfa(
        Array.from(bySeason.entries())
          .sort((a, b) => a[0] - b[0])
          .map(([s, e]) => ({ season: s, home_win_pct: e.wins / e.games })),
      )
      // parity: temp_df = games with temp & total_runs, temp > 0; sample ≤5000 (seeded)
      const tempRows = games
        .filter((g) => g.temp !== null && g.temp > 0 && g.total_runs !== null)
        .map((g) => ({ temp: g.temp as number, total_runs: g.total_runs }))
      if (tempRows.length > 100) {
        if (tempRows.length > 5000) {
          // deterministic LCG sample (mirrors pandas sample(min(5000, n), random_state=42))
          let seed = 42
          const rand = () => {
            seed = (seed * 1664525 + 1013904223) % 4294967296
            return seed / 4294967296
          }
          const picked: { temp: number; total_runs: number }[] = []
          const need = 5000
          for (let i = 0; i < tempRows.length && picked.length < need; i++) {
            if (rand() < need / tempRows.length) picked.push(tempRows[i])
          }
          setTempData(picked)
        } else {
          setTempData(tempRows)
        }
      } else {
        setTempData(null)
      }
    })
  }, [minYear, maxYear])

  const corr = useMemo(() => {
    if (!features || features.length === 0) return null
    const matrix = features.map((r) => NUM_FEATS.map((k) => Number(r[k as keyof FeatureRow])))
    return correlationMatrix(matrix)
  }, [features])

  const trend = useMemo(() => {
    if (!tempData) return null
    const xs = tempData.map((d) => d.temp)
    const ys = tempData.map((d) => d.total_runs)
    const { x, yhat } = lowess(ys, xs)
    return { x, yhat }
  }, [tempData])

  return (
    <div>
      <h3>Betting Features</h3>
      <Alert kind="warning">
        This season-summary view is descriptive research. It contains hindsight and is excluded from
        forward model evaluation.
      </Alert>
      <div style={{ maxWidth: 240 }}>
        <Select label="Season" value={season} options={seasons} onChange={setSeason} format={String} />
      </div>
      {features === null ? (
        <div className="spinner" aria-label="loading" />
      ) : (
        <div>
          <p>
            <strong>{features.length}</strong> games in {season} with full feature coverage.
          </p>
          <DataTable
            columns={['date', 'Visitor', 'Home', 'Home Win %', 'Visitor Win %', 'Home RS/G', 'Home RA/G', 'Visitor RS/G', 'Visitor RA/G', 'Home Pyth W%', 'Visitor Pyth W%', 'Win % Diff', 'Pyth W% Diff', 'RS Advantage', 'RA Advantage', 'Day/Night', 'Attendance', 'Temperature', 'Wind Speed', 'Home Win?', 'Total Runs']}
            rows={features.slice(0, 50).map((r) => [
              r.date, r.away_team, r.home_team,
              r.home_wpct.toFixed(3), r.away_wpct.toFixed(3),
              r.home_rsg.toFixed(2), r.home_rag.toFixed(2),
              r.away_rsg.toFixed(2), r.away_rag.toFixed(2),
              r.home_pyth.toFixed(3), r.away_pyth.toFixed(3),
              r.wpct_diff.toFixed(3), r.pyth_diff.toFixed(3),
              r.rs_advantage.toFixed(2), r.ra_advantage.toFixed(2),
              r.daynight, r.attendance ?? '—', r.temp ?? '—', r.windspeed ?? '—',
              r.home_win, r.total_runs,
            ])}
          />
          {corr && (
            <Plot
              data={[
                {
                  type: 'heatmap',
                  z: corr,
                  x: READABLE_FEATS,
                  y: READABLE_FEATS,
                  colorscale: 'RdBu',
                  zmin: -1,
                  zmax: 1,
                  text: corr.map((row) => row.map((v) => v.toFixed(2))),
                  texttemplate: '%{text}',
                },
              ]}
              layout={{
                title: { text: 'Feature Correlation Heatmap', font: CHART_FONT },
                font: { ...CHART_FONT, size: 11 },
              }}
            />
          )}
          <Expander title="Feature data dictionary">
            <DataTable
              columns={['column', 'description']}
              rows={[
                ['home_WPct', 'Home Win %, season standings'],
                ['vis_WPct', 'Visitor Win %, season standings'],
                ['WPct_diff', 'Home WPct minus visitor WPct'],
                ['PythWPct_diff', 'Home Pythagorean WPct minus visitor'],
                ['home_RS_G', 'Home runs scored per game'],
                ['home_RA_G', 'Home runs allowed per game'],
                ['vis_RS_G', 'Visitor runs scored per game'],
                ['vis_RA_G', 'Visitor runs allowed per game'],
                ['RS_advantage', 'Home RS/G minus visitor RS/G'],
                ['RA_advantage', 'Visitor RA/G minus home RA/G'],
                ['home_win', 'Indicator (1=home team won)'],
                ['total_runs', 'Total runs scored in game'],
              ]}
            />
          </Expander>
          <h4>Home Win % over time (all seasons in range)</h4>
          {hfa && (
            <Plot
              data={[{ x: hfa.map((h) => h.season), y: hfa.map((h) => h.home_win_pct), mode: 'lines+markers' }]}
              layout={{
                title: { text: 'Home Field Advantage — Win % by season', font: CHART_FONT },
                xaxis: { title: { text: 'Season' } },
                yaxis: { title: { text: 'Home Win %' } },
                shapes: [
                  { type: 'line', x0: 0, x1: 1, xref: 'paper', y0: 0.5, y1: 0.5, line: { dash: 'dot', color: 'gray' } },
                ],
                annotations: [{ x: 1, y: 0.5, xref: 'paper', yref: 'y', text: '50%', showarrow: false, xanchor: 'right' }],
                showlegend: false,
                font: CHART_FONT,
              }}
            />
          )}
          {trend && (
            <Plot
              data={[
                {
                  type: 'scatter',
                  mode: 'markers',
                  x: tempData!.map((d) => d.temp),
                  y: tempData!.map((d) => d.total_runs),
                  opacity: 0.4,
                },
                { type: 'scatter', mode: 'lines', x: trend.x, y: trend.yhat, name: 'LOWESS' },
              ]}
              layout={{
                title: { text: 'Temperature vs Total Runs (sample)', font: CHART_FONT },
                xaxis: { title: { text: 'Temp (°F)' } },
                yaxis: { title: { text: 'Total Runs' } },
                showlegend: false,
                font: CHART_FONT,
              }}
            />
          )}
          <Expander title="Download feature CSV">
            <DownloadButton
              label="Download features.csv"
              filename={`features_${season}.csv`}
              content={toCSV(
                ['date', 'visitor', 'home_team', 'home_WPct', 'vis_WPct', 'home_RS_G', 'home_RA_G', 'vis_RS_G', 'vis_RA_G', 'home_RD_G', 'vis_RD_G', 'home_PythWPct', 'vis_PythWPct', 'WPct_diff', 'PythWPct_diff', 'RS_advantage', 'RA_advantage', 'daynight', 'attendance', 'temp', 'windspeed', 'home_win', 'total_runs'],
                features.map((r) => [
                  r.date, r.away_team, r.home_team,
                  r.home_wpct.toFixed(4), r.away_wpct.toFixed(4),
                  r.home_rsg.toFixed(3), r.home_rag.toFixed(3),
                  r.away_rsg.toFixed(3), r.away_rag.toFixed(3),
                  '', '',
                  r.home_pyth.toFixed(4), r.away_pyth.toFixed(4),
                  r.wpct_diff.toFixed(4), r.pyth_diff.toFixed(4),
                  r.rs_advantage.toFixed(3), r.ra_advantage.toFixed(3),
                  r.daynight, r.attendance ?? '', r.temp ?? '', r.windspeed ?? '',
                  r.home_win, r.total_runs,
                ]),
              )}
            />
          </Expander>
        </div>
      )}
    </div>
  )
}

/* ── Savant Research tab ─────────────────────────────────────────── */

function SavantTab() {
  const [ranking, setRanking] = useState<McRankingRow[] | null>(null)
  const [trials, setTrials] = useState<McTrialRow[] | null>(null)
  const [metrics, setMetrics] = useState<SavantMetricRow[] | null>(null)

  useEffect(() => {
    loadJSON<McRankingRow[]>('models/mc_ranking.json').then(setRanking).catch(() => setRanking(null))
    loadJSON<McTrialRow[]>('models/mc_trials.json').then(setTrials).catch(() => setTrials(null))
    loadJSON<SavantMetricRow[]>('models/savant_metrics.json').then(setMetrics).catch(() => setMetrics(null))
  }, [])

  return (
    <div>
      <h3>Savant Feature Research — Monte Carlo Selection</h3>
      <p>
        Results of a Monte Carlo search over Baseball Savant advanced metrics. 1,000 random trials were
        run, sampling random subsets of Statcast columns, training XGBoost with TimeSeriesSplit CV
        across three bet targets. Features are ranked by how often they appeared in the{' '}
        <strong>top 10% of trials by ROC-AUC</strong>.
      </p>
      {ranking === null || ranking.length === 0 ? (
        <Alert kind="info">
          Monte Carlo results not found. Run <code>python scripts/monte_carlo_features.py --trials 1000</code> to
          generate them.
        </Alert>
      ) : (
        <div>
          <div style={{ display: 'flex', gap: '0.7rem', flexWrap: 'wrap' }}>
            <Metric label="Baseline Moneyline AUC" value={BASELINE_AUC.moneyline.toFixed(4)} />
            <Metric label="Baseline Spread AUC" value={BASELINE_AUC.spread.toFixed(4)} />
            <Metric label="Baseline Totals AUC" value={BASELINE_AUC.totals.toFixed(4)} />
            <Metric label="Valid Trials" value={trials ? trials.length.toLocaleString() : '—'} />
          </div>
          {metrics && metrics.length > 0 && (
            <div>
              <hr className="divider" />
              <h4>Savant-Enriched Model Performance</h4>
              <div className="cols">
                {['moneyline', 'spread', 'totals'].map((model) => {
                  const m = metrics.find((x) => x.model === model)
                  if (!m) return <div key={model} />
                  const delta = m.auc - BASELINE_AUC[model]
                  return (
                    <Metric
                      key={model}
                      label={`${model[0].toUpperCase()}${model.slice(1)} AUC (Savant)`}
                      value={m.auc.toFixed(4)}
                      delta={`${delta > 0 ? '+' : ''}${delta.toFixed(4)} vs baseline`}
                      deltaClass={delta >= 0 ? 'up' : 'down'}
                    />
                  )
                })}
              </div>
            </div>
          )}
          {trials && (
            <div>
              <hr className="divider" />
              <Plot
                data={['moneyline', 'spread', 'totals'].map((target) => ({
                  type: 'box',
                  x: trials.filter((t) => t.target === target).map((t) => t.target[0].toUpperCase() + t.target.slice(1)),
                  y: trials.filter((t) => t.target === target).map((t) => t.auc),
                  name: target,
                  boxpoints: false,
                }))}
                layout={{
                  title: { text: 'Trial AUC by Bet Target (1,000 trials)', font: CHART_FONT },
                  xaxis: { title: { text: 'Bet Target' } },
                  yaxis: { title: { text: 'ROC-AUC' } },
                  shapes: (['Moneyline', 'Spread', 'Totals'] as const).map((name) => ({
                    type: 'line',
                    x0: 0,
                    x1: 1,
                    xref: 'paper',
                    y0: BASELINE_AUC[name.toLowerCase()],
                    y1: BASELINE_AUC[name.toLowerCase()],
                    line: { dash: 'dot', color: 'gray' },
                  })),
                  annotations: (['Moneyline', 'Spread', 'Totals'] as const).map((name) => ({
                    x: 1,
                    xref: 'paper',
                    y: BASELINE_AUC[name.toLowerCase()],
                    text: `${name} baseline`,
                    showarrow: false,
                    xanchor: 'right',
                  })),
                  font: CHART_FONT,
                }}
              />
            </div>
          )}
          {(['batter', 'pitcher'] as const).map((type) => {
            const ranks = ranking.filter((r) => r.type === type).slice(0, 20)
            const sorted = [...ranks].sort((a, b) => a.appearance_rate - b.appearance_rate)
            return (
              <div key={type}>
                <h4>{type === 'batter' ? 'Top Batter Features' : 'Top Pitcher Features'}</h4>
                <Plot
                  data={[
                    {
                      type: 'bar',
                      orientation: 'h',
                      x: sorted.map((r) => r.appearance_rate * 100),
                      y: sorted.map((r) => r.feature),
                      marker: {
                        color: sorted.map((r) => r.appearance_rate * 100),
                        colorscale: type === 'batter' ? 'Blues' : 'Reds',
                      },
                    },
                  ]}
                  layout={{
                    title: {
                      text:
                        type === 'batter'
                          ? 'Batter Feature Selection Frequency'
                          : 'Pitcher Feature Selection Frequency',
                      font: CHART_FONT,
                    },
                    xaxis: { title: { text: 'Appearance Rate in Top Trials (%)' } },
                    yaxis: { title: { text: 'Savant Column' } },
                    height: 500,
                    showlegend: false,
                    font: CHART_FONT,
                  }}
                />
              </div>
            )
          })}
          <Expander title="Full feature ranking table">
            <DataTable
              columns={['Savant Column', 'Type', 'Appearances in Top Trials', 'Rate (%)']}
              rows={ranking.map((r) => [
                r.feature,
                r.type,
                r.top_trial_appearances,
                (r.appearance_rate * 100).toFixed(1),
              ])}
            />
          </Expander>
        </div>
      )}
    </div>
  )
}

/* ── Model Evaluation tab ───────────────────────────────────────── */

function EvalTab() {
  const [report, setReport] = useState<ForwardReport | null>(null)
  const [error, setError] = useState(false)

  useEffect(() => {
    loadJSON<ForwardReport>('models/forward_report.json')
      .then((r) => setReport(r))
      .catch(() => setError(true))
  }, [])

  return (
    <div>
      <h3>Model Evaluation</h3>
      <Alert kind="info">
        Execution-realistic performance is unavailable until matching decisions, prices, and
        settlements are recorded.
      </Alert>
      <h3>Forward research evidence</h3>
      {error || report === null ? (
        <Alert kind="info">
          Forward evaluation is unavailable until timestamped decision and result archives are
          supplied.
        </Alert>
      ) : report.available ? (
        <div>
          <p>
            <small>
              Research release {report.release_id} · Published {report.as_of_time}
            </small>
          </p>
          <Alert kind="warning">
            These challenger scores are research evidence. Model promotion and the complete-season
            coverage gate remain pending. Profitability requires matching execution and settlement
            records.
          </Alert>
          <DataTable columns={report.columns} rows={report.rows} />
          <p>
            <small>
              Spread and totals binary scores exclude pushes and missing offered contracts. Their
              probabilities are conditional on a non-push outcome and cannot price a full market.
            </small>
          </p>
          <DownloadButton
            label="Download research metrics"
            filename={`research-${report.release_id}.csv`}
            content={toCSV(report.columns, report.rows)}
          />
        </div>
      ) : (
        <Alert kind="info">
          Forward evaluation is unavailable until timestamped decision and result archives are
          supplied.
        </Alert>
      )}
    </div>
  )
}

export default function ModelsPage() {
  const [seasons, setSeasons] = useState<number[]>([])
  const { minYear, maxYear } = useSeasonRange()
  useEffect(() => {
    loadJSON<SeasonsIndex>('stats/seasons.json')
      .then((s) => setSeasons(s.seasons))
      .catch(() => setSeasons([]))
  }, [])

  const seasonsInRange = seasons.filter(
    (s) => s >= Math.min(minYear, maxYear) && s <= Math.max(minYear, maxYear),
  )

  return (
    <div>
      <h2>Models</h2>
      <Tabs
        tabs={[
          { label: 'Betting Features', content: <BettingFeaturesTab seasons={seasonsInRange} /> },
          {
            label: 'ML Models',
            content: (
              <div>
                <h3>ML Betting Models</h3>
                <p>
                  Active-model evidence must identify the model, timestamped inputs, offered contract,
                  and independent forward evaluation. Legacy season-summary scores are withheld.
                </p>
                <Alert kind="info">No promoted model evidence is available in this view.</Alert>
              </div>
            ),
          },
          { label: 'Model Evaluation', content: <EvalTab /> },
          { label: 'Savant Research', content: <SavantTab /> },
        ]}
      />
    </div>
  )
}
