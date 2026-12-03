import { useEffect, useMemo, useState } from 'react'
import { Alert, DataTable, Expander, Metric, Select, Slider, Tabs } from '../components/ui'
import Plot from '../components/Plot'
import { loadJSON } from '../lib/data'
import type { BattingLeaderRow, PitchingLeaderRow, SeasonsIndex } from '../lib/types'
import {
  ALL_PROPS,
  type Prop,
  type RegistryEntry,
  analysePlayer,
  buildRegistry,
  getPlayerGameLog,
  matchPlayer,
  suggestedLine,
  type GameLogEntry,
} from '../lib/pick6'
import { parseDkScreenshot, type ParsedPick } from '../lib/ocr'

const CHART_FONT = { family: 'Source Sans 3, sans-serif', size: 13, color: '#12233D' }

function HeroCard({ name, prop, season, line, rec, tier, confidence, seasonAvg, games, over }: {
  name: string
  prop: string
  season: number
  line: number
  rec: string
  tier: string
  confidence: number
  seasonAvg: number
  games: number
  over: number
}) {
  return (
    <div
      style={{
        background: 'linear-gradient(135deg, #002D72 0%, #D50032 100%)',
        padding: '2rem',
        borderRadius: 15,
        color: 'white',
        margin: '1rem 0',
      }}
    >
      <h2 style={{ margin: 0, fontSize: '1.8rem' }}>{name}</h2>
      <p style={{ margin: '0.5rem 0', fontSize: '1.1rem', opacity: 0.9 }}>
        {prop} · {season}
      </p>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: '1.5rem' }}>
        <div>
          <p style={{ margin: 0, fontSize: '0.9rem', opacity: 0.8 }}>DraftKings Line</p>
          <p style={{ margin: 0, fontSize: '2.5rem', fontWeight: 'bold' }}>{line.toFixed(1)}</p>
        </div>
        <div style={{ textAlign: 'right' }}>
          <p style={{ margin: 0, fontSize: '0.9rem', opacity: 0.8 }}>Recommendation</p>
          <p style={{ margin: 0, fontSize: '2.5rem', fontWeight: 'bold', color: '#ffd700' }}>{rec}</p>
          <p style={{ margin: '0.5rem 0 0 0', fontSize: '1.2rem' }}>{tier}</p>
        </div>
      </div>
      <div style={{ marginTop: '1.5rem', paddingTop: '1.5rem', borderTop: '1px solid rgba(255,255,255,0.2)' }}>
        <p style={{ margin: 0, fontSize: '1rem' }}>
          Confidence: <strong>{(confidence * 100).toFixed(1)}%</strong> &nbsp;·&nbsp; Season avg:{' '}
          <strong>{seasonAvg.toFixed(2)}</strong>
        </p>
        <p style={{ margin: '0.5rem 0 0 0', fontSize: '0.9rem', opacity: 0.8 }}>
          Last {games} games: {over} over, {games - over} under
        </p>
      </div>
    </div>
  )
}

/* ── Tab 1: Calculator ──────────────────────────────────────────── */

function CalculatorTab({ seasons, registry }: { seasons: number[]; registry: RegistryEntry[] }) {
  const [search, setSearch] = useState('')
  const [selectedKey, setSelectedKey] = useState('')
  const [prop, setProp] = useState<Prop>('Hits')
  const [dkLine, setDkLine] = useState(1.5)

  const matches = useMemo(() => {
    if (!search.trim()) return []
    const lower = search.trim().toLowerCase()
    const found = registry.filter((p) => p.full_name.toLowerCase().includes(lower))
    return found
      .sort((a, b) => b.season - a.season)
      .filter((p, i, arr) => arr.findIndex((q) => q.id === p.id) === i)
      .slice(0, 30)
  }, [search, registry])

  const selected = useMemo(
    () => matches.find((m) => `${m.full_name} (${m.season})` === selectedKey) ?? matches[0],
    [matches, selectedKey],
  )

  const [gameLog, setGameLog] = useState<GameLogEntry[] | null>(null)
  const [seasonUsed, setSeasonUsed] = useState<number | null>(null)
  const [logError, setLogError] = useState(false)

  useEffect(() => {
    setGameLog(null)
    setSeasonUsed(null)
    setLogError(false)
    if (!selected || !prop) return
    getPlayerGameLog(selected.id, prop, selected.season).then((res) => {
      if (res && res.entries.length > 0) {
        setGameLog(res.entries)
        setSeasonUsed(res.seasonUsed)
      } else {
        setLogError(true)
      }
    })
  }, [selected, prop, seasons])

  const res = useMemo(
    () => (gameLog && gameLog.length > 0 ? analysePlayer(gameLog, dkLine) : null),
    [gameLog, dkLine],
  )

  const sugLine = useMemo(
    () => (gameLog && gameLog.length > 0 ? suggestedLine(gameLog.reduce((s, r) => s + r.stat, 0) / gameLog.length) : null),
    [gameLog],
  )

  useEffect(() => {
    if (sugLine !== null) setDkLine(sugLine)
  }, [sugLine])

  const chart = useMemo(() => gameLog?.slice(-20) ?? [], [gameLog])

  return (
    <div>
      <h3>📊 DraftKings Pick 6 – Line Comparison</h3>
      <p>Search for a player, enter the DK line, and get a MORE / LESS recommendation.</p>
      <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap' }}>
        <div style={{ flex: 2, minWidth: 260 }}>
          <div className="control-label">🔍 Search Player</div>
          <input
            className="input"
            style={{ width: '100%' }}
            placeholder="Type player name (e.g., Aaron Judge, Shohei Ohtani)"
            value={search}
            onChange={(e) => {
              setSearch(e.target.value)
              setSelectedKey('')
            }}
          />
          {matches.length > 0 && (
            <Select
              label="Select Player"
              value={selectedKey || `${matches[0].full_name} (${matches[0].season})`}
              options={matches.map((m) => `${m.full_name} (${m.season})`)}
              onChange={setSelectedKey}
            />
          )}
          {search.trim() && matches.length === 0 && <Alert kind="info">No players found. Try a different name.</Alert>}
        </div>
        <div style={{ flex: 1, minWidth: 180 }}>
          <Select label="Prop Type" value={prop} options={[...ALL_PROPS]} onChange={(v) => setProp(v as Prop)} />
        </div>
      </div>

      {selected && gameLog === null && !logError && <div className="spinner" aria-label="loading" />}
      {selected && logError && (
        <Alert kind="warning">
          No {prop} game log data found for this player in {selected.season}.
        </Alert>
      )}

      {selected && gameLog && res && (
        <div>
          <div style={{ maxWidth: 320 }}>
            <div className="control-label">DraftKings Pick 6 Line for {prop}</div>
            <input
              className="input"
              type="number"
              min={0.5}
              max={50}
              step={0.5}
              value={dkLine}
              onChange={(e) => setDkLine(Number(e.target.value))}
            />
          </div>
          <HeroCard
            name={selected.full_name}
            prop={prop}
            season={seasonUsed ?? selected.season}
            line={dkLine}
            rec={res.recommendation}
            tier={res.tier}
            confidence={res.confidence}
            seasonAvg={res.season_avg}
            games={res.total_games}
            over={res.games_over}
          />

          <h3>📈 Performance Analysis</h3>
          <div style={{ display: 'flex', gap: '0.7rem', flexWrap: 'wrap' }}>
            <Metric label="Last 3 Games Avg" value={res.last_3_avg.toFixed(2)} delta={`${res.last_3_avg - dkLine >= 0 ? '+' : ''}${(res.last_3_avg - dkLine).toFixed(2)} vs line`} deltaClass={res.last_3_avg >= dkLine ? 'up' : 'down'} />
            <Metric label="Last 5 Games Avg" value={res.last_5_avg.toFixed(2)} delta={`${res.last_5_avg - dkLine >= 0 ? '+' : ''}${(res.last_5_avg - dkLine).toFixed(2)} vs line`} deltaClass={res.last_5_avg >= dkLine ? 'up' : 'down'} />
            <Metric label="Last 10 Games Avg" value={res.last_10_avg.toFixed(2)} delta={`${res.last_10_avg - dkLine >= 0 ? '+' : ''}${(res.last_10_avg - dkLine).toFixed(2)} vs line`} deltaClass={res.last_10_avg >= dkLine ? 'up' : 'down'} />
            <Metric label="Season Avg" value={res.season_avg.toFixed(2)} delta={`${res.season_avg - dkLine >= 0 ? '+' : ''}${(res.season_avg - dkLine).toFixed(2)} vs line`} deltaClass={res.season_avg >= dkLine ? 'up' : 'down'} />
          </div>

          <h3>📋 Recent Game Log (Last 10)</h3>
          <DataTable
            columns={['Date', 'H/A', 'Opponent', prop, 'Result']}
            rows={[...gameLog.slice(-10)]
              .reverse()
              .map((r) => [
                r.date,
                r.ha,
                r.opponent,
                r.stat.toFixed(2),
                r.stat > dkLine ? `✅ OVER (${r.stat.toFixed(1)})` : `❌ UNDER (${r.stat.toFixed(1)})`,
              ])}
          />

          <h3>🎯 Hit Rate Analysis</h3>
          <div style={{ display: 'flex', gap: '0.7rem', flexWrap: 'wrap' }}>
            {(() => {
              const l3 = gameLog.slice(-3)
              const o3 = l3.filter((r) => r.stat > dkLine).length
              const l5 = gameLog.slice(-5)
              const o5 = l5.filter((r) => r.stat > dkLine).length
              return (
                <>
                  <Metric label="Last 3 Games" value={`${o3}/3 Over`} delta={l3.length >= 3 ? `${((o3 / 3) * 100).toFixed(0)}% hit rate` : '—'} deltaClass="neutral" />
                  <Metric label="Last 5 Games" value={`${o5}/5 Over`} delta={l5.length >= 5 ? `${((o5 / 5) * 100).toFixed(0)}% hit rate` : '—'} deltaClass="neutral" />
                  <Metric label={`Last ${res.total_games} Games`} value={`${res.games_over}/${res.total_games} Over`} delta={res.total_games > 0 ? `${((res.games_over / res.total_games) * 100).toFixed(0)}% hit rate` : '—'} deltaClass="neutral" />
                </>
              )
            })()}
          </div>

          <h3>📊 Trend Chart</h3>
          <Plot
            data={[
              {
                type: 'bar',
                x: chart.map((_, i) => i + 1),
                y: chart.map((r) => r.stat),
                marker: {
                  color: chart.map((r) => (r.stat > dkLine ? '#16a34a' : '#dc2626')),
                },
                name: 'Over',
                showlegend: true,
              },
            ]}
            layout={{
              title: { text: `${selected.full_name} — ${prop} (Last ${chart.length} games)`, font: CHART_FONT },
              yaxis: { title: { text: prop } },
              shapes: [{ type: 'line', x0: 0, x1: 1, xref: 'paper', y0: dkLine, y1: dkLine, line: { dash: 'dash', color: '#f59e0b' } }],
              annotations: [{ x: 1, xref: 'paper', y: dkLine, text: `DK Line ${dkLine.toFixed(1)}`, showarrow: false, xanchor: 'right', yanchor: 'bottom' }],
              font: CHART_FONT,
            }}
          />

          <Expander title="ℹ️ How This Works">
            <p>
              <strong>Probability model</strong> — fits a Normal distribution to this player&apos;s last 10
              games (weighted 70%) and full-season average (30%) to estimate <code>P(stat &gt; line)</code>.
            </p>
            <p>
              <strong>Confidence Tiers:</strong>
            </p>
            <DataTable
              columns={['Tier', 'Probability', 'Meaning']}
              rows={[
                ['🔥 ELITE', '≥ 65%', 'Highest-confidence pick'],
                ['💪 STRONG', '60–65%', 'Very confident'],
                ['✅ GOOD', '55–60%', 'Solid above breakeven'],
                ['⚠️ LEAN', '< 55%', 'Lower confidence — use sparingly'],
              ]}
            />
            <p>
              <strong>MORE</strong> = model expects player to <em>exceed</em> the line
              <br />
              <strong>LESS</strong> = model expects player to <em>fall short</em>
            </p>
            <p>
              <strong>Suggested Line</strong> shown by default is 87% of season avg rounded to nearest 0.5.
              Always verify against the actual DraftKings line before placing a pick.
            </p>
          </Expander>
        </div>
      )}
    </div>
  )
}

/* ── Tab 2: Top Picks ───────────────────────────────────────────── */

function TopPicksTab({ seasons }: { seasons: number[] }) {
  const [prop, setProp] = useState<'Hits' | 'Home Runs' | 'RBI' | 'Runs' | 'Strikeouts'>('Hits')
  const [season, setSeason] = useState<number>(0)
  const [topN, setTopN] = useState(25)
  const [batLeaders, setBatLeaders] = useState<BattingLeaderRow[]>([])
  const [pitLeaders, setPitLeaders] = useState<PitchingLeaderRow[]>([])

  useEffect(() => {
    if (seasons.length && !season) setSeason(seasons[seasons.length - 1])
  }, [seasons, season])

  useEffect(() => {
    if (!season) return
    loadJSON<BattingLeaderRow[]>(`stats/batting_leaders/${season}.json`).then(setBatLeaders).catch(() => setBatLeaders([]))
    loadJSON<PitchingLeaderRow[]>(`stats/pitching_leaders/${season}.json`).then(setPitLeaders).catch(() => setPitLeaders([]))
  }, [season])

  interface TopRow {
    name: string
    team: string
    PA: number
    stat: number
    perGame: number
    seasonAvg: number
    sug: number
    tier: string
    GS: number
    SO: number
  }

  const rows: TopRow[] = useMemo(() => {
    if (prop === 'Strikeouts') {
      return pitLeaders
        .filter((r) => r.SO > 0)
        .map((r) => {
          const seasonAvg = Math.round((r.SO / Math.max(r.GS, 0) || r.SO) * 100) / 100
          const sug = suggestedLine(seasonAvg)
          const ratio = seasonAvg / (sug > 0 ? sug : 1)
          const t = ratio >= 1.2 ? '🔥 ELITE' : ratio >= 1.12 ? '💪 STRONG' : ratio >= 1.05 ? '✅ GOOD' : '⚠️ LEAN'
          return { name: r.full_name, team: r.team, PA: 0, stat: 0, perGame: 0, seasonAvg, sug, tier: t, GS: r.GS, SO: r.SO }
        })
        .sort((a, b) => b.seasonAvg - a.seasonAvg)
        .slice(0, topN)
    }
    const statCol: Record<string, keyof BattingLeaderRow> = {
      Hits: 'H', 'Home Runs': 'HR', RBI: 'RBI', Runs: 'R',
    }
    const col = statCol[prop]
    return batLeaders
      .filter((r) => r.PA >= 50)
      .map((r) => {
        const gApprox = Math.max(1, r.PA / 4.5)
        const perGame = Math.round((Number(r[col]) / gApprox) * 1000) / 1000
        const sug = suggestedLine(perGame)
        const ratio = perGame / (sug > 0 ? sug : 1)
        const t = ratio >= 1.2 ? '🔥 ELITE' : ratio >= 1.12 ? '💪 STRONG' : ratio >= 1.05 ? '✅ GOOD' : '⚠️ LEAN'
        return { name: r.full_name, team: r.team, PA: r.PA, stat: Number(r[col]), perGame, seasonAvg: perGame, sug, tier: t, GS: 0, SO: 0 }
      })
      .filter((r) => r.sug >= 0.5)
      .sort((a, b) => b.perGame - a.perGame)
      .slice(0, topN)
  }, [prop, batLeaders, pitLeaders, topN])

  const counts = useMemo(
    () => ({
      elite: rows.filter((r) => r.tier === '🔥 ELITE').length,
      strong: rows.filter((r) => r.tier === '💪 STRONG').length,
      good: rows.filter((r) => r.tier === '✅ GOOD').length,
    }),
    [rows],
  )

  return (
    <div>
      <h3>⭐ Top Prop Picks by Category</h3>
      <p>Season average vs. suggested DK lines — sorted by confidence tier.</p>
      <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap', maxWidth: 720 }}>
        <Select
          label="Prop Type"
          value={prop}
          options={['Hits', 'Home Runs', 'RBI', 'Runs', 'Strikeouts'] as const}
          onChange={(v) => setProp(v as typeof prop)}
        />
        <Select label="Season" value={season} options={seasons} onChange={setSeason} format={String} />
        <div style={{ width: 220 }}>
          <Slider label="Players to show" value={topN} min={10} max={50} onChange={setTopN} />
        </div>
      </div>
      <hr className="divider" />
      {rows.length === 0 ? (
        <Alert kind="warning">No {prop === 'Strikeouts' ? 'pitching' : 'batting'} data available for {season}.</Alert>
      ) : (
        <div>
          <div style={{ display: 'flex', gap: '0.7rem', flexWrap: 'wrap' }}>
            <Metric label="🔥 Elite" value={counts.elite} />
            <Metric label="💪 Strong" value={counts.strong} />
            <Metric label="✅ Good" value={counts.good} />
          </div>
          <hr className="divider" />
          {prop === 'Strikeouts' ? (
            <div>
              <DataTable
                columns={['#', 'Player', 'Team', 'GS', 'SO', 'K/Start', 'Sug. Line', 'Tier']}
                rows={rows.map((r, i) => [i + 1, r.name, r.team, r.GS, r.SO, r.seasonAvg.toFixed(1), r.sug.toFixed(1), r.tier])}
              />
              <p>
                <small>
                  Top {rows.length} K/Start candidates · {season} season · Suggested Line ≈ 87% of
                  K/start avg · Verify against live DK lines.
                </small>
              </p>
            </div>
          ) : (
            <div>
              <DataTable
                columns={['#', 'Player', 'Team', 'PA', `${prop} (Season)`, `${prop}/Game`, 'Sug. Line', 'Tier']}
                rows={rows.map((r, i) => [i + 1, r.name, r.team, r.PA, r.stat, r.perGame.toFixed(2), r.sug.toFixed(1), r.tier])}
              />
              <p>
                <small>
                  Top {rows.length} {prop}/game candidates · {season} season · Suggested Line ≈ 87% of
                  per-game avg · Always verify against live DK lines.
                </small>
              </p>
            </div>
          )}
        </div>
      )}
      <Expander title="ℹ️ Tier calculation">
        <DataTable
          columns={['Tier', 'Ratio (avg ÷ line)', 'Meaning']}
          rows={[
            ['🔥 ELITE', '≥ 1.20×', 'Player consistently exceeds this line'],
            ['💪 STRONG', '1.12–1.20×', 'Very likely to hit'],
            ['✅ GOOD', '1.05–1.12×', 'Solid edge above breakeven'],
            ['⚠️ LEAN', '< 1.05×', 'No strong season-average edge'],
          ]}
        />
        <p>
          <strong>Suggested Line</strong> is a conservative estimate (~87% of per-game average). The
          actual DraftKings line may differ — always check before betting.
        </p>
      </Expander>
    </div>
  )
}

/* ── Tab 3: Season Leaders ──────────────────────────────────────── */

function SeasonLeadersTab({ seasons }: { seasons: number[] }) {
  const [season, setSeason] = useState<number>(0)
  const [topN, setTopN] = useState(20)
  const [batLeaders, setBatLeaders] = useState<BattingLeaderRow[]>([])
  const [pitLeaders, setPitLeaders] = useState<PitchingLeaderRow[]>([])

  useEffect(() => {
    if (seasons.length && !season) setSeason(seasons[seasons.length - 1])
  }, [seasons, season])

  useEffect(() => {
    if (!season) return
    loadJSON<BattingLeaderRow[]>(`stats/batting_leaders/${season}.json`).then(setBatLeaders).catch(() => setBatLeaders([]))
    loadJSON<PitchingLeaderRow[]>(`stats/pitching_leaders/${season}.json`).then(setPitLeaders).catch(() => setPitLeaders([]))
  }, [season])

  function batTable(stat: keyof BattingLeaderRow, label: string) {
    const d = [...batLeaders]
      .map((r) => {
        const gApprox = Math.max(1, r.PA / 4.5)
        return { ...r, perGame: Math.round((Number(r[stat]) / gApprox) * 1000) / 1000 }
      })
      .sort((a, b) => Number(b[stat]) - Number(a[stat]))
      .slice(0, topN)
    const extra = stat === 'BA' || stat === 'HR' ? [] : ['BA', 'HR'].filter((c) => c !== stat)
    const columns = ['#', 'Player', 'Team', 'PA', label, `${label}/G`, ...(extra.length ? ['AVG'] : [])]
    return (
      <div>
        <DataTable
          columns={columns}
          rows={d.map((r, i) => {
            const base = [i + 1, r.full_name, r.team, r.PA, Number(r[stat]), r.perGame.toFixed(3)]
            if (extra.length) base.push(r.BA.toFixed(3))
            return base
          })}
        />
        <p>
          <small>
            Top {d.length} by {label} — {season}
          </small>
        </p>
      </div>
    )
  }

  return (
    <div>
      <h3>🏆 Season Leaders</h3>
      <div style={{ display: 'flex', gap: '1rem', maxWidth: 420 }}>
        <Select label="Season" value={season} options={seasons} onChange={setSeason} format={String} />
        <div style={{ width: 220 }}>
          <Slider label="Top N" value={topN} min={10} max={50} onChange={setTopN} />
        </div>
      </div>
      <Tabs
        tabs={[
          { label: '🪄 Hits', content: batTable('H', 'Hits') },
          { label: '💣 Home Runs', content: batTable('HR', 'Home Runs') },
          { label: '🏃 Runs', content: batTable('R', 'Runs') },
          { label: '🎯 RBI', content: batTable('RBI', 'RBI') },
          {
            label: '⚡ K (Pitcher)',
            content:
              pitLeaders.length === 0 ? (
                <Alert kind="info">No pitching data available.</Alert>
              ) : (
                <div>
                  <DataTable
                    columns={['#', 'Player', 'Team', 'GS', 'IP', 'SO', 'K/GS', 'ERA', 'WHIP']}
                    rows={[...pitLeaders]
                      .sort((a, b) => b.SO - a.SO)
                      .slice(0, topN)
                      .map((r, i) => [
                        i + 1, r.full_name, r.team, r.GS, r.IP.toFixed(1), r.SO,
                        (r.SO / Math.max(r.GS, 0)).toFixed(2) || '0.00',
                        r.ERA.toFixed(2), r.WHIP.toFixed(2),
                      ])}
                  />
                  <p>
                    <small>
                      Top {Math.min(topN, pitLeaders.length)} by Strikeouts — {season}
                    </small>
                  </p>
                </div>
              ),
          },
        ]}
      />
    </div>
  )
}

/* ── Tab 4: Screenshot Import ───────────────────────────────────── */

interface ResultRow {
  Player: string
  OCRName: string
  Prop: string
  Line: number
  Rec: 'MORE' | 'LESS'
  Tier: string
  Confidence: number
  SeasonAvg: number
  Last10Avg: number
}

function ScreenshotTab({ seasons, registry }: { seasons: number[]; registry: RegistryEntry[] }) {
  const [season, setSeason] = useState<number>(0)
  const [preview, setPreview] = useState<string | null>(null)
  const [ocrRunning, setOcrRunning] = useState(false)
  const [rawOcr, setRawOcr] = useState<string | null>(null)
  const [parsed, setParsed] = useState<ParsedPick[] | null>(null)
  const [results, setResults] = useState<ResultRow[] | null>(null)
  const [unmatched, setUnmatched] = useState<string[]>([])
  const [progress, setProgress] = useState(0)
  const [manualCount, setManualCount] = useState(6)
  const [manualPicks, setManualPicks] = useState<{ name: string; prop: Prop; line: number }[]>([])

  const curYear = new Date().getFullYear()
  useEffect(() => {
    if (seasons.length && !season) {
      // default to most recent complete season (prior year) — parity with the page
      const idx = seasons.includes(curYear) && seasons.length > 1 ? 1 : 0
      const sorted = [...seasons].sort((a, b) => b - a)
      setSeason(sorted[idx] ?? sorted[0])
    }
  }, [seasons, season, curYear])

  async function analyse(picks: { display_name: string; first_initial?: string; last_name?: string; line: number; prop: Prop }[]) {
    setResults(null)
    setUnmatched([])
    setProgress(0)
    const rows: ResultRow[] = []
    const un: string[] = []
    for (let i = 0; i < picks.length; i++) {
      const pick = picks[i]
      setProgress(Math.round((i / picks.length) * 100))
      let matched: { id: string; full_name: string } | null = null
      if (pick.first_initial && pick.last_name) {
        matched = matchPlayer({ first_initial: pick.first_initial, last_name: pick.last_name }, registry, season)
      } else {
        const lower = pick.display_name.toLowerCase()
        const candidates = registry.filter((p) => p.full_name.toLowerCase().includes(lower))
        if (candidates.length > 0) {
          const best = [...candidates].sort((a, b) => b.season - a.season)[0]
          matched = { id: best.id, full_name: best.full_name }
        }
      }
      if (!matched) {
        const rawLast = pick.last_name?.toLowerCase() ?? ''
        const alias = rawLast ? undefined : undefined
        un.push(pick.display_name + (alias ? ` (tried alias → ${alias})` : ' (no fuzzy match found)'))
        continue
      }
      const gl = await getPlayerGameLog(matched.id, pick.prop, season)
      if (!gl || gl.entries.length === 0) {
        un.push(`${pick.display_name} (no ${pick.prop} data in ${season})`)
        continue
      }
      const res = analysePlayer(gl.entries, pick.line)
      rows.push({
        Player: matched.full_name,
        OCRName: pick.display_name,
        Prop: pick.prop,
        Line: pick.line,
        Rec: res.recommendation,
        Tier: res.tier,
        Confidence: res.confidence,
        SeasonAvg: Math.round(res.season_avg * 100) / 100,
        Last10Avg: Math.round(res.last_10_avg * 100) / 100,
      })
    }
    setProgress(100)
    setResults(rows)
    setUnmatched(un)
  }

  async function handleUpload(f: File) {
    setPreview(URL.createObjectURL(f))
    setResults(null)
    setParsed(null)
    setRawOcr(null)
    setOcrRunning(true)
    try {
      const { picks, rawText } = await parseDkScreenshot(f)
      setRawOcr(rawText)
      const complete = picks.filter((p) => p.line !== null && p.prop !== null) as {
        display_name: string
        first_initial: string
        last_name: string
        line: number
        prop: Prop
      }[]
      setParsed(picks)
      if (complete.length > 0) await analyse(complete)
    } catch (e) {
      setRawOcr(String(e))
    } finally {
      setOcrRunning(false)
    }
  }

  const sortedResults = results ? [...results].sort((a, b) => b.Confidence - a.Confidence) : []

  return (
    <div>
      <h3>📷 Screenshot Import — DraftKings Pick 6</h3>
      <p>
        Upload a DraftKings Pick 6 screenshot and get instant MORE / LESS recommendations based on
        historical game-log statistics.
      </p>
      <div style={{ maxWidth: 240 }}>
        <Select label="Season" value={season} options={[...seasons].sort((a, b) => b - a)} onChange={setSeason} format={String} />
      </div>

      <div className="card" style={{ marginTop: '1rem' }}>
        <div className="control-label">Upload DraftKings Pick 6 screenshot</div>
        <input
          type="file"
          accept="image/png,image/jpeg"
          onChange={(e) => {
            const f = e.target.files?.[0]
            if (f) handleUpload(f)
          }}
        />
        <p>
          <small>Drag-and-drop or click to browse. PNG / JPG accepted. OCR runs entirely in your browser.</small>
        </p>
      </div>

      {preview && <img src={preview} alt="Uploaded screenshot" style={{ maxWidth: '100%', borderRadius: 8 }} />}

      {ocrRunning && (
        <div>
          <div className="progress-outer" style={{ margin: '0.8rem 0' }}>
            <div className="progress-inner" style={{ width: '100%' }} />
          </div>
          <p>Running OCR — parsing player cards…</p>
        </div>
      )}

      {rawOcr !== null && (
        <Expander title="🔍 Raw OCR output (debug)" defaultOpen={parsed !== null && parsed.length === 0}>
          <pre style={{ background: '#EDF1F1', padding: '0.6rem', borderRadius: 8, overflow: 'auto', fontSize: '0.78rem' }}>{rawOcr}</pre>
          {parsed && parsed.length > 0 && (
            <p>
              <strong>Parsed picks:</strong> {parsed.length}
            </p>
          )}
          <p>
            <small>
              <strong>Registry rows:</strong> {registry.length} | <strong>Sample names:</strong>{' '}
              {registry.slice(0, 10).map((p) => p.full_name).join(', ')}
            </small>
          </p>
        </Expander>
      )}

      {parsed !== null && parsed.length === 0 && !ocrRunning && (
        <Alert kind="warning">
          Could not extract any player props from this screenshot.
          <br />
          Tips: use a full-resolution screenshot with all card text visible.
        </Alert>
      )}
      {parsed !== null && parsed.length > 0 && !ocrRunning && results === null && (
        <Alert kind="success">Detected {parsed.length} props — analysing…</Alert>
      )}

      {results !== null && (
        <div>
          {progress < 100 && <p>Processing picks… {progress}%</p>}
          <h3>🏆 Ranked Recommendations</h3>
          {sortedResults.map((r, rank) => {
            const recColor = r.Rec === 'MORE' ? '#16a34a' : '#dc2626'
            return (
              <div
                key={`${r.Player}-${r.Prop}-${r.Line}`}
                style={{
                  background: '#f8fafc',
                  borderLeft: `4px solid ${recColor}`,
                  padding: '0.75rem 1rem',
                  borderRadius: 8,
                  marginBottom: '0.5rem',
                  color: '#111827',
                  border: '1px solid #cbd5e1',
                }}
              >
                <span style={{ fontSize: '1.05rem', fontWeight: 700 }}>#{rank + 1} {r.Player}</span>
                {r.OCRName.toLowerCase() !== r.Player.toLowerCase().split(' ').slice(-1)[0] && r.OCRName !== r.Player ? (
                  <span style={{ opacity: 0.5, fontSize: '0.8rem' }}> ← {r.OCRName}</span>
                ) : null}
                &nbsp;·&nbsp; <span style={{ opacity: 0.75 }}>{r.Prop}</span>
                &nbsp;· Line: <strong>{r.Line}</strong>
                &nbsp;&nbsp;
                <span style={{ color: recColor, fontWeight: 900, fontSize: '1.1rem' }}>{r.Rec}</span>
                &nbsp; {r.Tier}
                &nbsp;&nbsp;
                <span style={{ opacity: 0.6, fontSize: '0.9rem' }}>
                  Conf: {(r.Confidence * 100).toFixed(1)}% &nbsp;|&nbsp; Season avg: {r.SeasonAvg.toFixed(2)}{' '}
                  &nbsp;|&nbsp; L10 avg: {r.Last10Avg.toFixed(2)}
                </span>
              </div>
            )
          })}
          <h3>📋 Summary Table</h3>
          <DataTable
            columns={['Player', 'OCR Name', 'Prop', 'DK Line', 'Rec', 'Tier', 'Confidence', 'Season Avg', 'Last 10 Avg']}
            rows={sortedResults.map((r) => [
              r.Player, r.OCRName, r.Prop, r.Line, r.Rec, r.Tier,
              `${(r.Confidence * 100).toFixed(1)}%`, r.SeasonAvg.toFixed(2), r.Last10Avg.toFixed(2),
            ])}
          />
          {unmatched.length > 0 && (
            <Expander title={`⚠️ ${unmatched.length} player(s) not matched / no data`}>
              {unmatched.map((name) => (
                <p key={name} style={{ margin: '0.15rem 0' }}>
                  - {name}
                </p>
              ))}
            </Expander>
          )}
        </div>
      )}

      <hr className="divider" />
      <h3>✍️ Manual Entry</h3>
      <p>Enter each prop you see on the DraftKings card:</p>
      <div style={{ maxWidth: 240 }}>
        <div className="control-label">Number of picks</div>
        <input
          className="input"
          type="number"
          min={1}
          max={12}
          value={manualCount}
          onChange={(e) => setManualCount(Math.max(1, Math.min(12, Number(e.target.value))))}
        />
      </div>
      {Array.from({ length: manualCount }, (_, idx) => {
        const cur = manualPicks[idx] ?? { name: '', prop: 'Hits' as Prop, line: 0.5 }
        return (
          <div key={idx} style={{ display: 'flex', gap: '0.8rem', margin: '0.5rem 0', alignItems: 'flex-end', flexWrap: 'wrap' }}>
            <div style={{ flex: 3, minWidth: 200 }}>
              <div className="control-label">Player #{idx + 1} name</div>
              <input
                className="input"
                style={{ width: '100%' }}
                value={cur.name}
                onChange={(e) => {
                  const next = [...manualPicks]
                  next[idx] = { ...cur, name: e.target.value }
                  setManualPicks(next)
                }}
              />
            </div>
            <div style={{ flex: 2, minWidth: 160 }}>
              <Select
                label={`Prop #${idx + 1}`}
                value={cur.prop}
                options={[...ALL_PROPS]}
                onChange={(v) => {
                  const next = [...manualPicks]
                  next[idx] = { ...cur, prop: v as Prop }
                  setManualPicks(next)
                }}
              />
            </div>
            <div style={{ flex: 1, minWidth: 110 }}>
              <div className="control-label">Line #{idx + 1}</div>
              <input
                className="input"
                type="number"
                min={0.5}
                max={50}
                step={0.5}
                value={cur.line}
                onChange={(e) => {
                  const next = [...manualPicks]
                  next[idx] = { ...cur, line: Number(e.target.value) }
                  setManualPicks(next)
                }}
              />
            </div>
          </div>
        )
      })}
      <button
        type="button"
        className="btn primary"
        onClick={() => {
          const picks = manualPicks.filter((p) => p.name.trim())
          if (picks.length > 0) {
            analyse(picks.map((p) => ({ display_name: p.name.trim(), line: p.line, prop: p.prop })))
          }
        }}
      >
        🔍 Analyse Picks
      </button>
    </div>
  )
}

/* ── Page ───────────────────────────────────────────────────────── */

export default function Pick6Page() {
  const [seasons, setSeasons] = useState<number[]>([])
  const [registry, setRegistry] = useState<RegistryEntry[] | null>(null)

  useEffect(() => {
    loadJSON<SeasonsIndex>('stats/seasons.json')
      .then((s) => setSeasons(s.seasons))
      .catch(() => setSeasons([]))
  }, [])

  useEffect(() => {
    if (seasons.length === 0) return
    buildRegistry(seasons).then(setRegistry)
  }, [seasons])

  return (
    <div>
      <h1>🎯 DraftKings Pick 6 – MLB</h1>
      <p>Analyze player props vs. DraftKings Pick 6 lines using historical game logs.</p>
      <hr className="divider" />
      {registry === null ? (
        <div className="spinner" aria-label="loading" />
      ) : (
        <Tabs
          tabs={[
            { label: '📊 DK Pick 6 Calculator', content: <CalculatorTab seasons={seasons} registry={registry} /> },
            { label: '⭐ Top Picks', content: <TopPicksTab seasons={seasons} /> },
            { label: '🏆 Season Leaders', content: <SeasonLeadersTab seasons={seasons} /> },
            { label: '📷 Screenshot Import', content: <ScreenshotTab seasons={seasons} registry={registry} /> },
          ]}
        />
      )}
    </div>
  )
}
