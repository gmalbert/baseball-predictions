import { useEffect, useMemo, useState } from 'react'
import { Alert, DataTable, Expander, Metric, MultiSelect, Select, Slider, Tabs } from '../components/ui'
import Plot from '../components/Plot'
import { loadJSON } from '../lib/data'
import { useSeasonRange } from '../lib/seasonRange'
import type {
  BattingLeaderRow,
  PitchingLeaderRow,
  SeasonsIndex,
  StandingsRow,
  TeamBattingRow,
  TeamPitchingRow,
} from '../lib/types'

const CHART_FONT = { family: 'Source Sans 3, sans-serif', size: 13, color: '#12233D' }

function useSeasons() {
  const [seasons, setSeasons] = useState<number[]>([])
  useEffect(() => {
    loadJSON<SeasonsIndex>('stats/seasons.json')
      .then((s) => setSeasons(s.seasons))
      .catch(() => setSeasons([]))
  }, [])
  return seasons
}

/* ── Standings tab ──────────────────────────────────────────────── */

function StandingsTab({ seasons }: { seasons: number[] }) {
  const [year, setYear] = useState<number>(0)
  const [allStandings, setAllStandings] = useState<Record<number, StandingsRow[]>>({})
  const [trendTeams, setTrendTeams] = useState<string[]>([])

  useEffect(() => {
    if (seasons.length && !year) setYear(seasons[seasons.length - 1])
  }, [seasons, year])

  useEffect(() => {
    if (!year) return
    if (allStandings[year]) return
    loadJSON<StandingsRow[]>(`stats/standings/${year}.json`).then((rows) => {
      setAllStandings((prev) => ({ ...prev, [year]: rows }))
    }).catch(() => setAllStandings((prev) => ({ ...prev, [year]: [] })))
    // trend chart needs all seasons
    Promise.all(
      seasons.map((s) => loadJSON<StandingsRow[]>(`stats/standings/${s}.json`).catch(() => [] as StandingsRow[])),
    ).then((all) => {
      const map: Record<number, StandingsRow[]> = {}
      seasons.forEach((s, i) => (map[s] = all[i]))
      setAllStandings((prev) => ({ ...prev, ...map }))
      // parity: standings.groupby("team")["WPct"].mean().nlargest(10)
      const teamMeans = new Map<string, { sum: number; n: number }>()
      for (const r of all.flat()) {
        const e = teamMeans.get(r.team) ?? { sum: 0, n: 0 }
        e.sum += r.WPct
        e.n += 1
        teamMeans.set(r.team, e)
      }
      const topTeams = Array.from(teamMeans.entries())
        .map(([team, e]) => ({ team, mean: e.sum / e.n }))
        .sort((a, b) => b.mean - a.mean)
        .slice(0, 10)
        .map((t) => t.team)
      setTrendTeams((prev) => (prev.length ? prev : topTeams.slice(0, 6)))
    })
  }, [year, seasons, allStandings])

  const rows = useMemo(() => {
    const yr = allStandings[year] ?? []
    return [...yr].sort((a, b) => b.WPct - a.WPct)
  }, [allStandings, year])

  const allTeams = useMemo(() => {
    const s = new Set<string>()
    Object.values(allStandings).flat().forEach((r) => s.add(r.team))
    return Array.from(s).sort()
  }, [allStandings])

  const best = rows[0]
  const worst = rows[rows.length - 1]

  return (
    <div>
      <h3>Standings</h3>
      <div style={{ maxWidth: 240 }}>
        <Select label="Select season" value={year} options={seasons} onChange={setYear} format={(v) => String(v)} />
      </div>
      <div style={{ display: 'flex', gap: '0.7rem', flexWrap: 'wrap', margin: '0.6rem 0' }}>
        <Metric label="Teams" value={rows.length} />
        <Metric label="Best record" value={best ? `${best.team} (${best.W}-${best.L})` : '—'} />
        <Metric label="Worst record" value={worst ? `${worst.team} (${worst.W}-${worst.L})` : '—'} />
      </div>
      <DataTable
        columns={['Team', 'Games', 'W', 'L', 'Win %', 'Pythagorean W%', 'Runs Scored', 'Runs Allowed', 'Run Diff', 'Run Diff / G', 'RS / G', 'RA / G']}
        rows={rows.map((r) => [
          r.team, r.G, r.W, r.L, r.WPct.toFixed(3), r.PythWPct.toFixed(3), r.RS, r.RA, r.RD,
          r.RD_per_G.toFixed(2), r.RS_per_G.toFixed(2), r.RA_per_G.toFixed(2),
        ])}
      />
      <div className="cols" style={{ marginTop: '1rem' }}>
        <Plot
          data={[
            {
              type: 'bar',
              orientation: 'h',
              x: [...rows].sort((a, b) => a.WPct - b.WPct).map((r) => r.WPct),
              y: [...rows].sort((a, b) => a.WPct - b.WPct).map((r) => r.team),
              marker: { color: [...rows].sort((a, b) => a.WPct - b.WPct).map((r) => r.WPct), colorscale: 'RdYlGn' },
            },
          ]}
          layout={{
            title: { text: `Win % — ${year}`, font: CHART_FONT },
            xaxis: { title: { text: 'Win %' } },
            showlegend: false,
            font: CHART_FONT,
          }}
        />
        <Plot
          data={[
            {
              type: 'scatter',
              mode: 'markers+text',
              x: rows.map((r) => r.RS_per_G),
              y: rows.map((r) => r.RA_per_G),
              text: rows.map((r) => r.team),
              textposition: 'top center',
              marker: { color: rows.map((r) => r.WPct), colorscale: 'RdYlGn', size: 10 },
            },
          ]}
          layout={{
            title: { text: `Runs Scored vs Allowed / G — ${year}`, font: CHART_FONT },
            xaxis: { title: { text: 'RS / G' } },
            yaxis: { title: { text: 'RA / G' } },
            shapes: [
              {
                type: 'line', x0: 0, x1: 1, xref: 'paper',
                y0: rows.reduce((s, r) => s + r.RA_per_G, 0) / (rows.length || 1),
                y1: rows.reduce((s, r) => s + r.RA_per_G, 0) / (rows.length || 1),
                line: { dash: 'dot', color: 'gray' },
              },
              {
                type: 'line', y0: 0, y1: 1, yref: 'paper',
                x0: rows.reduce((s, r) => s + r.RS_per_G, 0) / (rows.length || 1),
                x1: rows.reduce((s, r) => s + r.RS_per_G, 0) / (rows.length || 1),
                line: { dash: 'dot', color: 'gray' },
              },
            ],
            showlegend: false,
            font: CHART_FONT,
          }}
        />
      </div>
      <h4>Win % Trend — Select Teams</h4>
      <div style={{ maxWidth: 420, margin: '0.4rem 0' }}>
        <MultiSelect label="Select teams" options={allTeams} selected={trendTeams} onChange={setTrendTeams} />
      </div>
      {trendTeams.length > 0 && (
        <Plot
          data={trendTeams.map((team) => {
            const pts = seasons
              .map((s) => {
                const r = (allStandings[s] ?? []).find((x) => x.team === team)
                return r ? { season: s, WPct: r.WPct } : null
              })
              .filter(Boolean) as { season: number; WPct: number }[]
            return { x: pts.map((p) => p.season), y: pts.map((p) => p.WPct), name: team, mode: 'lines+markers' }
          })}
          layout={{
            title: { text: 'Season Win % over time', font: CHART_FONT },
            xaxis: { title: { text: 'Season' } },
            yaxis: { title: { text: 'Win %' } },
            font: CHART_FONT,
          }}
        />
      )}
    </div>
  )
}

/* ── Team batting / pitching tabs ───────────────────────────────── */

function TeamBattingTab({ seasons }: { seasons: number[] }) {
  const [year, setYear] = useState<number>(0)
  const [metric, setMetric] = useState<'BA' | 'SLG' | 'HR' | 'R' | 'SB' | 'K'>('BA')
  const [allRows, setAllRows] = useState<Record<number, TeamBattingRow[]>>({})

  useEffect(() => {
    if (seasons.length && !year) setYear(seasons[seasons.length - 1])
  }, [seasons, year])

  useEffect(() => {
    if (!year) return
    Promise.all(
      seasons.map((s) => loadJSON<TeamBattingRow[]>(`stats/team_batting/${s}.json`).catch(() => [] as TeamBattingRow[])),
    ).then((all) => {
      const map: Record<number, TeamBattingRow[]> = {}
      seasons.forEach((s, i) => (map[s] = all[i]))
      setAllRows((prev) => ({ ...prev, ...map }))
    })
  }, [year, seasons])

  const rows = useMemo(
    () => [...(allRows[year] ?? [])].sort((a, b) => b[metric] - a[metric]),
    [allRows, year, metric],
  )

  const leagueAvg = seasons.map((s) => {
    const rs = allRows[s] ?? []
    if (!rs.length) return null
    const mean = rs.reduce((acc, r) => acc + r[metric], 0) / rs.length
    return { season: s, value: mean }
  }).filter(Boolean) as { season: number; value: number }[]

  return (
    <div>
      <h3>Team Batting</h3>
      <div style={{ display: 'flex', gap: '1rem', maxWidth: 380 }}>
        <Select label="Season" value={year} options={seasons} onChange={setYear} format={String} />
        <Select
          label="Sort by"
          value={metric}
          options={['BA', 'SLG', 'HR', 'R', 'SB', 'K'] as const}
          onChange={(v) => setMetric(v as typeof metric)}
        />
      </div>
      <DataTable
        columns={['Team', 'Games', 'Plate App', 'At Bats', 'Runs', 'Hits', '2B', '3B', 'HR', 'RBI', 'Walks', 'K', 'Stolen Bases', 'AVG', 'SLG']}
        rows={rows.map((r) => [
          r.team, r.G, r.PA, r.AB, r.R, r.H, r['2B'], r['3B'], r.HR, r.RBI, r.BB, r.K, r.SB,
          r.BA.toFixed(3), r.SLG.toFixed(3),
        ])}
      />
      <div className="cols" style={{ marginTop: '1rem' }}>
        <Plot
          data={[
            {
              type: 'bar',
              orientation: 'h',
              x: rows.slice(0, 15).reverse().map((r) => r[metric]),
              y: rows.slice(0, 15).reverse().map((r) => r.team),
              marker: { color: rows.slice(0, 15).reverse().map((r) => r[metric]), colorscale: 'Blues' },
            },
          ]}
          layout={{
            title: { text: `${metric} leaders — ${year}`, font: CHART_FONT },
            showlegend: false,
            font: CHART_FONT,
          }}
        />
        <Plot
          data={[
            { x: leagueAvg.map((p) => p.season), y: leagueAvg.map((p) => p.value), mode: 'lines+markers' },
          ]}
          layout={{
            title: { text: `League-Avg ${metric} over time`, font: CHART_FONT },
            font: CHART_FONT,
          }}
        />
      </div>
      <Plot
        data={[
          {
            type: 'scatter',
            mode: 'markers+text',
            x: rows.map((r) => r.BA),
            y: rows.map((r) => r.HR),
            text: rows.map((r) => r.team),
            textposition: 'top center',
            marker: { color: rows.map((r) => r.R), colorscale: 'Viridis', size: 10 },
          },
        ]}
        layout={{
          title: { text: `BA vs HR — ${year}`, font: CHART_FONT },
          xaxis: { title: { text: 'Batting Average' } },
          yaxis: { title: { text: 'Home Runs' } },
          showlegend: false,
          font: CHART_FONT,
        }}
      />
    </div>
  )
}

function TeamPitchingTab({ seasons }: { seasons: number[] }) {
  const [year, setYear] = useState<number>(0)
  const [metric, setMetric] = useState<'ERA' | 'WHIP' | 'K9' | 'BB9' | 'HR9'>('ERA')
  const [allRows, setAllRows] = useState<Record<number, TeamPitchingRow[]>>({})

  useEffect(() => {
    if (seasons.length && !year) setYear(seasons[seasons.length - 1])
  }, [seasons, year])

  useEffect(() => {
    if (!year) return
    Promise.all(
      seasons.map((s) => loadJSON<TeamPitchingRow[]>(`stats/team_pitching/${s}.json`).catch(() => [] as TeamPitchingRow[])),
    ).then((all) => {
      const map: Record<number, TeamPitchingRow[]> = {}
      seasons.forEach((s, i) => (map[s] = all[i]))
      setAllRows((prev) => ({ ...prev, ...map }))
    })
  }, [year, seasons])

  const asc = metric === 'ERA' || metric === 'WHIP' || metric === 'BB9' || metric === 'HR9'
  const rows = useMemo(
    () => [...(allRows[year] ?? [])].sort((a, b) => (asc ? a[metric] - b[metric] : b[metric] - a[metric])),
    [allRows, year, metric, asc],
  )

  const leagueAvg = seasons.map((s) => {
    const rs = allRows[s] ?? []
    if (!rs.length) return null
    return {
      season: s,
      ERA: rs.reduce((a, r) => a + r.ERA, 0) / rs.length,
      WHIP: rs.reduce((a, r) => a + r.WHIP, 0) / rs.length,
      K9: rs.reduce((a, r) => a + r.K9, 0) / rs.length,
    }
  }).filter(Boolean) as { season: number; ERA: number; WHIP: number; K9: number }[]

  const barRows = asc
    ? [...(allRows[year] ?? [])].sort((a, b) => a.ERA - b.ERA).slice(0, 15)
    : [...(allRows[year] ?? [])].sort((a, b) => b[metric] - a[metric]).slice(0, 15)

  return (
    <div>
      <h3>Team Pitching</h3>
      <div style={{ display: 'flex', gap: '1rem', maxWidth: 460 }}>
        <Select label="Season" value={year} options={seasons} onChange={setYear} format={String} />
        <Select
          label="Sort by (lower = better for ERA/WHIP)"
          value={metric}
          options={['ERA', 'WHIP', 'K9', 'BB9', 'HR9'] as const}
          onChange={(v) => setMetric(v as typeof metric)}
        />
      </div>
      <DataTable
        columns={['Team', 'Games', 'Inn. Pitched', 'Hits Allowed', 'HR Allowed', 'Runs Allowed', 'Earned Runs', 'Walks', 'Strikeouts', 'ERA', 'WHIP', 'K / 9', 'BB / 9', 'HR / 9']}
        rows={rows.map((r) => [
          r.team, r.G, r.IP.toFixed(1), r.HA, r.HRA, r.RA, r.ER, r.BB, r.SO,
          r.ERA.toFixed(2), r.WHIP.toFixed(3), r.K9.toFixed(2), r.BB9.toFixed(2), r.HR9.toFixed(2),
        ])}
      />
      <div className="cols" style={{ marginTop: '1rem' }}>
        <Plot
          data={[
            {
              type: 'bar',
              orientation: 'h',
              x: [...barRows].sort((a, b) => (asc ? b[metric] - a[metric] : a[metric] - b[metric])).map((r) => r[metric]),
              y: [...barRows].sort((a, b) => (asc ? b[metric] - a[metric] : a[metric] - b[metric])).map((r) => r.team),
              marker: {
                color: [...barRows].sort((a, b) => (asc ? b[metric] - a[metric] : a[metric] - b[metric])).map((r) => r[metric]),
                colorscale: asc ? 'RdYlGn_r' : 'RdYlGn',
              },
            },
          ]}
          layout={{
            title: { text: `${metric} — ${year}`, font: CHART_FONT },
            showlegend: false,
            font: CHART_FONT,
          }}
        />
        <Plot
          data={[
            {
              type: 'scatter',
              mode: 'markers+text',
              x: rows.map((r) => r.ERA),
              y: rows.map((r) => r.WHIP),
              text: rows.map((r) => r.team),
              textposition: 'top center',
              marker: { color: rows.map((r) => r.K9), colorscale: 'Viridis', size: 10 },
            },
          ]}
          layout={{
            title: { text: `ERA vs WHIP — ${year}`, font: CHART_FONT },
            xaxis: { title: { text: 'ERA' } },
            yaxis: { title: { text: 'WHIP' } },
            showlegend: false,
            font: CHART_FONT,
          }}
        />
      </div>
      <Plot
        data={[
          {
            x: leagueAvg.map((p) => p.season),
            y: leagueAvg.map((p) => p.ERA),
            name: 'ERA',
            mode: 'lines+markers',
            xaxis: 'x',
            yaxis: 'y',
          },
          {
            x: leagueAvg.map((p) => p.season),
            y: leagueAvg.map((p) => p.WHIP),
            name: 'WHIP',
            mode: 'lines+markers',
            xaxis: 'x2',
            yaxis: 'y2',
          },
          {
            x: leagueAvg.map((p) => p.season),
            y: leagueAvg.map((p) => p.K9),
            name: 'K9',
            mode: 'lines+markers',
            xaxis: 'x3',
            yaxis: 'y3',
          },
        ]}
        layout={{
          title: { text: 'League-Average ERA / WHIP / K9 over time', font: CHART_FONT },
          grid: { rows: 1, columns: 3 },
          xaxis: { anchor: 'y', domain: [0, 0.3] },
          yaxis: { anchor: 'x', title: { text: 'ERA' } },
          xaxis2: { anchor: 'y2', domain: [0.36, 0.63] },
          yaxis2: { anchor: 'x2', title: { text: 'WHIP' } },
          xaxis3: { anchor: 'y3', domain: [0.7, 1] },
          yaxis3: { anchor: 'x3', title: { text: 'K9' } },
          font: CHART_FONT,
        }}
      />
    </div>
  )
}

/* ── Individual leaders tabs ────────────────────────────────────── */

function BattingLeadersTab({ seasons }: { seasons: number[] }) {
  const [year, setYear] = useState<number>(0)
  const [metric, setMetric] = useState<'BA' | 'SLG' | 'HR' | 'RBI' | 'SB' | 'BB' | 'K'>('BA')
  const [topN, setTopN] = useState(25)
  const [rows, setRows] = useState<BattingLeaderRow[]>([])

  useEffect(() => {
    if (seasons.length && !year) setYear(seasons[seasons.length - 1])
  }, [seasons, year])

  useEffect(() => {
    if (!year) return
    loadJSON<BattingLeaderRow[]>(`stats/batting_leaders/${year}.json`)
      .then(setRows)
      .catch(() => setRows([]))
  }, [year])

  const sorted = [...rows].sort((a, b) => (metric === 'K' ? a[metric] - b[metric] : b[metric] - a[metric]))
  const df = sorted.slice(0, topN)

  return (
    <div>
      <h3>Individual Batting Leaders</h3>
      <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap', maxWidth: 620 }}>
        <Select label="Season" value={year} options={seasons} onChange={setYear} format={String} />
        <Select
          label="Sort by"
          value={metric}
          options={['BA', 'SLG', 'HR', 'RBI', 'SB', 'BB', 'K'] as const}
          onChange={(v) => setMetric(v as typeof metric)}
        />
        <div style={{ width: 220 }}>
          <Slider label="Show top N" value={topN} min={10} max={50} onChange={setTopN} />
        </div>
      </div>
      <DataTable
        columns={['Player', 'Team', 'Plate App', 'At Bats', 'Hits', '2B', '3B', 'HR', 'RBI', 'Walks', 'K', 'Stolen Bases', 'AVG', 'SLG']}
        rows={df.map((r) => [
          r.full_name, r.team, r.PA, r.AB, r.H, r['2B'], r['3B'], r.HR, r.RBI, r.BB, r.K, r.SB,
          r.BA.toFixed(3), r.SLG.toFixed(3),
        ])}
      />
      <div className="cols" style={{ marginTop: '1rem' }}>
        <Plot
          data={[
            {
              type: 'bar',
              orientation: 'h',
              x: [...df].reverse().map((r) => r[metric]),
              y: [...df].reverse().map((r) => r.full_name),
              marker: { color: [...df].reverse().map((r) => r[metric]), colorscale: 'Blues' },
            },
          ]}
          layout={{
            title: { text: `Top ${topN} by ${metric} — ${year}`, font: CHART_FONT },
            showlegend: false,
            font: CHART_FONT,
          }}
        />
        <Plot
          data={[
            {
              type: 'scatter',
              mode: 'markers',
              x: rows.map((r) => r.BA),
              y: rows.map((r) => r.SLG),
              marker: {
                size: rows.map((r) => Math.max(6, Math.sqrt(r.PA) * 0.55)),
                color: rows.map((r) => r.HR),
                colorscale: 'Reds',
              },
              text: rows.map((r) => r.full_name),
            },
          ]}
          layout={{
            title: { text: `BA vs SLG (size=PA) — ${year}`, font: CHART_FONT },
            xaxis: { title: { text: 'BA' } },
            yaxis: { title: { text: 'SLG' } },
            showlegend: false,
            font: CHART_FONT,
          }}
        />
      </div>
    </div>
  )
}

function PitchingLeadersTab({ seasons }: { seasons: number[] }) {
  const [year, setYear] = useState<number>(0)
  const [metric, setMetric] = useState<'ERA' | 'WHIP' | 'K9' | 'BB9' | 'K_BB' | 'SO' | 'IP'>('ERA')
  const [topN, setTopN] = useState(25)
  const [rows, setRows] = useState<PitchingLeaderRow[]>([])

  useEffect(() => {
    if (seasons.length && !year) setYear(seasons[seasons.length - 1])
  }, [seasons, year])

  useEffect(() => {
    if (!year) return
    loadJSON<PitchingLeaderRow[]>(`stats/pitching_leaders/${year}.json`)
      .then(setRows)
      .catch(() => setRows([]))
  }, [year])

  const asc = metric === 'ERA' || metric === 'WHIP' || metric === 'BB9'
  const sorted = [...rows].sort((a, b) => (asc ? a[metric] - b[metric] : b[metric] - a[metric]))
  const df = sorted.slice(0, topN)

  const DICT: [string, string][] = [
    ['GS', 'Games started'], ['IP', 'Innings pitched'], ['H', 'Hits allowed'],
    ['HR', 'Home runs allowed'], ['ER', 'Earned runs allowed'], ['BB', 'Walks allowed'],
    ['SO', 'Strikeouts'], ['ERA', 'Earned run average'], ['WHIP', 'Walks+Hits per inning pitched'],
    ['K9', 'Strikeouts per 9 innings'], ['BB9', 'Walks per 9 innings'], ['K_BB', 'Strikeout-to-walk ratio'],
  ]

  return (
    <div>
      <h3>Individual Pitching Leaders</h3>
      <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap', maxWidth: 640 }}>
        <Select label="Season" value={year} options={seasons} onChange={setYear} format={String} />
        <Select
          label="Sort by"
          value={metric}
          options={['ERA', 'WHIP', 'K9', 'BB9', 'K_BB', 'SO', 'IP'] as const}
          onChange={(v) => setMetric(v as typeof metric)}
          format={(v) =>
            ({ ERA: 'ERA', WHIP: 'WHIP', K9: 'K / 9', BB9: 'BB / 9', K_BB: 'K / BB', SO: 'Strikeouts', IP: 'Inn. Pitched' } as Record<string, string>)[String(v)]
          }
        />
        <div style={{ width: 220 }}>
          <Slider label="Show top N" value={topN} min={10} max={50} onChange={setTopN} />
        </div>
      </div>
      <Expander title="Stats data dictionary">
        <DataTable columns={['column', 'description']} rows={DICT} />
      </Expander>
      <DataTable
        columns={['Pitcher', 'Team', 'Starts', 'Inn. Pitched', 'Hits', 'HR', 'Earned Runs', 'Walks', 'Strikeouts', 'ERA', 'WHIP', 'K / 9', 'BB / 9', 'K / BB']}
        rows={df.map((r) => [
          r.full_name, r.team, r.GS, r.IP.toFixed(1), r.H, r.HR, r.ER, r.BB, r.SO,
          r.ERA.toFixed(2), r.WHIP.toFixed(3), r.K9.toFixed(2), r.BB9.toFixed(2), r.K_BB.toFixed(2),
        ])}
      />
      <div className="cols" style={{ marginTop: '1rem' }}>
        <Plot
          data={[
            {
              type: 'bar',
              orientation: 'h',
              x: [...df].sort((a, b) => (asc ? b[metric] - a[metric] : a[metric] - b[metric])).map((r) => r[metric]),
              y: [...df].sort((a, b) => (asc ? b[metric] - a[metric] : a[metric] - b[metric])).map((r) => r.full_name),
              marker: {
                color: [...df].sort((a, b) => (asc ? b[metric] - a[metric] : a[metric] - b[metric])).map((r) => r[metric]),
                colorscale: asc ? 'OrRd' : 'Greens',
              },
            },
          ]}
          layout={{
            title: { text: `Top ${topN} by ${metric} — ${year}`, font: CHART_FONT },
            showlegend: false,
            font: CHART_FONT,
          }}
        />
        <Plot
          data={[
            {
              type: 'scatter',
              mode: 'markers',
              x: rows.map((r) => r.ERA),
              y: rows.map((r) => r.WHIP),
              marker: {
                size: rows.map((r) => Math.max(6, Math.sqrt(r.IP) * 0.9)),
                color: rows.map((r) => r.K9),
                colorscale: 'Viridis',
              },
              text: rows.map((r) => r.full_name),
            },
          ]}
          layout={{
            title: { text: `ERA vs WHIP (size=IP) — ${year}`, font: CHART_FONT },
            xaxis: { title: { text: 'ERA' } },
            yaxis: { title: { text: 'WHIP' } },
            showlegend: false,
            font: CHART_FONT,
          }}
        />
      </div>
    </div>
  )
}

export default function StatsPage() {
  const seasons = useSeasons()
  const { minYear, maxYear } = useSeasonRange()
  // parity: frames filtered with season.between(min_year, max_year) before display
  const seasonsInRange = useMemo(
    () => seasons.filter((s) => s >= Math.min(minYear, maxYear) && s <= Math.max(minYear, maxYear)),
    [seasons, minYear, maxYear],
  )
  return (
    <div>
      <h2>Stats</h2>
      {seasons.length === 0 ? (
        <Alert kind="info">Loading season data… If this persists, the nightly data export has not run yet.</Alert>
      ) : (
        <Tabs
          tabs={[
            { label: 'Standings', content: <StandingsTab seasons={seasonsInRange} /> },
            { label: 'Team Batting', content: <TeamBattingTab seasons={seasonsInRange} /> },
            { label: 'Team Pitching', content: <TeamPitchingTab seasons={seasonsInRange} /> },
            { label: 'Batting Leaders', content: <BattingLeadersTab seasons={seasonsInRange} /> },
            { label: 'Pitching Leaders', content: <PitchingLeadersTab seasons={seasonsInRange} /> },
          ]}
        />
      )}
    </div>
  )
}
