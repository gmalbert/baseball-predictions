import { useEffect, useMemo, useState } from 'react'
import { Alert, Columns, Expander, Metric, Select, Slider, DataTable, Tabs } from '../components/ui'
import Plot from '../components/Plot'
import { headToHead, rollingTeamForm, teamName, loadSeasonRange } from '../lib/analytics'
import { useSeasonRange } from '../lib/seasonRange'
import type { GameLogRow } from '../lib/types'

const CHART_FONT = { family: 'Source Sans 3, sans-serif', size: 13, color: '#12233D' }

function H2HTab({ games, teams }: { games: GameLogRow[]; teams: string[] }) {
  const [teamA, setTeamA] = useState(teams[0] ?? '')
  const [teamB, setTeamB] = useState(teams[1] ?? '')

  const h2h = useMemo(
    () => (teamA && teamB && teamA !== teamB ? headToHead(games, teamA, teamB) : []),
    [games, teamA, teamB],
  )

  const bySeason = useMemo(() => {
    const m = new Map<number, { wins: number; games: number }>()
    for (const r of h2h) {
      const season = Number(r.date.slice(0, 4))
      const e = m.get(season) ?? { wins: 0, games: 0 }
      e.wins += r.a_win
      e.games += 1
      m.set(season, e)
    }
    return Array.from(m.entries())
      .sort((a, b) => a[0] - b[0])
      .map(([season, e]) => ({ season, a_wins: e.wins, games: e.games, a_wpct: e.wins / e.games }))
  }, [h2h])

  if (teamA === teamB) {
    return (
      <div>
        <h3>Head-to-Head History</h3>
        <Columns ratios={[1, 1]}>
          {[
            <div key="a">
              <Select label="Team A" value={teamA} options={teams} onChange={setTeamA} />
            </div>,
            <div key="b">
              <Select label="Team B" value={teamB} options={teams} onChange={setTeamB} />
            </div>,
          ]}
        </Columns>
        <Alert kind="warning">Select two different teams.</Alert>
      </div>
    )
  }

  const aWins = h2h.reduce((s, r) => s + r.a_win, 0)
  const total = h2h.length
  const bWins = total - aWins

  return (
    <div>
      <h3>Head-to-Head History</h3>
      <Columns ratios={[1, 1]}>
        {[
          <div key="a">
            <Select label="Team A" value={teamA} options={teams} onChange={setTeamA} />
          </div>,
          <div key="b">
            <Select label="Team B" value={teamB} options={teams} onChange={setTeamB} />
          </div>,
        ]}
      </Columns>
      {total === 0 ? (
        <Alert kind="info">No matchups found for the selected teams and year range.</Alert>
      ) : (
        <div>
          <Columns ratios={[1, 1, 1]}>
            {[
              <Metric key="a" label={`${teamA} wins`} value={`${aWins} (${((aWins / total) * 100).toFixed(1)}%)`} />,
              <Metric key="b" label={`${teamB} wins`} value={`${bWins} (${((bWins / total) * 100).toFixed(1)}%)`} />,
              <Metric key="t" label="Total games" value={total} />,
            ]}
          </Columns>
          <Plot
            data={[
              {
                x: h2h.map((r) => r.date),
                y: h2h.map((r) => r.a_runs),
                mode: 'markers+lines',
                name: `${teamA} runs`,
                line: { color: '#1f77b4' },
              },
              {
                x: h2h.map((r) => r.date),
                y: h2h.map((r) => r.b_runs),
                mode: 'markers+lines',
                name: `${teamB} runs`,
                line: { color: '#d62728' },
              },
            ]}
            layout={{
              title: { text: `${teamA} vs ${teamB} — Runs by game`, font: CHART_FONT },
              xaxis: { title: { text: 'Date' } },
              yaxis: { title: { text: 'Runs' } },
              font: CHART_FONT,
            }}
          />
          <Plot
            data={[
              {
                type: 'bar',
                x: bySeason.map((s) => s.season),
                y: bySeason.map((s) => s.a_wpct),
                marker: { color: bySeason.map((s) => s.a_wpct), colorscale: 'RdYlGn' },
              },
            ]}
            layout={{
              title: { text: `${teamA} win % vs ${teamB} by season`, font: CHART_FONT },
              xaxis: { title: { text: 'Season' } },
              yaxis: { title: { text: `${teamA} W%` } },
              shapes: [{ type: 'line', x0: 0, x1: 1, xref: 'paper', y0: 0.5, y1: 0.5, line: { dash: 'dot', color: 'gray' } }],
              showlegend: false,
              font: CHART_FONT,
            }}
          />
          <Expander title="Raw game log">
            <DataTable
              columns={['Date', 'Visitor', 'Home', 'Visitor Runs', 'Home Runs', `${teamA} Win`]}
              rows={h2h.map((r) => [r.date, r.visteam, r.hometeam, r.vruns, r.hruns, r.a_win])}
            />
          </Expander>
        </div>
      )}
    </div>
  )
}

function FormTab({ games, teams }: { games: GameLogRow[]; teams: string[] }) {
  const [team, setTeam] = useState(teams[0] ?? '')
  const [window_, setWindow] = useState(10)

  const form = useMemo(() => rollingTeamForm(games, team, window_), [games, team, window_])

  return (
    <div>
      <h3>Team Rolling Form</h3>
      <div style={{ maxWidth: 320 }}>
        <Select label="Team" value={team} options={teams} onChange={setTeam} />
        <Slider
          label="Rolling window (games)"
          value={window_}
          min={5}
          max={30}
          onChange={setWindow}
        />
      </div>
      {form.length === 0 ? (
        <Alert kind="info">No data found.</Alert>
      ) : (
        <div>
          <Plot
            data={[
              {
                x: form.map((r) => r.date),
                y: form.map((r) => r.roll_RS),
                name: 'Avg RS',
                line: { color: 'green' },
              },
              {
                x: form.map((r) => r.date),
                y: form.map((r) => r.roll_RA),
                name: 'Avg RA',
                line: { color: 'red' },
              },
            ]}
            layout={{
              title: { text: `${team} — ${window_}-game rolling runs scored/allowed`, font: CHART_FONT },
              xaxis: { title: { text: 'Date' } },
              yaxis: { title: { text: 'Runs (rolling avg)' } },
              font: CHART_FONT,
            }}
          />
          <Plot
            data={[
              {
                x: form.map((r) => r.date),
                y: form.map((r) => r.roll_W),
                line: { color: '#1f77b4' },
              },
            ]}
            layout={{
              title: { text: `${team} — ${window_}-game rolling win rate`, font: CHART_FONT },
              xaxis: { title: { text: 'Date' } },
              yaxis: { title: { text: 'Win rate' } },
              shapes: [{ type: 'line', x0: 0, x1: 1, xref: 'paper', y0: 0.5, y1: 0.5, line: { dash: 'dot', color: 'gray' } }],
              showlegend: false,
              font: CHART_FONT,
            }}
          />
          <h4>Recent 20 games</h4>
          <DataTable
            columns={[
              'Date',
              'Runs Scored',
              'Runs Allowed',
              'W',
              `Avg RS (${window_}g)`,
              `Avg RA (${window_}g)`,
              `Win Rate (${window_}g)`,
              'Rolling Run Diff',
            ]}
            rows={[...form]
              .slice(-20)
              .reverse()
              .map((r) => [r.date, r.RS, r.RA, r.W, r.roll_RS, r.roll_RA, r.roll_W, r.roll_RD])}
          />
        </div>
      )}
    </div>
  )
}

export default function MatchupPage() {
  const [games, setGames] = useState<GameLogRow[] | null>(null)
  const { minYear, maxYear } = useSeasonRange()

  useEffect(() => {
    // sidebar season range filter (parity: gameinfo between min_year and max_year)
    setGames(null)
    loadSeasonRange(Math.min(minYear, maxYear), Math.max(minYear, maxYear)).then(setGames)
  }, [minYear, maxYear])

  const teams = useMemo(() => {
    if (!games) return []
    const s = new Set<string>()
    for (const g of games) {
      s.add(teamName(g.visteam))
      s.add(teamName(g.hometeam))
    }
    return Array.from(s).sort()
  }, [games])

  return (
    <div>
      <h2>Matchup Analysis</h2>
      {games === null ? (
        <div className="spinner" aria-label="loading" />
      ) : (
        <Tabs
          tabs={[
            { label: 'Head-to-Head', content: <H2HTab games={games} teams={teams} /> },
            { label: 'Rolling Form', content: <FormTab games={games} teams={teams} /> },
          ]}
        />
      )}
    </div>
  )
}
