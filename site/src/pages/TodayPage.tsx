import { useEffect, useMemo, useState } from 'react'
import { Alert, Columns, DataTable, Expander, Metric } from '../components/ui'
import Plot from '../components/Plot'
import DecisionBoard from '../components/DecisionBoard'
import { loadJSON, pct } from '../lib/data'
import { headToHead, loadSeasonRange, rollingTeamForm } from '../lib/analytics'
import type { GameLogRow, GameRecord, LatestOdds, TeamContext, TodayData, VenueHistory } from '../lib/types'

const CHART_FONT = { family: 'Source Sans 3, sans-serif', size: 13, color: '#12233D' }

const MLB_TO_RETRO: Record<string, string> = {
  'Arizona Diamondbacks': 'Diamondbacks', 'Atlanta Braves': 'Braves',
  'Baltimore Orioles': 'Orioles', 'Boston Red Sox': 'Red Sox',
  'Chicago Cubs': 'Cubs', 'Chicago White Sox': 'White Sox',
  'Cincinnati Reds': 'Reds', 'Cleveland Guardians': 'Guardians',
  'Colorado Rockies': 'Rockies', 'Detroit Tigers': 'Tigers',
  'Houston Astros': 'Astros', 'Kansas City Royals': 'Royals',
  'Los Angeles Angels': 'Angels', 'Los Angeles Dodgers': 'Dodgers',
  'Miami Marlins': 'Marlins', 'Milwaukee Brewers': 'Brewers',
  'Minnesota Twins': 'Twins', 'New York Mets': 'Mets',
  'New York Yankees': 'Yankees', 'Oakland Athletics': 'Athletics',
  'Sacramento Athletics': 'Athletics', 'Philadelphia Phillies': 'Phillies',
  'Pittsburgh Pirates': 'Pirates', 'San Diego Padres': 'Padres',
  'Seattle Mariners': 'Mariners', 'San Francisco Giants': 'Giants',
  'St. Louis Cardinals': 'Cardinals', 'Tampa Bay Rays': 'Rays',
  'Texas Rangers': 'Rangers', 'Toronto Blue Jays': 'Blue Jays',
  'Washington Nationals': 'Nationals',
}

const STATUS_BADGE: Record<string, string> = {
  Final: '🏁', 'Game Over': '🏁', 'In Progress': '🔴 LIVE', Scheduled: '🕐',
  'Pre-Game': '⏳', Warmup: '⏳', Delayed: '⚠️', Suspended: '⚠️',
  Postponed: '🚫', Cancelled: '🚫',
}

function localTime(value: string): string {
  const d = new Date(value)
  return (
    d.toLocaleString('en-US', {
      timeZone: 'America/New_York',
      year: 'numeric', month: '2-digit', day: '2-digit',
      hour: 'numeric', minute: '2-digit', hour12: true,
    }) + ' ET'
  )
}

function flagValue(val: boolean | null): string {
  if (val === true) return 'Yes ✅'
  if (val === false) return 'No ❌'
  return 'N/A'
}

/* ── Schedule list view ─────────────────────────────────────────── */

function ScheduleList({ data, onSelect }: { data: TodayData; onSelect: (g: GameRecord) => void }) {
  return (
    <div>
      <h3>Schedule — {data.date_label}</h3>
      {data.games.length === 0 ? (
        data.schedule_status === 'unavailable' ? (
          <Alert kind="warning">
            The MLB schedule source is unavailable. The empty list is not a verified off day.
          </Alert>
        ) : (
          <Alert kind="info">No MLB games are scheduled for this baseball date.</Alert>
        )
      ) : (
        <div>
          <p>
            <small>
              {data.games.length} game{data.games.length !== 1 ? 's' : ''} today
            </small>
          </p>
          {data.games.map((g) => {
            const icon = STATUS_BADGE[g.status] ?? ''
            const isScored = ['final', 'game over', 'in progress', 'live', 'completed'].includes(g.status.toLowerCase())
            const gtime = g.game_datetime ? localTime(g.game_datetime) : 'TBD'
            return (
              <div className="card" key={g.game_id} style={{ padding: '0.7rem 1rem' }}>
                <div style={{ display: 'grid', gridTemplateColumns: '4fr 3fr 2fr', gap: '0.6rem', alignItems: 'center' }}>
                  <div>
                    <strong>{g.away_name}</strong> @ <strong>{g.home_name}</strong>
                    {isScored && g.away_score !== null && g.home_score !== null ? (
                      <> <strong>{g.away_score} – {g.home_score}</strong></>
                    ) : null}
                    <br />
                    <small>🏟 {g.venue_name}</small>
                  </div>
                  <div>
                    <small>
                      🕐 {gtime} &nbsp;|&nbsp; {icon} {g.status}
                    </small>
                    <br />
                    <small>Away SP: {g.away_probable_pitcher || 'TBD'}</small>
                    <br />
                    <small>Home SP: {g.home_probable_pitcher || 'TBD'}</small>
                  </div>
                  <div>
                    <button type="button" className="btn" onClick={() => onSelect(g)}>
                      View Details →
                    </button>
                  </div>
                </div>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}

/* ── Game detail view ──────────────────────────────────────────── */

function GameDetail({ g, games, onBack }: { g: GameRecord; games: GameLogRow[]; onBack: () => void }) {
  const awayFull = g.away_name
  const homeFull = g.home_name
  const awayRetro = MLB_TO_RETRO[awayFull] ?? awayFull
  const homeRetro = MLB_TO_RETRO[homeFull] ?? homeFull
  const ctx = g.context

  const [venueHistory, setVenueHistory] = useState<VenueHistory | null>(null)
  const [latestOdds, setLatestOdds] = useState<LatestOdds | null>(null)
  useEffect(() => {
    loadJSON<VenueHistory>('weather/venue_history.json').then(setVenueHistory).catch(() => setVenueHistory(null))
    loadJSON<LatestOdds>('odds/latest.json').then(setLatestOdds).catch(() => setLatestOdds(null))
  }, [])

  const h2h = useMemo(() => headToHead(games, awayRetro, homeRetro), [games, awayRetro, homeRetro])
  const awayForm = useMemo(() => rollingTeamForm(games, awayRetro, 10).slice(-20), [games, awayRetro])
  const homeForm = useMemo(() => rollingTeamForm(games, homeRetro, 10).slice(-20), [games, homeRetro])

  const gtime = g.game_datetime ? localTime(g.game_datetime) : 'TBD'
  const awaySp = g.away_probable_pitcher || 'TBD'
  const homeSp = g.home_probable_pitcher || 'TBD'

  const h2hBySeason = useMemo(() => {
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
      .map(([season, e]) => ({ season, wpct: e.wins / e.games }))
  }, [h2h])

  const venueRows = useMemo(() => {
    if (!venueHistory?.available) return []
    return venueHistory.venues[homeRetro] ?? []
  }, [venueHistory, homeRetro])

  const gameOdds = useMemo(() => {
    if (!latestOdds) return []
    const awayLast = awayFull.split(' ').slice(-1)[0]
    const homeLast = homeFull.split(' ').slice(-1)[0]
    return latestOdds.rows.filter(
      (r) =>
        r.home_team.toLowerCase().includes(homeLast.toLowerCase()) ||
        r.away_team.toLowerCase().includes(awayLast.toLowerCase()),
    )
  }, [latestOdds, awayFull, homeFull])

  function platoonAdv(pctLeft: number | null, spThrows: string | null): string {
    if (!pctLeft) return '?'
    if (spThrows === 'L') return `${((1 - pctLeft) * 100).toFixed(0)}% RHB vs LHP`
    if (spThrows === 'R') return `${(pctLeft * 100).toFixed(0)}% LHB vs RHP`
    return '?'
  }

  function FormBlock({ team, form, color }: { team: string; form: GameLogRow extends never ? never : { date: string; RS: number; RA: number; W: number; roll_W: number }[]; color: string }) {
    return (
      <div>
        <strong>{team}</strong>
        {form.length === 0 ? (
          <p>
            <small>No form data available.</small>
          </p>
        ) : (
          <div>
            <Plot
              data={[{ x: form.map((r) => r.date), y: form.map((r) => r.roll_W), line: { color } }]}
              layout={{
                title: { text: `${team} — 10-game win rate`, font: CHART_FONT },
                yaxis: { title: { text: 'Win rate (10g)' } },
                shapes: [{ type: 'line', x0: 0, x1: 1, xref: 'paper', y0: 0.5, y1: 0.5, line: { dash: 'dot', color: 'gray' } }],
                height: 250,
                margin: { t: 30, b: 10, l: 40, r: 10 },
                showlegend: false,
                font: CHART_FONT,
              }}
            />
            <DataTable
              columns={['Date', 'R', 'RA', 'Result']}
              rows={form.slice(-5).map((r) => [
                new Date(r.date).toLocaleDateString('en-US', { month: 'short', day: 'numeric' }),
                r.RS,
                r.RA,
                r.W ? '✔ W' : '✘ L',
              ])}
            />
          </div>
        )}
      </div>
    )
  }

  return (
    <div>
      <button type="button" className="btn" style={{ marginBottom: '0.6rem' }} onClick={onBack}>
        ← Back to Schedule
      </button>
      <h2>
        {awayFull} @ {homeFull}
      </h2>
      <div style={{ display: 'flex', gap: '0.7rem', flexWrap: 'wrap' }}>
        <Metric label="Status" value={g.status} />
        <Metric label="Game Time" value={gtime} />
        <Metric label="Venue" value={g.venue_name} />
        <Metric label="Series" value={g.series_description || 'Regular Season'} />
      </div>

      <hr className="divider" />

      {/* Team records */}
      {ctx && (ctx.team_records.away || ctx.team_records.home) && (
        <div>
          <h3>📋 Team Records (Current Season)</h3>
          <Columns ratios={[1, 1]}>
            {[
              <div key="a">
                <p>
                  <strong>{awayFull} (Away)</strong>
                </p>
                {ctx.team_records.away ? (
                  <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
                    <Metric label="W-L" value={`${ctx.team_records.away.W}-${ctx.team_records.away.L}`} />
                    <Metric label="Win %" value={ctx.team_records.away.pct.toFixed(3)} />
                    <Metric label="Streak" value={ctx.team_records.away.streak} />
                    <Metric label="Last 10" value={ctx.team_records.away.last10} />
                  </div>
                ) : (
                  <p>
                    <small>Record unavailable.</small>
                  </p>
                )}
              </div>,
              <div key="h">
                <p>
                  <strong>{homeFull} (Home)</strong>
                </p>
                {ctx.team_records.home ? (
                  <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
                    <Metric label="W-L" value={`${ctx.team_records.home.W}-${ctx.team_records.home.L}`} />
                    <Metric label="Win %" value={ctx.team_records.home.pct.toFixed(3)} />
                    <Metric label="Streak" value={ctx.team_records.home.streak} />
                    <Metric label="Last 10" value={ctx.team_records.home.last10} />
                  </div>
                ) : (
                  <p>
                    <small>Record unavailable.</small>
                  </p>
                )}
              </div>,
            ]}
          </Columns>
          <hr className="divider" />
        </div>
      )}

      {/* Probable pitchers */}
      <h3>⚾ Probable Pitchers</h3>
      <Columns ratios={[1, 1]}>
        {[
          <div key="a">
            <p>
              <strong>{awayFull} (Away)</strong> · {awaySp}
            </p>
            {ctx?.pitcher_stats.away ? (
              <DataTable
                columns={['Stat', 'Value']}
                rows={Object.entries(ctx.pitcher_stats.away)}
              />
            ) : (
              awaySp !== 'TBD' && (
                <p>
                  <small>Stats not yet available for this season.</small>
                </p>
              )
            )}
          </div>,
          <div key="h">
            <p>
              <strong>{homeFull} (Home)</strong> · {homeSp}
            </p>
            {ctx?.pitcher_stats.home ? (
              <DataTable
                columns={['Stat', 'Value']}
                rows={Object.entries(ctx.pitcher_stats.home)}
              />
            ) : (
              homeSp !== 'TBD' && (
                <p>
                  <small>Stats not yet available for this season.</small>
                </p>
              )
            )}
          </div>,
        ]}
      </Columns>

      <hr className="divider" />

      {/* Game context factors */}
      <h3>🔍 Game Context Factors</h3>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '0.7rem' }}>
        <Metric
          label="🏟️ Park Factor"
          value={ctx?.park_factor ? ctx.park_factor.toFixed(3) : 'N/A'}
          delta={
            ctx?.park_factor
              ? ctx.park_factor > 1.05
                ? '↑ hitter-friendly'
                : ctx.park_factor < 0.95
                  ? '↓ pitcher-friendly'
                  : '≈ neutral'
              : undefined
          }
          deltaClass="neutral"
          help="Avg total runs/game at this park vs league avg (>1.0 = hitter-friendly). Last 3 seasons."
        />
        <Metric
          label="⚾ Ump Park Avg R/G"
          value={ctx?.ump_park_avg ? `${ctx.ump_park_avg.toFixed(1)} R/G` : 'N/A'}
          help="Historical avg total runs/game in games played at this park. Reflects umpire/park run environment."
        />
        <div>
          <p>
            <strong>⚔️ Platoon Matchup</strong>
          </p>
          <p>
            <small>
              Away SP: <strong>{awaySp.split(' ').slice(-1)[0]} ({ctx?.away_sp_hand ?? '?'}HP)</strong> → Home batters:{' '}
              {platoonAdv(ctx?.platoon_home_pct_left ?? null, ctx?.away_sp_hand ?? null)}
            </small>
          </p>
          <p>
            <small>
              Home SP: <strong>{homeSp.split(' ').slice(-1)[0]} ({ctx?.home_sp_hand ?? '?'}HP)</strong> → Away batters:{' '}
              {platoonAdv(ctx?.platoon_away_pct_left ?? null, ctx?.home_sp_hand ?? null)}
            </small>
          </p>
        </div>
      </div>

      {/* Umpire profile */}
      <Expander title="⚖️ Umpire Profile" defaultOpen>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '0.5rem' }}>
          <div>
            <strong>🧑‍⚖️ Plate:</strong> {ctx?.plate_umpire?.name ?? 'TBD'}
          </div>
          <div>
            {ctx?.base_umpires?.[0] ? (
              <small>
                <strong>1B:</strong> {ctx.base_umpires[0]}
              </small>
            ) : null}
            {ctx?.base_umpires?.[1] ? (
              <>
                <br />
                <small>
                  <strong>2B:</strong> {ctx.base_umpires[1]}
                </small>
              </>
            ) : null}
          </div>
          <div>
            {ctx?.base_umpires?.[2] ? (
              <small>
                <strong>3B:</strong> {ctx.base_umpires[2]}
              </small>
            ) : null}
          </div>
        </div>
        {ctx?.plate_umpire && ctx.plate_umpire.matched ? (
          <div>
            <div style={{ display: 'flex', gap: '0.6rem', flexWrap: 'wrap' }}>
              <Metric label="📊 Avg Runs/G" value={ctx.plate_umpire.avg_runs?.toFixed(2) ?? '—'} />
              <Metric label="🎮 Career Games" value={ctx.plate_umpire.games?.toLocaleString() ?? '—'} />
              <Metric
                label="↕ vs League Avg"
                value={ctx.plate_umpire.vs_league !== null ? `${ctx.plate_umpire.vs_league >= 0 ? '+' : ''}${ctx.plate_umpire.vs_league.toFixed(2)}` : '—'}
                delta={ctx.plate_umpire.vs_league !== null && ctx.plate_umpire.vs_league > 0 ? 'Over avg' : 'Under avg'}
                deltaClass="neutral"
              />
              <Metric
                label="📈 Trend (20g)"
                value={ctx.plate_umpire.trend20 !== null ? `${ctx.plate_umpire.trend20 >= 0 ? '+' : ''}${ctx.plate_umpire.trend20.toFixed(2)}` : '—'}
                delta={
                  ctx.plate_umpire.trend20 !== null
                    ? ctx.plate_umpire.trend20 > 0.2
                      ? 'Rising'
                      : ctx.plate_umpire.trend20 < -0.2
                        ? 'Falling'
                        : 'Stable'
                    : undefined
                }
                deltaClass="neutral"
              />
            </div>
            <p>
              <small>
                <strong>Tendency:</strong>{' '}
                {(ctx.plate_umpire.vs_league ?? 0) > 0 ? '🔺 Higher-run environment' : '🔻 Lower-run environment'} ·
                Retrosheet ID: <code>{ctx.plate_umpire.retro_id}</code>
              </small>
            </p>
          </div>
        ) : ctx?.plate_umpire?.name ? (
          <p>
            <small>
              No Retrosheet match found for <strong>{ctx.plate_umpire.name}</strong>. Historical metrics
              unavailable — retrosheet and statsapi IDs may not align.
            </small>
          </p>
        ) : (
          <p>
            <small>Umpire assignments not yet posted — typically available 1–2 hours before first pitch.</small>
          </p>
        )}
      </Expander>

      <hr className="divider" />

      {/* Team context: rest, bullpen, day/night, IL */}
      <Columns ratios={[1, 1]}>
        {([
          ['Away', awayFull, ctx?.team_context.away ?? null],
          ['Home', homeFull, ctx?.team_context.home ?? null],
        ] as [string, string, TeamContext | null][]).map(([side, team, tc]) => (
          <div key={String(side)}>
            <p>
              <strong>{team} ({side})</strong>
            </p>
            <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
              <Metric label="📅 Rest" value={tc ? tc.rest : 'N/A'} help="Days since last game." />
              <Metric
                label="💪 Bullpen IP/G"
                value={tc?.bullpen_ipg ? `${tc.bullpen_ipg.toFixed(1)} IP/G` : 'N/A'}
                help="Avg relief innings/game (last 2 seasons). Higher = bullpen-heavy team."
              />
              <Metric
                label="🌙 Day/Night W%"
                value={
                  tc && tc.day_w_pct !== null && tc.night_w_pct !== null
                    ? `Day ${(tc.day_w_pct * 100).toFixed(0)}% / Night ${(tc.night_w_pct * 100).toFixed(0)}%`
                    : 'N/A'
                }
                help="Historical win % in day vs night games (last 3 seasons)."
              />
            </div>
            {tc && tc.il.length > 0 ? (
              <Expander title={`🏥 IL (${tc.il.length} player${tc.il.length !== 1 ? 's' : ''})`}>
                {tc.il.map((name) => (
                  <p key={name} style={{ margin: '0.15rem 0' }}>
                    - {name}
                  </p>
                ))}
              </Expander>
            ) : (
              <p>
                <small>🏥 IL: None reported</small>
              </p>
            )}
          </div>
        ))}
      </Columns>

      <hr className="divider" />

      {/* H2H */}
      <h3>🆚 Head-to-Head History (2020–present)</h3>
      {h2h.length === 0 ? (
        <Alert kind="info">
          No historical matchups found between <strong>{awayRetro}</strong> and{' '}
          <strong>{homeRetro}</strong> in the 2020–present dataset.
        </Alert>
      ) : (
        <div>
          <div style={{ display: 'flex', gap: '0.7rem', flexWrap: 'wrap' }}>
            <Metric label={`${awayRetro} wins`} value={`${h2h.filter((r) => r.a_win).length}  (${pct(h2h.filter((r) => r.a_win).length / h2h.length, 0)})`} />
            <Metric label={`${homeRetro} wins`} value={`${h2h.length - h2h.filter((r) => r.a_win).length}  (${pct((h2h.length - h2h.filter((r) => r.a_win).length) / h2h.length, 0)})`} />
            <Metric label="Games played" value={h2h.length} />
          </div>
          <Plot
            data={[
              { x: h2h.map((r) => r.date), y: h2h.map((r) => r.a_runs), mode: 'markers+lines', name: `${awayRetro} runs`, line: { color: '#1f77b4' } },
              { x: h2h.map((r) => r.date), y: h2h.map((r) => r.b_runs), mode: 'markers+lines', name: `${homeRetro} runs`, line: { color: '#d62728' } },
            ]}
            layout={{
              title: { text: `${awayRetro} vs ${homeRetro} — Runs by game`, font: CHART_FONT },
              xaxis: { title: { text: 'Date' } },
              yaxis: { title: { text: 'Runs' } },
              font: CHART_FONT,
            }}
          />
          <Plot
            data={[
              {
                type: 'bar',
                x: h2hBySeason.map((s) => s.season),
                y: h2hBySeason.map((s) => s.wpct),
                marker: { color: h2hBySeason.map((s) => s.wpct), colorscale: 'RdYlGn' },
              },
            ]}
            layout={{
              title: { text: `${awayRetro} win % vs ${homeRetro} by season`, font: CHART_FONT },
              xaxis: { title: { text: 'Season' } },
              yaxis: { title: { text: `${awayRetro} W%` } },
              shapes: [{ type: 'line', x0: 0, x1: 1, xref: 'paper', y0: 0.5, y1: 0.5, line: { dash: 'dot', color: 'gray' } }],
              showlegend: false,
              font: CHART_FONT,
            }}
          />
          <Expander title="Full game log">
            <DataTable
              columns={['Date', 'Visitor', 'Home', 'Visitor Runs', 'Home Runs', `${awayRetro} Win`]}
              rows={h2h.map((r) => [r.date, r.visteam, r.hometeam, r.vruns, r.hruns, r.a_win])}
            />
          </Expander>
        </div>
      )}

      <hr className="divider" />

      {/* Recent form */}
      <h3>📈 Recent Form — Last 20 Games</h3>
      <Columns ratios={[1, 1]}>
        {[
          <FormBlock key="a" team={awayFull} form={awayForm} color="#1f77b4" />,
          <FormBlock key="h" team={homeFull} form={homeForm} color="#d62728" />,
        ]}
      </Columns>

      <hr className="divider" />

      {/* Odds */}
      <h3>💰 Odds</h3>
      {ctx?.espn_odds ? (
        <div>
          <p>
            <small>
              Source: <strong>{ctx.espn_odds.provider}</strong> (ESPN public API — free, no quota) ·
              refreshes every 30 min
            </small>
          </p>
          <Columns ratios={[1, 1, 1]}>
            {[
              <div key="ml">
                <p>
                  <strong>💵 Moneyline</strong>
                </p>
                <Metric label={awayFull} value={String(ctx.espn_odds.ml_away)} />
                <Metric label={homeFull} value={String(ctx.espn_odds.ml_home)} />
              </div>,
              <div key="rl">
                <p>
                  <strong>📏 Run Line</strong>
                </p>
                <Metric label="Spread" value={String(ctx.espn_odds.details)} />
                <Metric label="Home spread odds" value={String(ctx.espn_odds.spread_home)} />
              </div>,
              <div key="ou">
                <p>
                  <strong>📊 Over/Under</strong>
                </p>
                <Metric label="Total" value={String(ctx.espn_odds.over_under)} />
                <p>
                  Over: <strong>{ctx.espn_odds.over_odds}</strong> &nbsp;/&nbsp; Under:{' '}
                  <strong>{ctx.espn_odds.under_odds}</strong>
                </p>
              </div>,
            ]}
          </Columns>
        </div>
      ) : (
        <Alert kind="info">
          No ESPN odds found for this game yet. Odds typically open 1–2 days before game time.
        </Alert>
      )}

      <hr className="divider" />

      {/* Weather */}
      <h3>🌤️ Weather &amp; Situational Context</h3>
      {ctx?.weather ? (
        ctx.weather.is_dome ? (
          <div>
            <Alert kind="info">
              🏟️ <strong>{g.venue_name}</strong> has a retractable / fixed roof — weather has no
              significant impact on this game.
            </Alert>
            <p>
              <strong>Model Weather Flags</strong>
            </p>
            <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
              <Metric label="Wind Out" value="N/A" help="Not applicable for domed parks" />
              <Metric label="Wind In" value="N/A" help="Not applicable for domed parks" />
              <Metric label="Dome Park" value="Yes ✅" help="Enclosed/retractable roof park — weather effects are muted" />
              <Metric label="Cold Temp" value="N/A" help="Not applicable for domed parks" />
              <Metric label="Hot Temp" value="N/A" help="Not applicable for domed parks" />
              <Metric label="Overcast" value="N/A" help="Not applicable for domed parks" />
            </div>
          </div>
        ) : (
          <div>
            <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
              <Metric label="Temperature" value={`${(ctx.weather.temp_f ?? 0).toFixed(0)} °F`} />
              <Metric label="Wind" value={`${(ctx.weather.wind_mph ?? 0).toFixed(0)} mph`} />
              <Metric label="Precip" value={`${(ctx.weather.precip_mm ?? 0).toFixed(1)} mm`} />
              <Metric label="Cloud Cover" value={`${(ctx.weather.cloud_cover_pct ?? 0).toFixed(0)}%`} />
            </div>
            <p>
              <small>
                Humidity: {(ctx.weather.humidity_pct ?? 0).toFixed(0)}% · Source: Open-Meteo forecast at{' '}
                <strong>{g.venue_name}</strong> · Game-time hours averaged (1–9 PM local)
              </small>
            </p>
            <p>
              <strong>Model Weather Flags</strong>
            </p>
            <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
              <Metric label="Wind Out" value="N/A" help="Wind blowing toward outfield (park-specific). Not modeled directly." />
              <Metric label="Wind In" value="N/A" help="Wind blowing into the infield (park-specific). Not modeled directly." />
              <Metric label="Dome Park" value="No ❌" help="Outdoor park — dome flag is off" />
              <Metric
                label="Cold Temp"
                value={flagValue((ctx.weather.temp_f ?? 70) < 50)}
                help="Temp < 50 °F — offense may be suppressed"
              />
              <Metric
                label="Hot Temp"
                value={flagValue((ctx.weather.temp_f ?? 70) > 90)}
                help="Temp > 90 °F — offense may be elevated"
              />
              <Metric
                label="Overcast"
                value={flagValue((ctx.weather.cloud_cover_pct ?? 0) > 75)}
                help="Cloud cover > 75% — overcast conditions"
              />
            </div>
          </div>
        )
      ) : (
        <Alert kind="warning">⚠️ Weather data unavailable — venue not recognised or network error.</Alert>
      )}

      {/* Historical weather at venue */}
      <Expander title="📅 Historical Weather at This Venue">
        {venueHistory === null || !venueHistory.available ? (
          <Alert kind="info">
            Historical weather data has not been built yet. Run{' '}
            <code>python scripts/fetch_weather_history.py</code> once to populate it.
          </Alert>
        ) : venueRows.length === 0 ? (
          <p>
            <small>No historical weather rows found for this home team/venue.</small>
          </p>
        ) : (
          <div>
            <DataTable
              columns={['Season', 'Games', 'Avg Temp (°F)', 'Avg Wind (mph)', 'Avg Precip (mm)', 'Avg Humidity (%)', 'Avg Cloud (%)']}
              rows={venueRows.map((r) => [
                r.season, r.games, r.temp_f.toFixed(1), r.wind_mph.toFixed(1),
                r.precip_mm.toFixed(2), r.humidity_pct.toFixed(1), r.cloud_cover_pct.toFixed(1),
              ])}
            />
            <p>
              <small>
                Averages across game-time hours (1–9 PM local) ·{' '}
                {venueRows.reduce((s, r) => s + r.games, 0).toLocaleString()} games · {homeRetro} home park
              </small>
            </p>
          </div>
        )}
      </Expander>

      {/* Multi-book odds */}
      <Expander title="📚 Multi-book comparison (Odds API)">
        <p>
          <small>
            {latestOdds?.has_key
              ? 'Live odds fetched automatically from The Odds API (refreshed hourly).'
              : 'Showing saved odds data. Set ODDS_API_KEY in the environment to enable automatic live fetching.'}
          </small>
        </p>
        {gameOdds.length === 0 ? (
          <p>
            <small>No multi-book data for this matchup in the saved file.</small>
          </p>
        ) : (
          (['h2h', 'spreads', 'totals'] as const).map((market) => {
            const mdf = gameOdds
              .filter((r) => r.market === market)
              .sort((a, b) => a.bookmaker.localeCompare(b.bookmaker))
            if (mdf.length === 0) return null
            const label = market === 'h2h' ? '💵 Moneyline' : market === 'spreads' ? '📏 Run Line' : '📊 Over/Under'
            return (
              <div key={market}>
                <p>
                  <strong>{label}</strong>
                </p>
                <DataTable
                  columns={['Book', 'Side', 'Odds', 'Line']}
                  rows={mdf.map((r) => [r.bookmaker, r.outcome_name, r.outcome_price, r.outcome_point ?? ''])}
                />
              </div>
            )
          })
        )}
      </Expander>
    </div>
  )
}

export default function TodayPage() {
  const [data, setData] = useState<TodayData | null>(null)
  const [games, setGames] = useState<GameLogRow[] | null>(null)
  const [selected, setSelected] = useState<GameRecord | null>(null)

  useEffect(() => {
    loadJSON<TodayData>('today.json')
      .then((d) => setData(d))
      .catch(() => setData({ target_date: '', date_label: '', schedule_status: 'unavailable', games: [] }))
    const year = new Date().getFullYear()
    loadSeasonRange(2020, year).then(setGames)
  }, [])

  return (
    <div>
      <h2>Today</h2>
      <DecisionBoard />
      <hr className="divider" />
      {data === null || games === null ? (
        <div className="spinner" aria-label="loading" />
      ) : selected === null ? (
        <ScheduleList data={data} onSelect={setSelected} />
      ) : (
        <GameDetail g={selected} games={games} onBack={() => setSelected(null)} />
      )}
    </div>
  )
}
