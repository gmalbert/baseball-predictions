import { useEffect, useMemo, useState } from 'react'
import { Alert, Columns, DownloadButton, Expander, Metric, MultiSelect, Select, Toggle, toCSV } from './ui'
import { loadJSON, pct } from '../lib/data'
import type { DecisionRelease, DecisionsIndex } from '../lib/types'

function formatET(iso: string): string {
  const d = new Date(iso)
  return d.toLocaleString('en-US', {
    timeZone: 'America/New_York',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: 'numeric',
    minute: '2-digit',
    hour12: true,
  }) + ' ET'
}

function DecisionReleaseView({ release }: { release: DecisionRelease }) {
  const books = useMemo(
    () => Array.from(new Set(release.rows.map((r) => r.bookmaker_id))).sort(),
    [release],
  )
  const markets = useMemo(
    () => Array.from(new Set(release.rows.map((r) => r.market_id))).sort(),
    [release],
  )
  const [selectedBooks, setSelectedBooks] = useState<string[]>([])
  const [selectedMarkets, setSelectedMarkets] = useState<string[]>([])
  const [includePasses, setIncludePasses] = useState(true)
  const [inspectId, setInspectId] = useState<string>('')

  const selected = useMemo(() => {
    let rows = release.rows
    if (selectedBooks.length) rows = rows.filter((r) => selectedBooks.includes(r.bookmaker_id))
    if (selectedMarkets.length) rows = rows.filter((r) => selectedMarkets.includes(r.market_id))
    if (!includePasses) rows = rows.filter((r) => r.currently_actionable)
    return [...rows].sort((a, b) => {
      const act = Number(b.currently_actionable) - Number(a.currently_actionable)
      if (act !== 0) return act
      return b.expected_value - a.expected_value
    })
  }, [release, selectedBooks, selectedMarkets, includePasses])

  const eligible = useMemo(() => release.rows.filter((r) => r.currently_actionable).length, [release])

  if (release.as_of_time) {
    return (
      <div>
        <p>
          <small>Forecast published {formatET(release.as_of_time)}</small>
        </p>
        <div style={{ display: 'flex', gap: '0.7rem', flexWrap: 'wrap', margin: '0.6rem 0' }}>
          <Metric label="Scheduled games" value={release.scheduled_games} />
          <Metric label="Published decisions" value={release.published_decisions} />
          <Metric label="Currently eligible" value={eligible} />
        </div>
        {release.rows.length === 0 ? (
          release.blocked_status ? (
            <Alert kind="warning">
              Matchup forecasts are blocked because required model inputs are unavailable.
            </Alert>
          ) : (
            <Alert kind="info">
              This release has no policy decisions. Research forecasts do not qualify as
              opportunities.
            </Alert>
          )
        ) : (
          <div>
            <div style={{ display: 'flex', gap: '0.8rem', flexWrap: 'wrap', alignItems: 'flex-end', margin: '0.7rem 0' }}>
              <MultiSelect label="Books" options={books} selected={selectedBooks} onChange={setSelectedBooks} />
              <MultiSelect label="Markets" options={markets} selected={selectedMarkets} onChange={setSelectedMarkets} />
              <Toggle label="Include passed decisions" checked={includePasses} onChange={setIncludePasses} />
            </div>
            <p>
              <small>
                Published action records the policy decision at its original time. Current status
                also checks quote freshness. Probability edge and estimated EV are distinct
                measures.
              </small>
            </p>
            <Columns ratios={[1]}>
              {[
                <div key="table">
                  <div className="df-wrap">
                    <table className="df-table">
                      <thead>
                        <tr>
                          <th>Game</th>
                          <th>Market</th>
                          <th>Selection</th>
                          <th>Line</th>
                          <th>Book</th>
                          <th>Price</th>
                          <th>Win probability</th>
                          <th>Lower estimate</th>
                          <th>Upper estimate</th>
                          <th>Estimated EV / stake</th>
                          <th>Current status</th>
                          <th>Why pass</th>
                        </tr>
                      </thead>
                      <tbody>
                        {selected.map((r) => (
                          <tr key={r.decision_id}>
                            <td>{r.game_id}</td>
                            <td>{r.market_id}</td>
                            <td>{r.selection}</td>
                            <td>{r.point === null ? '' : r.point}</td>
                            <td>{r.bookmaker_id}</td>
                            <td>{r.price_decimal.toFixed(3)}</td>
                            <td>{pct(r.probability, 0)}</td>
                            <td>{pct(r.probability_low, 0)}</td>
                            <td>{pct(r.probability_high, 0)}</td>
                            <td>{pct(r.expected_value, 0)}</td>
                            <td>{r.current_status}</td>
                            <td>{r.reason_codes}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <DownloadButton
                    label="Download decisions CSV"
                    filename={`decisions-${release.target_date}.csv`}
                    content={toCSV(release.export_columns, release.export_rows)}
                  />
                  {selected.length === 0 && <Alert kind="info">No decisions match these filters.</Alert>}
                  {selected.length > 0 && (
                    <div style={{ marginTop: '1rem', maxWidth: 420 }}>
                      <Select
                        label="Inspect a decision"
                        value={inspectId || selected[0].decision_id}
                        options={selected.map((r) => r.decision_id)}
                        onChange={setInspectId}
                      />
                      {(() => {
                        const receipt =
                          release.receipts[inspectId || selected[0].decision_id]
                        if (!receipt) return null
                        return (
                          <Expander title="Decision receipt" defaultOpen>
                            <p>
                              <strong>{receipt.selection}</strong> · {receipt.market_id} ·{' '}
                              {receipt.action}
                            </p>
                            <p>
                              <small>
                                Model: {receipt.model_run_id} · Quote time: {receipt.observed_at}
                              </small>
                            </p>
                            <pre
                              style={{
                                background: '#EDF1F1',
                                padding: '0.7rem',
                                borderRadius: 8,
                                overflow: 'auto',
                                fontSize: '0.78rem',
                                maxHeight: 320,
                              }}
                            >
                              {JSON.stringify(receipt.receipt, null, 2)}
                            </pre>
                            <p>
                              <small>receipt_sha256: {receipt.receipt_sha256}</small>
                            </p>
                            <DownloadButton
                              label="Download receipt JSON"
                              filename={`receipt-${inspectId || selected[0].decision_id}.json`}
                              content={JSON.stringify(receipt.receipt, null, 2)}
                              mime="application/json"
                            />
                          </Expander>
                        )
                      })()}
                    </div>
                  )}
                </div>,
              ]}
            </Columns>
          </div>
        )}
      </div>
    )
  }
  return null
}

export default function DecisionBoard() {
  const [index, setIndex] = useState<DecisionsIndex | null>(null)
  const [release, setRelease] = useState<DecisionRelease | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    loadJSON<DecisionsIndex>('decisions/index.json')
      .then((idx) => {
        setIndex(idx)
        if (idx.releases.length > 0) {
          return loadJSON<DecisionRelease>(idx.releases[idx.releases.length - 1].file).then(setRelease)
        }
      })
      .catch(() => setError('awaiting'))
  }, [])

  return (
    <div>
      <h3>Decision board</h3>
      {index && index.releases.length > 0 && (
        <p>
          <small>
            Baseball date: <strong>{index.releases[index.releases.length - 1].target_date}</strong>
          </small>
        </p>
      )}
      {error === 'awaiting' && (
        <Alert kind="info">
          Awaiting a published forecast release. No verified decisions are available yet.
        </Alert>
      )}
      {index && index.releases.length === 0 && (
        <Alert kind="info">
          Awaiting a published forecast release. No verified decisions are available yet.
        </Alert>
      )}
      {release && release.error === 'unverified' && (
        <Alert kind="warning">
          The published forecast release could not be verified. Decisions are unavailable.
        </Alert>
      )}
      {release && release.error === 'none' && <DecisionReleaseView release={release} />}
    </div>
  )
}
