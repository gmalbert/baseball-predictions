import { useState } from 'react'
import { Alert, Columns, Expander, Metric, Select, Slider, Tabs } from '../components/ui'

/** page_utils._american_to_implied_prob */
function americanToImpliedProb(americanOdds: number): number {
  if (americanOdds >= 0) return 100 / (americanOdds + 100)
  return Math.abs(americanOdds) / (Math.abs(americanOdds) + 100)
}

/** page_utils._kelly_fraction — full-Kelly bet fraction, floored at 0. */
function kellyFraction(prob: number, americanOdds: number): number {
  const decimal = americanOdds >= 0 ? americanOdds / 100 + 1 : 100 / Math.abs(americanOdds) + 1
  const b = decimal - 1
  const q = 1 - prob
  return Math.max((b * prob - q) / b, 0)
}

const TIER_FRACTIONS: Record<string, number> = { HIGH: 0.5, MEDIUM: 0.25, LOW: 0.125 }

function KellyCalculator() {
  const [bankroll, setBankroll] = useState(1000)
  const [unit, setUnit] = useState(50)
  const [tier, setTier] = useState<'HIGH' | 'MEDIUM' | 'LOW'>('HIGH')
  const [odds, setOdds] = useState(-110)

  const implied = americanToImpliedProb(odds)
  const [winProb, setWinProb] = useState(() => Math.round((implied + 0.04) * 100) / 100)

  const tierFraction = TIER_FRACTIONS[tier]
  const fullKelly = kellyFraction(winProb, odds)
  const appliedKelly = fullKelly * tierFraction
  const betSize = appliedKelly * bankroll
  const unitsToBet = betSize / unit

  return (
    <div className="card">
      <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap', marginBottom: '0.5rem' }}>
        <div style={{ minWidth: 140 }}>
          <div className="control-label">Bankroll ($)</div>
          <input
            className="input"
            type="number"
            min={100}
            max={1000000}
            step={100}
            value={bankroll}
            onChange={(e) => setBankroll(Number(e.target.value))}
          />
        </div>
        <div style={{ minWidth: 140 }}>
          <div className="control-label">Unit size ($)</div>
          <input
            className="input"
            type="number"
            min={1}
            max={10000}
            step={10}
            value={unit}
            onChange={(e) => setUnit(Number(e.target.value))}
          />
        </div>
        <div style={{ minWidth: 160 }}>
          <Select label="Confidence tier" value={tier} options={['HIGH', 'MEDIUM', 'LOW']} onChange={setTier} />
        </div>
        <div style={{ minWidth: 200 }}>
          <div className="control-label">American odds (e.g. -110, +150)</div>
          <input
            className="input"
            type="number"
            min={-2000}
            max={2000}
            step={5}
            value={odds}
            onChange={(e) => setOdds(Number(e.target.value))}
          />
        </div>
      </div>
      <p>
        <small>Implied probability: {(implied * 100).toFixed(1)}%</small>
      </p>
      <Slider
        label="Estimated win probability"
        value={winProb}
        min={0.01}
        max={0.99}
        step={0.01}
        onChange={setWinProb}
        format={(v) => `${(v * 100).toFixed(0)}%`}
      />
      <div style={{ display: 'flex', gap: '0.7rem', flexWrap: 'wrap', margin: '0.8rem 0' }}>
        <Metric label="Full Kelly %" value={`${(fullKelly * 100).toFixed(2)}%`} />
        <Metric label="Tier fraction" value={`${(tierFraction * 100).toFixed(2)}%`} />
        <Metric label="Applied Kelly %" value={`${(appliedKelly * 100).toFixed(2)}%`} />
        <Metric label="Bet size ($)" value={`$${betSize.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`} />
        <Metric label="Units to bet" value={`${unitsToBet.toFixed(2)} units`} />
      </div>
      <Expander title="Kelly Formula">
        <div style={{ padding: '0.6rem 0', fontSize: '1.05rem', fontFamily: 'Georgia, serif' }}>
          f* = (bp − q) / b &nbsp;&nbsp; where b = decimal payout − 1, p̂ = estimated win probability, q = 1 − p̂
        </div>
      </Expander>
    </div>
  )
}

export default function PerformancePage() {
  return (
    <div>
      <h2>Performance</h2>
      <Tabs
        tabs={[
          {
            label: 'Pick History',
            content: (
              <div>
                <p>
                  Verified paper and executed records will appear here after journal integration.
                  Historical predictions alone do not establish an executed result.
                </p>
                <Alert kind="info">
                  No verified decision and execution history is available. Legacy surrogate-price
                  backtests are withheld.
                </Alert>
              </div>
            ),
          },
          {
            label: 'Model Performance',
            content: (
              <div>
                <Alert kind="info">
                  Profitability is unavailable until decisions are matched to actual prices and
                  settlements.
                </Alert>
              </div>
            ),
          },
          {
            label: 'Bankroll',
            content: (
              <div>
                <Columns
                  ratios={[1, 1]}
                >
                  {[
                    <div key="kelly">
                      <h3>Kelly Calculator</h3>
                      <KellyCalculator />
                    </div>,
                    <div key="sim">
                      <h3>Historical Bankroll Simulation</h3>
                      <Alert kind="info">No backtest data available for simulation.</Alert>
                    </div>,
                  ]}
                </Columns>
              </div>
            ),
          },
        ]}
      />
    </div>
  )
}
