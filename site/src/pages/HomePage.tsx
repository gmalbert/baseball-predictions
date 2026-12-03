import { Link } from 'react-router-dom'
import DecisionBoard from '../components/DecisionBoard'

export default function HomePage() {
  return (
    <div>
      <h1>Betting Cleanup</h1>
      <p className="page-subtitle">Baseball forecasts, price comparisons and auditable decisions</p>

      <DecisionBoard />

      <hr className="divider" />

      <div style={{ display: 'flex', gap: '1.2rem', flexWrap: 'wrap' }}>
        <Link to="/today" className="btn" style={{ textDecoration: 'none' }}>
          📅 Schedule and matchup context
        </Link>
        <Link to="/stats" className="btn" style={{ textDecoration: 'none' }}>
          📊 Player and team research
        </Link>
        <Link to="/performance" className="btn" style={{ textDecoration: 'none' }}>
          📈 Review performance
        </Link>
      </div>
    </div>
  )
}
