import { NavLink } from 'react-router-dom'
import { useLocation } from 'react-router-dom'

interface NavItem {
  to: string
  label: string
  icon: string
}

const NAV_GROUPS: { title: string; items: NavItem[] }[] = [
  {
    title: 'Decisions',
    items: [
      { to: '/', label: 'Home', icon: '🏠' },
      { to: '/today', label: 'Today', icon: '📅' },
      { to: '/pick6', label: 'Pick 6', icon: '🎟️' },
    ],
  },
  {
    title: 'Research',
    items: [
      { to: '/stats', label: 'Stats', icon: '📊' },
      { to: '/matchup', label: 'Matchup analysis', icon: '🔀' },
      { to: '/models', label: 'Models', icon: '🧠' },
    ],
  },
  {
    title: 'Review',
    items: [
      { to: '/performance', label: 'Performance', icon: '📈' },
      { to: '/about', label: 'About', icon: 'ℹ️' },
    ],
  },
]

/** Routes that show the sidebar "Season Filters" block (parity: page_utils.render_sidebar). */
const SEASON_FILTER_ROUTES = ['/stats', '/matchup', '/models']

export function currentSeasonYear(): number {
  // Baseball calendar year (ET); matches page_utils.baseball_year.
  const nowEt = new Date(new Date().toLocaleString('en-US', { timeZone: 'America/New_York' }))
  return nowEt.getFullYear()
}

interface SidebarProps {
  seasonRange: { minYear: number; maxYear: number }
  onSeasonChange: (range: { minYear: number; maxYear: number }) => void
}

export default function Sidebar({ seasonRange, onSeasonChange }: SidebarProps) {
  const location = useLocation()
  const year = currentSeasonYear()
  const { minYear, maxYear } = seasonRange
  const showSeasonFilter = SEASON_FILTER_ROUTES.includes(location.pathname)

  const years = Array.from({ length: year - 2020 + 1 }, (_, i) => 2020 + i)

  return (
    <nav className="sidebar">
      <div className="sidebar-brand">
        <img src="/logo.png" alt="Betting Cleanup" />
        <div>
          <div className="name">Betting Cleanup</div>
          <div className="tagline">MLB predictions</div>
        </div>
      </div>

      {NAV_GROUPS.map((group) => (
        <div key={group.title}>
          <div className="nav-section">{group.title}</div>
          {group.items.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.to === '/'}
              className={({ isActive }) => `nav-link${isActive ? ' active' : ''}`}
            >
              <span className="icon">{item.icon}</span>
              {item.label}
            </NavLink>
          ))}
        </div>
      ))}

      {showSeasonFilter && (
        <>
          <hr style={{ borderColor: 'rgba(103,213,198,0.25)', margin: '1rem 0.25rem' }} />
          <div className="nav-section" style={{ paddingBottom: 0 }}>Season Filters</div>
          <div style={{ padding: '0.4rem 0.75rem' }}>
            <div className="control-label" style={{ color: 'rgba(243,245,247,0.6)' }}>
              Season range
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <select
                className="select"
                style={{ background: '#203551', color: '#F3F5F7', borderColor: '#38507a' }}
                value={minYear}
                onChange={(e) => onSeasonChange({ minYear: Number(e.target.value), maxYear })}
              >
                {years.map((y) => (
                  <option key={y} value={y}>
                    {y}
                  </option>
                ))}
              </select>
              <span style={{ color: 'rgba(243,245,247,0.7)' }}>–</span>
              <select
                className="select"
                style={{ background: '#203551', color: '#F3F5F7', borderColor: '#38507a' }}
                value={maxYear}
                onChange={(e) => onSeasonChange({ minYear, maxYear: Number(e.target.value) })}
              >
                {years.map((y) => (
                  <option key={y} value={y}>
                    {y}
                  </option>
                ))}
              </select>
            </div>
            <div style={{ fontSize: '0.78rem', color: 'rgba(243,245,247,0.55)', marginTop: '0.35rem' }}>
              Using {Math.min(minYear, maxYear)}–{Math.max(minYear, maxYear)} regular-season games.
            </div>
          </div>
        </>
      )}

      <div className="sidebar-footer">
        Built as a fully static React site.
        <br />
        Data refreshed nightly via GitHub Actions.
      </div>
    </nav>
  )
}
