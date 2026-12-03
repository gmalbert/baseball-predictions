import { Routes, Route } from 'react-router-dom'
import { useState } from 'react'
import Sidebar from './components/Sidebar'
import Footer from './components/Footer'
import { SeasonRangeContext, type SeasonRange } from './lib/seasonRange'
import { currentSeasonYear } from './components/Sidebar'
import HomePage from './pages/HomePage'
import TodayPage from './pages/TodayPage'
import StatsPage from './pages/StatsPage'
import MatchupPage from './pages/MatchupPage'
import ModelsPage from './pages/ModelsPage'
import PerformancePage from './pages/PerformancePage'
import Pick6Page from './pages/Pick6Page'
import AboutPage from './pages/AboutPage'

export default function App() {
  const [seasonRange, setSeasonRange] = useState<SeasonRange>({
    minYear: 2020,
    maxYear: currentSeasonYear(),
  })

  return (
    <SeasonRangeContext.Provider value={seasonRange}>
      <div className="app-shell">
        <Sidebar seasonRange={seasonRange} onSeasonChange={setSeasonRange} />
        <main className="content">
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route path="/today" element={<TodayPage />} />
            <Route path="/stats" element={<StatsPage />} />
            <Route path="/matchup" element={<MatchupPage />} />
            <Route path="/models" element={<ModelsPage />} />
            <Route path="/performance" element={<PerformancePage />} />
            <Route path="/pick6" element={<Pick6Page />} />
            <Route path="/about" element={<AboutPage />} />
          </Routes>
          <Footer />
        </main>
      </div>
    </SeasonRangeContext.Provider>
  )
}
