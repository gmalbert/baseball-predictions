import { Routes, Route } from 'react-router-dom'
import Sidebar from './components/Sidebar'
import Footer from './components/Footer'
import HomePage from './pages/HomePage'
import TodayPage from './pages/TodayPage'
import StatsPage from './pages/StatsPage'
import MatchupPage from './pages/MatchupPage'
import ModelsPage from './pages/ModelsPage'
import PerformancePage from './pages/PerformancePage'
import Pick6Page from './pages/Pick6Page'
import AboutPage from './pages/AboutPage'

export default function App() {
  return (
    <div className="app-shell">
      <Sidebar />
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
  )
}
