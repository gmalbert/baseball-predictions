import { createContext, useContext } from 'react'

/**
 * Sidebar "Season Filters" range — parity with page_utils.render_sidebar,
 * shared by the Stats / Matchup / Models research pages.
 */
export interface SeasonRange {
  minYear: number
  maxYear: number
}

export const SeasonRangeContext = createContext<SeasonRange>({ minYear: 2020, maxYear: new Date().getFullYear() })

export function useSeasonRange(): SeasonRange {
  return useContext(SeasonRangeContext)
}
