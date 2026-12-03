/**
 * Data contract between the nightly export pipeline
 * (scripts/export_static_site_data.py → site/public/data/**) and the SPA.
 * Shapes mirror the Streamlit app's runtime frames exactly.
 */

/* ── manifest.json ──────────────────────────────────────────────── */

export interface DataManifest {
  generated_at: string
  season: number
  season_status: 'in_season' | 'off_season'
  baseball_date: string
  files: Record<string, string>
}

/* ── decisions (data/gold releases → decisions/*.json) ─────────── */

export interface DecisionRow {
  decision_id: string
  game_id: string
  game_date: string
  market_id: string
  selection: string
  point: number | null
  bookmaker_id: string
  price_decimal: number
  probability: number
  probability_low: number
  probability_high: number
  expected_value: number
  action: 'bet' | 'abstain'
  current_status: 'Eligible' | 'Future quote' | 'Stale quote' | 'Passed'
  reason_codes: string
  currently_actionable: boolean
}

export interface DecisionReceipt {
  selection: string
  market_id: string
  action: string
  model_run_id: string
  observed_at: string
  receipt_sha256: string
  receipt: Record<string, unknown>
}

export interface DecisionRelease {
  available: boolean
  error: 'none' | 'awaiting' | 'unverified'
  release_id: string
  target_date: string
  as_of_time: string
  scheduled_games: number
  published_decisions: number
  currently_eligible: number
  blocked_status: boolean
  has_decisions: boolean
  rows: DecisionRow[]
  receipts: Record<string, DecisionReceipt>
  export_columns: string[]
  export_rows: (string | number | null)[][]
}

export interface DecisionsIndex {
  releases: { release_id: string; target_date: string; file: string }[]
}

/* ── today.json (schedule + per-game frozen context) ────────────── */

export interface TeamRecord {
  W: number
  L: number
  pct: number
  streak: string
  last10: string
}

export interface PitcherStats {
  'W-L': string
  ERA: string
  IP: string
  GS: string
  K: string
  BB: string
  HR: string
  WHIP: string
  'K/9': string
}

export interface UmpireProfile {
  name: string
  retro_id: string | null
  avg_runs: number | null
  games: number | null
  vs_league: number | null
  trend20: number | null
  matched: boolean
}

export interface TeamContext {
  rest: string
  bullpen_ipg: number | null
  day_w_pct: number | null
  night_w_pct: number | null
  il: string[]
}

export interface EspnOdds {
  provider: string
  ml_away: string
  ml_home: string
  spread_home: string
  spread_away: string
  details: string
  over_under: string
  over_odds: string
  under_odds: string
}

export interface WeatherData {
  is_dome: boolean
  temp_f: number | null
  wind_mph: number | null
  wind_dir_deg: number | null
  precip_mm: number | null
  humidity_pct: number | null
  cloud_cover_pct: number | null
}

export interface GameContext {
  park_factor: number | null
  ump_park_avg: number | null
  platoon_away_pct_left: number | null
  platoon_home_pct_left: number | null
  away_sp_hand: string | null
  home_sp_hand: string | null
  plate_umpire: UmpireProfile | null
  base_umpires: (string | null)[]
  team_records: { away: TeamRecord | null; home: TeamRecord | null }
  pitcher_stats: { away: PitcherStats | null; home: PitcherStats | null }
  team_context: { away: TeamContext | null; home: TeamContext | null }
  espn_odds: EspnOdds | null
  weather: WeatherData | null
}

export interface GameRecord {
  game_id: string
  away_name: string
  home_name: string
  away_probable_pitcher: string
  home_probable_pitcher: string
  venue_name: string
  status: string
  game_datetime: string
  game_date: string
  series_description: string
  away_score: number | null
  home_score: number | null
  context: GameContext | null
}

export interface TodayData {
  target_date: string
  date_label: string
  schedule_status: 'available' | 'empty' | 'unavailable'
  games: GameRecord[]
}

/* ── gamelog/{season}.json (Retrosheet game log, 2020+) ─────────── */

export interface GameLogRow {
  date: string
  season: number
  visteam: string
  hometeam: string
  wteam: string
  lteam: string
  vruns: number
  hruns: number
  total_runs: number
  run_diff: number
  daynight: string | null
  attendance: number | null
  temp: number | null
  windspeed: number | null
}

/* ── stats/{standings,team_batting,team_pitching,...}/{season}.json ─ */

export interface StandingsRow {
  team: string
  G: number
  W: number
  L: number
  WPct: number
  PythWPct: number
  RS: number
  RA: number
  RD: number
  RD_per_G: number
  RS_per_G: number
  RA_per_G: number
}

export interface TeamBattingRow {
  team: string
  G: number
  PA: number
  AB: number
  R: number
  H: number
  '2B': number
  '3B': number
  HR: number
  RBI: number
  BB: number
  K: number
  SB: number
  BA: number
  SLG: number
}

export interface TeamPitchingRow {
  team: string
  G: number
  IP: number
  HA: number
  HRA: number
  RA: number
  ER: number
  BB: number
  SO: number
  ERA: number
  WHIP: number
  K9: number
  BB9: number
  HR9: number
}

export interface BattingLeaderRow {
  full_name: string
  team: string
  PA: number
  AB: number
  R: number
  H: number
  '2B': number
  '3B': number
  HR: number
  RBI: number
  BB: number
  K: number
  SB: number
  BA: number
  SLG: number
}

export interface PitchingLeaderRow {
  full_name: string
  team: string
  GS: number
  IP: number
  H: number
  HR: number
  ER: number
  BB: number
  SO: number
  ERA: number
  WHIP: number
  K9: number
  BB9: number
  K_BB: number
}

export interface SeasonsIndex {
  seasons: number[]
  current_season: number
}

/* ── models/*.json ──────────────────────────────────────────────── */

export interface FeatureRow {
  date: string
  home_team: string
  away_team: string
  home_wpct: number
  away_wpct: number
  home_rsg: number
  away_rsg: number
  home_rag: number
  away_rag: number
  home_pyth: number
  away_pyth: number
  wpct_diff: number
  pyth_diff: number
  rs_advantage: number
  ra_advantage: number
  daynight: string
  attendance: number | null
  temp: number | null
  windspeed: number | null
  home_win: number
  total_runs: number
}

export interface McTrialRow {
  trial: number
  target: string
  auc: number
}

export interface McRankingRow {
  feature: string
  type: 'batter' | 'pitcher'
  top_trial_appearances: number
  appearance_rate: number
}

export interface SavantMetricRow {
  model: string
  auc: number
  baseline: number
}

export interface ForwardReport {
  available: boolean
  release_id: string
  as_of_time: string
  columns: string[]
  rows: (string | number | null)[][]
}

/* ── pick6/*.json ───────────────────────────────────────────────── */

export interface PlayerEntry {
  id: string
  full_name: string
  team: string
  season: number
}

/** Compact batter game-log row: [playerId, yyyymmdd, opp, HA, PA, AB, H, 2B, 3B, HR, RBI, R, K] */
export type BatterLogRow = [string, string, string, 0 | 1, number, number, number, number, number, number, number, number, number]

/** Compact pitcher game-log row: [playerId, yyyymmdd, opp, HA, GS, IP_outs, K] */
export type PitcherLogRow = [string, string, string, 0 | 1, number, number, number]

export interface Pick6SeasonLogs {
  players: PlayerEntry[]
  batters: BatterLogRow[]
  pitchers: PitcherLogRow[]
}

/* ── odds/latest.json ───────────────────────────────────────────── */

export interface OddsRow {
  game_id: string
  commence_time: string
  away_team: string
  home_team: string
  bookmaker: string
  market: string
  outcome_name: string
  outcome_price: number | string
  outcome_point: number | string | null
  fetched_at: string
}

export interface LatestOdds {
  fetched_at: string
  has_key: boolean
  rows: OddsRow[]
}

/* ── weather/venue_history.json ─────────────────────────────────── */

export interface VenueSeasonWeather {
  season: number
  games: number
  temp_f: number
  wind_mph: number
  precip_mm: number
  humidity_pct: number
  cloud_cover_pct: number
}

export interface VenueHistory {
  available: boolean
  venues: Record<string, VenueSeasonWeather[]>
}
