/**
 * Pick 6 model — exact port of pages/6_Pick_6.py analysis logic.
 */
import type { BatterLogRow, Pick6SeasonLogs, PlayerEntry } from './types'

export const BATTER_PROPS = ['Hits', 'Home Runs', 'RBI', 'Runs', 'Total Bases', 'Hits+Runs+RBI'] as const
export const PITCHER_PROPS = ['Strikeouts'] as const
export const ALL_PROPS = [...BATTER_PROPS, ...PITCHER_PROPS] as const

export type Prop = (typeof ALL_PROPS)[number]

const TIER_THRESHOLDS: [number, string][] = [
  [0.65, '🔥 ELITE'],
  [0.6, '💪 STRONG'],
  [0.55, '✅ GOOD'],
  [0.0, '⚠️ LEAN'],
]

export function tier(prob: number): string {
  for (const [threshold, label] of TIER_THRESHOLDS) if (prob >= threshold) return label
  return '⚠️ LEAN'
}

export function roundLine(val: number): number {
  return Math.round(val * 2) / 2
}

export function suggestedLine(seasonAvg: number): number {
  return Math.max(0.5, roundLine(seasonAvg * 0.87))
}

/* ── Normal distribution (scipy.stats.norm.cdf parity) ──────────── */

function erf(x: number): number {
  // Abramowitz & Stegun 7.1.26
  const sign = x < 0 ? -1 : 1
  const ax = Math.abs(x)
  const t = 1 / (1 + 0.3275911 * ax)
  const y =
    1 -
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t *
      Math.exp(-ax * ax)
  return sign * y
}

export function normCdf(x: number, loc: number, scale: number): number {
  const z = (x - loc) / (scale * Math.SQRT2)
  return 0.5 * (1 + erf(z))
}

/* ── Game log rows (compact arrays → stat per game) ──────────────── */

export interface GameLogEntry {
  date: string
  opponent: string
  ha: 'Home' | 'Away'
  stat: number
}

/** BatterLogRow: [playerId, yyyymmdd, opp, HA(0|1), PA, AB, H, 2B, 3B, HR, RBI, R, K] */
function batterStat(row: BatterLogRow, prop: Prop): number {
  const [, , , , , , H, D, T, HR, RBI, R] = row
  switch (prop) {
    case 'Hits': return H
    case 'Home Runs': return HR
    case 'RBI': return RBI
    case 'Runs': return R
    case 'Total Bases': return H + D + 2 * T + 3 * HR
    case 'Hits+Runs+RBI': return H + R + RBI
    default: return NaN
  }
}

function parseDate(yyyymmdd: string): string {
  return `${yyyymmdd.slice(0, 4)}-${yyyymmdd.slice(4, 6)}-${yyyymmdd.slice(6, 8)}`
}

export function playerGameLog(
  logs: Pick6SeasonLogs,
  playerId: string,
  prop: Prop,
): GameLogEntry[] {
  if ((BATTER_PROPS as readonly string[]).includes(prop)) {
    const rows = logs.batters.filter((r) => r[0] === playerId)
    return rows
      .map((r) => ({
        date: parseDate(r[1]),
        opponent: r[2],
        ha: (r[3] === 1 ? 'Home' : 'Away') as 'Home' | 'Away',
        stat: batterStat(r, prop),
      }))
      .filter((e) => !Number.isNaN(e.stat))
      .sort((a, b) => a.date.localeCompare(b.date))
  }
  // Pitcher: [playerId, yyyymmdd, opp, HA, GS, IP_outs, K]
  const rows = logs.pitchers.filter((r) => r[0] === playerId)
  return rows
    .map((r) => ({
      date: parseDate(r[1]),
      opponent: r[2],
      ha: (r[3] === 1 ? 'Home' : 'Away') as 'Home' | 'Away',
      stat: r[6],
    }))
    .filter((e) => !Number.isNaN(e.stat))
    .sort((a, b) => a.date.localeCompare(b.date))
}

/* ── _analyse_player parity ─────────────────────────────────────── */

export interface Analysis {
  last_3_avg: number
  last_5_avg: number
  last_10_avg: number
  season_avg: number
  total_games: number
  games_over: number
  recommendation: 'MORE' | 'LESS'
  confidence: number
  tier: string
}

export function analysePlayer(gameLog: GameLogEntry[], dkLine: number): Analysis {
  const tail = (n: number) => gameLog.slice(-n)
  const mean = (rows: GameLogEntry[]) => rows.reduce((s, r) => s + r.stat, 0) / (rows.length || 1)

  const recent = tail(10)
  const last10Avg = mean(recent)
  const last3Avg = gameLog.length >= 3 ? mean(tail(3)) : last10Avg
  const last5Avg = gameLog.length >= 5 ? mean(tail(5)) : last10Avg
  const seasonAvg = mean(gameLog)

  const gamesOver = recent.filter((r) => r.stat > dkLine).length

  // sigma from last-10 sample std (ddof=1)
  let sigma = 1.0
  if (recent.length > 1) {
    const m = last10Avg
    const ss = recent.reduce((s, r) => s + (r.stat - m) ** 2, 0)
    sigma = Math.sqrt(ss / (recent.length - 1))
  }
  sigma = Math.max(sigma, 0.01)

  const muW = 0.7 * last10Avg + 0.3 * seasonAvg
  let probOver = 1 - normCdf(dkLine, muW, sigma)
  probOver = Math.max(0.05, Math.min(0.95, probOver))
  const probUnder = 1 - probOver

  const recommendation: 'MORE' | 'LESS' = probOver >= probUnder ? 'MORE' : 'LESS'
  const confidence = recommendation === 'MORE' ? probOver : probUnder

  return {
    last_3_avg: last3Avg,
    last_5_avg: last5Avg,
    last_10_avg: last10Avg,
    season_avg: seasonAvg,
    total_games: recent.length,
    games_over: gamesOver,
    recommendation,
    confidence,
    tier: tier(confidence),
  }
}

/* ── Player registry with season fallback ────────────────────────── */

const seasonCache = new Map<number, Pick6SeasonLogs>()

export async function loadPick6Season(season: number): Promise<Pick6SeasonLogs | null> {
  const cached = seasonCache.get(season)
  if (cached) return cached
  const { loadJSON } = await import('./data')
  try {
    const logs = await loadJSON<Pick6SeasonLogs>(`pick6/${season}.json`)
    seasonCache.set(season, logs)
    return logs
  } catch {
    return null
  }
}

export interface RegistryEntry extends PlayerEntry {}

/** Registry from the lightweight all-seasons index (most-recent season first, dedup by id). */
export async function buildRegistry(_seasons: number[]): Promise<RegistryEntry[]> {
  const { loadJSON } = await import('./data')
  try {
    return await loadJSON<RegistryEntry[]>('pick6/registry.json')
  } catch {
    return []
  }
}

/** _get_player_game_log parity — with up to 3 prior-season fallback. */
export async function getPlayerGameLog(
  playerId: string,
  prop: Prop,
  season: number,
): Promise<{ entries: GameLogEntry[]; seasonUsed: number } | null> {
  const isBatter = (BATTER_PROPS as readonly string[]).includes(prop)
  const trySeason = async (s: number) => {
    const logs = await loadPick6Season(s)
    if (!logs) return null
    const rows = (isBatter ? logs.batters : logs.pitchers).filter((r) => r[0] === playerId)
    if (rows.length === 0) return null
    return { entries: playerGameLog(logs, playerId, prop), seasonUsed: s }
  }
  const direct = await trySeason(season)
  if (direct && direct.entries.length > 0) return direct
  for (let fallback = season - 1; fallback >= Math.max(season - 4, 2020); fallback--) {
    if (fallback < 2020) break
    const fb = await trySeason(fallback)
    if (fb && fb.entries.length > 0) return fb
  }
  return null
}

/* ── OCR name matching (parity of _match_player + _OCR_ALIAS) ────── */

export const OCR_ALIAS: Record<string, string> = {
  onan: 'ohtani', ohtan: 'ohtani', ohtam: 'ohtani', ohtant: 'ohtani',
  rarper: 'harper', harpe: 'harper', crusz: 'cruz', monty: 'montgomery',
  kevan: 'kwan', freemman: 'freeman', fefreeman: 'freeman', wallner: 'wallner',
  bens: 'benson', forte: 'fortes', haart: 'hernandez',
}

/** difflib.SequenceMatcher.ratio parity: 2*M / (len(a)+len(b)) over longest matching blocks. */
function countMatches(a: string, b: string): number {
  if (!a.length || !b.length) return 0
  let bestLen = 0
  let bestAi = 0
  let bestBi = 0
  for (let i = 0; i < a.length; i++) {
    for (let j = 0; j < b.length; j++) {
      let k = 0
      while (i + k < a.length && j + k < b.length && a[i + k] === b[j + k]) k++
      if (k > bestLen) {
        bestLen = k
        bestAi = i
        bestBi = j
      }
    }
  }
  if (bestLen === 0) return 0
  return (
    bestLen +
    countMatches(a.slice(0, bestAi), b.slice(0, bestBi)) +
    countMatches(a.slice(bestAi + bestLen), b.slice(bestBi + bestLen))
  )
}

export function similarity(a: string, b: string): number {
  if (!a.length && !b.length) return 1
  if (!a.length || !b.length) return 0
  return (2 * countMatches(a, b)) / (a.length + b.length)
}

export function matchPlayer(
  pick: { first_initial: string; last_name: string },
  registry: RegistryEntry[],
  season: number,
): { id: string; full_name: string } | null {
  const rawLast = pick.last_name.toLowerCase()
  const last = OCR_ALIAS[rawLast] ?? rawLast
  const initial = pick.first_initial.toUpperCase()

  const suffixRe = /\s+(?:jr\.?|sr\.?|ii|iii|iv)$/i
  const lastBase = last.replace(suffixRe, '').trim()

  let seasonReg = registry.filter((p) => p.season === season)
  if (seasonReg.length === 0) seasonReg = registry

  const narrowByInitial = (rows: RegistryEntry[]) => {
    if (initial && initial !== '?') {
      const narrowed = rows.filter((p) => p.full_name.toUpperCase().startsWith(initial))
      if (narrowed.length > 0) return narrowed
    }
    return rows
  }

  const best = (rows: RegistryEntry[]) => {
    const narrowed = narrowByInitial(rows)
    const sorted = [...narrowed].sort((a, b) => b.season - a.season)
    return { id: sorted[0].id, full_name: sorted[0].full_name }
  }

  for (const candidateLast of [last, lastBase]) {
    if (!candidateLast) continue
    const pattern = new RegExp(`\\b${candidateLast.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`)
    const exact = seasonReg.filter((p) => pattern.test(p.full_name.toLowerCase()))
    if (exact.length > 0) return best(exact)
  }

  // fuzzy match over all registry words
  const words = new Set<string>()
  for (const p of seasonReg) {
    for (const w of p.full_name.toLowerCase().match(/[a-záéíóúñü]{3,}/g) ?? []) words.add(w)
  }
  let bestScore = 0
  let bestWord = ''
  for (const w of words) {
    const s = similarity(lastBase || last, w)
    if (s > bestScore) {
      bestScore = s
      bestWord = w
    }
  }
  if (bestScore >= 0.72 && bestWord) {
    const checkLast = lastBase || last
    if (initial === '?' && checkLast && checkLast[0] !== bestWord[0]) return null
    const fuzzyPattern = new RegExp(`\\b${bestWord.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`)
    const fuzzy = seasonReg.filter((p) => fuzzyPattern.test(p.full_name.toLowerCase()))
    if (fuzzy.length > 0) return best(fuzzy)
  }
  return null
}
