import type { GameLogRow } from './types'

/** retrosheet.py TEAM_NAMES — Retrosheet codes → short franchise names. */
export const TEAM_NAMES: Record<string, string> = {
  ANA: 'Angels', ARI: 'Diamondbacks', ATH: 'Athletics',
  ATL: 'Braves', BAL: 'Orioles', BOS: 'Red Sox',
  CHA: 'White Sox', CHN: 'Cubs', CIN: 'Reds',
  CLE: 'Guardians', COL: 'Rockies', DET: 'Tigers',
  HOU: 'Astros', KCA: 'Royals', LAN: 'Dodgers',
  MIA: 'Marlins', MIL: 'Brewers', MIN: 'Twins',
  MON: 'Expos', NYA: 'Yankees', NYN: 'Mets',
  OAK: 'Athletics', PHI: 'Phillies', PIT: 'Pirates',
  SDN: 'Padres', SEA: 'Mariners', SFN: 'Giants',
  SLN: 'Cardinals', TBA: 'Rays', TEX: 'Rangers',
  TOR: 'Blue Jays', WAS: 'Nationals', WSN: 'Nationals',
  FLO: 'Marlins', CAL: 'Angels', TBD: 'Rays',
}

export function teamName(code: string): string {
  return TEAM_NAMES[code.toUpperCase()] ?? code
}

/* ── retrosheet.head_to_head parity ─────────────────────────────── */

export interface H2HRow {
  date: string
  visteam: string
  hometeam: string
  vruns: number
  hruns: number
  a_runs: number
  b_runs: number
  a_win: number
}

export function headToHead(games: GameLogRow[], teamA: string, teamB: string): H2HRow[] {
  return games
    .filter(
      (g) =>
        (g.visteam === teamA && g.hometeam === teamB) ||
        (g.visteam === teamB && g.hometeam === teamA),
    )
    .map((g) => {
      const aHome = g.hometeam === teamA
      return {
        date: g.date,
        visteam: g.visteam,
        hometeam: g.hometeam,
        vruns: g.vruns,
        hruns: g.hruns,
        a_runs: aHome ? g.hruns : g.vruns,
        b_runs: aHome ? g.vruns : g.hruns,
        a_win: g.wteam === teamA ? 1 : 0,
      }
    })
    .sort((x, y) => x.date.localeCompare(y.date))
}

/* ── retrosheet.rolling_team_form parity ─────────────────────────── */

export interface FormRow {
  date: string
  season: number
  RS: number
  RA: number
  W: number
  roll_RS: number
  roll_RA: number
  roll_W: number
  roll_RD: number
}

export function rollingTeamForm(games: GameLogRow[], team: string, window: number): FormRow[] {
  const rows: { date: string; season: number; RS: number; RA: number; W: number }[] = []
  for (const g of games) {
    if (g.visteam === team) {
      rows.push({ date: g.date, season: g.season, RS: g.vruns, RA: g.hruns, W: g.wteam === team ? 1 : 0 })
    } else if (g.hometeam === team) {
      rows.push({ date: g.date, season: g.season, RS: g.hruns, RA: g.vruns, W: g.wteam === team ? 1 : 0 })
    }
  }
  rows.sort((a, b) => a.date.localeCompare(b.date))

  // pandas rolling(window, min_periods=1).mean().round(3)
  let sumRS = 0, sumRA = 0, sumW = 0
  const out: FormRow[] = rows.map((r, i) => {
    sumRS += r.RS
    sumRA += r.RA
    sumW += r.W
    if (i >= window) {
      sumRS -= rows[i - window].RS
      sumRA -= rows[i - window].RA
      sumW -= rows[i - window].W
    }
    const n = Math.min(i + 1, window)
    const roll_RS = Math.round((sumRS / n) * 1000) / 1000
    const roll_RA = Math.round((sumRA / n) * 1000) / 1000
    const roll_W = Math.round((sumW / n) * 1000) / 1000
    return { ...r, roll_RS, roll_RA, roll_W, roll_RD: Math.round((roll_RS - roll_RA) * 1000) / 1000 }
  })
  return out
}

/* ── Pearson correlation matrix (pandas DataFrame.corr parity) ──── */

export function correlationMatrix(rows: number[][]): number[][] {
  const n = rows.length
  const k = rows[0]?.length ?? 0
  const means = Array.from({ length: k }, (_, j) => {
    let s = 0
    for (let i = 0; i < n; i++) s += rows[i][j]
    return s / n
  })
  const cov = Array.from({ length: k }, () => new Array<number>(k).fill(0))
  for (let i = 0; i < n; i++) {
    for (let a = 0; a < k; a++) {
      for (let b = a; b < k; b++) {
        cov[a][b] += (rows[i][a] - means[a]) * (rows[i][b] - means[b])
      }
    }
  }
  const corr: number[][] = Array.from({ length: k }, () => new Array<number>(k).fill(1))
  for (let a = 0; a < k; a++) {
    for (let b = a + 1; b < k; b++) {
      const denom = Math.sqrt(cov[a][a] * cov[b][b])
      const c = denom === 0 ? 0 : cov[a][b] / denom
      corr[a][b] = c
      corr[b][a] = c
    }
  }
  return corr
}

/* ── LOWESS trendline (statsmodels smoothers_lowess parity, ────────
   defaults: frac 2/3, 3 robustifying iterations, delta 0) ──────── */

export function lowess(y: number[], x: number[], frac = 2 / 3, iters = 3): { x: number[]; yhat: number[] } {
  const n = x.length
  if (n === 0) return { x: [], yhat: [] }

  // statsmodels lowess requires exog sorted ascending
  const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => x[a] - x[b] || a - b)
  const xs = idx.map((i) => x[i])
  const ys = idx.map((i) => y[i])
  const bw = Math.max(1, Math.round(frac * n))
  const yhat = new Array<number>(n)
  let robustW = new Array<number>(n).fill(1)

  for (let it = 0; it <= iters; it++) {
    for (let i = 0; i < n; i++) {
      // window: bw nearest neighbours of xs[i]
      let l = i
      let r = i
      while (r - l + 1 < Math.min(bw, n)) {
        if (l === 0) r++
        else if (r === n - 1) l--
        else if (xs[i] - xs[l - 1] <= xs[r + 1] - xs[i]) l--
        else r++
      }
      const maxDist = Math.max(Math.abs(xs[i] - xs[l]), Math.abs(xs[r] - xs[i]))
      let sumW = 0
      let sx = 0
      let sy = 0
      let sxx = 0
      let sxy = 0
      for (let j = l; j <= r; j++) {
        const u = maxDist === 0 ? 0 : Math.abs(xs[i] - xs[j]) / maxDist
        const w = (1 - u * u) ** 3 * robustW[j] // tricube × robustness
        sumW += w
        sx += w * xs[j]
        sy += w * ys[j]
        sxx += w * xs[j] * xs[j]
        sxy += w * xs[j] * ys[j]
      }
      const denom = sumW * sxx - sx * sx
      yhat[i] =
        denom === 0
          ? sy / sumW
          : ((sumW * sxy - sx * sy) / denom) * xs[i] + (sy * sxx - sx * sxy) / denom
    }
    const resid = ys.map((v, i) => v - yhat[i])
    const med = medianAbs(resid)
    robustW = resid.map((r) =>
      Math.abs(r) < 1e-12 || med === 0 ? 1 : (1 - (Math.abs(r) / (6 * med)) ** 2) ** 2,
    )
  }
  return { x: xs, yhat }
}

function medianAbs(v: number[]): number {
  const a = v.map(Math.abs).sort((p, q) => p - q)
  return a.length ? a[Math.floor(a.length / 2)] : 1
}

/* ── Game log loading with a module-level cache ─────────────────── */

const gameLogCache = new Map<number, GameLogRow[]>()

export async function loadSeason(season: number): Promise<GameLogRow[]> {
  const cached = gameLogCache.get(season)
  if (cached) return cached
  const { loadJSON } = await import('./data')
  const rows = await loadJSON<GameLogRow[]>(`gamelog/${season}.json`)
  gameLogCache.set(season, rows)
  return rows
}

export async function loadSeasonRange(minYear: number, maxYear: number): Promise<GameLogRow[]> {
  const seasons: number[] = []
  for (let y = minYear; y <= maxYear; y++) seasons.push(y)
  const results = await Promise.all(
    seasons.map((s) => loadSeason(s).catch(() => [] as GameLogRow[])),
  )
  return results.flat()
}
