/**
 * Static data loader. All site data is pre-generated JSON emitted by the
 * nightly GitHub Actions pipeline (scripts/export_static_site_data.py) into
 * site/public/data/. The SPA fetches it at runtime — no backend required.
 */

export interface DataManifest {
  generated_at: string
  season: number
  files: Record<string, string>
}

export async function loadJSON<T>(path: string): Promise<T> {
  const res = await fetch(`${import.meta.env.BASE_URL}data/${path}`)
  if (!res.ok) throw new Error(`Failed to load ${path}: ${res.status}`)
  return res.json() as Promise<T>
}

/** Format helpers shared across pages (mirroring page_utils.py formatting). */

export function pct(x: number | null | undefined, digits = 1): string {
  if (x === null || x === undefined || Number.isNaN(x)) return '—'
  return `${(x * 100).toFixed(digits)}%`
}

export function fixed(x: number | null | undefined, digits = 2): string {
  if (x === null || x === undefined || Number.isNaN(x)) return '—'
  return x.toFixed(digits)
}

export function signedFixed(x: number | null | undefined, digits = 2): string {
  if (x === null || x === undefined || Number.isNaN(x)) return '—'
  return `${x >= 0 ? '+' : ''}${x.toFixed(digits)}`
}

export function americanOdds(x: number | null | undefined): string {
  if (x === null || x === undefined) return '—'
  const v = Math.round(x)
  return v > 0 ? `+${v}` : `${v}`
}

export function money(x: number | null | undefined): string {
  if (x === null || x === undefined || Number.isNaN(x)) return '—'
  const sign = x < 0 ? '-$' : '$'
  return `${sign}${Math.abs(x).toFixed(2)}`
}

/** BET / LEAN / PASS badge class from an edge label. */
export function edgeBadgeClass(edge: string | undefined): string {
  if (!edge) return 'badge pass'
  if (edge.includes('BET')) return 'badge bet'
  if (edge.includes('LEAN')) return 'badge lean'
  return 'badge pass'
}
