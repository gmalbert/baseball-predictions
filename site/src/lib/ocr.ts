/**
 * Screenshot OCR — browser port of _parse_dk_screenshot (pages/6_Pick_6.py).
 * Uses tesseract.js (loaded lazily) on 3 column crops + full-image pass.
 */
import type { Prop } from './pick6'

/** DK display text → internal prop name (mis-read tolerant). */
export const DK_PROP_MAP: Record<string, Prop> = {
  'strikeouts thrown': 'Strikeouts',
  strikeouts: 'Strikeouts',
  'irkeouts thrown': 'Strikeouts',
  'rkeouts thrown': 'Strikeouts',
  'trikeouts thrown': 'Strikeouts',
  irkeouts: 'Strikeouts',
  rkeouts: 'Strikeouts',
  trikeouts: 'Strikeouts',
  'serkeoute twrown': 'Strikeouts',
  serkeoute: 'Strikeouts',
  'strkeoute throw': 'Strikeouts',
  strkeoute: 'Strikeouts',
  erkeoute: 'Strikeouts',
  trrown: 'Strikeouts',
  'rune + r': 'Hits+Runs+RBI',
  'runs rls': 'Hits+Runs+RBI',
  'runs rs': 'Hits+Runs+RBI',
  'hits + runs + rbis': 'Hits+Runs+RBI',
  'hits+runs+rbis': 'Hits+Runs+RBI',
  'hits + runs + rbi': 'Hits+Runs+RBI',
  'hits + runs': 'Hits+Runs+RBI',
  'runs + rbis': 'Hits+Runs+RBI',
  'runs + rbi': 'Hits+Runs+RBI',
  'home runs': 'Home Runs',
  'home run': 'Home Runs',
  'total bases (from hits)': 'Total Bases',
  'total bases from hits': 'Total Bases',
  'total bases': 'Total Bases',
  'tal bases (from hits)': 'Total Bases',
  'tal bases (from hs)': 'Total Bases',
  'tal bases': 'Total Bases',
  hits: 'Hits',
  rbis: 'RBI',
  rbi: 'RBI',
  'runs scored': 'Runs',
  runs: 'Runs',
}

export interface ParsedPick {
  display_name: string
  first_initial: string
  last_name: string
  line: number | null
  prop: Prop | null
}

async function ocrImage(src: string): Promise<string> {
  const { default: Tesseract } = await import('tesseract.js')
  const res = await Tesseract.recognize(src, 'eng', {
    logger: () => undefined,
  })
  return res.data.text ?? ''
}

/** Crop a column into an offscreen canvas with contrast+grayscale enhancement. */
function cropColumn(img: HTMLImageElement, x0: number, x1: number, contrast: number): string {
  const canvas = document.createElement('canvas')
  canvas.width = Math.max(1, Math.round(x1 - x0))
  canvas.height = img.naturalHeight
  const ctx = canvas.getContext('2d')!
  ctx.filter = `grayscale(1) contrast(${contrast})`
  ctx.drawImage(img, x0, 0, x1 - x0, img.naturalHeight, 0, 0, canvas.width, canvas.height)
  return canvas.toDataURL('image/png')
}

const TIME_PAT = /\b\d{1,2}:\d{2}\b/g

const SKIP_WORDS = new Set([
  'pm', 'am', 'today', 'bot', 'top', 'current', 'curent', 'starts', 'start',
  'stants', 'inning', 'more', 'less', 'locked', 'srkeouts', 'irkeouts', 'strikeouts',
])

function extractLine(seg: string): number | null {
  if (seg.includes('@')) return null
  const segLower = seg.toLowerCase()
  if ([...SKIP_WORDS].some((w) => segLower.includes(w))) return null
  seg = seg.replace(TIME_PAT, '')
  const nums: number[] = []
  for (const m of seg.matchAll(/\b(\d{1,2}\.\d|\d{1,2})\b/g)) {
    const v = Number(m[0])
    if (v >= 0.5 && v <= 20.0) nums.push(v)
  }
  for (const raw of seg.matchAll(/\b([1-9][05])\b/g)) {
    const v = Number(raw[0]) / 10
    if (v >= 0.5 && v <= 9.5 && !nums.includes(v)) nums.push(v)
  }
  if (!nums.length) return null
  const frac = nums.filter((v) => v !== Math.floor(v))
  return frac[0] ?? nums[0]
}

const POSITIONS = String.raw`(?:SP|RP|OF|1B|2B|3B|SS|C|DH|P|CF|LF|RF)`
const NAME_PAT = new RegExp(
  String.raw`([A-Z])\.\s{0,3}([A-Z][A-Za-z\u00C0-\u017E]{1,20}(?:[\s\-][A-Z][A-Za-z]{1,15})?)` +
    String.raw`(?:\s+` + POSITIONS + String.raw`)?`,
  'g',
)
const FALLBACK_NAME_PAT = new RegExp(
  String.raw`(?<![A-Za-z])([A-Z][a-z]{2,15}(?:\s[A-Z][a-z]{2,10})?)` +
    String.raw`\s+(?:SP|RP|OF|1B|2B|3B|SS|C\b|DH|CF|LF|RF)`,
  'gi',
)
const FALLBACK_NUM_PAT = /(?<![A-Za-z.])([A-Z][a-z]{3,15})\s+\d{2,3}\b/g
const AMPERSAND_NAME_PAT = /&\s+([A-Z][a-z]{3,15})\b/g
const AT_INITIAL = /@([A-Z])\b/
const HYPHEN_INIT = /\b([A-Z])-([A-Z][a-z])/
const SP_GARBLE = /\bS\?(?!\w)|\$\?/
const TITLE_LA = /\bLa\s+([a-z]{3,15})\b/
const GARBLE_PREFIX = /(?:^|\s)[a-z]{1,3}\s+([A-Z][A-Za-z]{2,15})\b/
const CAMEL_SPLIT = /\b[A-Z][a-z]{0,3}([A-Z][a-z]{3,15})\b/
const POS_STRIP = /\s+(?:SP|RP|OF|1B|2B|3B|SS|DH|CF|LF|RF|C)$/i

function preprocess(line: string): string {
  line = line.replace(AT_INITIAL, (_m, g1) => `${g1}.`)
  line = line.replace(HYPHEN_INIT, (_m, g1, g2) => `${g1}. ${g2}`)
  line = line.replace(SP_GARBLE, 'SP')
  line = line.replace(TITLE_LA, (_m, g1: string) => `La ${g1[0].toUpperCase()}${g1.slice(1)}`)
  line = line.replace(GARBLE_PREFIX, (_m, g1) => ` ${g1}`)
  line = line.replace(CAMEL_SPLIT, (_m, g1) => g1)
  return line.trim()
}

function findAllNames(line: string): { initial: string; last: string }[] {
  const results: { initial: string; last: string; start: number; end: number }[] = []
  for (const nm of line.matchAll(NAME_PAT)) {
    const fi = nm[1].toUpperCase()
    const ln = nm[2].trim().replace(POS_STRIP, '').trim()
    if (ln.length >= 2 && !(ln === ln.toUpperCase())) {
      results.push({ initial: fi, last: ln, start: nm.index ?? 0, end: (nm.index ?? 0) + nm[0].length })
    }
  }
  const covered = (s: number, e: number) => results.some((r) => s < r.end && e > r.start)
  for (const nm of line.matchAll(FALLBACK_NAME_PAT)) {
    const parts = nm[1].trim().split(/\s+/)
    const ln = parts[parts.length - 1]
    if (ln.length >= 2) {
      const s = nm.index ?? 0
      const e = s + nm[0].length
      if (!covered(s, e)) results.push({ initial: '?', last: ln, start: s, end: e })
    }
  }
  for (const nm of line.matchAll(FALLBACK_NUM_PAT)) {
    const ln = nm[1].trim()
    if (ln.length >= 4 && !SKIP_WORDS.has(ln.toLowerCase())) {
      const s = nm.index ?? 0
      const e = s + nm[0].length
      if (!covered(s, e)) results.push({ initial: '?', last: ln, start: s, end: e })
    }
  }
  for (const nm of line.matchAll(AMPERSAND_NAME_PAT)) {
    const ln = nm[1].trim()
    const s = nm.index ?? 0
    const e = s + nm[0].length
    if (!covered(s, e)) results.push({ initial: '?', last: ln, start: s, end: e })
  }
  results.sort((a, b) => a.start - b.start)
  return results.map((r) => ({ initial: r.initial, last: r.last }))
}

const SORTED_PROPS = Object.entries(DK_PROP_MAP).sort((a, b) => b[0].length - a[0].length)

export async function parseDkScreenshot(file: File): Promise<{ picks: ParsedPick[]; rawText: string }> {
  const dataUrl = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result))
    reader.onerror = () => reject(new Error('Could not read file'))
    reader.readAsDataURL(file)
  })

  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image()
    el.onload = () => resolve(el)
    el.onerror = () => reject(new Error('Could not load image'))
    el.src = dataUrl
  })

  const W = img.naturalWidth
  const inset = Math.max(1, Math.floor(W / 50))
  const colW = Math.floor(W / 3)

  const crops = [
    cropColumn(img, 0, colW - inset, 2.5),
    cropColumn(img, colW + inset, 2 * colW - inset, 2.5),
    cropColumn(img, 2 * colW + inset, W, 2.5),
  ]

  const rawParts: string[] = []
  for (const crop of crops) {
    rawParts.push(await ocrImage(crop))
  }
  // Full-image sparse-text safety net (contrast 2.0)
  rawParts.push(await ocrImage(cropColumn(img, 0, W, 2.0)))
  const rawText = rawParts.join('\n---col---\n')

  const picks: ParsedPick[] = []
  const seen = new Set<string>()

  for (const colText of rawParts) {
    const lines = colText.split('\n').map((l) => l.trim()).filter(Boolean).map(preprocess)
    let i = 0
    while (i < lines.length) {
      const nameHits = findAllNames(lines[i])
      if (nameHits.length === 0) {
        i += 1
        continue
      }
      nameHits.forEach((hit, idx) => {
        const pick: ParsedPick = {
          display_name: hit.initial !== '?' ? `${hit.initial}. ${hit.last}` : hit.last,
          first_initial: hit.initial,
          last_name: hit.last,
          line: null,
          prop: null,
        }
        for (let j = i + 1; j < Math.min(i + 15, lines.length); j++) {
          const seg = lines[j].trim()
          if (pick.line === null) {
            const extracted = extractLine(seg)
            if (extracted !== null) {
              pick.line = extracted
              continue
            }
          }
          if (pick.line !== null && pick.prop === null) {
            const candidates = [seg.toLowerCase()]
            if (j + 1 < lines.length) candidates.push((seg + ' ' + lines[j + 1].trim()).toLowerCase())
            for (const candidate of candidates) {
              const matched: Prop[] = []
              for (const [dkName, internal] of SORTED_PROPS) {
                if (candidate.includes(dkName) && !matched.includes(internal)) matched.push(internal)
              }
              if (matched.length > 0) {
                pick.prop = matched[Math.min(idx, matched.length - 1)]
                break
              }
            }
          }
          if (pick.line !== null && pick.prop !== null) {
            const key = `${pick.first_initial}.${pick.last_name}|${pick.prop}|${pick.line}`
            if (!seen.has(key)) {
              seen.add(key)
              picks.push(pick)
            }
            break
          }
        }
      })
      i += 1
    }
  }

  return { picks, rawText }
}
