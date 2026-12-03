import { useMemo, useState, type ReactNode } from 'react'

/* ── st.metric equivalent ─────────────────────────────────────────── */

interface MetricProps {
  label: string
  value: ReactNode
  delta?: string
  deltaClass?: 'up' | 'down' | 'neutral'
  help?: string
}

export function Metric({ label, value, delta, deltaClass = 'neutral', help }: MetricProps) {
  return (
    <div className="metric-card" title={help}>
      <div className="metric-label">{label}</div>
      <div className="metric-value">{value}</div>
      {delta && <div className={`metric-delta ${deltaClass}`}>{delta}</div>}
    </div>
  )
}

/* ── st.columns equivalent ───────────────────────────────────────── */

export function Columns({ children, ratios }: { children: ReactNode[]; ratios?: number[] }) {
  return (
    <div className="cols">
      {children.map((child, i) => (
        <div key={i} style={ratios ? { flex: ratios[i] } : undefined}>
          {child}
        </div>
      ))}
    </div>
  )
}

/* ── st.tabs equivalent ──────────────────────────────────────────── */

export function Tabs({ tabs }: { tabs: { label: string; content: ReactNode }[] }) {
  const [active, setActive] = useState(0)
  return (
    <div>
      <div className="tabs">
        {tabs.map((t, i) => (
          <button
            key={t.label}
            type="button"
            className={`tab-btn${i === active ? ' active' : ''}`}
            onClick={() => setActive(i)}
          >
            {t.label}
          </button>
        ))}
      </div>
      <div>{tabs[active]?.content}</div>
    </div>
  )
}

/* ── st.expander equivalent ──────────────────────────────────────── */

export function Expander({ title, children, defaultOpen = false }: { title: string; children: ReactNode; defaultOpen?: boolean }) {
  return (
    <details className="expander" open={defaultOpen}>
      <summary>{title}</summary>
      <div className="expander-body">{children}</div>
    </details>
  )
}

/* ── st.dataframe equivalent ────────────────────────────────────── */

export type Cell = string | number | null | undefined

interface TableProps {
  columns: string[]
  rows: Cell[][]
  maxHeight?: number
}

/** Row height 35px, header 38px — mirrors get_dataframe_height. */
export function DataTable({ columns, rows, maxHeight }: TableProps) {
  const height = Math.min(rows.length * 35 + 40, maxHeight ?? 600)
  return (
    <div className="df-wrap" style={{ maxHeight: height }}>
      <table className="df-table">
        <thead>
          <tr>
            {columns.map((c) => (
              <th key={c}>{c}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              {row.map((cell, j) => (
                <td key={j}>{cell ?? '—'}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/* ── st.selectbox / slider equivalents used across pages ────────── */

export function Select<T extends string | number>({
  label,
  value,
  options,
  onChange,
  format,
}: {
  label: string
  value: T
  options: T[]
  onChange: (v: T) => void
  format?: (v: T) => string
}) {
  return (
    <div style={{ marginBottom: '0.6rem' }}>
      <div className="control-label">{label}</div>
      <select className="select" value={value} onChange={(e) => {
        const raw = e.target.value
        const parsed = typeof value === 'number' ? (Number(raw) as T) : (raw as T)
        onChange(parsed)
      }}>
        {options.map((o) => (
          <option key={String(o)} value={o}>
            {format ? format(o) : String(o)}
          </option>
        ))}
      </select>
    </div>
  )
}

export function Slider({
  label,
  value,
  min,
  max,
  step = 1,
  onChange,
  format,
}: {
  label: string
  value: number
  min: number
  max: number
  step?: number
  onChange: (v: number) => void
  format?: (v: number) => string
}) {
  return (
    <div style={{ marginBottom: '0.6rem' }}>
      <div className="control-label">
        {label}: <strong>{format ? format(value) : value}</strong>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        style={{ width: '100%', accentColor: '#006B63' }}
      />
    </div>
  )
}

/* ── st.info / st.warning / st.success equivalents ──────────────── */

export function Alert({ kind, children }: { kind: 'info' | 'warning' | 'success'; children: ReactNode }) {
  return <div className={`alert ${kind}`}>{children}</div>
}

/* ── st.toggle equivalent ───────────────────────────────────────── */

export function Toggle({
  label,
  checked,
  onChange,
}: {
  label: string
  checked: boolean
  onChange: (v: boolean) => void
}) {
  return (
    <label style={{ display: 'inline-flex', alignItems: 'center', gap: '0.45rem', fontWeight: 600, cursor: 'pointer' }}>
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} style={{ accentColor: '#006B63' }} />
      {label}
    </label>
  )
}

/* ── multiselect (decision board filters) ───────────────────────── */

export function MultiSelect({
  label,
  options,
  selected,
  onChange,
}: {
  label: string
  options: string[]
  selected: string[]
  onChange: (v: string[]) => void
}) {
  const [open, setOpen] = useState(false)
  const id = useMemo(() => label.replace(/\s+/g, '-').toLowerCase(), [label])
  return (
    <div style={{ position: 'relative', minWidth: 180 }}>
      <div className="control-label">{label}</div>
      <div
        className="select"
        style={{ display: 'flex', cursor: 'pointer', justifyContent: 'space-between', gap: 6 }}
        onClick={() => setOpen((o) => !o)}
      >
        <span style={{ overflow: 'hidden', whiteSpace: 'nowrap' }}>
          {selected.length === 0 ? 'All' : selected.length === 1 ? selected[0] : `${selected.length} selected`}
        </span>
        <span style={{ opacity: 0.6 }}>▾</span>
      </div>
      {open && (
        <div
          style={{
            position: 'absolute',
            top: '100%',
            left: 0,
            zIndex: 30,
            background: '#fff',
            border: '1px solid #CED8D8',
            borderRadius: 8,
            boxShadow: '0 6px 18px rgba(18,35,61,0.15)',
            padding: '0.4rem 0.6rem',
            maxHeight: 220,
            overflowY: 'auto',
            minWidth: 200,
          }}
        >
          {options.map((o) => (
            <label key={o} style={{ display: 'flex', gap: '0.4rem', alignItems: 'center', fontWeight: 500, padding: '0.15rem 0' }}>
              <input
                type="checkbox"
                checked={selected.includes(o)}
                onChange={(e) =>
                  onChange(e.target.checked ? [...selected, o] : selected.filter((s) => s !== o))
                }
                style={{ accentColor: '#006B63' }}
                id={`${id}-${o}`}
              />
              {o}
            </label>
          ))}
        </div>
      )}
    </div>
  )
}

/* ── download button (client-side blob, parity with st.download_button) ── */

export function DownloadButton({ label, filename, content, mime = 'text/csv' }: { label: string; filename: string; content: string; mime?: string }) {
  const handle = () => {
    const blob = new Blob([content], { type: mime })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = filename
    a.click()
    URL.revokeObjectURL(url)
  }
  return (
    <button type="button" className="btn" style={{ marginTop: '0.5rem' }} onClick={handle}>
      ⬇ {label}
    </button>
  )
}

export function toCSV(columns: string[], rows: (string | number | null | undefined)[][]): string {
  const esc = (v: string | number | null | undefined) => {
    const s = v === null || v === undefined ? '' : String(v)
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s
  }
  return [columns.map(esc).join(','), ...rows.map((r) => r.map(esc).join(','))].join('\n')
}
