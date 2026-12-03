import { useEffect, useRef, useState } from 'react'
import type Plotly from 'plotly.js-dist-min'

export type PlotData = Record<string, unknown>[]
export type PlotLayout = Record<string, unknown>
export type PlotConfig = Record<string, unknown>

interface PlotProps {
  data: PlotData
  layout?: PlotLayout
  config?: PlotConfig
  style?: React.CSSProperties
}

let plotlyModule: typeof Plotly | null = null
const plotlyPromise: Promise<typeof Plotly> = import('plotly.js-dist-min').then((m) => {
  plotlyModule = (m as { default: typeof Plotly }).default
  return plotlyModule
})

/**
 * Thin React wrapper around plotly.js — same engine Streamlit used via
 * st.plotly_chart, so figures render identically. plotly.js itself is
 * dynamically imported (a separate ~5 MB chunk) so chart-less pages load fast.
 */
export function Plot({ data, layout, config, style }: PlotProps) {
  const ref = useRef<HTMLDivElement>(null)
  const [ready, setReady] = useState(plotlyModule !== null)

  useEffect(() => {
    if (!ready) {
      let cancelled = false
      plotlyPromise.then(() => {
        if (!cancelled) setReady(true)
      })
      return () => {
        cancelled = true
      }
    }
    const el = ref.current
    if (!el || !plotlyModule) return

    const mergedLayout: PlotLayout = {
      margin: { t: 40, r: 20, b: 40, l: 50 },
      ...layout,
    }

    plotlyModule.react(el, data as never, mergedLayout as never, {
      responsive: true,
      displayModeBar: false,
      ...config,
    } as never)

    return () => {
      try {
        plotlyModule?.purge(el)
      } catch {
        /* element already unmounted */
      }
    }
  }, [ready, data, layout, config])

  return (
    <div ref={ref} style={{ width: '100%', minHeight: ready ? undefined : 180, ...style }}>
      {!ready && (
        <div style={{ display: 'flex', justifyContent: 'center', padding: '3rem 0' }}>
          <div className="spinner" aria-label="loading chart" />
        </div>
      )}
    </div>
  )
}

export default Plot
