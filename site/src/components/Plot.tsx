import { useEffect, useRef } from 'react'
import Plotly from 'plotly.js-dist-min'

export type PlotData = Record<string, unknown>[]
export type PlotLayout = Record<string, unknown>
export type PlotConfig = Record<string, unknown>

interface PlotProps {
  data: PlotData
  layout?: PlotLayout
  config?: PlotConfig
  style?: React.CSSProperties
}

/**
 * Thin React wrapper around plotly.js — same engine Streamlit used via
 * st.plotly_chart, so figures render identically. Uses Plotly.react for
 * efficient updates and handles resize via responsive layout.
 */
export function Plot({ data, layout, config, style }: PlotProps) {
  const ref = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const el = ref.current
    if (!el) return

    const mergedLayout: PlotLayout = {
      margin: { t: 40, r: 20, b: 40, l: 50 },
      ...layout,
    }

    Plotly.react(el, data as never, mergedLayout as never, {
      responsive: true,
      displayModeBar: false,
      ...config,
    } as never)

    return () => {
      try {
        Plotly.purge(el)
      } catch {
        /* element already unmounted */
      }
    }
  }, [data, layout, config])

  return <div ref={ref} style={{ width: '100%', ...style }} />
}

export default Plot
