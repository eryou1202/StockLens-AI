import { useState } from 'react'
import { type Route, colors } from './api'
import { pathOf } from './lines'

export type Line = { route: Route; values: (number | null)[] }
export function Chart({
  dates,
  lines,
  format,
  scale,
  cursor,
}: {
  dates: string[]
  lines: Line[]
  format: (v: number | null) => string
  scale?: { from: number; to: number; width: number }
  cursor?: number
}) {
  const [hover, move] = useState<number>()
  const n = dates.length
  const from = scale?.from ?? 0,
    to = scale?.to ?? n - 1
  const first = Math.max(0, Math.floor(from)),
    end = Math.min(n, Math.ceil(to) + 1)
  const width = scale?.width ?? 1000,
    height = scale ? 138 : 240
  const seen = lines
    .flatMap((l) => l.values.slice(first, end))
    .filter((v): v is number => v != null && Number.isFinite(v))
  if (!seen.length) return <div className="empty">当前区间没有可绘制的数据</div>
  const min = Math.min(...seen),
    max = Math.max(...seen)
  const x = (i: number) => ((i - from) * width) / (to - from || 1)
  const y = (v: number) => (max === min ? height / 2 : height - 10 - ((v - min) * (height - 20)) / (max - min))
  const active = hover ?? cursor
  const i = active ?? end - 1
  return (
    <div className="plot">
      <div className="row wrap">
        <b>{dates[i]}</b>
        {lines.map((l) => (
          <span style={{ color: colors[l.route] }} key={l.route}>
            {l.route}　{format(l.values[i])}
          </span>
        ))}
      </div>
      <div
        className="plot-area"
        style={{ height, marginRight: scale ? '0' : '84px', width: scale?.width }}
        onMouseLeave={() => move(undefined)}
        onMouseMove={(e) => {
          const b = e.currentTarget.getBoundingClientRect()
          const j = Math.round(from + ((to - from) * (e.clientX - b.left)) / b.width)
          move(j >= 0 && j < n ? j : undefined)
        }}
      >
        <svg width="100%" height="100%" preserveAspectRatio="none" viewBox={'0 0 ' + width + ' ' + height}>
          {lines.map((l) => (
            <path
              key={l.route}
              d={pathOf(l.values, x, y)}
              stroke={colors[l.route]}
              fill="none"
              strokeWidth="1.8"
              vectorEffect="non-scaling-stroke"
              strokeLinejoin="round"
            />
          ))}
          {active != null && (
            <line x1={x(i)} x2={x(i)} y1={0} y2={height} stroke="var(--muted)" strokeDasharray="4 4" />
          )}
        </svg>
        {(min === max ? [0.5] : scale ? [0, 0.5, 1] : [0, 0.25, 0.5, 0.75, 1]).map((f) => (
          <div key={f} className="gridline" style={{ top: 10 + (height - 20) * f }}>
            <small>{format(max - f * (max - min))}</small>
          </div>
        ))}
      </div>
      {!scale && (
        <div className="between muted mr-20">
          {[0, 0.25, 0.5, 0.75, 1].map((k) => (
            <small key={k}>{dates[Math.round(k * (n - 1))]}</small>
          ))}
        </div>
      )}
    </div>
  )
}
