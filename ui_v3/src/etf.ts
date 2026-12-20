export type Annual = {
  net: number
  mdd: number
  sharpe: number | null
  fills: number
  cost_fen: number
  phase: string
  end: string
}
export type WindowKey = 'walk' | 'all'
type Metrics = {
  cost_total: number
  net: number
  cagr: number
  mdd: number
  sharpe: number
  fills: number
  commission: number
  slippage: number
  annual_turnover: number
}
type Stats = Record<WindowKey, Metrics>
export type Item = {
  drawdowns?: Record<WindowKey, number[]>
  stats: Stats
  yearly: Record<string, Annual>
  weights: Record<string, number>
  nav: number[]
  signal: string
  gate: { pass: boolean; failed: string[] } | null
  band: number | null
}
export type Quote = { name: string; close: number; tradable: boolean; cross_border: boolean }
export type Board = {
  release_id: string
  study?: string
  gear?: { day: string; allocation: number[]; W: number; vol: number; ready: boolean } | null
  run: string
  previous: string
  region: string
  fee: string
  as_of: string
  dates: string[]
  walk: string[]
  capital: number
  lot: number
  quotes: Record<string, Quote>
  missing: [string, string][]
  strategies: string[]
  items: Record<string, Item>
  tests: Record<string, { holm: number; cagr_gap: number; mdd_gap: number }>
  prior_stats: Record<string, Stats>
  ppm: number
  cost: [number, number]
  ledger_error_fen: number
}
export const labels: Record<string, string> = {
  Regime_3Gear: '三档切换',
  Bull_Offense: '牛市进攻',
  Mix50: '固定混合',
  Matched: '同权益预算',
  B1_Smart: 'B1_Smart',
  RP: 'RP 风险平价',
  Twin: 'Static Twin',
  B0: 'B0 防守底线',
  B1: 'B1 原版基准',
}
export const colors: Record<string, string> = {
  Regime_3Gear: '#2dbdab',
  Bull_Offense: '#ef955b',
  Mix50: '#dc90ba',
  Matched: '#a3bf7c',
  B1_Smart: '#599bf8',
  RP: '#3ebeab',
  B1: '#c292f9',
  Twin: '#e9b059',
  B0: '#92a2b9',
}
export function curve(d: Board, key: string, win: WindowKey) {
  const start = win === 'walk' ? d.dates.indexOf(d.walk[0]) : 0
  const end = win === 'walk' ? start + d.walk.length : d.dates.length
  const nav = d.items[key].nav
  const dd = d.items[key].drawdowns?.[win]
  if (dd) return dd.map((v, i) => ({ day: d.dates[start + i], nav: nav[start + i] / 100, dd: v }))
  let peak = start ? nav[start - 1] : d.capital * 100
  return nav.slice(start, end).map((v, j) => {
    peak = Math.max(peak, v)
    return { day: d.dates[start + j], nav: v / 100, dd: v / peak - 1 }
  })
}
export function allocate(d: Board, key: string, amount: number, units: Record<string, number>) {
  const budget = Math.max(0, Math.round(amount * 100))
  const item = d.items[key],
    [floor, slip] = d.cost
  const rows = Object.entries(item.weights).map(([id, w]) => {
    const quote = d.quotes[id],
      price = Math.round(quote.close * 1000)
    const target = Math.round(w * budget)
    const lot = d.lot
    const nominal = (n: number) => Math.round((price * n) / 10)
    const execution = Math.round(price * (1 + slip / 10000))
    const cost = (n: number) => {
      if (!n) return 0
      const value = Math.round((n * execution) / 10)
      return value + Math.max(floor, Math.round((value * d.ppm) / 1e6))
    }
    let shares = quote.tradable && price > 0 ? Math.floor((w * budget) / nominal(lot)) * lot : 0
    const current = units[id] ?? 0
    return { id, w, quote, target, shares, current, cost, nominal }
  })
  // Keep the total within the available principal even if every leg needs the minimum fee.
  if (rows.reduce((n, r) => n + r.cost(r.shares), 0) > budget) {
    for (const r of rows) while (r.shares && r.cost(r.shares) > r.target) r.shares -= d.lot
  }
  const spent = rows.reduce((n, r) => n + r.cost(r.shares), 0)
  const trigger = rows.some((r) => r.current > 0)
  return {
    cash: budget - spent,
    fees: spent - rows.reduce((n, r) => n + r.nominal(r.shares), 0),
    rows: rows.map((r) => {
      const delta = r.shares - r.current
      const diff = r.nominal(delta)
      const skip = trigger && item.band != null && Math.abs(diff) < item.band * 100
      return { ...r, delta, diff, skip }
    }),
  }
}
