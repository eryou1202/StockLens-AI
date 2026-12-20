import { num } from './ui'

export const money = (v?: number | null) => (v == null ? '—' : num(v / 100, 2))
export const quote = (v?: number | null) => (v == null ? '—' : num(v / 1000, 3))
export const sign = (v?: number | null) => (!v ? '' : v > 0 ? 'gain' : 'loss')
export const kind: Record<string, string> = {
  opening: '期初',
  correction: '人工核对',
  trade: '成交',
  flow: '资金变动',
}
export const direction = (s: string) => (s === 'buy' ? '买入' : '卖出')
export async function call<T>(api: string, body?: object): Promise<T> {
  const res = await fetch('/api/v3/operations/' + api, {
    cache: 'no-store',
    signal: AbortSignal.timeout(20000),
    ...(body
      ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
      : {}),
  })
  const value = await res.json()
  if (!res.ok) throw Error(typeof value.detail === 'string' ? value.detail : '操作失败，请核对输入')
  return value as T
}
export type Entry = {
  day: string
  kind: string
  side: string
  symbol: string
  shares: number
  price: number
  amount: number
  fee: number
  cash: number
  fee_known: boolean
  tax: number
  transfer: number
  other: number
}
export type QuoteCheck = {
  symbol: string
  index: string
  name: string
  provider: string | null
  observed: string | null
  price: number | null
  iopv: number | null
  state: 'unknown' | 'green' | 'yellow' | 'red'
  premium: number | null
  live: boolean
  reason: string
}
export type Guard = QuoteCheck & {
  alternative: Pick<QuoteCheck, 'symbol' | 'name' | 'premium' | 'price' | 'observed' | 'index'> | null
  blocked: boolean
}
export type Watch = {
  level: 'green' | 'yellow' | 'red'
  source: string
  notice: string
  drawdown: number | null
  historical_mdd?: number
  timing_gap?: number
  reasons: string[]
}
export type Quotes = {
  checked: string | null
  observed: string | null
  source: string
  reason: string
  active: number
  priced: number
  rows: Record<string, QuoteCheck>
  limited?: boolean
  expires: number | null
}
type CountFee = { count: number; fee: number; small: number }
export type Pool = { original: CountFee; pooled: CountFee; enabled: boolean }
export type Transition = {
  comparison?: Pool
  strategy: string
  previous: string
  orders: Job[]
  signal: string
  source: string
  cash: number
  remaining: number
  fee: number
  slippage: number
  invalid: boolean
  reason: string
  quarter: string
  token: string
  rev: number
  release: string
}
export type Job = {
  slippage: number
  guard?: Guard | null
  symbol: string
  name: string
  side: string
  shares: number
  signal: string
  price: number
  low: number
  high: number
  fee: number
  amount: number
  lag: number
  affordable: number
}
export type Change = {
  symbol: string
  name: string
  price: number
  held: number
  weight: number
  amount: number
  delta: number
  remaining: number
  progress: number
  reason: string
}
export type Holding = {
  symbol: string
  shares: number
  price: number
  name: string
  market: number | null
  mark: number | null
  etf: boolean
  pnl: number | null
}
type Book = {
  rev: number
  cash: number
  strategy: string
  events: Entry[]
  pending: Job[] | null
  scheduled?: { strategy: string; quarter: string } | null
}
type Plan = {
  comparison?: Pool | null
  nav: number | null
  etf_nav: number
  as_of: string
  signal: string
  reason: string
  changes: Change[]
  orders: Job[]
  holds: Holding[]
  maximum: number
  quarter: string
  calendar_days: number
  days_to_review: number
  band: boolean
  deposit: number
}
type Stress = { label: string; loss: number | null; mdd?: number }
type Comparison = { day: string; nav: number[]; returns: number[]; flow: number }
export type Desk = {
  warning: Watch
  quotes: Quotes
  release: string
  book: Book
  plan: Plan & { buckets: Pick<Change, 'name' | 'amount' | 'progress' | 'remaining' | 'symbol'>[] }
  plans: string[]
  demo: boolean
  risk: { episodes: Stress[]; shocks: Stress[] }
  mirrors: {
    series: Comparison[]
    warning: string
    fee: number
    unknown: number
    missing: number
    slip: number
    drag: number
    difference: number
    residual: number
    change: number
    flows: number
    corrections: number
  }
}
export type Save = (x: Record<string, unknown>) => Promise<boolean>
export type Preview = { rows: Entry[]; fields: Record<string, string>; kind: string }
export const modes: Record<string, string> = {
  Strict_Baseline: '严格执行',
  Delay_1D: '晚一天',
  Friction_Blockage: '买入阻滞',
  Complexity_Penalty: '复杂度惩罚',
}
type Metrics = {
  net: number
  mdd: number
  fills: number
  penalty: number
  fees: number
  blocked: number
  error: number
}
export type Study = {
  days: string[]
  rule: string
  release: string
  names: Record<string, string>
  results: Record<string, Record<string, { walk: Metrics; all: Metrics; years: Record<string, Metrics> }>>
}
export type Day = {
  warning: Watch
  date: string
  cash: number
  nav: number
  market: number
  receivable: number
  reason: string
  signal: string
  orders: Record<string, number>
  changes: Change[]
  paid: number
  ledger_error_fen: number
  missing: string[]
  actions: { symbol: string; type: string; before: number; after: number; amount: number; pay: string }[]
  fills: {
    symbol: string
    units: number
    price_mills: number
    commission: number
    slippage: number
    penalty: number
    gross: number
  }[]
  failed: { symbol: string; reason: string; filled: number; requested: number }[]
}
