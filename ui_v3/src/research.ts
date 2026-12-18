import { fees, routes, inactive, type Market, type Quote, type Route } from './api'

export type Signal = 'positive' | 'wait' | 'missing' | 'off'
export type Row = Quote & { votes: number; valid: number; score: number | null; signals: Record<Route, Signal> }
export function rankMarket({ rows, states }: Market): Row[] {
  const ranks = new Map<Route, Map<number, number>>()
  for (const r of routes) {
    const sorted = rows
      .map((q) => q.scores[r])
      .filter((v): v is number => v != null && Number.isFinite(v))
      .sort((a, b) => a - b)
    const percentile = new Map<number, number>()
    for (let i = 0; i < sorted.length; ) {
      let j = i + 1
      while (sorted[j] === sorted[i]) j++
      percentile.set(sorted[i], (50 * (i + j)) / sorted.length)
      i = j
    }
    ranks.set(r, percentile)
  }
  return rows.map((q) => {
    let votes = 0,
      valid = 0,
      total = 0
    const signals = {} as Record<Route, Signal>
    for (const r of routes) {
      const state = states[r],
        v = q.scores[r]
      if (!state || inactive(state) || ['absent', 'no_event', 'unavailable'].includes(state)) signals[r] = 'off'
      else if (v == null || !Number.isFinite(v)) signals[r] = 'missing'
      else {
        signals[r] = v > 0 ? 'positive' : 'wait'
        valid++
        if (v > 0) votes++
        total += ranks.get(r)!.get(v)!
      }
    }
    return { ...q, votes, valid, score: valid ? total / valid : null, signals }
  })
}
export type Sort =
  | 'symbol'
  | 'close'
  | 'change5'
  | 'change20'
  | 'atr_pct'
  | 'amount20'
  | 'votes'
  | 'score'
  | Route
export type Criteria = {
  term: string
  minVotes: number
  positive: Route | ''
  liquidity: number
  vol: number
  trend: boolean
  stars: boolean
}
export const all: Criteria = {
  term: '',
  minVotes: 0,
  positive: '',
  liquidity: 0,
  vol: 0,
  trend: false,
  stars: false,
}
export function screen(rows: Row[], c: Criteria, key: Sort, asc: boolean, stars: Record<string, string>) {
  function value(q: Row) {
    if (key === 'votes') return q.valid ? q.votes / q.valid : null
    if (key === 'A' || key === 'B' || key === 'C' || key === 'D')
      return q.signals[key] === 'off' ? null : q.scores[key]
    return q[key]
  }
  return rows
    .filter(
      (q) =>
        (q.symbol + (q.name ?? '')).toUpperCase().includes(c.term.trim().toUpperCase()) &&
        (!c.stars || Object.hasOwn(stars, q.symbol)) &&
        q.votes >= c.minVotes &&
        (!c.positive || q.signals[c.positive] === 'positive') &&
        (!c.liquidity || (q.amount20 != null && q.amount20 >= c.liquidity)) &&
        (!c.vol || (q.atr_pct != null && q.atr_pct <= c.vol)) &&
        (!c.trend || (q.change20 != null && q.change20 > 0)),
    )
    .sort((a, b) => {
      const x = value(a),
        y = value(b)
      if (x == null || y == null) return Number(x == null) - Number(y == null)
      return (x < y ? -1 : x > y ? 1 : 0) * (asc ? 1 : -1) || a.symbol.localeCompare(b.symbol)
    })
}
export function ticker(input: string) {
  const s = input.trim().toUpperCase()
  return /^\d{6}$/.test(s) ? s + (/^[69]/.test(s) ? '.SH' : '.SZ') : s
}
export type Position = {
  symbol: string
  name: string
  cost: number
  shares: number
  stop: number | null
  take: number | null
  peak: number | null
  note: string
  example?: boolean
}
export type Book = { version: 1; positions: Position[]; stars: Record<string, string> }
export const empty: Book = { version: 1, positions: [], stars: {} }
export const storeKey = 'sl3.private.v1'
const symbolOK = (s: string) => typeof s === 'string' && /^\d{6}\.(SH|SZ)$/.test(s)
const priceOK = (v: number) => Number.isFinite(v) && v > 0 && v <= 1e6
export function parseBook(raw: string): Book {
  const b = JSON.parse(raw) as Book
  if (
    b.version !== 1 ||
    !Array.isArray(b.positions) ||
    !b.stars ||
    Array.isArray(b.stars) ||
    typeof b.stars !== 'object'
  )
    throw Error('备份格式不符')
  if (new Set(b.positions.map((p) => p.symbol)).size !== b.positions.length) throw Error('持仓代码重复')
  for (const p of b.positions) {
    if (
      !symbolOK(p.symbol) ||
      !priceOK(p.cost) ||
      !Number.isSafeInteger(p.shares) ||
      p.shares <= 0 ||
      p.shares > 1e9 ||
      typeof p.name !== 'string' ||
      typeof p.note !== 'string' ||
      [p.stop, p.take, p.peak].some((v) => v !== null && !priceOK(v)) ||
      (p.stop != null && p.take != null && p.take <= p.stop)
    )
      throw Error('请核对证券代码、成本、股数及止损止盈顺序')
  }
  for (const [s, n] of Object.entries(b.stars))
    if (!symbolOK(s) || typeof n !== 'string') throw Error('自选记录无效')
  return b
}
export function loadBook(storage: Pick<Storage, 'getItem'>) {
  const raw = storage.getItem(storeKey)
  return raw === null ? empty : parseBook(raw)
}
export function saveBook(storage: Pick<Storage, 'setItem'>, next: Book) {
  const raw = JSON.stringify(next)
  const checked = parseBook(raw)
  storage.setItem(storeKey, raw)
  return checked
}
export function position(b: Book, p: Position | null, original?: string): Book {
  const positions = b.positions.filter((x) => x.symbol !== original)
  if (p) positions.push(p)
  return { ...b, positions }
}
export function star(b: Book, s: string): Book {
  const stars = { ...b.stars }
  if (Object.hasOwn(stars, s)) delete stars[s]
  else stars[s] = ''
  return { ...b, stars }
}
export function evaluate(p: Position, price: number | null | undefined, capital: number) {
  const alerts: string[] = []
  const value = price != null ? price * p.shares : null
  const weight = value != null ? value / capital : null
  if (price == null) alerts.push('本批次无报价，请手动核对')
  else {
    if (p.stop != null && price <= p.stop) alerts.push('触及预设止损线')
    if (p.take != null && price >= p.take) alerts.push('已达参考止盈区')
    if (p.peak && p.peak > p.cost && price <= p.peak * 0.95) alerts.push('从盈利高点回落至少 5%')
    if (weight != null && weight > 0.2) alerts.push('单票超过本金 20%')
    if (!p.stop) alerts.push('尚未设置止损线')
  }
  return {
    alerts,
    value,
    weight,
    price: price ?? null,
    pnl: value == null ? null : value - p.cost * p.shares,
    gain: price == null ? null : price / p.cost - 1,
    stopGap: price && p.stop ? p.stop / price - 1 : null,
    takeGap: price && p.take ? p.take / price - 1 : null,
  }
}
export function estimate(
  price: number,
  capital: number,
  day: string,
  ceiling: number,
  used: number,
  same: number,
) {
  const budget = Math.min(capital * 0.2 - same, capital * ceiling - used)
  if (!(price > 0 && budget > 0)) return null
  let lo = 0,
    hi = Math.floor(budget / price / 100)
  const quote = (n: number) => fees(price, n * 100, day).find((f) => f.capital === capital)!
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2)
    if (quote(mid).debit <= budget) lo = mid
    else hi = mid - 1
  }
  return lo ? quote(lo) : null
}
export const discipline = [
  '大盘气候允许，合计仓位在上限内',
  '单只股票不超过本金的 20%',
  '知道今天买入的股票最早下一交易日才能卖',
  '已经记下止损价位',
]
export function toggleCheck(indices: number[], i: number) {
  return indices.includes(i) ? indices.filter((k) => k !== i) : [...indices, i]
}
export function navigation(small: boolean, pro: boolean, expanded: boolean) {
  return { width: small ? 64 : 211, showResearch: pro || expanded }
}
