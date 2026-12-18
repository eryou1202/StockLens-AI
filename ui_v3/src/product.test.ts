import { it, expect } from 'vitest'
import {
  empty,
  loadBook,
  saveBook,
  parseBook,
  position,
  evaluate,
  star,
  estimate,
  discipline,
  toggleCheck,
  navigation,
  screen,
  rankMarket,
  all,
  type Position,
} from './research'
import { ma, boll, rsi, macd, health } from './indicators'
import { pathOf } from './lines'
import type { Market } from './api'
import { gunzipSync } from 'node:zlib'
import { readFileSync } from 'node:fs'
const market: Market = JSON.parse(gunzipSync(readFileSync('public/snapshots/market.bin')).toString()).market
const p: Position = {
  symbol: '600519.SH',
  name: '贵州茅台',
  cost: 180,
  shares: 100,
  stop: 150,
  take: 230,
  peak: 240,
  note: 'test',
}
function storage() {
  const data = new Map<string, string>()
  return {
    getItem: (k: string) => data.get(k) ?? null,
    setItem: (k: string, v: string) => {
      data.set(k, v)
    },
  }
}
it('keeps the icon rail independent of manual and expert group expansion', () => {
  expect(navigation(false, false, false)).toEqual({ width: 211, showResearch: false })
  expect(navigation(true, false, true)).toEqual({ width: 64, showResearch: true })
  expect(navigation(true, true, false).showResearch).toBe(true)
})
it('roundtrips local positions through add, edit, remove and backup', () => {
  const db = storage()
  expect(loadBook(db)).toEqual(empty)
  saveBook(db, position(empty, p))
  const edited = { ...p, shares: 200 }
  const book = saveBook(db, position(loadBook(db), edited, p.symbol))
  expect(loadBook(db).positions).toEqual([edited])
  expect(parseBook(JSON.stringify(book))).toEqual(book)
  saveBook(db, position(book, null, p.symbol))
  expect(loadBook(db)).toEqual(empty)
})
it('refuses duplicates and corrupted imports before overwriting local records', () => {
  const db = storage()
  const book = saveBook(db, position(empty, p))
  expect(() => saveBook(db, position(book, p))).toThrow()
  expect(() => saveBook(db, position(empty, { ...p, stop: 255 }))).toThrow()
  expect(loadBook(db)).toEqual(book)
})
it('applies alert boundaries and does not invent a value for a missing quote', () => {
  expect(evaluate(p, 200, 100000).alerts.join()).not.toContain('20%')
  const v = evaluate(p, 201, 100000)
  expect(v.alerts.join()).toContain('20%')
  expect(v.alerts.join()).toContain('回落')
  expect(v.pnl).toBe(2100)
  expect(evaluate(p, 150, 100000).alerts.join()).toContain('止损')
  expect(evaluate(p, 230, 200000).alerts.join()).toContain('止盈')
  expect(evaluate(p, null, 200000).value).toBeNull()
})
it('persists favorites and notes independently of positions', () => {
  const db = storage()
  const book = star(empty, p.symbol)
  book.stars[p.symbol] = '留意'
  saveBook(db, book)
  expect(loadBook(db).stars[p.symbol]).toBe('留意')
  expect(star(book, p.symbol)).toEqual(empty)
})
it('caps lots by fees, existing single name value and remaining weather budget', () => {
  const date = '2024-12-31'
  expect(estimate(20, 100000, date, 0.3, 0, 0)?.shares).toBe(900)
  const f = estimate(20, 200000, date, 0.3, 57000, 10000)!
  expect(f.debit).toBeLessThan(3000)
  expect(f.shares).toBe(100)
  expect(f.buy_commission).toBe(5)
  expect(estimate(10, 100000, date, 0.3, 20000, 20000)).toBeNull()
  expect(estimate(10, 100000, date, 0, 0, 0)).toBeNull()
  expect(estimate(1524, 300000, date, 0.8, 0, 0)).toBeNull()
})
it('four independent reversible manual checks', () => {
  const checked = discipline.reduce<number[]>((s, _, i) => toggleCheck(s, i), [])
  expect(checked).toEqual([0, 1, 2, 3])
  expect(toggleCheck(checked, 1)).toEqual([0, 2, 3])
})
it.each(['inactive', 'missing_industry'])('excludes D when %s and ignores null scores', (state) => {
  const rows = rankMarket({
    states: { A: 'fitted', B: 'rule', C: 'prior', D: state },
    rows: [
      { ...market.rows[0], scores: { A: 2, B: 1, C: 1, D: 999 } },
      { ...market.rows[1], scores: { A: null, B: 0, C: -1, D: 1000 } },
    ],
  })
  expect(rows[0]).toMatchObject({ votes: 3, valid: 3, signals: { D: 'off' } })
  expect(rows[1]).toMatchObject({ votes: 0, valid: 2 })
  expect(rows[0].score!).toBeGreaterThan(rows[1].score!)
})
it('filters and sorts the named 120-stock pilot with nulls last', () => {
  expect(market.rows).toHaveLength(120)
  const rows = rankMarket(market)
  expect(screen(rows, { ...all, term: '贵州茅台' }, 'score', false, {}).map((r) => r.symbol)).toEqual([
    '600519.SH',
  ])
  expect(screen(rows, { ...all, stars: true }, 'score', false, {})).toHaveLength(0)
  const group = screen(rows, { ...all, minVotes: 2, liquidity: 1e8 }, 'close', false, {})
  expect(group.length).toBeGreaterThan(0)
  expect(
    group.every((r, i) => r.votes >= 2 && r.amount20! >= 1e8 && (!i || group[i - 1].close! >= r.close!)),
  ).toBe(true)
  expect(screen(rows, all, 'atr_pct', true, {}).at(-1)?.atr_pct).toBeNull()
})
it('computes causal MA and population bands without bridging missing values', () => {
  expect(ma([1, 2, 3, null, 4, 5], 2)).toEqual([null, 1.5, 2.5, null, null, 4.5])
  expect(boll([1, 3], 2).upper[1]).toBe(4)
  expect(
    pathOf(
      [1, null, 2],
      (i) => i,
      (x) => x,
    ),
  ).toBe('M0.00 1.00M2.00 2.00')
  expect(health([]).atr).toBeNull()
})
it('computes SMA-seeded MACD 12/26/9 with doubled histogram and fresh warmup after null', () => {
  const v = Array.from({ length: 40 }, (_, i) => i)
  const m = macd([...v, null, ...v])
  expect(m.dif[25]).toBeCloseTo(7)
  expect(m.hist[32]).toBeNull()
  expect(m.hist[33]).toBeCloseTo(0)
  expect(m.hist.slice(40, 74).every((v) => v === null)).toBe(true)
  expect(m.hist.slice(0, 40)).toEqual(macd(v).hist)
})
it('Wilder RSI distinguishes rising, falling, flat and missing windows', () => {
  const v = Array.from({ length: 18 }, (_, i) => i)
  expect(rsi(v)[13]).toBeNull()
  expect(rsi(v)[14]).toBe(100)
  expect(rsi(v.map((x) => -x))[14]).toBe(0)
  expect(rsi(v.map(() => 8))[14]).toBe(50)
  expect(rsi([...v, null, 1, 2]).at(-1)).toBeNull()
})
