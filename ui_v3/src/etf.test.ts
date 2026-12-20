import { expect, it } from 'vitest'
import { allocate, curve, type Board } from './etf'
import { readFileSync } from 'node:fs'
import { gunzipSync } from 'node:zlib'
const path = '../data/v3_research/stage2_5_etf_opt/20261220_193138_450691/'
const json = (file: string) => JSON.parse(readFileSync(path + file + '.json', 'utf8'))
const reg = json('registration'),
  diag = json('diagnostics')
const paths = JSON.parse(gunzipSync(readFileSync(path + 'paths.json.gz')).toString())
const data = {
  cost: reg.fees.base,
  ppm: reg.ppm,
  lot: reg.lot,
  capital: reg.capital,
  quotes: diag.quotes,
  dates: paths.dates,
  walk: paths.dates.filter((d: string) => d >= '2022' && d < '2026'),
  items: Object.fromEntries(
    reg.strategies.map((k: string) => [
      k,
      {
        band: k === 'RP' || k === 'B1_Smart' ? reg.band_yuan : null,
        weights: diag.checks['global_base_' + k].log.at(-1).weights,
        nav: paths.paths['global_base_' + k].nav_fen,
      },
    ]),
  ),
} as Board
it('reconstructs drawdowns from archived daily net asset values', () => {
  const base = json('summary').stats.global.base
  for (const k of reg.strategies)
    for (const w of ['walk', 'all'] as const) {
      const c = curve(data, k, w)
      expect(-Math.min(...c.map((r) => r.dd))).toBeCloseTo(base[k][w].mdd, 10)
      const last = (w === 'walk' ? data.walk : data.dates).at(-1)!
      expect(c.at(-1)?.day).toBe(last)
      expect(c.at(-1)?.nav).toBe(data.items[k].nav[data.dates.indexOf(last)] / 100)
    }
})
it('rounds to lots with enough cash for fees', () => {
  for (const k of reg.strategies)
    for (const amount of [1, 5000, 100000, 200000, 1234567]) {
      const a = allocate(data, k, amount, {})
      expect(a.cash).toBeGreaterThanOrEqual(0)
      expect(a.rows.every((x) => x.shares % reg.lot === 0)).toBe(true)
      expect(a.cash + a.fees + a.rows.reduce((v, x) => v + x.nominal(x.shares), 0)).toBe(amount * 100)
    }
})
it('applies the band only to rebalancing of candidates', () => {
  for (const k of reg.strategies) {
    const initial = allocate(data, k, data.capital, {})
    expect(initial.rows.some((r) => r.skip)).toBe(false)
    const held = allocate(data, k, data.capital, { [initial.rows[0].id]: 100 })
    for (const r of held.rows)
      expect(r.skip).toBe(Boolean(data.items[k].band && Math.abs(r.diff) < reg.band_yuan * 100))
  }
})
