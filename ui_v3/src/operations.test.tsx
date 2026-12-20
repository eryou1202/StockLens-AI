import { describe, it, expect, vi, afterEach } from 'vitest'
import { renderToStaticMarkup } from 'react-dom/server'
import { readFileSync } from 'node:fs'
import { Deviations } from './Operations'
import { Matrix } from './Replay'
import { money, quote, call, type Study } from './ops'
import { ReleaseBar } from './Release'

const root = '../data/v4_operations/replays/'
const pointer = JSON.parse(readFileSync(root + 'current.json', 'utf8'))
const study: Study = JSON.parse(readFileSync(root + pointer.run + '/summary.json', 'utf8'))
afterEach(() => vi.unstubAllGlobals())
describe('执行复盘', () => {
  it('renders four scenarios and nine independent years from the published audit', () => {
    for (const strategy of ['Regime_3Gear', 'B1_Smart']) {
      const html = renderToStaticMarkup(<Matrix study={study} strategy={strategy} />)
      for (let i = 2018; i <= 2026; i++) expect(html).toContain(i.toString())
      for (const word of ['严格执行', '晚一天', '买入阻滞', '复杂度惩罚', '走查', '残年'])
        expect(html).toContain(word)
    }
  })
  it('uses the server amount and progress without inferring a trigger', () => {
    const html = renderToStaticMarkup(
      <Deviations
        rows={[
          {
            name: '黄金',
            symbol: '518880.SH',
            price: 8000,
            held: 100,
            weight: 0.25,
            amount: 1600000,
            delta: 2000,
            remaining: 100000,
            progress: 94,
            reason: '未到复核日',
          },
        ]}
      />,
    )
    expect(html).toContain('未到复核日')
    expect(html).toContain('1,000.00')
    expect(html).not.toContain('688575')
    expect(money(null)).toBe('—')
    expect(quote(1234)).toBe('1.234')
  })
  it('shows ETF dates on the personal desk', () => {
    for (const id of [0, 1, 5, 6]) {
      const r = { market_date: '2026-12-17', etf_signal: '2026-09-30', etf_backtest: '2026-12-17' }
      const html = renderToStaticMarkup(
        <ReleaseBar operations r={r as never} session={{} as never} id={id} />,
      )
      expect(html).toContain(r.etf_signal)
      expect(html).not.toContain('2024')
    }
  })
  it('does not turn a preview failure into a write', async () => {
    const api = vi.fn().mockResolvedValue(Response.json({ detail: '重复行' }, { status: 422 }))
    vi.stubGlobal('fetch', api)
    await expect(call('preview', { name: 'foo.csv' })).rejects.toThrow('重复行')
    expect(api).toHaveBeenCalledTimes(1)
    expect(api.mock.calls[0][0]).toBe('/api/v3/operations/preview')
  })
})
