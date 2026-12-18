import { afterEach, expect, it, vi } from 'vitest'
import { renderToStaticMarkup } from 'react-dom/server'
import { readFileSync } from 'node:fs'
import { gunzipSync } from 'node:zlib'
import { Session, capitals, policies, routes, eligible, fees, type S } from './api'
import { Slot } from './Lab'
import { FeeAlert } from './Ledger'
import { TermTooltip } from './ui'
import { pathOf } from './lines'
import today from '../../docs/samples_v3/sample_today.json'
import ledger from '../../docs/samples_v3/sample_ledger.json'
import lab from '../../docs/samples_v3/sample_lab.json'
import glossary from '../../docs/samples_v3/glossary.json'

afterEach(() => vi.unstubAllGlobals())

it('locks the first run across all routes, even if a caller supplies another ID', async () => {
  const fetcher = vi.fn(async (_url: string) => Response.json(today))
  vi.stubGlobal('fetch', fetcher)
  const session = await Session.start(false)
  for (const path of ['today', 'ledger', 'lab', 'stocks/600519.SH', 'data/status']) {
    await session.get(path, { route: 'C', run_id: 'ignored' })
  }
  expect(fetcher.mock.calls[0][0]).not.toContain('run_id')
  for (const [url] of fetcher.mock.calls.slice(1))
    expect(new URL(url, 'http://localhost').searchParams.get('run_id')).toBe(today.run_id)
})

it.each([{ run_id: '20260101_120000_000000' }, { as_of: '2024-01-01' }, { dataset: 'other' }])(
  'rejects mixed snapshots %j',
  async (change) => {
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockResolvedValueOnce(Response.json(today))
        .mockResolvedValueOnce(Response.json({ ...ledger, ...change })),
    )
    const session = await Session.start(false)
    await expect(session.get('ledger')).rejects.toThrow('阻止混用')
  },
)
it('falls back as a session after startup fails and does not retry API on each page', async () => {
  const fetcher = vi.fn().mockRejectedValue(new Error('offline'))
  vi.stubGlobal('fetch', fetcher)
  const session = await Session.start(false)
  expect(session.offline && session.fallback).toBe(true)
  expect((await session.get('today', { route: 'C' })).run_id).toBe(today.run_id)
  expect(await session.get('ledger')).toEqual(ledger)
  expect(await session.get('lab')).toEqual(lab)
  expect(fetcher).toHaveBeenCalledTimes(1)
})
it('does not silently substitute a different snapshot after a late API failure', async () => {
  vi.stubGlobal(
    'fetch',
    vi
      .fn()
      .mockResolvedValueOnce(Response.json(today))
      .mockResolvedValueOnce(Response.json({ detail: '无此组合' }, { status: 404 })),
  )
  const session = await Session.start(false)
  await expect(session.get('lab')).rejects.toThrow('无此组合')
  expect(session.offline).toBe(false)
})
it.each(['inactive', 'missing_industry'])('excludes D when %s even with spurious positive returns', (state) => {
  const c = { ...lab.comparisons[3], route: 'D', state, net: 0.42 } as S['Comparison']
  expect(eligible(c)).toBe(false)
  const html = renderToStaticMarkup(<Slot c={c} />)
  expect(html).toContain('停用 / 未参评（缺少历史行业数据）')
  expect(html).not.toContain('42.00%')
})
it('breaks null segments without erasing valid zeros', () => {
  const id = (v: number) => v
  expect(pathOf([null, 3, 0, null, null, 6, 7, null], id, id)).toBe('M1.00 3.00L2.00 0.00M5.00 6.00L6.00 7.00')
  expect(pathOf([null, null], id, id)).toBe('')
})
it('renders all 35 accessible explanations from the frozen glossary', () => {
  const keys = Object.keys(glossary) as (keyof typeof glossary)[]
  expect(keys).toHaveLength(35)
  for (const termKey of keys) {
    const html = renderToStaticMarkup(<TermTooltip termKey={termKey} />)
    expect(html).toContain(glossary[termKey])
    expect(html).toContain('>' + termKey + '<')
  }
})
it('rounds per side in fen, including minimum fees and historical tax boundaries', () => {
  expect(fees(25, 1000, ledger.as_of)).toEqual(ledger.fees)
  expect(fees(1, 100, ledger.as_of)[0]).toMatchObject({ buy_commission: 5, sell_commission: 5 })
  expect(fees(100, 1000, '2022-04-28')[0].transfer).toBe(4)
  expect(fees(100, 1000, '2022-04-29')[0].transfer).toBe(2)
  expect(fees(100, 1000, '2023-08-27')[0].stamp).toBe(99.9)
  expect(fees(100, 1000, '2023-08-28')[0].stamp).toBe(49.95)
})
it('distinguishes affordable, concentration and debit warnings', () => {
  const alert = (price: number) => renderToStaticMarkup(<FeeAlert f={fees(price, 1000, today.as_of)[0]} />)
  expect(alert(20)).toContain('预算内')
  expect(alert(20.01)).toContain('超单票 20%')
  expect(alert(20.01)).not.toContain('资金不足')
  expect(alert(100)).toContain('资金不足')
})
it('checks all offline supplements against the frozen batch and fee table', () => {
  function read<T extends S['Lab' | 'Ledger' | 'Today' | 'Stock']>(name: string): T {
    const d = JSON.parse(gunzipSync(readFileSync('public/snapshots/' + name + '.bin')).toString())
    expect([d.contract, d.run_id, d.as_of, d.dataset, d.research_only]).toEqual([
      '3.0.0',
      today.run_id,
      today.as_of,
      'pilot',
      true,
    ])
    return d
  }
  for (const r of ['B', 'D']) expect(read<S['Today']>(r).route).toBe(r)
  for (const capital of capitals)
    for (const execution of policies) {
      const key = capital + '-' + execution
      const data = read<S['Lab']>('lab-' + key)
      expect(data.comparisons.map((c) => c.route)).toEqual(routes)
      for (const c of data.comparisons) {
        expect(c.replay).toHaveLength(c.total_orders)
        if (key === '200000-E1' && c.route === 'A') continue
        const d = read<S['Ledger']>(c.route + '-' + key)
        expect(d.fees).toEqual(fees(25, 1000, today.as_of))
      }
    }
  const symbols: string[] = JSON.parse(readFileSync('public/snapshots/symbols.json', 'utf8'))
  expect(symbols.length).toBe(120)
  for (const symbol of symbols.filter((s) => s !== '600519.SH')) {
    for (const adjust of ['qfq', 'raw']) {
      const d = read<S['Stock']>(symbol + '-' + adjust)
      expect([d.symbol, d.adjust]).toEqual([symbol, adjust])
      expect(d.history.map((h) => h.date)).toEqual(d.candles.map((c) => c.date))
    }
  }
})
it('reuses the locked run on refresh and rejects a substituted first response', async () => {
  const fetcher = vi.fn(async (_url: string) => Response.json(today))
  vi.stubGlobal('fetch', fetcher)
  expect((await Session.start(false, today.run_id)).offline).toBe(false)
  expect(fetcher.mock.calls[0][0]).toContain('run_id=' + today.run_id)
  expect((await Session.start(false, '20260101_000000_000000')).fallback).toBe(true)
})
