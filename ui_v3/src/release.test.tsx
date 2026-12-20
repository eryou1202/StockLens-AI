import { it, expect, vi, afterEach } from 'vitest'
import { openRelease, ReleaseBar } from './Release'
import { renderToStaticMarkup } from 'react-dom/server'
import sample from '../../docs/samples_v3/sample_today.json'

afterEach(() => vi.unstubAllGlobals())
const current = {
  release_id: '20261220_123000_123456',
  market_date: '2026-12-17',
  stock_signal: null,
  clean_snapshot: 'sha',
  archive_snapshot: 'sha',
  pit_sha256: 'sha',
  blockers: [],
  etf_signal: '2026-09-30',
  stock_backtest: '2026-12-17',
  etf_backtest: '2026-12-17',
}

it('discovers the publication before locking a session', async () => {
  const request = vi
    .fn()
    .mockResolvedValueOnce(Response.json(current))
    .mockResolvedValueOnce(
      Response.json({
        ...sample,
        run_id: current.release_id,
        as_of: current.market_date,
        dataset: 'full',
        cards: [],
      }),
    )
  vi.stubGlobal('fetch', request)
  const { session, r } = await openRelease()
  expect(request.mock.calls[0][0]).toBe('/api/v3/release/status')
  expect(request.mock.calls[1][0]).toContain(current.release_id)
  for (let i = 0; i < 6; i++) {
    const markup = renderToStaticMarkup(<ReleaseBar r={r} session={session} id={i} />)
    expect(markup).toContain(current.market_date)
    expect(markup).toContain(i === 5 ? current.etf_signal : '暂无有效信号')
    expect(markup).not.toContain(sample.as_of)
  }
})
it('fails closed rather than mixing an online release with pilot', async () => {
  const request = vi
    .fn()
    .mockResolvedValueOnce(Response.json(current))
    .mockResolvedValueOnce(Response.json(sample))
  vi.stubGlobal('fetch', request)
  await expect(openRelease()).rejects.toThrow()
})
