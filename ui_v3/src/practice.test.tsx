import { renderToStaticMarkup as render } from 'react-dom/server'
import { it, expect, vi } from 'vitest'
import { KeySettings, PoolSwitch, Copilot } from './Copilot'
import { Comparison, Equity } from './Sandbox'
const info = {
  original: { fee: 3500, count: 7, small: 7 },
  pooled: { fee: 500, count: 1, small: 0 },
  enabled: true,
}
it('discloses both server estimates and defaults to protection', () => {
  const show = (enabled: boolean) => render(<PoolSwitch info={{ ...info, enabled }} onChange={vi.fn()} />)
  expect(show(true)).toContain('checked')
  expect(show(true)).toContain('35.00')
  expect(show(false)).toContain('5.00')
  expect(show(false)).not.toContain('checked')
  expect(render(<PoolSwitch info={{ ...info, original: info.pooled }} onChange={vi.fn()} />)).toBe('')
})
it('never requests keys or external advice on render', () => {
  const request = vi.spyOn(globalThis, 'fetch')
  const html = render(
    <>
      <KeySettings />
      <Copilot label="AI 点评本轮演练" context={{ kind: 'sandbox' }} />
    </>,
  )
  expect(html).toContain('无密钥可本地核对')
  expect(html).toContain('DeepSeek 配置')
  expect(html).not.toContain('api.deepseek.com')
  expect(request).not.toHaveBeenCalled()
  request.mockRestore()
})
it('the practice chart only displays the supplied prefix including a flat first day', () => {
  const html = render(
    <Equity
      curve={[
        { day: '2020-02-20', mine: 0, smart: 0, light: 'green', flow: 0, trades: 0, strategy: 'B1_Smart' },
      ]}
    />,
  )
  expect(html).not.toMatch(/NaN|Infinity|2020-02-21/)
  expect(html.match(/polyline/g)).toHaveLength(4)
})
it('separates practice stats from the baseline', () => {
  const account = {
    net: 0.01,
    mdd: 0.02,
    fees: 500,
    count: 1,
    nav: 20200000,
    cash: 500000,
    error: 0,
    receivable: 0,
  }
  const html = render(<Comparison mine={account} smart={{ ...account, fees: 3500 }} />)
  for (const s of ['纪律线', '勾稽误差', '202,000.00', '5.00', '35.00']) expect(html).toContain(s)
})
