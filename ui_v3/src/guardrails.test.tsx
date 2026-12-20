import { renderToStaticMarkup as render } from 'react-dom/server'
import { expect, it, vi } from 'vitest'
import { Fuse, Warning, gears, SwitchDialog, MarketCheck } from './Guardrails'
import type { Desk, Guard, Job, Quotes, Watch } from './ops'
const data: Watch = {
  level: 'red',
  source: '历史账户',
  notice: '历史无溢价数据',
  drawdown: 0.1664,
  reasons: ['达到回撤阈值'],
  historical_mdd: 0.1664,
  timing_gap: -0.22,
}
it('keeps the four manual gears and opens the non-trade preview', () => {
  expect(Object.keys(gears)).toEqual(['B1_Smart', 'B0', 'RP', 'Mix50'])
  const html = render(
    <SwitchDialog next="RP" d={{ book: { strategy: 'B1_Smart' } } as Desk} close={vi.fn()} save={vi.fn()} />,
  )
  expect(html).toContain('主推核心')
  expect(html).toContain('低波稳健')
  expect(html).toContain('换挡过渡预演单')
  expect(html).toContain('不会自动成交')
})
it('renders three risk levels and keeps the historical replay read-only', () => {
  const red = render(<Warning data={data} current="B1_Smart" shift={vi.fn()} />)
  for (const term of ['16.64%', '预案 A', '预案 B', '预演换至 RP', '预演换至 B0']) expect(red).toContain(term)
  expect(render(<Warning data={data} />)).not.toContain('预案 B')
  expect(render(<Warning data={{ ...data, level: 'green' }} />)).toContain('正常观察')
  expect(render(<Warning data={{ ...data, level: 'yellow' }} shift={vi.fn()} />)).toContain(
    '用新增资金补低配',
  )
})
it('flags a blocked purchase and only shows a server-supplied alternative', () => {
  const g = { state: 'red', blocked: true, premium: 0.034 } as Guard
  const show = (guard: Guard) => render(<Fuse order={{ guard } as Job} />)
  expect(show(g)).toContain('暂停直接买入')
  expect(show(g)).toContain('先保留现金')
  expect(
    show({
      ...g,
      alternative: {
        symbol: '510310.SH',
        name: '沪深300',
        price: 4,
        premium: 0.001,
        index: '沪深300',
        observed: null,
      },
    }),
  ).toContain('510310.SH')
  expect(show({ ...g, state: 'yellow', blocked: false })).toContain('分批限价')
  expect(show({ ...g, state: 'unknown', premium: null, blocked: false })).toContain('无法核价')
})
it('does not convert missing IOPV into a zero premium', () => {
  const html = render(
    <MarketCheck
      quotes={{ rows: {}, reason: '休市时段', priced: 0 } as Quotes}
      refresh={vi.fn()}
      busy={false}
    />,
  )
  expect(html).toContain('沿用历史快照')
  expect(html).not.toContain('0.00%')
})
