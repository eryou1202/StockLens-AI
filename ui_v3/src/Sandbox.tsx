import { useState, useEffect } from 'react'
import { ArrowLeft, CalendarDays, FastForward, Flag, Play, RotateCcw, TimerReset } from 'lucide-react'
import { PinCard, dragCard } from './Chat'
import { Copilot, KeySettings } from './Copilot'
import { call, quote, money, sign, type Watch } from './ops'
import { pct } from './ui'
import { gears } from './Guardrails'

type Stats = {
  net: number
  mdd: number
  fees: number
  count: number
  nav: number
  cash: number
  error: number
  receivable: number
}
type Point = {
  day: string
  mine: number
  smart: number
  light: string
  flow: number
  trades: number
  strategy: string
}
type Practice = {
  historical_drawdown: number
  historical_red: boolean
  scene: string
  start: string
  rev: number
  date: string
  strategy: string
  signal: string
  review: boolean
  finished: boolean
  can_fill: boolean
  mine: Stats
  smart: Stats
  curve: Point[]
  warning: Watch
  holdings: { name: string; symbol: string; units: number; price: number; value: number; frozen: boolean }[]
  orders: {
    name: string
    symbol: string
    units: number
    price: number
    amount: number
    fee: number
    lag: number
  }[]
  trades: {
    symbol: string
    day: string
    units: number
    price_mills: number
    commission: number
    manual?: boolean
  }[]
  blocked: { symbol: string; date: string; reason: string }[]
}
const lights: Record<string, string> = { green: '正常观察', yellow: '黄色关注', red: '红色预警' }
export function Equity({ curve }: { curve: Point[] }) {
  const [index, hover] = useState<number>()
  const values = curve.flatMap((r) => [r.mine, r.smart])
  const lo = Math.min(0, ...values),
    hi = Math.max(0, ...values)
  const x = (j: number) => 8 + (784 * j) / Math.max(1, curve.length - 1)
  const y = (v: number) => (hi === lo ? 96 : 174 - (156 * (v - lo)) / (hi - lo))
  const i = index ?? curve.length - 1
  const point = curve[i] ?? curve.at(-1)!
  return (
    <section className="op-card sim-chart">
      <div className="bar">
        <h2>净值对照</h2>
        <small>扣除追加本金影响 · 区间累计收益</small>
      </div>
      <div className="bar readout">
        <b>{point.day}</b>
        <span className="blue">我的演练 {pct(point.mine)}</span>
        <span className="amber">B1_Smart {pct(point.smart)}</span>
      </div>
      <svg
        viewBox="0 0 800 192"
        role="img"
        aria-label="我的演练与纪律基准"
        onMouseLeave={() => hover(undefined)}
        onMouseMove={(e) => {
          const b = e.currentTarget.getBoundingClientRect()
          hover(
            Math.round(
              Math.max(0, Math.min(1, (((e.clientX - b.left) * 800) / b.width - 8) / 784)) *
                (curve.length - 1),
            ),
          )
        }}
      >
        {[18, 57, 96, 135, 174].map((n) => (
          <path key={n} d={'M8 ' + n + 'H792'} stroke="var(--line)" />
        ))}
        <path d={'M8 ' + y(0) + 'H792'} stroke="var(--muted)" strokeDasharray="2 6" />
        <path d={'M' + x(i) + ' 10V182'} stroke="var(--muted)" />
        {(['mine', 'smart'] as const).map((key) => (
          <g key={key} stroke={key === 'mine' ? 'var(--blue)' : 'var(--amber)'}>
            <polyline
              strokeWidth={key === 'mine' ? 3 : 2}
              strokeDasharray={key === 'mine' ? undefined : '5 5'}
              fill="none"
              points={curve.map((p, j) => x(j) + ',' + y(p[key])).join(' ')}
            />
            <circle
              cx={x(i)}
              cy={y(point[key])}
              r={key === 'mine' ? 5 : 3}
              fill="var(--panel)"
              strokeWidth={2}
            />
          </g>
        ))}
      </svg>
      <div className="between muted">
        <small>{curve[0].day}</small>
        {curve.length === 1 && <small>推进后开始比较</small>}
        <small>{curve.at(-1)?.day}</small>
      </div>
    </section>
  )
}
export function Comparison({ mine, smart }: { mine: Stats; smart: Stats }) {
  return (
    <section className="op-card sim-stats">
      <div>
        <b>账户核对</b>
        <b className="blue">我的演练</b>
        <b className="amber">纪律线</b>
      </div>
      {(['nav', 'cash', 'net', 'mdd', 'fees', 'count', 'error'] as const).map((k, i) => (
        <div key={k}>
          <span>
            {['总资产', '可用现金', '区间收益', '最大回撤', '累计佣金', '成交笔数', '勾稽误差（分）'][i]}
          </span>
          {[mine, smart].map((z, j) => (
            <b key={j} className={k === 'net' ? sign(z[k]) : k === 'mdd' ? 'amber' : ''}>
              {k === 'net' || k === 'mdd' ? pct(z[k]) : k === 'count' || k === 'error' ? z[k] : money(z[k])}
            </b>
          ))}
        </div>
      ))}
    </section>
  )
}
function Orders({ p, send }: { p: Practice; send: (x: object) => void }) {
  const [manual, edit] = useState(false)
  return (
    <form
      className="op-card"
      onSubmit={(e) => {
        e.preventDefault()
        const f = new FormData(e.currentTarget)
        send({
          op: 'fill',
          edits: manual
            ? Object.fromEntries(
                p.orders.map((o) => [o.symbol, { price: f.get(o.symbol), fee: f.get(o.symbol + 'fee') }]),
              )
            : {},
        })
      }}
    >
      <div className="bar">
        <h2>分步执行清单</h2>
        {p.orders.length > 0 && (
          <>
            <label>
              <input type="checkbox" checked={manual} onChange={(e) => edit(e.target.checked)} />
              手动核对价格与佣金
            </label>
            <button className="primary row" disabled={!p.can_fill}>
              <Play size={14} />
              一键模拟成交
            </button>
          </>
        )}
      </div>
      {!p.orders.length ? (
        <p>今天没有待执行指令。可继续推进，或试验其他档位。</p>
      ) : (
        <>
          <p>
            确认即推进至最后一个执行日。按当日开盘价计入滑点与佣金，不提前动用卖款。手动价格超出当日高低区间时不成交。
          </p>
          {!p.can_fill && <p className="amber">剩余区间不足以完成本批指令。</p>}
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  {['标的', '步骤', '方向', '份数', '参考价', '参考金额', '佣金'].map((v) => (
                    <th key={v}>{v}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {p.orders.map((o) => (
                  <tr key={o.symbol}>
                    <td>
                      {o.name} <small>{o.symbol}</small>
                    </td>
                    <td>T+{o.lag}</td>
                    <td className={sign(o.units)}>{o.units > 0 ? '买入' : '卖出'}</td>
                    <td>{Math.abs(o.units)}</td>
                    <td>
                      {manual ? (
                        <input
                          type="number"
                          name={o.symbol}
                          min=".001"
                          step=".001"
                          required
                          defaultValue={quote(o.price).replaceAll(',', '')}
                        />
                      ) : (
                        quote(o.price)
                      )}
                    </td>
                    <td>{money(o.amount)}</td>
                    <td>
                      {manual ? (
                        <input
                          type="number"
                          name={o.symbol + 'fee'}
                          min="0"
                          step=".01"
                          required
                          defaultValue={money(o.fee).replaceAll(',', '')}
                        />
                      ) : (
                        money(o.fee)
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </form>
  )
}
function Exercise({ p, send }: { p: Practice; send: (x: object) => void }) {
  const progress = { kind: 'sandbox', label: '演练场 · ' + p.date, rev: p.rev }
  const [custom, choose] = useState(false)
  return (
    <>
      <section className="op-card sim-clock" data-scope={p.rev} {...dragCard(progress)}>
        <div className="bar">
          <h1>
            <TimerReset size={23} /> 历史演练场
          </h1>
          <PinCard chip={progress} />
          <select
            aria-label="选择剧本"
            value={custom ? 'custom' : p.scene}
            onChange={(e) => {
              const scene = e.target.value
              choose(scene === 'custom')
              if (scene !== 'custom' && confirm('切换后从期初重新开始？')) send({ op: 'reset', scene })
            }}
          >
            {['A', 'B', 'C', 'D'].map((k) => (
              <option key={k} value={k}>
                历史剧本 {k}
              </option>
            ))}
            <option value="custom">自定义区间</option>
          </select>
          <button
            className="soft"
            onClick={() => {
              if (confirm('重新开始本剧本？')) send({ op: 'reset', scene: p.scene, restart: true })
            }}
          >
            <RotateCcw size={14} />
            重置剧本
          </button>
        </div>
        {(custom || p.scene === 'custom') && (
          <form
            className="bar"
            onSubmit={(e) => {
              e.preventDefault()
              const f = new FormData(e.currentTarget)
              send({ op: 'reset', scene: 'custom', start: f.get('start'), end: f.get('end') })
              choose(false)
            }}
          >
            <label>
              起始日
              <input name="start" type="date" required />
            </label>
            <label>
              结束日
              <input name="end" type="date" required />
            </label>
            <button className="soft">开始自定义演练</button>
          </form>
        )}
        <div className="bar clock-row">
          <div>
            <small>模拟收盘 · 第 {p.curve.length} 个交易日</small>
            <strong>{p.date}</strong>
          </div>
          <button className="primary row" disabled={p.finished} onClick={() => send({ op: 'day' })}>
            <Play size={14} />
            推进一日
          </button>
          <button className="soft" disabled={p.finished} onClick={() => send({ op: 'week' })}>
            <FastForward size={16} />
            推进一周
          </button>
          <button className="soft" disabled={p.finished} onClick={() => send({ op: 'review' })}>
            <CalendarDays size={16} />
            下个复核日
          </button>
          <button className="soft" disabled={p.finished} onClick={() => send({ op: 'alert' })}>
            <Flag size={15} />
            下个预警日
          </button>
          <button className="soft" disabled={p.finished} onClick={() => send({ op: 'red' })}>
            下个红灯日
          </button>
        </div>
        <div className={'practice-alert ' + p.warning.level}>
          <b>●　我的演练 · {lights[p.warning.level]}</b>　{p.warning.reasons.join(' · ') || '当前未触发预警'}
          {'　·　'}
          {p.finished ? '区间结束' : p.review ? '今日复核' : '非复核日'} · 目标生效 {p.signal}
        </div>
        <p className={p.historical_red ? 'history-red' : ''}>
          历史 B1_Smart 自 2018 年以来距高点回撤 {pct(p.historical_drawdown)}
          {p.historical_red ? ' · 历史回撤红灯' : ''}　仅作背景，独立于本轮两账户。
        </p>
        <p>
          以 20 万元空仓开局。直接推进视为跳过本次待执行清单，纪律线自动照章执行。历史无可靠
          IOPV，未判断溢价。
        </p>
      </section>
      <div className="sim-grid">
        <Equity curve={p.curve} />
        <Comparison mine={p.mine} smart={p.smart} />
      </div>
      <section className="op-card bar">
        <h2>我的操作</h2>
        <select
          disabled={p.finished}
          aria-label="演练档位"
          value={p.strategy}
          onChange={(e) => send({ op: 'strategy', strategy: e.target.value })}
        >
          {Object.entries(gears).map(([k, v]) => (
            <option key={k} value={k}>
              {v}
            </option>
          ))}
        </select>
        <form
          className="bar"
          onSubmit={(e) => {
            e.preventDefault()
            send({ op: 'deposit', amount: new FormData(e.currentTarget).get('amount') })
          }}
        >
          <input
            required
            aria-label="模拟追加金额"
            name="amount"
            type="number"
            min=".01"
            step=".01"
            defaultValue="5000"
          />
          <button disabled={p.finished} className="soft">
            模拟追加资金
          </button>
        </form>
        <small>两账同步入金</small>
      </section>
      <Copilot label="AI 点评本轮演练" context={progress} />
      <Orders p={p} send={send} />
      <section className="op-card">
        <h2>当前持仓</h2>
        <div className="scroll">
          <table>
            <tbody>
              {p.holdings.map((h) => (
                <tr key={h.symbol}>
                  <td>
                    {h.name}　{h.symbol}
                  </td>
                  <td>{h.units} 份</td>
                  <td>
                    {h.frozen ? '冻结估值 ' : ''}
                    {quote(h.price)}
                  </td>
                  <td>¥ {money(h.value)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {!p.holdings.length && <p>尚未建仓</p>}
        <details>
          <summary>成交流水与阻滞 · {p.trades.length} 笔成交</summary>
          {p.blocked.map((b, i) => (
            <p className="amber" key={i}>
              {b.date} · {b.symbol} · {b.reason}
            </p>
          ))}
          {[...p.trades].reverse().map((r, i) => (
            <p key={i}>
              {r.day}　{r.symbol}　{r.units} 份　¥ {quote(r.price_mills)}　佣金 {money(r.commission)} 元{' '}
              {r.manual ? '手动核对' : ''}
            </p>
          ))}
        </details>
      </section>
    </>
  )
}
export default function Sandbox() {
  const [p, set] = useState<Practice>(),
    [busy, lock] = useState(false),
    [err, note] = useState('')
  async function send(x?: object) {
    if (busy) return
    lock(true)
    note('')
    try {
      set(await call<Practice>('sandbox', x ? { ...x, rev: p?.rev } : undefined))
    } catch (e) {
      note(String(e))
    } finally {
      lock(false)
    }
  }
  const offline = import.meta.env.MODE === 'offline'
  useEffect(() => {
    if (!offline) void send()
    window.scrollTo(0, 0)
  }, [])
  return (
    <div className="ops practice">
      <div className="bar sim-head">
        <a className="row" href="#today">
          <ArrowLeft size={16} /> 返回工作台
        </a>
        <span>StockLens AI　/　隔离模拟 · 仅使用历史行情</span>
        {!offline && <KeySettings />}
      </div>
      {err && (
        <div className="notice" role="alert">
          {err} <button onClick={() => send()}>刷新进度</button>
        </div>
      )}
      {p ? (
        <fieldset disabled={busy} className="stack" aria-busy={busy}>
          <Exercise p={p} key={p.rev} send={send} />
        </fieldset>
      ) : (
        !err && <p>{offline ? '演练账本需要连接本机后端。' : '正在核对演练进度…'}</p>
      )}
    </div>
  )
}
