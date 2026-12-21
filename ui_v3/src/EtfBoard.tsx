import { useEffect, useMemo, useState } from 'react'
import type { MouseEvent } from 'react'
import {
  Activity,
  BarChart3,
  Calculator,
  CalendarDays,
  Check,
  ChevronDown,
  CircleAlert,
  Layers,
  ShieldCheck,
} from 'lucide-react'
import { num, pct, useDesk } from './ui'
import { colors, curve, labels, type allocate } from './etf'
import { call } from './ops'
import type { Board, WindowKey } from './etf'
import './etf.css'

const phase: Record<string, string> = { warm: '预热期', walk: '走查期', partial: '残年' }
const signed = (x: number) => (x > 0 ? '+' : '') + pct(x)
const tone = (x: number) => (x > 0 ? 'et-up' : x < 0 ? 'et-down' : '')
const short = (k: string) =>
  ['Twin', 'Regime_3Gear', 'Bull_Offense', 'Mix50', 'Matched'].includes(k) ? labels[k] : k
const tabs = { global: '含跨境', ex513500: '仅去 513500', domestic: '纯国内' }
const fees = { base: '万三 · 最低 5 元', no_floor: '万三免五', double: '双倍滑点' }
function Switch({
  items,
  value,
  set,
}: {
  items: Record<string, string>
  value: string
  set: (v: string) => void
}) {
  return (
    <div className="et-switch">
      {Object.entries(items).map(([id, label]) => (
        <button type="button" key={id} aria-pressed={id === value} onClick={() => set(id)}>
          {label}
        </button>
      ))}
    </div>
  )
}
function Spark({ values, color }: { values: number[]; color: string }) {
  const min = Math.min(...values),
    span = Math.max(...values) - min || 1
  const coords = values
    .map((v, i) => `${(i * 130) / (values.length - 1)},${29 - ((v - min) * 27) / span}`)
    .join(' ')
  return (
    <svg aria-hidden viewBox="0 0 130 32" preserveAspectRatio="none">
      <polyline
        points={coords}
        fill="none"
        stroke={color}
        strokeWidth="1.5"
        vectorEffect="non-scaling-stroke"
      />
    </svg>
  )
}
function locate(e: MouseEvent, n: number, left: number, right: number) {
  const { x, width } = e.currentTarget.getBoundingClientRect()
  const t = (((e.clientX - x) * 1000) / width - left) / (right - left)
  return Math.max(0, Math.min(n - 1, Math.floor(t * n)))
}
import { PinCard, dragCard } from './Chat'
function Matrix({ d, focus, set }: { d: Board; focus: string; set: (k: string) => void }) {
  const [view, show] = useState('both'),
    [hover, select] = useState(-1)
  const matrix = {
    kind: 'matrix',
    label: '逐年战绩 · ' + focus,
    focus,
    fee: d.fee,
    region: d.region,
    study: d.study ?? 'stage25',
  }
  const item = d.items[focus],
    years = Object.keys(item.yearly)
  const names = d.strategies
  const series = years.map((y) =>
    view === 'both'
      ? [item.yearly[y].net, -item.yearly[y].mdd]
      : names.map((k) => (view === 'net' ? d.items[k].yearly[y].net : -d.items[k].yearly[y].mdd)),
  )
  const step = 934 / years.length
  const tick = 0.05
  const hi = Math.max(1, Math.ceil(Math.max(...series.flat()) / tick))
  const lo = Math.min(-1, Math.floor(Math.min(...series.flat()) / tick))
  const Y = (v: number) => 20 + (195 * (hi - v / tick)) / (hi - lo)
  const X = (i: number) => 50 + step * (i + 0.5)
  const ticks = Array.from({ length: hi - lo + 1 }, (_, i) => hi - i)
  const active = years[hover]
  const [detail, toggle] = useState(false)
  return (
    <section className="et-panel matrix" {...dragCard(matrix)}>
      <div className="et-bar">
        <h2>
          <BarChart3 />
          逐年战绩矩阵{' '}
          <span className="et-tag">
            {years[0]} – {years.at(-1)}
          </span>
        </h2>
        <PinCard chip={matrix} />
        <Switch items={{ both: '收益与回撤', net: '全部收益', mdd: '全部回撤' }} value={view} set={show} />
      </div>
      <div className="et-key">
        {view === 'both' ? (
          <>
            <select aria-label="逐年对比方案" value={focus} onChange={(e) => set(e.target.value)}>
              {names.map((k) => (
                <option key={k} value={k}>
                  {labels[k]}
                </option>
              ))}
            </select>
            <span>
              <i className="et-positive" />
              当年收益
            </span>
            <span>
              <i className="et-negative" />
              当年亏损
            </span>
            <span>
              <i className="et-loss" />
              最大回撤
            </span>
          </>
        ) : (
          names.map((k) => (
            <span key={k}>
              <i style={{ background: colors[k] }} />
              {short(k)}
            </span>
          ))
        )}
        <small>回撤向下绘制 · 每年重置高点</small>
      </div>
      <div className="et-chart">
        <svg
          className="et-bars"
          viewBox="0 0 1000 245"
          role="img"
          aria-label="年度收益率和年内最大回撤"
          onMouseMove={(e) => select(locate(e, years.length, 50, 984))}
          onMouseLeave={() => select(-1)}
        >
          {years.map((y, i) => (
            <rect
              key={y}
              x={X(i) - step / 2}
              y="7"
              height="218"
              width={step}
              fill={
                hover === i ? 'var(--hover)' : item.yearly[y].phase === 'walk' ? 'var(--wash)' : 'transparent'
              }
              opacity={hover === i ? 1 : 0.45}
            />
          ))}
          {ticks.map((n) => (
            <g key={n}>
              <text x="42" y={Y(n * tick) + 4} textAnchor="end">
                {n * 5}%
              </text>
              <line
                x1="50"
                x2="984"
                y1={Y(n * tick)}
                y2={Y(n * tick)}
                stroke={n === 0 ? 'var(--muted)' : 'var(--line)'}
                strokeDasharray={n ? '3 4' : 'none'}
              />
            </g>
          ))}
          {series.map((values, i) => (
            <g key={i}>
              {values.map((v, j) => {
                const width = view === 'both' ? 22 : Math.min(12, step / names.length - 4)
                const x = X(i) + (j - (values.length - 1) / 2) * (width + 3)
                const c =
                  view === 'both'
                    ? j
                      ? 'var(--amber)'
                      : v >= 0
                        ? 'var(--red)'
                        : 'var(--green)'
                    : colors[names[j]]
                return (
                  <g key={j}>
                    <rect
                      x={x - width / 2}
                      y={Math.min(Y(0), Y(v))}
                      width={width}
                      height={Math.abs(Y(v) - Y(0))}
                      fill={c}
                      rx="2.5"
                      opacity={j && view === 'both' ? 0.78 : 0.93}
                    />
                    {view === 'both' && j === 0 && (
                      <text
                        x={x}
                        y={v >= 0 ? Y(v) - 6 : Y(v) + 13}
                        textAnchor="middle"
                        style={{ fill: c, fontWeight: 600 }}
                      >
                        {signed(v)}
                      </text>
                    )}
                  </g>
                )
              })}
              <text x={X(i)} y="240" textAnchor="middle">
                {years[i]}
                {item.yearly[years[i]].phase === 'partial' ? '*' : ''}
              </text>
            </g>
          ))}
        </svg>
        {active && (
          <div
            className="et-tip"
            style={hover > 4 ? { right: 100 - X(hover) / 10 + '%' } : { left: X(hover) / 10 + '%' }}
          >
            <b>
              {active} · {phase[item.yearly[active].phase]}
            </b>
            <small>收益 / 最大回撤</small>
            {names.map((k) => {
              const a = d.items[k].yearly[active]
              return (
                <div key={k}>
                  <span>{short(k)}</span>
                  <b className={tone(a.net)}>{signed(a.net)}</b>
                  <b className="et-dd">{pct(a.mdd)}</b>
                </div>
              )
            })}
          </div>
        )}
      </div>
      <div className="et-caption">
        * 截至 {d.as_of}，残年只展示区间收益。
        <button onClick={() => toggle(!detail)}>
          {detail ? '显示收益 / 回撤 / 笔数' : '查看逐年夏普与费用'} ↔
        </button>
      </div>
      <div className="et-scroll">
        <table className="et-matrix">
          <thead>
            <tr>
              <th rowSpan={2}>年份 · 阶段</th>
              {names.map((k) => (
                <th className={k === focus ? 'et-focus' : ''} key={k} colSpan={detail ? 2 : 3}>
                  <button
                    onClick={() => {
                      set(k)
                      show('both')
                    }}
                  >
                    <i style={{ background: colors[k] }} />
                    {short(k)}
                  </button>
                </th>
              ))}
            </tr>
            <tr>
              {names.flatMap((k) =>
                (detail ? ['夏普', '费用 / 元'] : ['收益', '回撤', '笔数']).map((x, j) => (
                  <th key={k + j} className={j === 0 ? 'et-start' : ''}>
                    {x}
                  </th>
                )),
              )}
            </tr>
          </thead>
          <tbody>
            {years.map((y, i) => (
              <tr
                key={y}
                className={i === hover ? 'et-hl' : ''}
                onMouseEnter={() => select(i)}
                onMouseLeave={() => select(-1)}
              >
                <td>
                  <b>{y}</b>{' '}
                  <span className={'et-phase ' + item.yearly[y].phase}>{phase[item.yearly[y].phase]}</span>
                </td>
                {names.flatMap((k) => {
                  const q = d.items[k].yearly[y]
                  return detail
                    ? [
                        <td key={k} className="et-start">
                          {num(q.sharpe)}
                        </td>,
                        <td key={k + 'c'}>{num(q.cost_fen / 100)}</td>,
                      ]
                    : [
                        <td className={'et-start ' + tone(q.net)} key={k}>
                          {signed(q.net)}
                        </td>,
                        <td className="et-dd" key={k + 'd'}>
                          {pct(q.mdd)}
                        </td>,
                        <td key={k + 'n'}>{q.fills}</td>,
                      ]
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}

function Curves({ d, win }: { d: Board; win: WindowKey }) {
  const [keys, choose] = useState(d.strategies.slice(0, 5)),
    [at, move] = useState(-1)
  const data = useMemo(() => Object.fromEntries(d.strategies.map((k) => [k, curve(d, k, win)])), [d, win])
  const dates = data[keys[0]],
    n = dates.length
  const x = (i: number) => 65 + (914 * i) / (n - 1)
  const navs = keys.flatMap((k) => data[k].map((p) => p.nav))
  const max = Math.ceil(Math.max(...navs) / 10000),
    min = Math.floor(Math.min(...navs) / 10000)
  const depth = Math.max(
    0.01,
    Math.ceil(-Math.min(...keys.flatMap((k) => data[k].map((p) => p.dd))) * 100) / 100,
  )
  const y = (v: number, dd: boolean) =>
    dd ? 244 - (v / depth) * 83 : 195 - ((v / 10000 - min) * 174) / (max - min || 1)
  const active = dates[at]
  return (
    <section className="et-panel">
      <div className="et-bar">
        <h2>
          <Activity />
          账户净值与水下回撤
        </h2>
        <small>原始本金 {num(d.capital, 0)} 元 · 跨年连续持仓 · 选择 2–5 组</small>
      </div>
      <div className="et-key et-picker">
        {d.strategies.map((k) => {
          const on = keys.includes(k)
          return (
            <button
              key={k}
              aria-pressed={on}
              disabled={on ? keys.length <= 2 : keys.length >= 5}
              onClick={() => choose(on ? keys.filter((z) => z !== k) : [...keys, k])}
            >
              <i style={{ background: on ? colors[k] : 'var(--track)' }}>{on && <Check size={12} />}</i>
              {short(k)}
            </button>
          )
        })}
      </div>
      <div className="et-chart">
        <svg
          role="img"
          aria-label="交互净值回撤曲线"
          viewBox="0 0 1000 360"
          onMouseMove={(e) => move(locate(e, n, 65, 979))}
          onMouseLeave={() => move(-1)}
        >
          {[false, true].map((dd) => (
            <g key={String(dd)}>
              {Array.from({ length: dd ? 3 : 5 }, (_, i) => {
                const v = dd ? (-depth * i) / 2 || 0 : 10000 * (min + ((max - min) * i) / 4)
                return (
                  <g key={i}>
                    <line stroke="var(--line)" x1="65" x2="979" y1={y(v, dd)} y2={y(v, dd)} />
                    <text x="55" textAnchor="end" y={y(v, dd) + 4}>
                      {dd ? pct(v, 1) : num(v / 10000, 1) + '万'}
                    </text>
                  </g>
                )
              })}
              {keys.map((k) => (
                <polyline
                  key={k}
                  fill="none"
                  strokeWidth={dd ? 1.25 : 1.7}
                  stroke={colors[k]}
                  points={data[k]
                    .map((v, i) => x(i).toFixed(2) + ',' + y(dd ? v.dd : v.nav, dd).toFixed(2))
                    .join(' ')}
                />
              ))}
              {active &&
                keys.map((k) => (
                  <circle
                    key={k}
                    r="3.6"
                    cx={x(at)}
                    cy={y(dd ? data[k][at].dd : data[k][at].nav, dd)}
                    fill={colors[k]}
                  />
                ))}
            </g>
          ))}
          {Array.from({ length: 7 }, (_, j) => {
            const i = Math.round((j * (n - 1)) / 6)
            return (
              <text x={x(i)} textAnchor="middle" key={j} y="351">
                {dates[i].day.slice(0, 7)}
              </text>
            )
          })}
          {active && (
            <line x1={x(at)} x2={x(at)} y1="10" y2="328" stroke="var(--muted)" strokeDasharray="3 3" />
          )}
        </svg>
        {active && (
          <div
            className="et-tip"
            style={at > n / 2 ? { right: 101 - x(at) / 10 + '%' } : { left: x(at) / 10 + 1 + '%' }}
          >
            <b>{active.day}</b>
            <small>账户净值（元） / 回撤</small>
            {keys.map((k) => (
              <div key={k}>
                <span style={{ color: colors[k] }}>{short(k)}</span>
                <b>{num(data[k][at].nav)}</b>
                <b className="et-dd">{pct(data[k][at].dd)}</b>
              </div>
            ))}
          </div>
        )}
      </div>
      <small>净值沿用实际账户金额，走查窗不重置本金。回撤从所选窗口的期初资产开始计算。</small>
    </section>
  )
}

function Calc({ d, focus, set }: { d: Board; focus: string; set: (v: string) => void }) {
  const [amount, input] = useState(String(d.capital))
  const [units, edit] = useState<Record<string, number>>({})
  const item = d.items[focus],
    money = Number(amount)
  const valid = money > 0 && Number.isSafeInteger(Math.round(money * 100))
  const token = JSON.stringify([amount, focus, d.study, d.fee, d.region, units])
  const [reply, setReply] = useState<{ token: string; value?: ReturnType<typeof allocate> }>()
  useEffect(() => {
    if (!valid) return
    let live = true
    const timeout = setTimeout(
      () =>
        call<ReturnType<typeof allocate>>('allocation', {
          amount,
          units,
          focus,
          study: d.study,
          fee: d.fee,
          region: d.region,
          release: d.release_id,
        })
          .then((value) => {
            if (live) setReply({ token, value })
          })
          .catch(() => {
            if (live) setReply({ token })
          }),
      180,
    )
    return () => {
      live = false
      clearTimeout(timeout)
    }
  }, [token, d])
  const a = reply?.token === token ? reply.value : undefined
  return (
    <section className="et-panel">
      <div className="et-bar">
        <h2>
          <Calculator />
          配置与调仓试算
        </h2>
        <small>
          目标日 {item.signal}　收盘价 {d.as_of}
        </small>
      </div>
      <div className="et-tools">
        <label>
          模拟本金（元）
          <input
            type="number"
            aria-label="模拟本金"
            min="0"
            step="0.01"
            value={amount}
            onChange={(e) => input(e.target.value)}
          />
        </label>
        <label>
          配置方案
          <select aria-label="配置方案" value={focus} onChange={(e) => set(e.target.value)}>
            {d.strategies.map((k) => (
              <option key={k} value={k}>
                {labels[k]}
              </option>
            ))}
          </select>
        </label>
        <div>
          建仓后预计现金<b>{valid && a ? '¥ ' + num(a.cash / 100) : '—'}</b>
        </div>
        <div>
          建仓摩擦估算<b>{valid && a ? '¥ ' + num(a.fees / 100) : '—'}</b>
        </div>
        <button className="et-link" onClick={() => edit({})}>
          清空持有份额
        </button>
      </div>
      {!valid ? (
        <p className="et-dd">请输入有效正数本金</p>
      ) : !a ? (
        <p className="et-hint">{reply?.token === token ? '试算暂不可用' : '正在核算整手与费用…'}</p>
      ) : (
        <>
          <p className="et-hint">
            {item.band
              ? '首次按目标建仓。已有持仓时，单笔整手偏差 ≥ ' + num(item.band, 0) + ' 元才提示复核。'
              : '原版基准没有 1.7 万元调仓门槛，显示整手差额供复核。'}{' '}
            数量按每手 {d.lot} 份取整。
          </p>
          <div className="et-scroll">
            <table>
              <thead>
                <tr>
                  {[
                    '基金 / 代码',
                    '收盘价',
                    '目标权重',
                    '目标金额',
                    '目标份额',
                    '持有份额',
                    '差额（元）',
                    '人工核对',
                  ].map((t) => (
                    <th key={t}>{t}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {a.rows.map((q) => (
                  <tr key={q.id}>
                    <td>
                      {q.quote.name} <small>{q.id}</small>
                    </td>
                    <td>{num(q.quote.close, 3)}</td>
                    <td>{pct(q.w)}</td>
                    <td>{num(q.target / 100)}</td>
                    <td>{num(q.shares, 0)}</td>
                    <td>
                      <input
                        aria-label={q.id + '持有份额'}
                        type="number"
                        min="0"
                        step={d.lot}
                        value={units[q.id] ?? ''}
                        placeholder="0"
                        onChange={(e) => edit({ ...units, [q.id]: Math.max(0, Math.trunc(+e.target.value)) })}
                      />
                    </td>
                    <td>{num(q.diff / 100)}</td>
                    <td>
                      {!q.quote.tradable
                        ? '不可交易'
                        : q.current % d.lot
                          ? '复核零头'
                          : !q.delta
                            ? q.shares
                              ? '无偏差'
                              : '不足一手'
                            : q.skip
                              ? '未达门槛'
                              : (q.delta > 0 ? '增加 ' : '减少 ') + num(Math.abs(q.delta), 0) + ' 份'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <small>
            本金为含持仓总资产。预计现金按空仓建仓、扣除当档佣金及滑点后估算。录入持仓只核对整手差额，不代表可用卖款。实际成交和现金余额需人工复核。
          </small>
        </>
      )}
    </section>
  )
}

export default function EtfBoard({ offline, connect }: { offline: boolean; connect: () => void }) {
  const { session } = useDesk()
  const [study, switchStudy] = useState('stage3')
  const [region, setRegion] = useState('global'),
    [fee, setFee] = useState('base'),
    [win, windowKey] = useState<WindowKey>('walk')
  const [selection, set] = useState('B1_Smart'),
    [d, load] = useState<Board>(),
    [error, fail] = useState(''),
    [reload, retry] = useState(0)
  useEffect(() => {
    if (offline) return
    const abort = new AbortController()
    fail('')
    fetch(
      '/api/v3/etf-board?' + new URLSearchParams({ region, fee, study, release_id: session.first.run_id }),
      {
        signal: abort.signal,
      },
    )
      .then(async (res) => {
        if (!res.ok) throw Error()
        return (await res.json()) as Board
      })
      .then((x) => {
        if (!abort.signal.aborted) load(x)
      })
      .catch(() => {
        if (!abort.signal.aborted) fail('无法读取已校验的 ETF 快照，请检查本机服务。')
      })
    return () => abort.abort()
  }, [offline, region, fee, reload, study, session])
  if (offline || error)
    return (
      <section className="et-panel">
        <h2>ETF 实盘看板</h2>
        <p>{offline ? '本页只显示本机真实研究记录，离线样本模式未加载数据。' : error}</p>
        <button className="et-link" onClick={() => (offline ? connect() : retry(reload + 1))}>
          连接本地服务
        </button>
      </section>
    )
  if (!d) return <div role="status">正在读取 ETF 研究记录…</div>
  const focus = d.items[selection] ? selection : d.strategies[0],
    busy = d.region !== region || d.fee !== fee || d.study !== study
  const alt = d.fee !== 'base' || d.region !== 'global'
  return (
    <div className="et-page" data-study={d.study} aria-busy={busy}>
      <div className="et-bar et-head">
        <div>
          <h1>
            ETF 实盘看板 <span className="badge blue">模拟研究</span>
          </h1>
          <small>
            <CalendarDays size={14} /> 截至 {d.as_of}　·　本金 {num(d.capital, 0)} 元　·　
            {win === 'walk' ? d.walk.length : d.dates.length} 个交易日
          </small>
        </div>
        <Switch
          items={{
            walk: '走查窗  ' + d.walk[0].slice(0, 4) + '–' + d.walk.at(-1)?.slice(0, 4),
            all: '全周期  ' + d.dates[0].slice(0, 4) + '–' + d.as_of.slice(0, 4),
          }}
          value={win}
          set={(v) => windowKey(v as WindowKey)}
        />
      </div>
      <div className="et-bar et-filters">
        <Switch
          value={study}
          items={{ stage3: '三档风控', stage25: '原配置对照' }}
          set={(v) => {
            switchStudy(v)
            set('B1_Smart')
          }}
        />
        <div>
          <Layers size={16} />
          压力对照
        </div>
        <Switch value={region} items={tabs} set={setRegion} />
        <Switch value={fee} items={fees} set={setFee} />
        <a
          href="#etf"
          onClick={(e) => {
            e.preventDefault()
            document.querySelector('.et-tools')?.closest('section')?.scrollIntoView({ behavior: 'smooth' })
          }}
        >
          <Calculator size={15} />
          配置试算
        </a>
      </div>
      {alt && (
        <small className="et-dd">
          压力场景只做敏感性对照，统计徽章始终采用含跨境、保守费率的正式走查结论。
        </small>
      )}
      {d.gear && (
        <div className="gear-strip">
          <div>
            <b>三档目标 · {d.gear.day}</b>
            <small>季末计划，非当前持仓</small>
          </div>
          <div>
            <div className="gear-track">
              {d.gear.allocation.map((v, i) => (
                <i
                  key={i}
                  style={{ width: pct(v, 5), background: colors[['B0', 'B1_Smart', 'Bull_Offense'][i]] }}
                />
              ))}
            </div>
            <div className="gear-weights">
              {d.gear.allocation.map((v, i) => (
                <span key={i}>
                  {['防守', '均衡', '进攻'][i]} {pct(v, 1)}
                </span>
              ))}
            </div>
          </div>
          <div>
            <small>当时市场宽度</small>
            <b>{d.gear.ready ? pct(d.gear.W) : '数据不足'}</b>
          </div>
          <div>
            <small>均衡组合 60 日波动</small>
            <b>{pct(d.gear.vol)}</b>
          </div>
        </div>
      )}
      <div className="et-cards">
        {d.strategies.map((k) => {
          const a = d.items[k],
            m = a.stats[win]
          return (
            <button
              key={k}
              aria-pressed={k === focus}
              style={{ '--series': colors[k] } as React.CSSProperties}
              onClick={() => set(k)}
            >
              <div>
                <b>{labels[k]}</b>
                <span className={'et-status ' + (a.gate ? 'is-candidate' : '')}>
                  {a.gate ? (a.gate.pass ? '通过快筛' : '研究候选') : '基准'}
                </span>
              </div>
              <div>
                <strong className={tone(m.cagr)}>{signed(m.cagr)}</strong>
                <Spark values={curve(d, k, win).map((v) => v.nav)} color={colors[k]} />
              </div>
              <small>扣费后年化</small>
              <div>
                <small>
                  最大回撤 <b className="et-dd">{pct(m.mdd)}</b>
                </small>
                <small>夏普 {num(m.sharpe)}</small>
              </div>
            </button>
          )
        })}
      </div>
      {d.study === 'stage3' && (
        <small>
          三档切换 Regime_3Gear · 牛市进攻 Bull_Offense ·
          固定混合为均衡与进攻各半。同权益预算匹配季度目标，实际仓位会因整手和调仓门槛偏离。B1_Smart
          沿用上轮研究候选状态。
        </small>
      )}
      <Matrix key={'m' + d.run} d={d} focus={focus} set={set} />
      <Curves key={'c' + d.run} d={d} win={win} />
      <Calc d={d} focus={focus} set={set} />
      <details className="et-panel">
        <summary>
          <ShieldCheck size={18} />
          统计裁决与上轮快照 <ChevronDown size={16} />
        </summary>
        <p className="et-hint">
          正式走查窗 · 含跨境 · 保守费率。{Object.keys(d.tests).length} 项同时做 Holm 校正，p ≤ 0.05
          且通过所有预注册门槛才能过筛。
        </p>
        <div className="et-scroll">
          <table>
            <thead>
              <tr>
                <th>主检验</th>
                <th>年化差</th>
                <th>回撤差</th>
                <th>Holm p</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(d.tests).map(([k, z]) => (
                <tr key={k}>
                  <td>{k.includes(' vs ') ? k.replace(' vs ', ' 对 ') : k.replace(/_([^_]*)$/, ' 对 $1')}</td>
                  <td>{signed(z.cagr_gap)}</td>
                  <td>{signed(z.mdd_gap)}</td>
                  <td>{num(z.holm, 4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="et-hint">上轮快照 {d.previous} · 原始含跨境配置 · 当前费率与时间窗</p>
        <div className="et-scroll">
          <table>
            <thead>
              <tr>
                <th>上轮方案</th>
                <th>年化</th>
                <th>最大回撤</th>
                <th>成交</th>
                <th>佣金与滑点</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(d.prior_stats).map(([k, z]) => (
                <tr key={k}>
                  <td>{short(k)}</td>
                  <td>{signed(z[win].cagr)}</td>
                  <td>{pct(z[win].mdd)}</td>
                  <td>{z[win].fills}</td>
                  <td>¥ {num(z[win].cost_total)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
      <div className="et-foot">
        <CircleAlert size={17} />
        <div>
          <b>估值与风险说明</b>
          <p>
            持仓缺价日沿用上次估值且不交易。
            {d.missing.length ? d.missing.map((x) => x.join(' ')).join('、') : '此场景没有持仓缺价。'}
          </p>
          <p>
            历史跨境溢价缺少完整数据。快筛批次 {d.run} · 勾稽误差 {d.ledger_error_fen}{' '}
            分。历史模拟不保证未来表现，不构成投资建议。
          </p>
        </div>
      </div>
    </div>
  )
}
