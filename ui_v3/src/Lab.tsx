import { Security } from './personal'
import { useEffect, useState } from 'react'
import { ChartNoAxesCombined, History, ListChecks, ChevronRight, ChevronLeft } from 'lucide-react'
import { colors, disabledText, eligible, inactive, names, routes, type S, type Route } from './api'
import { Controls, Pending, Seg, TermTooltip as Term, num, pct, tone, useData, useDesk } from './ui'
import { Chart } from './Chart'

export function Slot({ c }: { c: S['Comparison'] }) {
  const ok = eligible(c)
  return (
    <section className="panel slot">
      <div className="between">
        <h2>
          <i className="dot" style={{ color: colors[c.route] }} />
          {c.route} · {names[c.route]}
        </h2>
        <span className="badge neutral">{ok ? '已回放' : inactive(c.state) ? '停用' : '未参评'}</span>
      </div>
      {ok ? (
        <>
          <strong className={tone(c.net)}>{pct(c.net)}</strong> <Term termKey="net">净收益</Term>
          <div className="between muted wrap">
            <span>
              <Term termKey="drawdown">回撤</Term> {pct(c.drawdown)}
            </span>
            <span>
              <Term termKey="turnover">换手</Term> {pct(c.turnover)}
            </span>
          </div>
        </>
      ) : (
        <p className="amber">
          {inactive(c.state)
            ? c.route === 'D' || c.state === 'missing_industry'
              ? disabledText
              : '停用 / 未参评'
            : '本组合无可用回放'}
        </p>
      )}
    </section>
  )
}
const metrics = { nav: '净值', drawdown: '回撤', turnover: '换手率', exposure: '持仓暴露' }
type Metric = keyof typeof metrics
function Curves({ rows }: { rows: S['Comparison'][] }) {
  const [metric, set] = useState<Metric>('nav')
  const [hidden, toggle] = useState<Route[]>([])
  const active = rows.filter(eligible)
  const dates = Array.from(new Set(active.flatMap((c) => c.curve.map((p) => p.date)))).sort()
  const lines = active
    .filter((c) => !hidden.includes(c.route))
    .map((c) => {
      const points = new Map(c.curve.map((p) => [p.date, p[metric]]))
      return { route: c.route, values: dates.map((date) => points.get(date) ?? null) }
    })
  return (
    <section className="panel block-panel">
      <div className="between wrap">
        <h2>
          <ChartNoAxesCombined />
          路线对比
        </h2>
        <Seg
          items={Object.keys(metrics) as Metric[]}
          value={metric}
          set={set}
          label={(m) => <Term termKey={m}>{metrics[m]}</Term>}
        />
      </div>
      <div className="row wrap">
        {active.map((c) => (
          <button
            className="legend row"
            aria-pressed={!hidden.includes(c.route)}
            key={c.route}
            onClick={() =>
              toggle(hidden.includes(c.route) ? hidden.filter((r) => r !== c.route) : [...hidden, c.route])
            }
          >
            <i className="dot" style={{ color: colors[c.route] }} />
            {c.route} {names[c.route]}
          </button>
        ))}
      </div>
      <Chart dates={dates} lines={lines} format={metric === 'nav' ? (v) => num(v, 0) : (v) => pct(v)} />
      <p className="note muted">
        仅展示可参评路线。收盘净值按元计，报告期末另计预估退出费用。小样仅用于检查流程。
      </p>
    </section>
  )
}
const explain: Record<string, string> = {
  buy: '买入',
  sell: '卖出',
  filled: '成交',
  cash_lot_or_capacity: '资金、整手或容量限制',
  slots: '持股数限制',
  limit_up: '涨停',
  limit_down: '跌停',
  gap: '跳空',
  halt_or_missing: '停牌或缺行情',
  enter: '入选',
  expiry: '到期',
  backup: '候补',
  take: '止盈',
  expectancy: '预期变化',
  risk: '风险控制',
  buffer: '缓冲带',
  weak: '转弱',
  stop: '止损',
}
const limit = 10
function Replay({ c }: { c: S['Comparison'] }) {
  const { session, capital, policy } = useDesk()
  const [page, go] = useState(0),
    [status, filter] = useState(''),
    [side, direction] = useState('')
  const [data, set] = useState<{ rows: S['Trade'][]; total: number }>()
  const [error, fail] = useState(''),
    [revision, retry] = useState(0)
  const all = Boolean(status || side)
  const remotePage = all ? 0 : page
  useEffect(() => {
    let live = true
    async function load() {
      fail('')
      set(undefined)
      const get = async (offset: number, size: number) => {
        const d = await session.get<S['Lab']>('lab', { capital, execution: policy, offset, limit: size })
        const row = d.comparisons.find((r) => r.route === c.route)
        if (!row || row.total_orders !== c.total_orders) throw Error('回放记录不一致')
        return row.replay
      }
      if (!all) {
        const rows = remotePage === 0 ? c.replay : await get(remotePage * limit, limit)
        if (live) set({ rows, total: c.total_orders })
        return
      }
      // 3.0.0 only supports offset/limit. Fetch in bounded pages before filtering.
      const rows: S['Trade'][] = []
      for (let start = 0; live && start < c.total_orders; start += 500) rows.push(...(await get(start, 500)))
      if (live) set({ rows, total: rows.length })
    }
    load().catch((e) => {
      if (live) fail(e.message)
    })
    return () => {
      live = false
    }
  }, [session, c, capital, policy, all, remotePage, revision])
  const filtered =
    data?.rows.filter(
      (t) => (!side || t.side === side) && (!status || (status === 'filled') === (t.status === 'filled')),
    ) ?? []
  const rows = all ? filtered.slice(page * limit, (page + 1) * limit) : filtered
  const total = all ? filtered.length : (data?.total ?? 0)
  const pages = Math.max(1, Math.ceil(total / limit))
  return (
    <section className="panel block-panel">
      <div className="between wrap">
        <h2>
          <History />
          成交回放 · {c.route}
        </h2>
        <div className="row">
          <select
            aria-label="状态"
            value={status}
            onChange={(e) => {
              go(0)
              filter(e.target.value)
            }}
          >
            <option value="">全部状态</option>
            <option value="filled">成交</option>
            <option value="rejected">拒单</option>
          </select>
          <select
            aria-label="方向"
            value={side}
            onChange={(e) => {
              go(0)
              direction(e.target.value)
            }}
          >
            <option value="">全部方向</option>
            <option value="buy">买入</option>
            <option value="sell">卖出</option>
          </select>
        </div>
      </div>
      {!data ? (
        <Pending error={error} retry={() => retry((v) => v + 1)} />
      ) : rows.length ? (
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {['日期', '代码', '方向', '状态', '原因', '股数', '价格', '佣金', '过户费', '印花税'].map((h) => (
                  <th key={h}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((t, i) => (
                <tr key={i}>
                  <td>{t.date}</td>
                  <td>
                    <Security symbol={t.symbol} />
                  </td>
                  <td>{explain[t.side] ?? t.side}</td>
                  <td className={t.status === 'filled' ? 'green' : 'amber'} title={t.status}>
                    {t.status === 'filled' ? '成交' : '拒单 · ' + (explain[t.status] ?? t.status)}
                  </td>
                  <td title={t.reason}>{explain[t.reason] ?? t.reason}</td>
                  <td>{num(t.shares, 0)}</td>
                  <td>{num(t.price)}</td>
                  <td>{num(t.commission)}</td>
                  <td>{num(t.transfer)}</td>
                  <td>{num(t.stamp)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="empty">没有匹配的记录</div>
      )}
      <div className="row justify-end muted">
        共 {total} 条
        <button className="icon" title="上一页" disabled={!data || page === 0} onClick={() => go(page - 1)}>
          <ChevronLeft size={16} />
        </button>
        {page + 1} / {pages}
        <button className="icon" title="下一页" disabled={!data || page + 1 >= pages} onClick={() => go(page + 1)}>
          <ChevronRight size={16} />
        </button>
      </div>
    </section>
  )
}
function ArchiveYears() {
  const { session, capital, policy } = useDesk()
  type Paper = Record<string, Record<string, { net: number; mdd: number; end: string }>>
  const [value, set] = useState<{ key: string; data?: Paper }>()
  const key = [session.first.run_id, capital, policy].join('/')
  useEffect(() => {
    const ac = new AbortController()
    const args = new URLSearchParams({ run_id: session.first.run_id, execution: policy, capital: String(capital) })
    fetch('/api/v3/release/lab-years?' + args, { signal: ac.signal })
      .then(async (r) => {
        if (!r.ok) throw Error()
        const d = await r.json()
        if (d.run_id !== session.first.run_id) throw Error()
        if (!ac.signal.aborted) set({ key, data: d.years })
      })
      .catch(() => {
        if (!ac.signal.aborted) set({ key })
      })
    return () => ac.abort()
  }, [session, capital, policy, key])
  if (value?.key !== key || !value?.data) return <p>{value?.key === key ? '年度账本未就绪' : '读取逐年账本…'}</p>
  const years = value.data
  return (
    <section className="panel block-panel archive-years">
      <h2>历史研究归档 · 逐年收益 / 最大回撤</h2>
      <p className="note muted">旧账本收盘净值，回撤每年重置。B 独立选股已封存，以下结果不参与推荐。</p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>年份</th>
              {routes.map((r) => (
                <th key={r}>路线 {r}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {Object.keys(years.A).map((y) => (
              <tr key={y}>
                <td>{y === session.first.as_of.slice(0, 4) ? '截至 ' + session.first.as_of : y}</td>
                {routes.map((r) => {
                  const x = years[r][y]
                  return (
                    <td key={r}>
                      {x ? (
                        <>
                          <span className={tone(x.net)}>{pct(x.net)}</span> /{' '}
                          <span className="amber">{pct(x.mdd)}</span>
                        </>
                      ) : (
                        '—'
                      )}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}
export default function Lab() {
  const { capital, policy, route, setRoute } = useDesk()
  const query = useData<S['Lab']>('lab', { capital, execution: policy, offset: 0, limit })
  const rows = routes.map(
    (r) =>
      query.data?.comparisons.find((c) => c.route === r) ?? {
        route: r,
        state: 'absent',
        net: null,
        turnover: null,
        drawdown: null,
        curve: [],
        papers: [],
        total_orders: 0,
        replay: [],
      },
  )
  const c = rows.find((v) => v.route === route)!
  return (
    <>
      <div className="between wrap">
        <span className="muted">实验 5 · 同资金、同规则对比</span>
        <Controls lab />
      </div>
      {!query.data ? (
        <Pending {...query} />
      ) : (
        <>
          <div className="slots">
            {rows.map((row) => (
              <Slot c={row} key={row.route} />
            ))}
          </div>
          {query.data.dataset === 'full' && <ArchiveYears />}
          <Curves rows={rows} />
          <section className="panel block-panel">
            <div className="between wrap">
              <h2>
                <ListChecks />
                考卷体检与回放
              </h2>
              <div className="row">
                路线
                <Seg items={routes} value={route} set={setRoute} />
              </div>
            </div>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>考卷</th>
                    <th>评卷状态</th>
                    <th>得分 / 100</th>
                    <th className="words">未通过项</th>
                  </tr>
                </thead>
                <tbody>
                  {['A', 'B', 'C', 'D', 'E'].map((k) => {
                    const p = c.papers.find((x) => x.paper === k)
                    return (
                      <tr key={k}>
                        <td>{k} 卷</td>
                        <td>
                          {
                            {
                              graded: '已评卷',
                              diagnostic: '压力诊断',
                              missing: '样本缺失',
                              unavailable: '停用',
                            }[p?.status ?? 'missing']
                          }
                        </td>
                        <td>{eligible(c) ? num(p?.score) : '—'}</td>
                        <td className="words">{p?.failures.join('、') || '—'}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </section>
          <Replay key={route + policy + capital} c={c} />
        </>
      )}
    </>
  )
}
