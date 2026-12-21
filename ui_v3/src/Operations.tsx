import { useState, useEffect } from 'react'
import { ShieldCheck, ArrowRightLeft, Wallet, ArrowUpRight, Plus, CheckCircle2 } from 'lucide-react'
import { gears, Warning, Fuse, SwitchDialog, MarketCheck } from './Guardrails'
import type { Quotes } from './ops'
import { num, pct } from './ui'
import { Watchlist } from './Account'
import Ledger from './Ledger'
import RecordEditor from './RecordEditor'
import { call, money, quote, sign, direction, kind, type Change, type Desk, type Job, type Save } from './ops'
import './operations.css'
import { PinCard, dragCard } from './Chat'
import { Copilot, PoolSwitch } from './Copilot'

export function Deviations({ rows, band = true }: { rows: Change[]; band?: boolean }) {
  return (
    <div className="scroll">
      <table>
        <thead>
          <tr>
            {[
              '资产 · ETF',
              '收盘价',
              '当前份额',
              '目标权重',
              '整手偏差金额',
              band ? '距 1.7 万元' : '门槛',
              '复核原因',
            ].map((x) => (
              <th key={x}>{x}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((x) => (
            <tr key={x.symbol}>
              <td>
                {x.name} <small>{x.symbol}</small>
              </td>
              <td>{quote(x.price)}</td>
              <td>{num(x.held, 0)}</td>
              <td>{pct(x.weight)}</td>
              <td>
                {!x.price ? (
                  '—'
                ) : (
                  <>
                    <span className={x.delta > 0 ? 'blue' : 'muted'}>
                      {x.delta > 0 ? '低配 ' : x.delta < 0 ? '超配 ' : ''}
                    </span>
                    {money(x.amount)}
                  </>
                )}
              </td>
              <td>
                {band && x.price ? (
                  <div className="distance">
                    <progress max="100" value={x.progress} />
                    {money(x.remaining)}
                  </div>
                ) : (
                  '—'
                )}
              </td>
              <td>{x.reason}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function fund(o: { symbol: string; name: string }, extra = {}) {
  return { kind: 'fund', symbol: o.symbol, label: o.symbol + ' ' + o.name, ...extra }
}
function Ticket({ o, save, disabled }: { o: Job; save: Save; disabled: boolean }) {
  const [open, toggle] = useState(false)
  return (
    <section className="ticket" {...dragCard(fund(o))}>
      <PinCard chip={fund(o)} />
      <div className="bar">
        <b className={o.side === 'buy' ? 'gain' : 'loss'}>
          T+{o.lag} · {direction(o.side)} {num(o.shares, 0)} 份
        </b>
        <strong>
          {o.name} <small>{o.symbol}</small>
        </strong>
        <span>
          参考 ¥{quote(o.low)} – {quote(o.high)}
        </span>
        <span>
          约 ¥{money(o.amount)}　佣金 ¥{money(o.fee)}　滑点 ¥{money(o.slippage)}
        </span>
        <button className="soft" disabled={disabled || o.guard?.blocked} onClick={() => toggle(!open)}>
          {open ? '收起' : '核对成交'}
        </button>
      </div>
      <Fuse order={o} />
      {o.affordable < o.shares && (
        <p className="amber">原有现金预计仅可覆盖 {o.affordable} 份。仍需核对已到账卖款，禁止垫资。</p>
      )}
      {open && !o.guard?.blocked && (
        <form
          className="bar"
          onSubmit={async (e) => {
            e.preventDefault()
            const f = new FormData(e.currentTarget)
            if (
              await save({
                op: 'complete',
                symbol: o.symbol,
                date: f.get('date'),
                price: f.get('price'),
                shares: f.get('shares'),
                fee: f.get('fee'),
              })
            )
              toggle(false)
          }}
        >
          <label>
            实际成交日
            <input required name="date" type="date" min={o.signal} />
          </label>
          <label>
            实际成交价
            <input required name="price" type="number" min=".001" step=".001" />
          </label>
          <label>
            实际份额
            <input required name="shares" type="number" defaultValue={o.shares} min={1} max={o.shares} />
          </label>
          <label>
            实际佣金
            <input required name="fee" type="number" min="0" step=".01" />
          </label>
          <label>
            <input required type="checkbox" /> 已完成执行，已核对交易日
          </label>
          <button className="primary">仅记账</button>
        </form>
      )}
    </section>
  )
}

function Actions({
  d,
  save,
  shift,
  refresh,
  busy,
  changePool,
}: {
  changePool: (value: boolean) => void
  d: Desk
  save: Save
  shift: (k: string) => void
  refresh: () => void
  busy: boolean
}) {
  const { book: b, plan: p } = d
  const [cash, set] = useState('5000')
  const [preview, show] = useState<Desk['plan']>()
  const [error, fail] = useState('')
  const active = p.orders.length > 0
  const today = {
    kind: 'today',
    rev: b.rev,
    demo: d.demo,
    label: b.strategy + ' · ' + p.as_of,
    concentrate: p.comparison?.enabled,
  }
  const stocks = p.holds.filter((x) => !x.etf)
  const [pending, wait] = useState(false)
  async function previewCash(concentrate = true) {
    wait(true)
    show(undefined)
    try {
      const data = await call<Desk>(
        'account?mirrors=false&demo=' +
          d.demo +
          '&deposit=' +
          encodeURIComponent(cash) +
          '&concentrate=' +
          concentrate,
      )
      if (data.book.rev !== b.rev || data.release !== d.release) throw Error('账本或行情已变更，请刷新')
      show(data.plan)
      fail('')
    } catch (e) {
      fail(String(e))
      show(undefined)
    } finally {
      wait(false)
    }
  }
  return (
    <>
      <section {...dragCard(today)} className={'op-card hero ' + (active ? 'focus' : '')}>
        <div className="hero-icon">{active ? <ArrowRightLeft /> : <ShieldCheck />}</div>
        <div>
          <div className="eyebrow">{gears[b.strategy]}</div>
          <h2>
            {!b.events.length
              ? '先录入期初余额'
              : active
                ? '有 ' + p.orders.length + ' 项待人工核对'
                : p.nav == null || p.reason.includes('暂停')
                  ? '请先核对行情'
                  : '今日无需操作'}
          </h2>
          <p>{p.reason}</p>
          <div className="cycle">
            <span>
              本期目标生效日 <b>{p.signal}</b>
            </span>
            <span>
              最新行情日 <b>{d.quotes.observed?.slice(0, 10) ?? p.as_of}</b>
            </span>
            <span>
              下次季末复核日 <b>{p.quarter}</b> · 约 {p.days_to_review} 天
            </span>
          </div>
          <small>持仓估值基于 {p.as_of} 收盘。复核日按自然季末工作日预计，以实际交易日为准。</small>
        </div>
        <div className="hero-end">
          <PinCard chip={today} />
          {b.events.length ? (
            <>
              <span>ETF 账户资产</span>
              <strong>¥ {money(p.etf_nav)}</strong>
              <a href="#ledger">核对我的实盘 ↗</a>
            </>
          ) : (
            <a href="#ledger" className="primary">
              录入现金与持仓
            </a>
          )}
        </div>
      </section>
      <Warning data={d.warning} shift={shift} current={b.strategy} />
      <MarketCheck quotes={d.quotes} refresh={refresh} busy={busy} />
      {active && (
        <section className="op-card">
          <h2>分步执行清单</h2>
          <PoolSwitch info={p.comparison} onChange={changePool} />
          <p>
            先卖后买。参考区间为定量参考价上下 10 bp，非盘口报价。仅在券商已成交后记录，部分成交不自动追单。
          </p>
          {p.orders.map((o) => (
            <Ticket
              key={o.symbol}
              o={o}
              save={save}
              disabled={o.side === 'buy' && p.orders.some((j) => j.side === 'sell')}
            />
          ))}
          <button
            className="soft"
            onClick={() => confirm('结束剩余计划？不会产生成交。') && void save({ op: 'cancel' })}
          >
            结束本次计划
          </button>
        </section>
      )}
      <div className="op-grid">
        <section className="op-card" id="topup">
          <h2>
            <Plus /> 用新增资金补低配
          </h2>
          <p>不卖出，仅用本次入金。小额补仓豁免常规门槛，请关注最低佣金。</p>
          <div className="bar">
            <input
              aria-label="新增资金"
              disabled={pending}
              type="number"
              value={cash}
              onChange={(e) => {
                set(e.target.value)
                show(undefined)
              }}
            />
            {[5000, 20000].map((v) => (
              <button
                className="soft"
                key={v}
                disabled={pending}
                onClick={() => {
                  set(String(v))
                  show(undefined)
                }}
              >
                {num(v, 0)}
              </button>
            ))}
            <button
              disabled={pending || !!b.pending?.length || !(+cash > 0)}
              className="primary"
              onClick={() => previewCash()}
            >
              预览补仓
            </button>
          </div>
          {error && <p role="alert">{error}</p>}
          {preview && (
            <>
              <p>
                {preview.orders.length
                  ? '下列数量按参考价估算，仅供核对。'
                  : '本次不足以补齐一手，保留现金。'}
              </p>
              <PoolSwitch info={preview.comparison} onChange={(v) => void previewCash(v)} />
              {preview.orders.map((o) => (
                <div
                  className="bar"
                  key={o.symbol}
                  {...dragCard(
                    fund(o, { deposit: cash, concentrate: preview.comparison?.enabled, rev: b.rev }),
                  )}
                >
                  <PinCard
                    chip={fund(o, { deposit: cash, concentrate: preview.comparison?.enabled, rev: b.rev })}
                  />
                  <b>
                    {o.name} · {o.symbol}
                  </b>{' '}
                  {o.shares} 份　¥ {money(o.amount)}　佣金 {money(o.fee)}
                  <Fuse order={o} />
                </div>
              ))}
              <button
                className="primary"
                disabled={busy || pending}
                onClick={() =>
                  void save({ op: 'deposit', amount: cash, concentrate: preview.comparison?.enabled })
                }
              >
                确认资金已到账并保存计划
              </button>
            </>
          )}
        </section>
        <section className="op-card">
          <h2>
            <CheckCircle2 /> 复核节奏
          </h2>
          <div className="op-metrics">
            <div>
              最大整手偏差<b>¥ {money(p.maximum)}</b>
            </div>
            <div>
              距预计复核日<b>{p.days_to_review} 天</b>
            </div>
          </div>
          <p>
            自今天计至 {p.quarter}。
            {p.band ? '季末交易日复核，首次建仓除外。' : 'B0 在新季度首个交易日复核，不设小额门槛。'}
          </p>
        </section>
      </div>
      <section className="op-card">
        <div className="bar">
          <h2>逐只 ETF 偏差</h2>
          <small>整手后比较，不卖出个人股票</small>
        </div>
        {p.band && (
          <>
            <p>每个资产桶展示最大单笔偏差，按单只 ETF 判断门槛，不合并小额订单。</p>
            <div className="op-metrics">
              {p.buckets.map((x) => (
                <div key={x.name}>
                  {x.name} · {x.symbol}
                  <b>¥ {money(x.amount)}</b>
                  <progress aria-label={x.name} value={x.progress} max={100} />
                  <small>还差 {money(x.remaining)} 元</small>
                </div>
              ))}
            </div>
          </>
        )}
        <Deviations rows={p.changes} band={p.band} />
      </section>
      {stocks.length > 0 && (
        <section className="op-card">
          <h2>个人股票核对 · 不纳入 ETF 预算</h2>
          {stocks.map((h) => (
            <p key={h.symbol}>
              {h.symbol} {h.name}　{h.shares} 股　市值 ¥ {money(h.market)}
            </p>
          ))}
        </section>
      )}
    </>
  )
}

function Mirrors({ d }: { d: Desk }) {
  const m = d.mirrors,
    [idx, set] = useState(-1)
  const current = m.series[idx] ?? m.series.at(-1)
  return (
    <>
      <section className="op-card">
        <div className="bar">
          <h2>纪律对照 · 同期资金</h2>
          {current && (
            <select aria-label="对照日期" value={current.day} onChange={(e) => set(e.target.selectedIndex)}>
              {m.series.map((x) => (
                <option key={x.day}>{x.day}</option>
              ))}
            </select>
          )}
        </div>
        {m.warning && <p className="amber">{m.warning}</p>}
        {current && (
          <>
            <div className="op-metrics">
              {['我的实际账户', '严守 B1_Smart', '首次建仓后不动'].map((x, i) => (
                <div key={x}>
                  {x}
                  <b>¥ {money(current.nav[i])}</b>
                  <strong className={sign(current.returns[i])}>{pct(current.returns[i])}</strong>
                </div>
              ))}
            </div>
            <p>
              自 {m.series[0].day}{' '}
              收盘起，同本金、同日净出入金，收益按资金流调整。买完不动账户后续入金保留现金。实际账仅依据手工或交割单，分红、拆分需手工核对。
            </p>
          </>
        )}
      </section>
      {m.difference != null && (
        <section className="op-card">
          <h2>损耗账单 · 截至 {m.series.at(-1)?.day}</h2>
          <div className="op-metrics">
            {Object.entries({
              净出入金: m.flows,
              资产变动扣除出入金: m.change,
              实付佣金及税费: m.fee,
              开盘滑点估计: m.slip,
              闲置现金拖累估计: m.drag,
              配置与操作残差: m.residual,
              实际减纪律账户: m.difference,
            }).map(([k, v]) => (
              <div key={k}>
                {k}
                <b className={k.includes('实际') ? sign(v) : ''}>{money(v)}</b>
              </div>
            ))}
          </div>
          <p>
            正滑点和正拖累代表损耗。按成交与开盘差价、相对影子多留现金乘其投资部分日收益估计。未报费用{' '}
            {m.missing} 笔，缺开盘价 {m.unknown} 笔，未计入估计。残差含配置、影子费用、人工核对{' '}
            {m.corrections} 次及缺失项，不能单独归因选股。
          </p>
        </section>
      )}
      <div className="op-grid">
        {[d.risk.episodes, d.risk.shocks].map((rows, i) => (
          <section className="op-card" key={i}>
            <h2>{i ? '当前持仓冲击测试' : '历史回撤折算 · ' + d.book.strategy}</h2>
            <p>
              {i
                ? '按持仓市值线性冲击，缺 IOPV 不估算。'
                : '将该方案区间最大回撤作用于当前总资产，不代表损失上限。'}
            </p>
            {rows.map((x) => (
              <div key={x.label} className="risk-line">
                <span>{x.label}</span>
                <small>{x.mdd != null && pct(x.mdd)}</small>
                <b className={sign(x.loss)}>{money(x.loss)} 元</b>
              </div>
            ))}
          </section>
        ))}
      </div>
    </>
  )
}

function Personal({ d, save }: { d: Desk; save: Save }) {
  const [tab, change] = useState('我的实盘')
  return (
    <>
      <div className="bar">
        {['我的实盘', '自选观察池', '历史模型模拟账本'].map((v) => (
          <button className={tab === v ? 'primary' : 'soft'} key={v} onClick={() => change(v)}>
            {v}
          </button>
        ))}
      </div>
      {tab === '自选观察池' ? (
        <Watchlist />
      ) : tab !== '我的实盘' ? (
        <Ledger />
      ) : (
        <>
          <section className="op-card">
            <h2>
              <Wallet /> 本机账户
            </h2>
            <div className="op-metrics">
              <div>
                总资产（元）<b>{money(d.plan.nav)}</b>
              </div>
              <div>
                可用现金<b>{money(d.book.cash)}</b>
              </div>
              <div>
                持仓数量<b>{d.plan.holds.length} 只</b>
              </div>
            </div>
            {d.plan.holds.length > 0 && (
              <div className="scroll">
                <table>
                  <thead>
                    <tr>
                      {['证券', '份额', '成本', '快照价', '市值', '浮盈亏'].map((k) => (
                        <th key={k}>{k}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {d.plan.holds.map((h) => (
                      <tr key={h.symbol} {...(h.etf ? dragCard(fund(h, { rev: d.book.rev })) : {})}>
                        <td>
                          {h.name} <small>{h.symbol}</small>{' '}
                          {h.etf && <PinCard chip={fund(h, { rev: d.book.rev })} />}
                        </td>
                        <td>{num(h.shares, 0)}</td>
                        <td>{quote(h.price)}</td>
                        <td>{quote(h.mark)}</td>
                        <td>{money(h.market)}</td>
                        <td className={sign(h.pnl)}>{money(h.pnl)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <RecordEditor d={d} save={save} />
          </section>
          <Mirrors d={d} />
          <details className="op-card">
            <summary>账户流水 · {d.book.events.length} 条</summary>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    {['日期', '事件', '代码', '份数', '价格', '金额', '佣金', '余额'].map((k) => (
                      <th key={k}>{k}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {[...d.book.events].reverse().map((e, i) => (
                    <tr key={i}>
                      <td>{e.day}</td>
                      <td>{e.side ? direction(e.side) : kind[e.kind]}</td>
                      <td>{e.symbol}</td>
                      <td>{e.shares}</td>
                      <td>{quote(e.price)}</td>
                      <td>{money(e.amount)}</td>
                      <td>{money(e.fee_known ? e.fee : null)}</td>
                      <td>{money(e.cash)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </>
      )}
    </>
  )
}

export default function Operations({ ledger, release }: { ledger: boolean; release: string }) {
  const [next, shift] = useState('')
  const [demo, setDemo] = useState(sessionStorage.getItem('v41.demo') === 'yes')
  const [d, set] = useState<Desk>(),
    [err, fail] = useState(''),
    [busy, lock] = useState(false)
  const [pool, changePool] = useState(true)
  const endpoint = (demo: boolean) => 'account?demo=' + demo + '&mirrors=' + ledger + '&concentrate=' + pool
  function check(a: Desk) {
    if (a.release !== release) throw Error('发布已变化，请刷新')
    set(a)
  }
  useEffect(() => {
    let active = true
    call<Desk>(endpoint(demo))
      .then((a) => {
        if (active) check(a)
      })
      .catch((e) => {
        if (active) fail(String(e))
      })
    return () => {
      active = false
    }
  }, [demo, release, ledger, pool])
  function switchBook(v: boolean) {
    sessionStorage.setItem('v41.demo', v ? 'yes' : 'no')
    setDemo(v)
  }
  async function refresh(manual = true) {
    if (busy) return
    lock(true)
    fail('')
    try {
      const q = manual ? await call<Quotes>('refresh', {}) : undefined
      const data = await call<Desk>(endpoint(demo))
      data.quotes.limited = q?.limited
      shift('')
      check(data)
    } catch (e) {
      fail(String(e))
    } finally {
      lock(false)
    }
  }
  useEffect(() => {
    if (!d || busy || ledger || d.quotes.expires == null) return
    const timer = setTimeout(() => void refresh(false), 1000 * (1 + d.quotes.expires))
    return () => clearTimeout(timer)
  }, [d, busy, ledger])
  async function save(x: Record<string, unknown>) {
    if (!d || busy) return false
    lock(true)
    fail('')
    try {
      const dest = x.op === 'demo' || demo
      const rev = dest === demo ? d.book.rev : (await call<Desk>('account?demo=true&mirrors=false')).book.rev
      await call('record?demo=' + dest, { concentrate: d.plan.comparison?.enabled, ...x, rev, release })
      check(await call<Desk>(endpoint(dest)))
      switchBook(dest)
      return true
    } catch (e) {
      fail(String(e))
      return false
    } finally {
      lock(false)
    }
  }
  if (!d || d.demo !== demo) return <div role="status">{err || '正在核对本机余额…'}</div>
  return (
    <>
      <div className="bar op-head">
        <h1>
          {ledger ? '我的实盘与自选' : '今日行动'}{' '}
          <span className={'badge ' + (demo ? 'amber' : 'blue')}>{demo ? '模拟账户' : '本机账本'}</span>
        </h1>
        <select
          aria-label="策略档位"
          disabled={busy}
          value={d.book.strategy}
          onChange={(e) => shift(e.target.value)}
        >
          {d.plans.map((k) => (
            <option key={k} value={k}>
              {gears[k]}
            </option>
          ))}
        </select>
        {demo ? (
          <button className="soft" onClick={() => switchBook(false)}>
            返回真实账户
          </button>
        ) : (
          <button className="soft" disabled={busy} onClick={() => void save({ op: 'demo' })}>
            载入 20 万元模拟初始仓位
          </button>
        )}
        <a className="link" href={ledger ? '#today' : '#ledger'}>
          {ledger ? '今日行动' : '我的实盘'} <ArrowUpRight size={15} />
        </a>
      </div>
      {err && (
        <div role="alert" className="notice">
          {err}
        </div>
      )}
      <Copilot
        key={[demo, d.book.rev, pool, d.quotes.checked, ledger].join('-')}
        label={ledger ? 'AI 复盘我的操作' : 'AI 解读今日态势'}
        context={{
          label: d.book.strategy + ' · ' + d.plan.as_of,
          kind: ledger ? 'ledger' : 'today',
          rev: d.book.rev,
          demo,
          concentrate: pool,
        }}
      />
      {next && <SwitchDialog d={d} next={next} save={save} close={() => shift('')} />}
      {d.book.scheduled && (
        <div className="notice bar">
          已预约 {d.book.scheduled.quarter} 季末复核后切至 {gears[d.book.scheduled.strategy]}
          ，当前仍按原档位。
          <button className="soft" disabled={busy} onClick={() => void save({ op: 'unschedule' })}>
            取消预约
          </button>
        </div>
      )}
      {ledger ? (
        <Personal key={demo + '-' + d.book.rev} d={d} save={save} />
      ) : (
        <Actions
          changePool={changePool}
          key={demo + '-' + d.book.rev + '-' + d.quotes.checked + '-' + d.quotes.active}
          d={d}
          save={save}
          shift={shift}
          refresh={() => void refresh()}
          busy={busy}
        />
      )}
      <small>
        仅用于人工核对，不连接券商，不发送交易。以券商实际交割与可用余额为准。仅供研究，不构成投资建议。
      </small>
    </>
  )
}
