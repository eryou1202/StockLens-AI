import { useEffect, useRef, useState } from 'react'
import { ShieldCheck, RefreshCw, ArrowLeftRight, X, CalendarClock } from 'lucide-react'
import {
  call,
  quote,
  money,
  direction,
  type Desk,
  type Job,
  type Save,
  type Transition,
  type Watch,
  type Quotes,
} from './ops'
import { pct, num } from './ui'
import './guardrails.css'
import { PoolSwitch } from './Copilot'

export const gears: Record<string, string> = {
  B1_Smart: 'B1_Smart（主推核心）',
  B0: 'B0（防守底线）',
  RP: 'RP（低波稳健）',
  Mix50: 'Mix50（平衡进取）',
}
const words = { red: '红色预警', green: '正常观察', yellow: '黄色关注' }
export function Warning({
  data,
  shift,
  current,
}: {
  data: Watch
  shift?: (k: string) => void
  current?: string
}) {
  const { level, reasons, drawdown } = data
  return (
    <section className={'op-card guard-rail lamp-' + level}>
      <div className="bar">
        <span className="lamp-label">
          <i />
          {words[level]}
        </span>
        <b>距高点回撤 {drawdown == null ? '待核' : pct(drawdown)}</b>
        <small>{data.source}</small>
        {level === 'yellow' && shift && (
          <a
            className="link"
            href="#topup"
            onClick={(e) => {
              e.preventDefault()
              document.getElementById('topup')?.scrollIntoView({ behavior: 'smooth' })
            }}
          >
            用新增资金补低配 ↓
          </a>
        )}
      </div>
      {reasons.length > 0 && (
        <ul>
          {reasons.map((msg) => (
            <li key={msg}>{msg}</li>
          ))}
        </ul>
      )}
      {level === 'green' && <p>可核项目未触发预警。绿灯不代表买入许可。</p>}
      {level === 'yellow' && <p>先核对偏离和现金，不必因单次波动恐慌卖出。</p>}
      {data.notice && <p>{data.notice}</p>}
      {level === 'red' && shift && (
        <div className="op-grid">
          <div className="safety-choice">
            <strong>预案 A　坚守纪律不动</strong>
            <p>
              本档历史最大回撤 {pct(data.historical_mdd)}。2022–2025 三档自动切换相对主推核心的累计收益差为{' '}
              {pct(data.timing_gap)}。本灯不触发卖出。
            </p>
          </div>
          <div className="safety-choice">
            <strong>预案 B　主动降档避险</strong>
            <p>先查看卖买顺序和成本，确认后仅保存人工计划。</p>
            <div className="bar">
              {(current === 'B0' ? [] : current === 'RP' ? ['B0'] : ['RP', 'B0']).map((key) => (
                <button className="soft" key={key} onClick={() => shift(key)}>
                  预演换至 {key}
                </button>
              ))}
              {current === 'B0' && <small>已经处于防守档。</small>}
            </div>
          </div>
        </div>
      )}
    </section>
  )
}
export function Fuse({ order: o }: { order: Job }) {
  const q = o.guard
  if (!q) return null
  const alternative = q.alternative
  return (
    <div className={'fuse lamp-' + q.state}>
      <b>
        {q.blocked
          ? '熔断 · 暂停直接买入'
          : q.state === 'yellow'
            ? '关注 · 分批限价'
            : q.state === 'green'
              ? '溢价正常'
              : '无法核价 · 成交前人工复核'}
      </b>
      {q.premium != null && (
        <span>
          {' '}
          参考溢价 {pct(q.premium, 3)}　IOPV {num(q.iopv, 4)}　{q.observed}
        </span>
      )}
      {q.blocked &&
        (alternative ? (
          <p>
            同指数平替参考 · {alternative.index}　{alternative.name} {alternative.symbol}　溢价{' '}
            {pct(alternative.premium, 3)}　报价 ¥{num(alternative.price, 3)}。需另核流动性及费用，不自动替换。
          </p>
        ) : (
          <p>没有同期低溢价平替。先保留现金或人工核对货币基金，等待回落。</p>
        ))}
    </div>
  )
}

export function MarketCheck({
  quotes: q,
  refresh,
  busy,
}: {
  quotes: Quotes
  refresh: () => void
  busy: boolean
}) {
  const [open, set] = useState(false)
  return (
    <section className="op-card market-check">
      <div className="bar">
        <h2>
          <ShieldCheck /> ETF 溢价监控
        </h2>
        <small>
          {q.priced} / {Object.keys(q.rows).length} 可核价
        </small>
        <button className="soft" onClick={() => set(!open)}>
          {open ? '收起报价' : '查看报价与平替池'}
        </button>
        <button className="primary bar" disabled={busy} onClick={refresh}>
          <RefreshCw size={15} />
          一键刷新行情
        </button>
      </div>
      <p className={!q.priced ? 'amber' : ''}>
        {q.reason || '盘中更新'}　{q.priced ? '仅对可核价基金执行溢价判断。' : '无法核价 / 沿用历史快照。'}
        {q.checked && ' 最近查询 ' + q.checked}
        {q.limited && ' · 30 秒内复用缓存'}
      </p>
      {open && (
        <>
          <p>
            {q.source} · 仅使用交易时段内 90 秒内的同条报价与估值，休市记录仅供查阅。低于 1% 正常，1%–2%
            关注，超过 2% 拦截。跨境参考值可能滞后。
          </p>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  {['指数 / 品种', '代码', '末次报价', 'IOPV', '参考溢价', '行情时间', '来源 / 状态'].map(
                    (h) => (
                      <th key={h}>{h}</th>
                    ),
                  )}
                </tr>
              </thead>
              <tbody>
                {Object.values(q.rows).map((x) => (
                  <tr key={x.symbol}>
                    <td>{x.index}</td>
                    <td>{x.symbol}</td>
                    <td>{num(x.price, 3)}</td>
                    <td>{num(x.iopv, 4)}</td>
                    <td className={'lamp-label lamp-' + x.state}>{pct(x.premium, 3)}</td>
                    <td>{x.observed ?? '—'}</td>
                    <td>
                      {x.provider} {x.reason || '可核价'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  )
}

export function SwitchDialog({
  d,
  next,
  save,
  close,
}: {
  d: Desk
  next: string
  save: Save
  close: () => void
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [pool, changePool] = useState(true)
  const [x, set] = useState<Transition>(),
    [agree, confirm] = useState(false),
    [err, fail] = useState(''),
    [busy, lock] = useState(false)
  useEffect(() => {
    dialog.current?.showModal()
    let active = true
    call<Transition>(
      'switch?strategy=' + encodeURIComponent(next) + '&demo=' + d.demo + '&concentrate=' + pool,
    )
      .then((r) => {
        if (!active) return
        if (r.release !== d.release || r.rev !== d.book.rev) throw Error('发布或账本已变更，请刷新后预演')
        set(r)
      })
      .catch((e) => {
        if (active) fail(String(e))
      })
    return () => {
      active = false
    }
  }, [next, d, pool])
  async function submit(mode: string) {
    if (!x || busy) return
    lock(true)
    const ok = await save({ op: 'switch', strategy: next, mode, token: x.token, concentrate: pool })
    if (ok) close()
    else {
      fail('预演已失效，请关闭并刷新后重新核对。')
      lock(false)
    }
  }
  return (
    <dialog
      className="gear-modal"
      ref={dialog}
      aria-label="换挡过渡预演单"
      onCancel={(e) => {
        e.preventDefault()
        if (!busy) close()
      }}
    >
      <div className="bar">
        <h2>
          <ArrowLeftRight size={18} /> 换挡过渡预演单
        </h2>
        <button className="soft" disabled={busy} aria-label="关闭预演" onClick={close}>
          <X size={16} />
        </button>
      </div>
      <p>
        {gears[d.book.strategy]} → {gears[next]}　·　{d.demo ? '模拟账户' : '真实账本'}　·　不会自动成交
      </p>
      {err && <p role="alert">{err}</p>}
      {!x && !err && <p>正在核算每只 ETF 的整手偏差…</p>}
      {x && (
        <>
          <div className="op-grid">
            <section className="safety-choice">
              <strong>立即分步换挡</strong>
              <p>
                目标生效日 {x.signal}　·　{x.source}
              </p>
              <p>{x.reason} 未成交卖款不可提前使用。</p>
              <PoolSwitch
                info={x.comparison}
                onChange={(v) => {
                  confirm(false)
                  set(undefined)
                  changePool(v)
                }}
              />
              <div className="bar">
                <b>佣金 ¥{money(x.fee)}</b>
                <b>滑点 ¥{money(x.slippage)}</b>
              </div>
              <p>若全部按估计价成交，余款 ¥{money(x.remaining)}。熔断项仅作测算。</p>
              <label>
                <input type="checkbox" checked={agree} onChange={(e) => confirm(e.target.checked)} />
                按新路线立即执行
              </label>
              <button
                className="primary"
                disabled={busy || !agree || x.invalid || !!err}
                onClick={() => void submit('now')}
              >
                确认换挡并保存分步计划
              </button>
            </section>
            <section className="safety-choice">
              <strong>预约至下次季末生效</strong>
              <p>预计 {x.quarter} · 当前路线保持不变。下个季末目标发布后，根据届时余额重新生成合并计划。</p>
              <p>只变更目标和待核清单。未记录的旧计划将被替换，已记账成交保留。</p>
              <button className="soft" disabled={busy || !!err} onClick={() => void submit('defer')}>
                <CalendarClock size={15} />
                预约季末换挡
              </button>
            </section>
          </div>
          <h3>先卖后买 · 预计 {x.orders.length} 笔</h3>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  {['执行顺序', '基金', '份额', '参考价', '预计金额', '佣金', '滑点'].map((v) => (
                    <th key={v}>{v}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {x.orders.map((o) => (
                  <SwitchRow key={o.symbol} o={o} />
                ))}
              </tbody>
            </table>
          </div>
          {!x.orders.length && <p>没有可执行的整手差额。</p>}
          <p>按当前 ETF 资产计算，不涉及个人股票。T+1 卖出，T+2 按实际到账现金买入。实际结果以交割单为准。</p>
        </>
      )}
    </dialog>
  )
}
function SwitchRow({ o }: { o: Job }) {
  return (
    <>
      <tr>
        <td className={o.side === 'buy' ? 'gain' : 'loss'}>
          T+{o.lag} {direction(o.side)}
        </td>
        <td>
          {o.name} {o.symbol}
        </td>
        <td>{o.shares}</td>
        <td>{quote(o.price)}</td>
        <td>{money(o.amount)}</td>
        <td>{money(o.fee)}</td>
        <td>{money(o.slippage)}</td>
      </tr>
      {o.guard && (
        <tr>
          <td colSpan={7}>
            <Fuse order={o} />
          </td>
        </tr>
      )}
    </>
  )
}
