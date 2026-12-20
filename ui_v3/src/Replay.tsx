import { useEffect, useState } from 'react'
import { ChevronLeft, ChevronRight, CalendarRange } from 'lucide-react'
import { pct, num } from './ui'
import { labels } from './etf'
import { Copilot } from './Copilot'
import { Deviations } from './Operations'
import { Warning } from './Guardrails'
import { call, sign, quote, money, modes, type Day, type Study } from './ops'

const reasons: Record<string, string> = {
  cash_or_lot: '现金或整手不足',
  halt_or_missing: '停牌或缺价',
  limit_up: '涨停',
  limit_down: '跌停',
  settlement: '份额未解锁',
  no_reference: '缺参考价',
  odd_lot: '零头限制',
}
export function Matrix({ study, strategy }: { study: Study; strategy: string }) {
  const subset = study.results[strategy],
    cases = Object.keys(subset)
  return (
    <section className="op-card">
      <div className="bar">
        <h2>逐年阻滞压力测试</h2>
        <small>净收益 / 年内最大回撤　·　成交笔数</small>
      </div>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>自然年</th>
              {cases.map((k) => (
                <th key={k}>{modes[k]}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {['walk', ...Object.keys(subset[cases[0]].years)].map((y) => (
              <tr key={y} className={y === 'walk' ? 'highlight' : ''}>
                <td>
                  {y === 'walk'
                    ? '走查 · 2022–25'
                    : y + ' ' + (y < '2022' ? '预热' : y === '2026' ? '残年' : '走查')}
                </td>
                {cases.map((c) => {
                  const q = y === 'walk' ? subset[c].walk : subset[c].years[y]
                  return (
                    <td key={c}>
                      <b className={sign(q.net)}>{pct(q.net)}</b> /{' '}
                      <span className="amber">{pct(q.mdd)}</span> <small>· {q.fills} 笔</small>
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        {study.rule} 年末为独立回撤窗口，残年截至 {study.days.at(-1)}。B0、B1 保留旧版复核节奏与补单规则。
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>复杂度对照 · 走查</th>
              <th>成交笔数</th>
              <th>佣金与滑点</th>
              <th>额外惩罚</th>
              <th>惩罚后净收益</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(study.results).map(([k, v]) => {
              const z = v.Complexity_Penalty.walk
              return (
                <tr key={k}>
                  <td>{labels[k]}</td>
                  <td>{z.fills}</td>
                  <td>{money(z.fees)}</td>
                  <td>{money(z.penalty)}</td>
                  <td className={sign(z.net)}>{pct(z.net)}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </section>
  )
}

export default function Replay({ release }: { release: string }) {
  const [s, set] = useState<Study>(),
    [k, pick] = useState('B1_Smart'),
    [caseId, mode] = useState('Strict_Baseline')
  const [day, move] = useState(''),
    [err, fail] = useState(''),
    [row, show] = useState<Day>()
  useEffect(() => {
    call<Study>('audit')
      .then((x) => {
        if (x.release !== release) throw Error('发布批次不一致')
        set(x)
        move(x.days.at(-1)!)
      })
      .catch((e) => fail(String(e)))
  }, [release])
  useEffect(() => {
    if (!day) return
    let valid = true
    fail('')
    show(undefined)
    call<Day>('day?' + new URLSearchParams({ strategy: k, case: caseId, date: day }))
      .then((x) => {
        if (valid) show(x)
      })
      .catch((e) => {
        if (valid) fail(String(e))
      })
    return () => {
      valid = false
    }
  }, [day, k, caseId])
  if (!s) return <p>{err || '正在校验逐日流水…'}</p>
  const i = s.days.indexOf(day)
  return (
    <>
      <div className="bar op-head">
        <h1>逐日拟真复盘</h1>
        <select aria-label="复盘方案" value={k} onChange={(e) => pick(e.target.value)}>
          {Object.keys(s.results).map((v) => (
            <option value={v} key={v}>
              {labels[v]}
            </option>
          ))}
        </select>
        <select aria-label="阻滞场景" value={caseId} onChange={(e) => mode(e.target.value)}>
          {Object.keys(modes).map((v) => (
            <option value={v} key={v}>
              {modes[v]}
            </option>
          ))}
        </select>
      </div>
      <Copilot
        key={day + k + caseId}
        label="AI 复盘我的操作"
        context={{ kind: 'replay', date: day, case: caseId, strategy: k }}
      />
      <section className="op-card">
        <div className="bar">
          <h2>
            <CalendarRange /> 收盘核账
          </h2>
          <button
            className="soft"
            aria-label="上一交易日"
            disabled={i <= 0}
            onClick={() => move(s.days[i - 1])}
          >
            <ChevronLeft size={17} />
          </button>
          <input
            aria-label="交易日"
            type="date"
            value={day}
            min={s.days[0]}
            max={s.days.at(-1)}
            onChange={(e) => move(e.target.value)}
          />
          <button
            className="soft"
            aria-label="下一交易日"
            disabled={i === s.days.length - 1}
            onClick={() => move(i < 0 ? (s.days.find((x) => x > day) ?? s.days.at(-1)!) : s.days[i + 1])}
          >
            <ChevronRight size={17} />
          </button>
          <button className="soft" onClick={() => move(s.days.at(-1)!)}>
            最近交易日
          </button>
          <button className="soft" onClick={() => move(s.days[0])}>
            建仓日
          </button>
        </div>
        {err && <p className="amber">未找到该交易日，请核对休市安排。</p>}
        {row && row.date === day && (
          <>
            <Warning data={row.warning} />
            <div className="op-metrics">
              {Object.entries({
                '净值（元）': row.nav,
                可用现金: row.cash,
                持仓市值: row.market,
                应收分红: row.receivable,
              }).map(([name, val]) => (
                <div key={name}>
                  {name}
                  <b>{money(val)}</b>
                </div>
              ))}
            </div>
            <div className="bar highlight">
              <strong>{row.reason}</strong>
              <span>目标日 {row.signal}</span>
              <span>到账分红 {money(row.paid)} 元</span>
              <b>勾稽误差 {row.ledger_error_fen} 分</b>
            </div>
            {row.missing.length > 0 && <p className="amber">{row.missing.join('、')} 缺价，沿用此前估值</p>}
            {row.actions.map((a) => (
              <p key={a.symbol}>
                {a.symbol}　
                {a.type === 'split'
                  ? a.before + ' → ' + a.after + ' 份'
                  : '应收 ' + money(a.amount) + ' 元 · ' + a.pay + ' 支付'}
              </p>
            ))}
            {row.failed.map((a) => (
              <p className="amber" key={a.symbol}>
                {a.symbol} · {reasons[a.reason] ?? a.reason}，计划 {a.requested} / 实际 {a.filled} 份
              </p>
            ))}
            <p>
              收盘计划　
              {Object.entries(row.orders)
                .map(([sym, q]) => s.names[sym] + ' ' + (q > 0 ? '买' : '卖') + Math.abs(q) + ' 份')
                .join('　') || '无新增指令'}
            </p>
            {!row.fills.length ? (
              <p>开盘无成交</p>
            ) : (
              <div className="scroll">
                <table>
                  <thead>
                    <tr>
                      {['开盘成交', '方向', '份额', '价格', '金额', '佣金', '滑点', '复杂度惩罚'].map((h) => (
                        <th key={h}>{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {row.fills.map((f) => (
                      <tr key={f.symbol}>
                        <td>
                          {s.names[f.symbol]} {f.symbol}
                        </td>
                        <td>{f.units > 0 ? '买入' : '卖出'}</td>
                        <td>{num(Math.abs(f.units), 0)}</td>
                        <td>{quote(f.price_mills)}</td>
                        <td>{money(f.gross)}</td>
                        <td>{money(f.commission)}</td>
                        <td>{money(f.slippage)}</td>
                        <td>{money(f.penalty)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <details>
              <summary>查看逐只收盘持仓与偏差</summary>
              <Deviations rows={row.changes} band={k !== 'B1' && k !== 'B0'} />
            </details>
          </>
        )}
      </section>
      <Matrix study={s} strategy={k} />
    </>
  )
}
