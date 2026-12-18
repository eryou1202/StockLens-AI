import { Security } from './personal'
import { Calculator, LockKeyhole, ClipboardCheck, WalletCards } from 'lucide-react'
import { useState } from 'react'
import type { S } from './api'
import { Controls, KPIs, Pending, TermTooltip as Term, num, pct, useData, useDesk } from './ui'

export function FeeAlert({ f }: { f: S['Fee'] }) {
  return (
    <>
      {!f.affordable && <span className="badge red">资金不足</span>}
      {f.breaches_limit && <span className="badge amber">超单票 20%</span>}
      {f.affordable && !f.breaches_limit && <span className="green">预算内</span>}
    </>
  )
}
function FeeTable({ rows }: { rows: S['Fee'][] }) {
  return (
    <div className="scroll">
      <table>
        <thead>
          <tr>
            <th>资金</th>
            <th>买入支出</th>
            <th>
              <Term termKey="slippage">双边滑点</Term>
            </th>
            <th>
              <Term termKey="commission">佣金 · 买 / 卖</Term>
            </th>
            <th>
              <Term termKey="transfer">过户费</Term>
            </th>
            <th>
              <Term termKey="stamp">印花税</Term>
            </th>
            <th>往返成本</th>
            <th>纪律检查</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((f) => (
            <tr key={f.capital}>
              <td>{f.capital / 10000} 万</td>
              <td>{num(f.debit)}</td>
              <td>{num(f.slippage)}</td>
              <td>
                {num(f.buy_commission)} / {num(f.sell_commission)}
              </td>
              <td>{num(f.transfer)}</td>
              <td>{num(f.stamp)}</td>
              <td>
                <b>{num(f.roundtrip_cost)}</b>
              </td>
              <td>
                <FeeAlert f={f} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
function Quote({ price, shares }: { price: number; shares: number }) {
  const { session, route, capital, policy } = useDesk()
  const query = useData<S['Ledger']>(
    'ledger',
    { route, execution: policy, capital, price, shares, fee_date: session.first.as_of },
    session.offline ? 0 : 240,
  )
  return query.data ? <FeeTable rows={query.data.fees} /> : <Pending {...query} />
}
function CalculatorPanel() {
  const [price, setPrice] = useState('25'),
    [shares, setShares] = useState('1000')
  const valid =
    +price >= 0.01 &&
    +price <= 100000 &&
    /^\d+(\.\d{1,2})?$/.test(price) &&
    +shares >= 100 &&
    +shares <= 1e7 &&
    +shares % 100 === 0
  return (
    <section className="panel block-panel">
      <div className="between wrap">
        <h2>
          <Calculator />
          手数与费用试算
        </h2>
        <div className="row wrap">
          <label>
            报价（元）
            <input
              type="number"
              value={price}
              onChange={(e) => setPrice(e.target.value)}
              min=".01"
              step=".01"
              max="100000"
            />
          </label>
          <label>
            股数{' '}
            <input
              type="number"
              min="100"
              max="10000000"
              step="100"
              value={shares}
              onChange={(e) => setShares(e.target.value)}
            />
          </label>
          <span className="badge neutral">{valid ? num(+shares / 100, 0) : '—'} 手</span>
        </div>
      </div>
      {valid ? (
        <Quote price={+price} shares={+shares} />
      ) : (
        <p className="amber">
          报价须在 0.01 至 100,000 元之间，最多两位小数。股数须为 100 的正整数倍，最多 1,000 万股。
        </p>
      )}
      <p className="note muted">
        同价往返，每边滑点 0.10%，佣金万三且最低 5 元。按初始资金试算，未考虑停牌、封板和其他申报限制。
      </p>
    </section>
  )
}
export default function Ledger() {
  const { route, capital, policy } = useDesk()
  const query = useData<S['Ledger']>('ledger', { route, execution: policy, capital })
  const d = query.data
  const value = d?.holdings.reduce((s, x) => s + x.value, 0) ?? 0
  return (
    <>
      <div className="between wrap">
        <h2>
          <WalletCards />
          模拟账户 · 元
        </h2>
        <Controls />
      </div>
      {!d ? (
        <Pending {...query} />
      ) : (
        <>
          <KPIs
            items={[
              [<Term termKey="nav">总资产</Term>, num(d.nav)],
              ['可用现金', num(d.cash)],
              ['持仓市值', num(value)],
              [<Term termKey="exposure">仓位占比</Term>, pct(d.nav ? value / d.nav : null)],
            ]}
          />
          <section className="panel block-panel">
            <h2>
              <ClipboardCheck />
              持仓与纪律<span className="count">{d.holdings.length}</span>
            </h2>
            {d.holdings.length ? (
              <div className="scroll">
                <table>
                  <thead>
                    <tr>
                      {['标的', '股数', '现价', '市值', '权重', '止损参考', '风险预警'].map((h) => (
                        <th key={h}>{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {d.holdings.map((h) => (
                      <tr key={h.symbol}>
                        <td>
                          <Security symbol={h.symbol} />
                        </td>
                        <td>{num(h.shares, 0)}</td>
                        <td>{num(h.mark)}</td>
                        <td>{num(h.value)}</td>
                        <td>{pct(h.weight)}</td>
                        <td>{num(h.stop)}</td>
                        <td className="amber">{h.alerts.join(' · ') || '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="empty">该组合没有持仓记录</div>
            )}
            <div className="row wrap muted note">
              <Term termKey="T+1" /> {d.reminders.join(' · ')}
              {policy === 'E0' && ' · 五日固定持有不执行提前止损'}
            </div>
          </section>
        </>
      )}
      <CalculatorPanel />
      {d && (
        <section className="panel block-panel">
          <h2>
            <LockKeyhole />
            <Term termKey="checkpoint">F 卷密封检查点</Term>
          </h2>
          {d.checkpoints.map((p) => (
            <div key={p.session} className="row wrap">
              <b>第 {p.session} 个交易日</b>
              <span className="badge neutral">
                {{ sealed: '已冻结', pending: '等待中', not_enrolled: '未入卷' }[p.state]}
              </span>
              {p.date ?? '—'}
              <code className="muted break-all">摘要 {p.digest ?? '—'}</code>
            </div>
          ))}
        </section>
      )}
    </>
  )
}
