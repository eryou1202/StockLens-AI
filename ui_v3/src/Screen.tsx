import { useState } from 'react'
import { ArrowUpDown, SlidersHorizontal } from 'lucide-react'
import { all, screen, type Criteria, type Sort } from './research'
import { routes } from './api'
import { num, pct, tone, useDesk } from './ui'
import { usePersonalBook, Security } from './personal'

export default function Screen() {
  const { session, pro, inspect } = useDesk()
  const { book, rows } = usePersonalBook()
  const [c, set] = useState<Criteria>(all)
  const [sort, order] = useState<Sort>('score'),
    [asc, ascending] = useState(false)
  const [page, go] = useState(0)
  function filter(delta: Partial<Criteria>) {
    set({ ...c, ...delta })
    go(0)
  }
  const ranked = screen(rows, c, sort, asc, book.stars)
  const count = Math.max(1, Math.ceil(ranked.length / 30)),
    index = Math.min(count - 1, page)
  const columns: [Sort, string][] = [
    ['symbol', '股票'],
    ['close', '快照价'],
    ['change5', '5 日涨跌'],
    ['change20', '20 日涨跌'],
    ['atr_pct', pro ? 'ATR% · 20日' : '日常波动'],
    ['amount20', '日均额 / 亿'],
    ...routes.map((r) => [r, r] as [Sort, string]),
    ['votes', '看多 / 有效'],
    ['score', '综合分'],
  ]
  return (
    <>
      <section className="panel block-panel filters">
        <div className="between wrap">
          <h2>
            <SlidersHorizontal />
            {session.first.dataset === 'full' ? '全量行情透视' : '多路线选股'}
            <span className="count">
              {ranked.length} / {rows.length}
            </span>
          </h2>
          <span className="muted">
            {session.first.dataset === 'pilot' ? '小样快照' : '归档快照'} · 共 {rows.length} 只
          </span>
        </div>
        <div className="row wrap">
          <input
            type="search"
            placeholder="搜索代码或中文简称"
            aria-label="搜索代码或中文简称"
            value={c.term}
            onChange={(e) => filter({ term: e.target.value })}
          />
          <select
            aria-label="看多路线数"
            disabled={session.first.dataset === 'full'}
            value={c.minVotes}
            onChange={(e) => filter({ minVotes: +e.target.value })}
          >
            <option value={0}>全部共振度</option>
            {[1, 2, 3, 4].map((n) => (
              <option key={n} value={n}>
                至少 {n} 条看多
              </option>
            ))}
          </select>
          <select
            aria-label="路线看多"
            disabled={session.first.dataset === 'full'}
            value={c.positive}
            onChange={(e) => filter({ positive: e.target.value as Criteria['positive'] })}
          >
            <option value="">全部路线</option>
            {routes.map((r) => (
              <option key={r} value={r}>
                路线 {r} 看多
              </option>
            ))}
          </select>
          <select aria-label="成交额" value={c.liquidity} onChange={(e) => filter({ liquidity: +e.target.value })}>
            <option value={0}>日均成交额</option>
            {[0.5, 1, 3, 5, 10].map((n) => (
              <option key={n} value={n * 1e8}>
                至少 {n} 亿
              </option>
            ))}
          </select>
          <select aria-label="波动" value={c.vol} onChange={(e) => filter({ vol: +e.target.value })}>
            <option value={0}>全部波动</option>
            {[2, 3, 5, 8].map((n) => (
              <option key={n} value={n / 100}>
                波动 ≤ {n}%
              </option>
            ))}
          </select>
          <label>
            <input type="checkbox" checked={c.trend} onChange={(e) => filter({ trend: e.target.checked })} /> 20
            日上涨
          </label>
          <label>
            <input type="checkbox" checked={c.stars} onChange={(e) => filter({ stars: e.target.checked })} />{' '}
            只看自选
          </label>
          <button
            className="link"
            onClick={() => {
              filter(all)
              order('score')
              ascending(false)
            }}
          >
            重置
          </button>
        </div>
        <div className="muted note">
          {session.first.dataset === 'full'
            ? '含历史退市证券，缺价或停牌不补价。无有效股票推荐，已停用共振筛选。'
            : '看多表示当日路线分数大于零。停用或缺分不计入分母。综合分是有效路线各自排名百分位的平均值，非上涨概率。'}
          {pro && ' 涨跌幅与 ATR% 使用可核验的前复权价，日均额取近 20 日。点击路线表头按原始评分排序。'}
        </div>
      </section>
      <section className="panel screener">
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {columns.map(([k, t]) => (
                  <th key={k} aria-sort={k === sort ? (asc ? 'ascending' : 'descending') : 'none'}>
                    <button
                      onClick={() => {
                        order(k)
                        ascending(k === sort ? !asc : k === 'symbol')
                        go(0)
                      }}
                    >
                      {t} {k === sort ? asc ? '↑' : '↓' : <ArrowUpDown size={11} />}
                    </button>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {ranked.slice(index * 30, (index + 1) * 30).map((q) => (
                <tr key={q.symbol} onClick={() => inspect(q.symbol)}>
                  <td>
                    <Security symbol={q.symbol} />
                  </td>
                  <td>{num(q.close)}</td>
                  <td className={tone(q.change5)}>{pct(q.change5)}</td>
                  <td className={tone(q.change20)}>{pct(q.change20)}</td>
                  <td>{pct(q.atr_pct)}</td>
                  <td>{num(q.amount20 == null ? null : q.amount20 / 1e8)}</td>
                  {routes.map((r) => (
                    <td
                      key={r}
                      title={pro ? num(q.scores[r], 5) : undefined}
                      className={q.signals[r] === 'positive' ? 'blue' : 'muted'}
                    >
                      {{ positive: '看多', wait: '观望', missing: '—', off: '停用' }[q.signals[r]]}
                    </td>
                  ))}
                  <td>
                    {q.valid ? (
                      <span className={q.votes >= 2 ? 'badge blue' : ''}>
                        {q.votes} / {q.valid}
                      </span>
                    ) : (
                      '—'
                    )}
                  </td>
                  <td>
                    <b>{num(q.score, 1)}</b>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {!ranked.length && <div className="empty">没有符合条件的股票，请检查本批次范围或调整筛选条件。</div>}
        <div className="row justify-end pager">
          <button disabled={!index} onClick={() => go(index - 1)}>
            上一页
          </button>
          {index + 1} / {count}
          <button disabled={index + 1 === count} onClick={() => go(index + 1)}>
            下一页
          </button>
        </div>
      </section>
    </>
  )
}
