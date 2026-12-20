import { useState } from 'react'
import { ShieldAlert, ChevronRight, ChevronDown, Layers3, Sparkles, FileText } from 'lucide-react'
import { disabledText, inactive, names, routes, type S } from './api'
import { TermTooltip as Term, num, pct, tone, useData, useDesk, Pending, Seg } from './ui'
import { pathOf } from './lines'
import { Favorite, Security, usePersonalBook } from './personal'
import { discipline, estimate, toggleCheck } from './research'
import { Example } from './Account'

function Weather({ w }: { w: S['Weather'] }) {
  const { pro } = useDesk()
  const [hue, label] = { GREEN: ['green', '绿灯'], RED: ['red', '红灯'], YELLOW: ['amber', '黄灯'] }[w.light]
  return (
    <section className="panel summary weather">
      <h2>
        <span className="step">01</span> 今天能不能买？
        <span className={'badge ml-auto ' + hue}>
          <i className="dot" />
          {label}
        </span>
      </h2>
      <div className={'dial ' + hue}>
        <svg viewBox="0 0 200 110" fill="none" aria-hidden>
          <path d="M12 101A88 88 0 0 1 188 101" stroke="var(--track)" strokeWidth="12" strokeLinecap="round" />
          <path
            d="M12 101A88 88 0 0 1 188 101"
            stroke="currentColor"
            strokeWidth="12"
            strokeLinecap="round"
            pathLength="100"
            strokeDasharray={w.ceiling * 100 + ' 100'}
          />
          {Array.from({ length: 31 }, (_, i) => (
            <line
              key={i}
              x1="100"
              x2="100"
              y1="27"
              y2={i % 5 ? 31 : 34}
              transform={'rotate(' + (i * 6 - 90) + ' 100 101)'}
              stroke="var(--muted)"
              opacity=".65"
            />
          ))}
        </svg>
        <strong>{pct(w.ceiling, 0)}</strong>
        <Term termKey="ceiling">仓位上限</Term>
      </div>
      <div title={w.message} className="progress">
        <i className={hue} style={{ width: pct(w.ceiling) }} />
      </div>
      <p className="text-center">
        {pro
          ? w.message
          : w.light === 'RED'
            ? '先复核持仓，暂停新增。'
            : (w.light === 'YELLOW' ? '偏谨慎，少追高。' : '趋势较强，仍需分散风险。') +
              '总仓不超 ' +
              pct(w.ceiling, 0) +
              '。'}
      </p>
    </section>
  )
}

function Budget({ b }: { b: S['Budget'] | null }) {
  return (
    <section className="panel summary">
      <h2>
        <Layers3 />
        三桶预算<span className="badge neutral ml-auto">路线 A</span>
      </h2>
      {b ? (
        <>
          <div className="budget">
            {(['attack', 'defense', 'cash'] as const).map((k) => (
              <i className={k} key={k} style={{ width: pct(b[k]) }} />
            ))}
          </div>
          <div className="between parts">
            {(['attack', 'defense', 'cash'] as const).map((k, i) => (
              <div key={k}>
                <div className="row muted">
                  <i className={'dot ' + k} />
                  <Term termKey={k}>{['冲刺', '防御', '现金'][i]}</Term>
                </div>
                <b>{pct(b[k], 1)}</b>
              </div>
            ))}
          </div>
          <p className="muted note">模型原始预算，尚未应用仓位上限与整手限制。</p>
        </>
      ) : (
        <div className="empty">该批次未生成路线 A 预算</div>
      )}
    </section>
  )
}
function Brief({ b }: { b: S['Brief'] }) {
  return (
    <section className="panel summary brief">
      <h2>
        <Sparkles />
        复盘简报
        <span className="badge neutral ml-auto">
          {{ rule: '规则摘要', ai: 'AI 简报', unavailable: '未生成' }[b.mode]}
        </span>
      </h2>
      <p>{b.text || '暂无归档简报'}</p>
      <small className="row muted">
        <FileText size={14} />
        来源 {b.sources.join(' · ') || '—'}
      </small>
    </section>
  )
}
function Pro({ p }: { p: S['Detail'] }) {
  const { route } = useDesk()
  return (
    <div className="details">
      <div className="row wrap">
        <b>#{p.rank}</b>
        <span>
          <Term termKey="score">评分</Term> {num(p.score, 5)}
        </span>
        <span>{{ attack: '冲刺桶', defense: '防御桶' }[p.bucket] ?? '单一组合'}</span>
        <span>{p.risk_state === 'fitted' ? '模型已训练' : <Term termKey="prior">规则估计</Term>}</span>
        <span>
          <Term termKey="atr">ATR</Term> {num(p.atr, 4)}
        </span>
        {p.horizon != null && <span>观察 {p.horizon} 日</span>}
        {route === 'D' && (
          <>
            <span>行业 {p.industry ?? '未知'}</span>
            <span>
              <Term termKey="diffusion">扩散度</Term> {pct(p.diffusion)}
            </span>
          </>
        )}
        {route === 'C' && (
          <span>
            <Term termKey="expected_return">预期收益</Term>{' '}
            <b className={tone(p.expected_return)}>{pct(p.expected_return)}</b>
          </span>
        )}
      </div>
      {route === 'C' && (
        <div className="row wrap">
          <div className="prob">
            {[p.up_probability, p.down_probability, p.timeout_probability].map(
              (v, i) =>
                v != null && (
                  <i
                    key={i}
                    style={{ width: pct(v), background: ['var(--up)', 'var(--down)', 'var(--muted)'][i] }}
                  />
                ),
            )}
          </div>
          {(['up_probability', 'down_probability', 'timeout_probability'] as const).map((k, i) => (
            <span key={k}>
              <Term termKey={k}>{['先涨', '先跌', '超时'][i]}</Term> {pct(p[k])}
            </span>
          ))}
        </div>
      )}
    </div>
  )
}
function Spark({ symbol }: { symbol: string }) {
  const { data } = useData<S['Stock']>('stocks/' + symbol, { adjust: 'qfq' })
  const v = data?.candles.slice(-20).map((r) => r.close) ?? []
  const clean = v.filter((n) => n != null)
  if (!clean.length) return <span className="spark muted">—</span>
  const lo = Math.min(...clean),
    hi = Math.max(...clean)
  const path = pathOf(
    v,
    (i) => (i * 100) / Math.max(1, v.length - 1),
    (n) => 31 - ((n - lo) * 27) / (hi - lo || 1),
  )
  const key = 'spark' + symbol.slice(0, 6)
  return (
    <svg
      aria-label="近 20 日前复权走势"
      className={'spark ' + tone(clean[clean.length - 1] - clean[0])}
      viewBox="0 0 100 38"
    >
      <defs>
        <linearGradient id={key} x1="0" y1="0" x2="0" y2="1">
          <stop stopColor="currentColor" stopOpacity=".22" />
          <stop offset="1" stopColor="currentColor" stopOpacity="0" />
        </linearGradient>
      </defs>
      {clean.length === v.length && <path d={path + 'L100 38H0Z'} fill={'url(#' + key + ')'} />}
      <path d={path} stroke="currentColor" strokeWidth="1.65" fill="none" strokeLinejoin="round" />
    </svg>
  )
}
function Review() {
  const { positions, used } = usePersonalBook()
  const { capital, session } = useDesk()
  const alerts = positions.filter((p) => p.alerts.length)
  const remain = used == null ? null : capital * session.first.weather.ceiling - used
  return (
    <section className="panel summary review">
      <h2>
        <span className="step">02</span> 我手里的票要不要动？
      </h2>
      {!positions.length ? (
        <>
          <div>
            <strong>先把手里的股票记下来</strong>
            <p>录入成本和止损、止盈价，按本批次收盘价逐只检查。</p>
          </div>
          <div className="row wrap">
            <a className="primary row" href="#ledger/add">
              30 秒录入我的持仓
            </a>
            <Example />
          </div>
        </>
      ) : (
        <>
          <div className="between wrap">
            <b>
              {positions.length} 只持仓 · {alerts.length} 只待复核
            </b>
            <a href="#ledger" className="link">
              查看持仓
            </a>
          </div>
          <div className="remind">
            {alerts.length
              ? alerts.map((p) => (
                  <div key={p.symbol}>
                    <Security symbol={p.symbol} />
                    <small className="amber">
                      {p.example ? '示例 · ' : ''}
                      {p.alerts.join('、')}
                    </small>
                  </div>
                ))
              : '未触及已设纪律线，请核对实际行情。'}
          </div>
          <p className={remain != null && remain < 0 ? 'red' : ''}>
            {session.first.dataset === 'full'
              ? '无有效模型仓位上限，请按自己的持仓纪律复核。'
              : remain == null
                ? '持仓报价不全，暂停股数试算'
                : remain < 0
                  ? '已超天气上限 ' + num(-remain) + ' 元'
                  : '总仓剩余空间 ' + num(remain) + ' 元'}
          </p>
        </>
      )}
    </section>
  )
}
function Plan({ card }: { card: S['Card'] }) {
  const { used, positions } = usePersonalBook()
  const { capital, session } = useDesk()
  const { as_of, weather } = session.first
  const [checked, set] = useState<number[]>([])
  const same = positions.find((x) => x.symbol === card.symbol)?.value ?? 0
  const f =
    used != null && card.action === 'watch'
      ? estimate(card.close, capital, as_of, weather.ceiling, used, same)
      : null
  return (
    <div className="plan">
      <div className="between wrap">
        {f ? (
          <div className="row wrap">
            <strong>参考 {num(f.shares, 0)} 股</strong>
            <span>
              预计占用 <b>¥{num(f.debit)}</b>
            </span>
            <span>
              往返成本 <b>¥{num(f.roundtrip_cost)}</b>
            </span>
            <small className="muted">含滑点 · 每边佣金最低 5 元</small>
          </div>
        ) : (
          <span className="muted">
            参考 0 股 ·{' '}
            {card.action === 'skip'
              ? '本日观望，不安排新增'
              : used == null
                ? '持仓报价不全'
                : '预算不足一手或已达上限'}
          </span>
        )}
        <details>
          <summary>买入前防冲动检查单　{checked.length}/4</summary>
          <div className="checks">
            {discipline.map((s, i) => (
              <label key={s}>
                <input
                  type="checkbox"
                  checked={checked.includes(i)}
                  onChange={() => set(toggleCheck(checked, i))}
                />
                {s}
                {i === 3 ? ' ¥' + num(card.ruler.stop) : ''}
              </label>
            ))}
            <small className="muted">仅供本人核对，勾选不会发起交易。</small>
          </div>
        </details>
      </div>
    </div>
  )
}
function Card({ card }: { card: S['Card'] }) {
  const { inspect, pro, capital } = useDesk()
  const { name, used, positions } = usePersonalBook()
  const r = card.ruler
  return (
    <article className="stock-card">
      <div
        role="button"
        tabIndex={0}
        onClick={() => inspect(card.symbol)}
        onKeyDown={(e) => {
          if (e.currentTarget === e.target && (e.key === 'Enter' || e.key === ' ')) {
            e.preventDefault()
            inspect(card.symbol)
          }
        }}
      >
        <div className="card-grid">
          <div className="symbol">
            <div className="row">
              <Favorite symbol={card.symbol} />
              <b>{name(card.symbol) || card.symbol}</b>
            </div>
            {name(card.symbol) && <small className="muted">{card.symbol}</small>}
            <span className={'badge ' + (card.action === 'watch' ? 'blue' : 'neutral')}>
              {card.action === 'watch' ? '关注' : '观望'}
            </span>
          </div>
          <strong className="text-right">{num(card.close)}</strong>
          <Spark symbol={card.symbol} />
          <div className="ruler">
            <div className="rail" />
            <div className="rail risk" style={{ left: pct(r.stop_x, 5), right: pct(1 - r.entry_x, 5) }} />
            <div className="rail gain" style={{ left: pct(r.entry_x, 5), right: pct(1 - r.take_x, 5) }} />
            {(['stop', 'entry', 'take'] as const).map((k, i) => (
              <div
                key={k}
                className={'marker ' + k}
                style={{ left: r[(k + '_x') as 'stop_x' | 'entry_x' | 'take_x'] * 100 + '%' }}
              >
                <small>{k === 'entry' ? '参考' : <Term termKey={k}>{i === 0 ? '止损' : '止盈'}</Term>}</small>
                <i />
                <b>{num(r[k])}</b>
              </div>
            ))}
          </div>
          <p>
            {pro
              ? card.reason
              : card.action === 'skip'
                ? '先观察，等条件改善再复核。'
                : '跌到 ' + num(r.stop) + ' 元复核风险，涨到 ' + num(r.take) + ' 元检查是否锁定利润。'}
          </p>
          <ChevronRight className="muted" size={16} />
        </div>
        {pro && <Pro p={card.professional} />}
      </div>
      <Plan card={card} key={[capital, used, positions.find((p) => p.symbol === card.symbol)?.value].join()} />
    </article>
  )
}
export default function Today() {
  const { route, setRoute, session, pro } = useDesk()
  const [expanded, show] = useState(false)
  const query = useData<S['Today']>('today', { route })
  const d = query.data
  const common = d ?? session.first
  if (session.first.dataset === 'full')
    return (
      <>
        <section className="panel block-panel release-hero">
          <div>
            <span className="badge blue">ETF 资产配置</span>
            <h2>先核对持仓，再看是否需要调整</h2>
            <p>暂无有效股票推荐。B1 四桶等权与 B0 债现组合用作研究基准，三档切换与纯进攻仅供比较。</p>
            <a href="#etf" className="primary row">
              查看 ETF 逐年回撤与配置试算
            </a>
          </div>
          <div>
            <h2>股票研究归档</h2>
            <p>六因子 B 独立选股已封存。可查全量行情与历史回放，旧排名不作买卖指引。</p>
            <a href="#stock" className="link">
              查看股票行情 →
            </a>
            　
            <a href="#lab" className="link">
              复核历史实验 →
            </a>
          </div>
        </section>
        <Review />
      </>
    )
  return (
    <>
      {!!common.warnings.length && (
        <div className="notice">
          <button className="row w-full text-left" aria-expanded={expanded} onClick={() => show(!expanded)}>
            <ShieldAlert size={17} />
            <b>风险提示</b>
            <span>{common.warnings[0]}</span>
            <small className="ml-auto">{expanded ? '收起' : '全部 ' + common.warnings.length + ' 条'}</small>
            <ChevronDown size={15} />
          </button>
          {expanded && common.warnings.slice(1).map((w, i) => <p key={i}>{w}</p>)}
        </div>
      )}
      <div className="summaries">
        <Weather w={common.weather} />
        <Review />
        <Brief b={common.briefing} />
      </div>
      <section className="panel watch">
        <div className="between watch-head wrap">
          <h2>
            <span className="step">03</span> 今日候选计划
            {d && <span className="count">{Math.min(5, d.cards.length)}</span>}
          </h2>
          <div className="row">
            <span className="muted">路线</span>
            <Seg
              items={routes}
              value={route}
              set={setRoute}
              label={(r) => (
                <>
                  {r}{' '}
                  <span>{pro ? names[r] : { A: '攻守搭配', B: '少换股', C: '盈亏比较', D: '同行强弱' }[r]}</span>
                </>
              )}
            />
          </div>
        </div>
        {!d ? (
          <Pending {...query} />
        ) : inactive(d.state) ? (
          <div className="empty amber">{route === 'D' ? disabledText : '停用 / 未参评'}</div>
        ) : d.cards.length ? (
          <>
            <p className="note muted guidance">
              按顶部本金逐只试算，单票最多 20%。各卡共享同一笔资金，股数不能相加。
            </p>
            <div className="card-grid card-label">
              <span>标的 / 动作</span>
              <span className="text-right">收盘价</span>
              <span className="spark">近 20 日</span>
              <span className="text-center">价格标尺 · 元</span>
              <span>观察理由</span>
            </div>
            {d.cards.slice(0, 5).map((c) => (
              <Card key={c.symbol} card={c} />
            ))}
          </>
        ) : (
          <div className="empty">{d.state === 'no_event' ? '未发现扩散机会' : '该日暂无观察标的'}</div>
        )}
      </section>
      <div className="panel block-panel plan-note">
        <Budget b={common.budget} />
        <div>
          <h2>如何使用这些数字</h2>
          <p>
            每张卡独立试算，不可相加。先扣已有持仓，再取单票 20% 和市场总仓剩余额度中较小的一项，按 100
            股向下取整。未录入时按空仓估算。
          </p>
          <p className="muted">价格标尺用于观察，触线不保证按该价成交。个人持仓提醒以你设定的价格为准。</p>
        </div>
      </div>
    </>
  )
}
