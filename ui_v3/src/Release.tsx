import { CalendarClock, Database, History, TriangleAlert } from 'lucide-react'
import { Session } from './api'
import './release.css'

export type Release = {
  release_id: string
  market_date: string
  stock_signal: string | null
  etf_signal: string | null
  stock_backtest: string
  etf_backtest: string
  stocks: number
  sessions: number
  qualification: string
  financial_end: string
  financial_symbols: number
  archive_id: string
  archive_status: string
  clean_snapshot: string
  archive_snapshot: string
  blockers: string[]
  pit_sha256: string
  etf_runs: string[]
}
export async function latest() {
  const res = await fetch('/api/v3/release/status', { cache: 'no-store', signal: AbortSignal.timeout(12000) })
  if (!res.ok) throw Error('没有通过校验的发布清单')
  const r: Release = await res.json()
  if (!/^\d{8}_\d{6}_\d{6}$/.test(r.release_id) || !r.market_date) throw Error('清单格式有误')
  return r
}
export async function openRelease() {
  const r = await latest()
  const session = await Session.start(false, r.release_id)
  if (session.offline || session.first.dataset !== 'full' || session.first.as_of !== r.market_date)
    throw Error('批次不一致')
  return { r, session }
}
export function ReleaseBar({
  r,
  session,
  id,
  operations,
}: {
  r?: Release
  session: Session
  id: number
  operations?: boolean
}) {
  const market = r?.market_date ?? session.first.as_of
  const fund = id === 5 || (operations && [0, 1, 6].includes(id))
  const signal = r ? (fund ? r.etf_signal : r.stock_signal) : null
  const tested = r ? (fund ? r.etf_backtest : r.stock_backtest) : session.first.as_of
  const today = new Intl.DateTimeFormat('sv-SE', { timeZone: 'Asia/Shanghai' }).format(new Date())
  const stale = market < today
  return (
    <div className="release-strip">
      <div className="release-dates">
        <span>
          <Database />
          行情更新日期 <b>{market}</b>
        </span>
        <span>
          <CalendarClock />
          {fund ? '季度模型信号日期' : '模型信号日期'}{' '}
          <b className={!signal || signal < market ? 'amber' : ''}>{signal ?? '暂无有效信号'}</b>
        </span>
        <span>
          <History />
          回测截止日期 <b>{tested}</b>
        </span>
      </div>
      <div className="release-info">
        <TriangleAlert size={15} />
        <div>
          {r ? (stale ? '历史快照，行情早于当前日期。' : '仅供研究。') : '离线历史小样，不可用于当前决策。'}
          {!signal
            ? '暂无有效股票推荐。'
            : signal < market
              ? '季度研究目标早于行情，非本日新信号。'
              : '仅为研究目标。'}
          {tested < market && '回测截止日早于行情。'}
          {r && !fund && '股票路线已封存研究归档，B 独立选股停用。'}
          {r &&
            [2, 3].includes(id) &&
            '历史评分与模拟账来自旧工程批次 ' + r.archive_id + '，不继承新行情的认证。'}
        </div>
      </div>
      {r && id === 4 && (
        <div className="release-proof">
          <strong>研究比较资格 · {r.qualification}</strong>　行情 {r.clean_snapshot.slice(0, 12)}
          　行业及风险警示 {r.pit_sha256.slice(0, 12)}　 财报试点 {r.financial_symbols} 股，截至{' '}
          {r.financial_end}，未覆盖全市场。
          <br />
          终审未通过　{r.blockers.join('、')}。 个人账本保存在本机 SQLite，自选备注存于浏览器。
        </div>
      )}
    </div>
  )
}
