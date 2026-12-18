import { Database, ShieldCheck, SlidersHorizontal } from 'lucide-react'
import type { S } from './api'
import { KPIs, TermTooltip as Term, num, pct, useData, useDesk, Pending } from './ui'

const states: Record<string, [string, string]> = {
  ok: ['正常', 'green'],
  partial: ['部分成功', 'amber'],
  tripped: ['曾熔断', 'red'],
  not_probed: ['未请求', 'neutral'],
}
export default function Data() {
  const { pro } = useDesk()
  const query = useData<S['DataStatus']>('data/status')
  const d = query.data
  if (!d) return <Pending {...query} />
  const c = d.config
  return (
    <>
      {d.full_status === 'isolated' && (
        <div className="panel isolation row wrap">
          <ShieldCheck size={21} />
          <b>
            <Term termKey="isolated">采集隔离</Term>
          </b>
          全量采集目录已物理隔离，当前面板仅读取已完成的安全快照。
        </div>
      )}
      <div className="between wrap">
        <h2>
          <Database />
          {d.dataset} · {d.last_bar ?? '—'}
        </h2>
        <span className="muted">锁定批次　{d.run_id}</span>
      </div>
      <KPIs
        items={[
          ['股票数', num(d.stocks, 0)],
          ['交易日', num(d.sessions, 0)],
          ['日历覆盖率', pct(d.coverage)],
          ['Tier-1 准入', d.tier1 ? '已通过' : '未通过'],
        ]}
      />
      <section className="panel block-panel">
        <h2>
          <Database />
          数据源健康矩阵
        </h2>
        {d.sources.length ? (
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  {['数据源', '状态', '请求分片', '成功分片', '熔断次数', '成功分片 / 秒'].map((v) => (
                    <th key={v}>{v}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {d.sources.map((s) => (
                  <tr key={s.source}>
                    <td>{s.source}</td>
                    <td>
                      <span className={'badge ' + (states[s.status]?.[1] ?? 'neutral')}>
                        <i className="dot" />
                        {states[s.status]?.[0] ?? s.status}
                      </span>
                    </td>
                    <td>{num(s.attempted, 0)}</td>
                    <td>{num(s.successful, 0)}</td>
                    <td>{num(s.circuits, 0)}</td>
                    <td>{num(s.rate, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p>该批次没有来源审计记录</p>
        )}
      </section>
      <section className="panel block-panel">
        <h2>
          <SlidersHorizontal />
          研究口径与风控参数<span className="badge neutral">只读</span>
        </h2>
        <div className="config">
          {Object.entries({
            资金档位: c.capitals.map((v) => v / 10000 + ' 万').join(' / '),
            单票上限: pct(c.cap, 0),
            执行规则: pro ? c.execution.join(' / ') : '持有五日 / 每日复核 / 每周复核',
            单边滑点: c.slip_bps + ' bp',
            佣金率: c.commission_bps + ' bp',
            最低佣金: num(c.minimum_commission) + ' 元',
            [pro ? '门控模式 · gate' : '研究模式']: pro ? c.gate : c.gate === 'learn' ? '学习权重' : '规则权重',
            契约版本: d.contract,
          }).map(([k, v]) => (
            <div key={k} className="between">
              <span className="muted">{k}</span>
              <b>{v}</b>
            </div>
          ))}
        </div>
      </section>
      <section className="panel block-panel">
        <h2>快照限制</h2>
        {d.warnings.map((w) => (
          <p key={w} className="muted">
            {w}
          </p>
        ))}
      </section>
    </>
  )
}
