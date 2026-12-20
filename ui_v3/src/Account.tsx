import { useRef, useState, type FormEvent } from 'react'
import { Download, Upload, Plus, Star, Wallet, ShieldAlert } from 'lucide-react'
import { usePersonalBook, Security } from './personal'
import { position, parseBook, ticker, type Position } from './research'
import { KPIs, num, pct, tone, useDesk, Seg } from './ui'
import Ledger from './Ledger'

function Editor({ record, done }: { record?: Position; done: () => void }) {
  const { book, save, quotes } = usePersonalBook()
  const [code, edit] = useState(record?.symbol ?? '')
  const [error, fail] = useState('')
  function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault()
    const f = new FormData(e.currentTarget)
    const text = (k: string) => String(f.get(k) ?? '').trim()
    const optional = (k: string) => (text(k) ? Number(text(k)) : null)
    const symbol = ticker(code)
    const p: Position = {
      symbol,
      name: text('name'),
      cost: +text('cost'),
      shares: +text('shares'),
      stop: optional('stop'),
      take: optional('take'),
      peak: optional('peak'),
      note: text('note'),
      example: record?.example,
    }
    const next = position(book, p, record?.symbol)
    try {
      parseBook(JSON.stringify(next))
    } catch (e) {
      fail((e as Error).message)
      return
    }
    if (save(next)) done()
  }
  return (
    <form className="panel block-panel editor" onSubmit={submit}>
      <h2>
        {record ? '编辑持仓' : '录入持仓'} <span className="badge neutral">仅保存在此浏览器</span>
      </h2>
      <div className="formgrid">
        <label>
          股票代码
          <input
            required
            autoFocus
            placeholder="例如 600519"
            value={code}
            onChange={(e) => edit(e.target.value)}
            maxLength={9}
          />
        </label>
        <label>
          股票名称
          <input
            name="name"
            maxLength={40}
            placeholder={quotes.get(ticker(code))?.name ?? '可选'}
            defaultValue={record?.name}
          />
        </label>
        <label>
          每股成本 · 元
          <input name="cost" type="number" min=".0001" step=".0001" required defaultValue={record?.cost} />
        </label>
        <label>
          持有股数
          <input name="shares" type="number" min="1" step="1" required defaultValue={record?.shares} />
        </label>
        {(['stop', 'take', 'peak'] as const).map((k, i) => (
          <label key={k}>
            {['止损价', '止盈价', '持有期间最高价'][i]} · 元
            <input
              name={k}
              type="number"
              step=".01"
              min=".01"
              placeholder="选填"
              defaultValue={record?.[k] ?? ''}
            />
          </label>
        ))}
        <label>
          买入笔记
          <input name="note" maxLength={500} placeholder="记录当时的理由" defaultValue={record?.note} />
        </label>
      </div>
      <p className="note muted">
        填写持有期间最高价后，若该价高于成本且快照价已回落至少 5%，首页会提醒复核。请使用与快照相同的价格口径。
      </p>
      {error && (
        <span className="red" role="alert">
          {error}
        </span>
      )}
      <div className="row">
        <button className="primary">保存记录</button>
        <button type="button" onClick={done}>
          取消
        </button>
      </div>
    </form>
  )
}
export function Example() {
  const { book, save, quotes } = usePersonalBook()
  const { session } = useDesk()
  function add() {
    const first = session.first.cards.find((c) => quotes.get(c.symbol)?.close)
    if (!first || book.positions.length) return
    save(
      position(book, {
        symbol: first.symbol,
        name: '',
        cost: first.close,
        shares: 100,
        stop: first.ruler.stop,
        take: first.ruler.take,
        peak: null,
        note: '示例持仓，仅供体验',
        example: true,
      }),
    )
  }
  return (
    <button
      className="link"
      disabled={!session.first.cards.some((c) => quotes.get(c.symbol)?.close)}
      onClick={add}
    >
      一键导入示例持仓
    </button>
  )
}
export function Watchlist() {
  const { book, quotes, save } = usePersonalBook()
  const stars = Object.entries(book.stars)
  return (
    <section className="panel block-panel">
      <div className="between">
        <h2>
          <Star />
          自选观察池<span className="count">{stars.length}</span>
        </h2>
        <a className="link" href="#stock">
          去选股
        </a>
      </div>
      {!stars.length ? (
        <p className="muted">点股票旁的星标，把想继续观察的股票放在这里。</p>
      ) : (
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {['标的', '快照价', '5 日涨跌', '20 日涨跌', '看多路线', '备注'].map((x) => (
                  <th key={x}>{x}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {stars.map(([s, n]) => {
                const q = quotes.get(s)
                return (
                  <tr key={s}>
                    <td>
                      <Security symbol={s} />
                    </td>
                    <td>{num(q?.close)}</td>
                    <td className={tone(q?.change5 ?? null)}>{pct(q?.change5)}</td>
                    <td className={tone(q?.change20 ?? null)}>{pct(q?.change20)}</td>
                    <td>{q?.valid ? q.votes + ' / ' + q.valid : '无信号'}</td>
                    <td>
                      <input
                        aria-label={'自选备注 ' + s}
                        value={n}
                        maxLength={500}
                        placeholder="添加备注"
                        onChange={(e) => save({ ...book, stars: { ...book.stars, [s]: e.target.value } })}
                      />
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
function Holdings() {
  const { capital, session } = useDesk()
  const { positions, used, book, save } = usePersonalBook()
  const [edit, set] = useState<string | null>(location.hash === '#ledger/add' ? '' : null)
  const [msg, message] = useState('')
  const file = useRef<HTMLInputElement>(null)
  function backup() {
    const a = document.createElement('a')
    a.href = URL.createObjectURL(new Blob([JSON.stringify(book, null, 2)], { type: 'application/json' }))
    a.download = 'StockLens-个人记录.json'
    a.click()
    setTimeout(() => URL.revokeObjectURL(a.href), 1000)
  }
  async function restore(f: File) {
    try {
      if (f.size > 5e6) throw Error('文件过大')
      const data = parseBook(await f.text())
      if (
        confirm(
          '用备份中的 ' +
            data.positions.length +
            ' 条持仓和 ' +
            Object.keys(data.stars).length +
            ' 条自选替换本地记录？',
        ) &&
        save(data, true)
      ) {
        set(null)
        message('已恢复备份')
      }
    } catch {
      message('未导入。文件无效或超过 5 MB，现有记录保持不变。')
    }
  }
  const totalCost = positions.reduce((s, p) => s + p.cost * p.shares, 0)
  function finish() {
    set(null)
    if (location.hash === '#ledger/add') location.hash = 'ledger'
  }
  return (
    <>
      <div className="notice row">
        <ShieldAlert size={16} />
        行情截至 {session.first.as_of}
        ，仅按历史收盘价估算。请核对实际交易日与分红送转。个人记录只保存在此浏览器，不会上传。
      </div>
      <div className="between wrap">
        <h2>
          <Wallet />
          个人持仓 · 元
        </h2>
        <div className="row wrap">
          <input
            ref={file}
            type="file"
            hidden
            accept=".json,application/json"
            onChange={(e) => {
              const f = e.target.files?.[0]
              if (f) restore(f)
              e.target.value = ''
            }}
          />
          <button className="row secondary" onClick={backup}>
            <Download size={15} />
            导出备份
          </button>
          <button className="row secondary" onClick={() => file.current?.click()}>
            <Upload size={15} />
            导入备份
          </button>
          <button className="row primary" onClick={() => set('')}>
            <Plus size={15} />
            新增持仓
          </button>
        </div>
      </div>
      {msg && <p role="status">{msg}</p>}
      {edit !== null && (
        <Editor key={edit} record={book.positions.find((p) => p.symbol === edit)} done={finish} />
      )}
      <KPIs
        items={[
          ['持仓市值', num(used)],
          ['占选定本金', pct(used == null ? null : used / capital)],
          [
            '浮动盈亏',
            <span className={tone(used == null ? null : used - totalCost)}>
              {num(used == null ? null : used - totalCost)}
            </span>,
          ],
          ['待复核', positions.filter((p) => p.alerts.length).length + ' 只'],
        ]}
      />
      <section className="panel block-panel">
        {!positions.length ? (
          <div className="row wrap">
            尚未录入持仓。
            <Example />
          </div>
        ) : (
          <>
            <div className="scroll">
              <table className="holdings">
                <thead>
                  <tr>
                    {[
                      '标的',
                      '成本 / 股数',
                      '现价 / 市值',
                      '浮盈亏 / 比例',
                      '占本金',
                      '止损 / 距离',
                      '止盈 / 距离',
                      '记录管理',
                    ].map((x) => (
                      <th key={x}>{x}</th>
                    ))}
                  </tr>
                </thead>
                {positions.map((p) => (
                  <tbody key={p.symbol}>
                    <tr>
                      <td>
                        <Security symbol={p.symbol} />
                        {p.example && <span className="badge amber">示例</span>}
                      </td>
                      <td>
                        {num(p.cost, 4)}
                        <br />
                        {num(p.shares, 0)}
                      </td>
                      <td>
                        {num(p.price)}
                        <br />
                        {num(p.value)}
                      </td>
                      <td className={tone(p.pnl)}>
                        {num(p.pnl)}
                        <br />
                        {pct(p.gain)}
                      </td>
                      <td className={(p.weight ?? 0) > 0.2 ? 'red' : ''}>{pct(p.weight)}</td>
                      <td>
                        {num(p.stop)}
                        <br />
                        {pct(p.stopGap)}
                      </td>
                      <td>
                        {num(p.take)}
                        <br />
                        {pct(p.takeGap)}
                      </td>
                      <td>
                        <button className="link" onClick={() => set(p.symbol)}>
                          编辑
                        </button>
                        　
                        <button
                          onClick={() => {
                            if (
                              confirm('仅移除 ' + p.symbol + ' 的本地持仓记录，确认已清仓？') &&
                              save(position(book, null, p.symbol))
                            )
                              finish()
                          }}
                        >
                          记录清仓
                        </button>
                      </td>
                    </tr>
                    <tr>
                      <td className="words" colSpan={8}>
                        <span className="amber">{p.alerts.join(' · ')}</span>　
                        <span className="muted">{p.note}</span>
                      </td>
                    </tr>
                  </tbody>
                ))}
              </table>
            </div>
            <small className="muted">
              距离为从快照价到预设价的涨跌幅。缺价时不计算合计市值或盈亏。单票占比按顶部本金计算。
            </small>
          </>
        )}
      </section>
      <Watchlist />
    </>
  )
}
export default function Account() {
  const [tab, set] = useState('我的真实持仓')
  return (
    <>
      <div>
        <Seg items={['我的真实持仓', '模型模拟账本 & 费率试算']} value={tab} set={set} />
      </div>
      {tab === '我的真实持仓' ? <Holdings /> : <Ledger />}
    </>
  )
}
