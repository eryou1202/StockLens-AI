import { useState } from 'react'
import { usePersonalBook } from './personal'
import { call, direction, money, quote, type Desk, type Save, type Preview } from './ops'

export default function RecordEditor({ d, save }: { d: Desk; save: Save }) {
  const { book } = usePersonalBook()
  const legacy = book.positions.filter((p) => !p.example)
  const [date, when] = useState(d.plan.as_of),
    [cash, set] = useState(String(d.book.cash / 100))
  const [list, update] = useState(
    d.plan.holds.map((x) => ({ symbol: x.symbol, shares: String(x.shares), price: String(x.price / 1000) })),
  )
  const [result, show] = useState<{ preview: Preview; name: string; content: string }>(),
    [error, fail] = useState('')
  async function upload(file: File) {
    fail('')
    show(undefined)
    try {
      if (file.size > 3 * 1024 * 1024) throw Error('请使用 3 MB 内的导出文件')
      const bytes = new Uint8Array(await file.arrayBuffer())
      let text = ''
      for (let j = 0; j < bytes.length; j += 16384)
        text += String.fromCharCode(...bytes.subarray(j, j + 16384))
      const params = { name: file.name, content: btoa(text) }
      const preview = await call<Preview>('preview', params)
      show({ ...params, preview })
    } catch (e) {
      fail(String(e))
    }
  }
  return (
    <div className="edit-area">
      <div className="bar">
        <label>
          记账日
          <input type="date" value={date} onChange={(e) => when(e.target.value)} />
        </label>
        <label>
          期初 / 核对现金（元）
          <input type="number" min={0} step=".01" value={cash} onChange={(e) => set(e.target.value)} />
        </label>
        <label className="soft file">
          导入 CSV / XLSX
          <input
            aria-label="上传交割单"
            type="file"
            accept=".csv,.xlsx"
            onChange={(e) => {
              const f = e.target.files?.[0]
              if (f) void upload(f)
              e.target.value = ''
            }}
          />
        </label>
      </div>
      <p>
        持仓表需代码、份额和成本价，覆盖持仓前请核对现金。交割单需先建期初账，再按成交日、方向、数量、成交价和实际费用追加。同日按原顺序。
      </p>
      {error && <p role="alert">{error}</p>}
      {result && (
        <section className="preview">
          <h3>
            入账前预览 · {result.preview.kind === 'trade' ? '交割单' : '替换持仓'} ·{' '}
            {result.preview.rows.length} 行
          </h3>
          <p>{Object.values(result.preview.fields).join(' / ')}</p>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  {[
                    '代码',
                    '份额',
                    '成本 / 成交价',
                    '成交日期',
                    '方向',
                    '金额',
                    '佣金',
                    '税费',
                    '过户费',
                    '其他',
                  ].map((t) => (
                    <th key={t}>{t}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {result.preview.rows.map((r, i) => (
                  <tr key={i}>
                    <td>{r.symbol}</td>
                    <td>{r.shares}</td>
                    <td>{quote(r.price)}</td>
                    <td>{r.day}</td>
                    <td>{r.side && direction(r.side)}</td>
                    <td>{money(r.amount)}</td>
                    <td>{r.side && !r.fee_known ? '缺失，未扣' : money(r.fee)}</td>
                    <td>{money(r.tax)}</td>
                    <td>{money(r.transfer)}</td>
                    <td>{money(r.other)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="bar">
            <button
              className="primary"
              onClick={() =>
                void save({ op: 'import', name: result.name, content: result.content, cash, date })
              }
            >
              确认整批入账
            </button>
            <button className="soft" onClick={() => show(undefined)}>
              取消
            </button>
          </div>
        </section>
      )}
      <details open={!d.book.events.length}>
        <summary>手动录入 / 修改持仓与现金</summary>
        {list.map((v, i) => (
          <div className="bar" key={i}>
            {(['symbol', 'shares', 'price'] as const).map((key, j) => (
              <label key={key}>
                {['代码', '份额', '成本价'][j]}
                <input
                  value={v[key]}
                  onChange={(e) =>
                    update(list.map((x, index) => (i === index ? { ...x, [key]: e.target.value } : x)))
                  }
                />
              </label>
            ))}
            <button className="soft" onClick={() => update(list.filter((_, n) => n !== i))}>
              移除
            </button>
          </div>
        ))}
        <div className="bar">
          <button className="soft" onClick={() => update([...list, { symbol: '', shares: '', price: '' }])}>
            ＋ 添加持仓
          </button>
          {legacy.length > 0 && !d.demo && (
            <button
              className="soft"
              onClick={() =>
                update(
                  legacy.map((x) => ({ symbol: x.symbol, shares: String(x.shares), price: String(x.cost) })),
                )
              }
            >
              读取旧浏览器持仓到草稿
            </button>
          )}
          <button
            className="primary"
            onClick={() => {
              if (!d.book.events.length || confirm('覆盖当前持仓和现金，保留历史，差额记为人工核对。继续？'))
                void save({ op: 'snapshot', cash, date, rows: list })
            }}
          >
            {d.book.events.length ? '保存余额与持仓' : '确认建账'}
          </button>
        </div>
        <small>请使用交易日收盘余额。首次无持仓可仅录现金。修正余额不算出入金，也不代记交易。</small>
      </details>
      {d.book.events.length > 0 && (
        <>
          <details>
            <summary>追加逐笔成交</summary>
            <form
              className="bar"
              onSubmit={(e) => {
                e.preventDefault()
                const f = new FormData(e.currentTarget)
                void save({ op: 'trade', day: date, ...Object.fromEntries(f.entries()) })
              }}
            >
              <select name="side" aria-label="成交方向">
                <option value="buy">买入</option>
                <option value="sell">卖出</option>
              </select>
              {['symbol', 'shares', 'price', 'fee', 'tax', 'transfer', 'other'].map((key, i) => (
                <label key={key}>
                  {['代码', '份数', '成交价', '佣金', '印花税', '过户费', '其他费'][i]}
                  <input name={key} required defaultValue={i >= 4 ? '0' : ''} />
                </label>
              ))}
              <button className="primary">记录实际成交</button>
            </form>
          </details>
          <details>
            <summary>追加出入金</summary>
            <form
              className="bar"
              onSubmit={(e) => {
                e.preventDefault()
                void save({ op: 'deposit', date, amount: new FormData(e.currentTarget).get('amount') })
              }}
            >
              <label>
                净额（转出填负数）
                <input name="amount" type="number" step=".01" required />
              </label>
              <button className="primary">确认现金变动</button>
            </form>
          </details>
        </>
      )}
    </div>
  )
}
