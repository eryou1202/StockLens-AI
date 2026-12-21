import { useEffect, useRef, useState, useMemo } from 'react'
import {
  CandlestickSeries,
  ColorType,
  CrosshairMode,
  HistogramSeries,
  LineSeries,
  type LogicalRange,
  createChart,
  createSeriesMarkers,
} from 'lightweight-charts'
import { CandlestickChart, CalendarRange, Search, Focus, Waypoints } from 'lucide-react'
import { routes, type S } from './api'
import { TermTooltip as Term, num, pct, Pending, Seg, useData, useDesk } from './ui'
import { Chart } from './Chart'
import { ma, macd, boll, rsi, health } from './indicators'
import { Favorite, usePersonalBook } from './personal'

function Checkup({ data }: { data: S['Stock'] }) {
  const { pro } = useDesk()
  const { quotes } = usePersonalBook()
  const q = quotes.get(data.symbol)
  const chip = { kind: 'stock', symbol: data.symbol, label: data.symbol + ' · 排雷' }
  const live = !useDesk().session.offline
  const h = health(data.candles)
  const trend =
    h.trend == null
      ? '趋势资料不足'
      : h.trend > 0.02
        ? '股价高于近 20 日均价，走势偏强'
        : h.trend < -0.02
          ? '股价低于近 20 日均价，走势偏弱'
          : '股价靠近近期均价，方向还不明显'
  const risk =
    h.risk == null
      ? '暂无法判断波动'
      : h.risk > 0.04
        ? '日常波动较大，先估算能承受的损失'
        : h.risk < 0.02
          ? '近期日常波动较小，仍要留意突发变化'
          : '近期波动适中，留意止损距离'
  const amount =
    h.activity == null
      ? '成交记录不足'
      : h.activity > 1.2
        ? '当日成交额明显高于近 20 日均值'
        : h.activity < 0.8
          ? '当日成交偏淡，注意流动性'
          : '当日成交额接近近期平均水平'
  return (
    <section className="panel block-panel diagnosis" {...(live ? dragCard(chip) : {})}>
      <div className="between wrap">
        <h2>{q?.name || data.symbol} · 个股体检</h2>
        {live && <PinCard chip={chip} />}
        <span className="muted">{data.adjust === 'raw' ? '原始价含除权跳空' : '前复权口径'} · 近 20 日</span>
      </div>
      <div className="three">
        {[trend, risk, amount].map((s, i) => (
          <div key={s}>
            <b>{['趋势', '波动', '成交'][i]}</b>
            {s}。
          </div>
        ))}
      </div>
      {pro && (
        <>
          <div className="row wrap metrics">
            {Object.entries({
              ATR20: num(h.atr, 4),
              'ATR%': pct(h.risk),
              '20 日振幅': pct(h.amplitude),
              区间位置: pct(h.location),
              '最高 / 最低': num(h.high) + ' / ' + num(h.low),
              '日均额 / 亿': num(h.amount == null ? null : h.amount / 1e8),
            }).map(([k, v]) => (
              <span key={k}>
                {k} <b>{v}</b>
              </span>
            ))}
          </div>
          <div className="row wrap metrics">
            {routes.map((r) => (
              <span key={r}>
                路线 {r} <b>{q?.signals[r] === 'off' ? '停用' : num(q?.scores[r], 5)}</b>
              </span>
            ))}
            <span>
              综合 <b>{num(q?.score, 1)}</b>
            </span>
          </div>
        </>
      )}
    </section>
  )
}
const averages = [5, 10, 20, 60]
const palette = ['#588df3', '#ce8c36', '#31b59d', '#a28ce8']

function Candles({ data }: { data: S['Stock'] }) {
  const { light, international, pro, route } = useDesk()
  const { book } = usePersonalBook()
  const today = useData<S['Today']>('today', { route })
  const plan = today.data?.cards.find((x) => x.symbol === data.symbol)?.ruler
  const own = book.positions.find((x) => x.symbol === data.symbol)
  const stop = own?.stop ?? plan?.stop,
    take = own?.take ?? plan?.take
  const [av, setAv] = useState([5, 20]),
    [band, setBand] = useState(false),
    [levels, setLevels] = useState(true)
  const [pane, choose] = useState('成交量')
  const visible = pro ? pane : '成交量'
  const range = useRef<LogicalRange | null>(null),
    resetting = useRef(false)
  const { candles, events, history } = data
  const studies = useMemo(() => {
    const closes = candles.map((c) => c.close)
    return {
      sma: averages.map((n) => ma(closes, n)),
      bands: boll(closes),
      rsi: rsi(closes),
      macd: macd(closes),
      volume: ma(
        candles.map((c) => c.volume),
        5,
      ),
    }
  }, [candles])
  const ref = useRef<HTMLDivElement>(null)
  const [cursor, mark] = useState<number>()
  const [scale, resize] = useState<{ from: number; to: number; width: number }>()
  const [revision, reset] = useState(0)
  useEffect(() => {
    const container = ref.current!
    const fg = light ? '#576477' : '#96A3B7',
      grid = light ? '#ecedf1' : '#232833'
    const red = '#E5534B',
      green = '#2DA47E',
      up = international ? green : red,
      down = international ? red : green
    const chart = createChart(container, {
      layout: {
        background: { type: ColorType.Solid, color: 'transparent' },
        textColor: fg,
        attributionLogo: true,
      },
      height: 440,
      width: container.clientWidth,
      grid: { vertLines: { color: grid }, horzLines: { color: grid } },
      rightPriceScale: { borderVisible: false, minimumWidth: 80, scaleMargins: { top: 0.11, bottom: 0.09 } },
      timeScale: { borderColor: grid, minBarSpacing: 0.1 },
      crosshair: { mode: CrosshairMode.Normal },
    })
    const series = chart.addSeries(CandlestickSeries, {
      upColor: up,
      downColor: down,
      wickUpColor: up,
      wickDownColor: down,
      borderVisible: false,
    })
    series.setData(
      candles.map(({ date, open, high, low, close }) =>
        open == null || high == null || low == null || close == null
          ? { time: date }
          : { time: date, open, high, low, close },
      ),
    )
    // Whitespace alone can bridge a gap in a line series. Split runs explicitly.
    function line(values: (number | null)[], color: string, pane = 0) {
      let points: { time: string; value: number }[] = []
      function flush() {
        if (!points.length) return
        const line = chart.addSeries(
          LineSeries,
          {
            color,
            lineWidth: 1,
            priceLineVisible: false,
            lastValueVisible: false,
            crosshairMarkerVisible: false,
            pointMarkersVisible: points.length === 1,
          },
          pane,
        )
        line.setData(points)
        points = []
      }
      values.forEach((v, i) => {
        if (v == null) flush()
        else points.push({ time: candles[i].date, value: v })
      })
      flush()
    }
    if (pro) {
      averages.forEach((n, i) => {
        if (av.includes(n)) line(studies.sma[i], palette[i])
      })
      if (band) {
        line(studies.bands.upper, '#849abd')
        line(studies.bands.lower, '#849abd')
        if (!av.includes(20)) line(studies.bands.mid, palette[2])
      }
    }
    if (levels) {
      if (stop) series.createPriceLine({ price: stop, title: '止损', color: down, lineWidth: 1 })
      if (take) series.createPriceLine({ price: take, title: '止盈', color: up, lineWidth: 1 })
    }
    if (visible === 'RSI(14)') line(studies.rsi, palette[0], 1)
    else {
      const vol = visible === '成交量'
      const histogram = chart.addSeries(
        HistogramSeries,
        {
          priceFormat: vol ? { type: 'volume' } : { type: 'price', precision: 3, minMove: 0.001 },
          priceLineVisible: false,
          lastValueVisible: false,
        },
        1,
      )
      histogram.setData(
        candles.map((c, i) => {
          const value = vol ? c.volume : studies.macd.hist[i]
          const color = vol
            ? c.close == null || c.open == null
              ? fg
              : c.close >= c.open
                ? up
                : down
            : (value ?? 0) >= 0
              ? up
              : down
          return value == null ? { time: c.date } : { time: c.date, value, color: color + '9a' }
        }),
      )
      if (vol) line(studies.volume, palette[0], 1)
      else {
        line(studies.macd.dif, palette[0], 1)
        line(studies.macd.dea, palette[1], 1)
      }
    }
    chart.panes()[1]?.setHeight(104)
    createSeriesMarkers(
      series,
      [...events]
        .sort((a, b) => a.date.localeCompare(b.date))
        .map((e) => ({
          time: e.date,
          position: 'aboveBar',
          color: e.verified ? '#4C8BF5' : '#E5A93C',
          shape: 'circle',
          text: e.verified ? '已核' : '待核',
          size: 0.6,
        })),
    )
    const time = chart.timeScale()
    function sync() {
      const range = time.getVisibleLogicalRange()
      if (range && time.width())
        resize({ from: Number(range.from), to: Number(range.to), width: time.width() })
    }
    const indices = new Map(candles.map((v, i) => [v.date, i]))
    chart.subscribeCrosshairMove((p) => mark(p.time ? indices.get(String(p.time)) : undefined))
    time.subscribeVisibleLogicalRangeChange(sync)
    time.subscribeSizeChange(sync)
    if (range.current) time.setVisibleLogicalRange(range.current)
    else time.fitContent()
    sync()
    const observer = new ResizeObserver(() => {
      if (container.clientWidth) chart.resize(container.clientWidth, 440)
    })
    observer.observe(container)
    return () => {
      range.current = resetting.current ? null : time.getVisibleLogicalRange()
      resetting.current = false
      observer.disconnect()
      chart.remove()
    }
  }, [
    data,
    light,
    international,
    revision,
    candles,
    events,
    pro,
    studies,
    visible,
    av,
    band,
    levels,
    stop,
    take,
  ])
  const index = cursor ?? candles.length - 1
  const c = candles[index]
  const byDate = new Map(history.map((r) => [r.date, r.scores]))
  const lines = routes.map((route) => ({
    route,
    values: candles.map((k) => byDate.get(k.date)?.[route] ?? null),
  }))
  return (
    <>
      <section className="panel block-panel">
        <div className="between wrap">
          <h2>
            <CandlestickChart />
            {data.symbol} <span className="badge neutral">日线</span>
          </h2>
          <button
            className="row link"
            onClick={() => {
              resetting.current = true
              reset((v) => v + 1)
            }}
          >
            <Focus size={15} />
            重置视野
          </button>
        </div>
        <div className="row wrap studies">
          {pro && (
            <>
              {averages.map((n, i) => (
                <button
                  key={n}
                  aria-pressed={av.includes(n)}
                  style={{ color: av.includes(n) ? palette[i] : undefined }}
                  onClick={() => setAv(av.includes(n) ? av.filter((v) => v !== n) : [...av, n])}
                >
                  MA{n}
                </button>
              ))}
              <button aria-pressed={band} onClick={() => setBand(!band)}>
                布林带 (20, 2)
              </button>
            </>
          )}
          <button
            disabled={!stop && !take}
            aria-pressed={levels && !!(stop || take)}
            onClick={() => setLevels(!levels)}
          >
            止盈止损线
          </button>
          <small className="muted">
            {stop || take
              ? '止损 ' +
                num(stop) +
                (own?.stop ? ' · 个人' : ' · 路线 ' + route) +
                '　止盈 ' +
                num(take) +
                (own?.take ? ' · 个人' : ' · 路线 ' + route)
              : '本路线和个人记录均无参考线'}
          </small>
        </div>
        {c && (
          <div className="row wrap ticks">
            <b>{c.date}</b>
            {(['open', 'high', 'low', 'close', 'volume', 'amount'] as const).map((k, i) => (
              <span key={k}>
                {['开', '高', '低', '收', '量 / 股', '额 / 元'][i]} <b>{num(c[k], i < 4 ? 2 : 0)}</b>
              </span>
            ))}
          </div>
        )}
        <div ref={ref} className="candles" />
        <div className="between wrap">
          {pro ? <Seg items={['成交量', 'MACD', 'RSI(14)']} value={visible} set={choose} /> : <b>成交量</b>}
          <span className="muted">
            {visible === '成交量'
              ? '5 日均量 ' + num(studies.volume[index], 0)
              : visible === 'MACD'
                ? 'DIF ' +
                  num(studies.macd.dif[index], 4) +
                  '　DEA ' +
                  num(studies.macd.dea[index], 4) +
                  '　MACD ' +
                  num(studies.macd.hist[index], 4)
                : 'RSI ' + num(studies.rsi[index])}
          </span>
        </div>
        {pro && (
          <>
            <h2>
              <Waypoints />
              历史<Term termKey="score">路线评分</Term>
            </h2>
            {scale && (
              <Chart
                dates={candles.map((k) => k.date)}
                lines={lines}
                scale={scale}
                cursor={cursor}
                format={(v) => num(v, 4)}
              />
            )}
            <p className="muted note">上下图共用交易日。空白表示没有可用评分，分值只在同一路线内比较。</p>
          </>
        )}
      </section>
      <section className="panel block-panel">
        <h2>
          <CalendarRange />
          除权与分红<span className="count">{events.length}</span>
        </h2>
        {events.length ? (
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>日期</th>
                  <th>现金分红（元 / 股）</th>
                  <th>送转（股 / 股）</th>
                  <th>核验</th>
                </tr>
              </thead>
              <tbody>
                {events.map((e, i) => (
                  <tr key={i}>
                    <td>{e.date}</td>
                    <td>{num(e.cash_per_share, 6)}</td>
                    <td>{num(e.bonus_per_share, 6)}</td>
                    <td>
                      <span className={'badge ' + (e.verified ? 'blue' : 'amber')}>
                        {e.verified ? '已核验' : '待核验'}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="muted">暂无归档事件</p>
        )}
        <small className="muted">
          <a href="https://www.tradingview.com/" target="_blank" rel="noreferrer" className="link">
            TradingView Lightweight Charts™
          </a>{' '}
          · Copyright (c) 2026 TradingView, Inc.
        </small>
      </section>
    </>
  )
}

import { PinCard, dragCard } from './Chat'
import { Copilot } from './Copilot'
export default function Stock({ initial, remember }: { initial: string; remember?: (s: string) => void }) {
  const { session } = useDesk()
  const { name, rows } = usePersonalBook()
  const [symbol, select] = useState(initial),
    [search, type] = useState(initial),
    [invalid, warn] = useState(false)
  const [adjust, set] = useState<S['Stock']['adjust']>(session.first.dataset === 'full' ? 'raw' : 'qfq')
  const query = useData<S['Stock']>('stocks/' + symbol, { adjust })
  const d = query.data
  function go(s: string) {
    const match = rows.filter((row) => row.name?.toUpperCase().includes(s))
    if (s && match.length === 1) s = match[0].symbol
    if (!/^\d{6}\.(SH|SZ)$/.test(s)) {
      warn(true)
      return
    }
    warn(false)
    select(s)
    type(s)
    remember?.(s)
  }
  return (
    <div className="stack">
      {!remember && (
        <div className="row">
          <Favorite symbol={symbol} />
          <h1>{name(symbol) || symbol}</h1>
          <span className="badge blue">模拟研究</span>
          {session.first.as_of}
        </div>
      )}
      <div className="between wrap">
        <form
          className="row"
          onSubmit={(e) => {
            e.preventDefault()
            const s = search.trim().toUpperCase()
            go(/^\d{6}$/.test(s) ? s + (/^[69]/.test(s) ? '.SH' : '.SZ') : s)
          }}
        >
          <input
            aria-label="股票代码"
            value={search}
            onChange={(e) => type(e.target.value)}
            placeholder="股票代码或简称"
            maxLength={12}
          />
          <button className="primary row">
            <Search size={14} />
            查询
          </button>
        </form>
        <Seg
          items={['qfq', 'raw'] as const}
          value={adjust}
          set={set}
          label={(k) => <Term termKey={k}>{k === 'qfq' ? '前复权' : '原始价'}</Term>}
        />
      </div>
      {invalid && <p className="amber">请输入唯一的股票简称或六位代码，例如 600519.SH</p>}
      <div className="row muted wrap">
        快捷查看{' '}
        {Array.from(new Set(['600519.SH', ...session.first.cards.map((c) => c.symbol)])).map((s) => (
          <button key={s} onClick={() => go(s)} className={s === symbol ? 'link' : ''}>
            {name(s) || s}
          </button>
        ))}
      </div>
      {!d ? (
        <Pending {...query} />
      ) : (
        <>
          {d.warnings
            .filter((w) => !session.first.warnings.includes(w))
            .map((w) => (
              <div className="notice" key={w}>
                {w}
              </div>
            ))}
          {!session.offline && session.first.dataset === 'full' && (
            <Copilot label="AI 排雷体检" key={d.symbol} context={{ kind: 'stock', symbol: d.symbol }} />
          )}
          <Checkup data={d} />
          {d.candles.length ? (
            <Candles key={symbol + adjust} data={d} />
          ) : (
            <div className="empty">该区间无行情记录</div>
          )}
        </>
      )}
    </div>
  )
}
