import { useCallback, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  LayoutDashboard,
  ChartNoAxesCombined,
  Wallet,
  FlaskConical,
  CandlestickChart,
  Database,
  Sun,
  Moon,
  Search,
  ChevronDown,
  ArrowUpDown,
  CalendarDays,
  BookOpen,
  ArrowUpRight,
  Check,
  ShieldCheck,
  PanelLeft,
  Radio,
  History,
} from 'lucide-react'
import { Session, type Route, type Policy } from './api'
import { Context, Modal, Seg, TermTooltip as Term } from './ui'
import Today from './Today'
import Operations from './Operations'
import Replay from './Replay'
import { ChatHost } from './Chat'
import { KeySettings } from './Copilot'
import { lazy, Suspense } from 'react'
import { TimerReset } from 'lucide-react'
import Account from './Account'
import Screen from './Screen'
import { PersonalProvider, SaveWarning, useMarket } from './personal'
import { navigation } from './research'
import './style.css'
import './product.css'
import Lab from './Lab'
import Stock from './Stock'
import Data from './Data'
const EtfBoard = lazy(() => import('./EtfBoard'))
import { latest, openRelease, ReleaseBar, type Release } from './Release'

const pages = [
  '今日行动',
  '我的实盘与自选',
  '选股与行情透视',
  '策略实验室',
  '数据中心',
  'ETF 实盘看板',
  '逐日拟真复盘',
  '演练场',
]
const icons = [
  LayoutDashboard,
  Wallet,
  CandlestickChart,
  FlaskConical,
  Database,
  ChartNoAxesCombined,
  History,
  TimerReset,
]
const slugs = ['today', 'ledger', 'stock', 'lab', 'data', 'etf', 'replay', 'sandbox']
function locationId() {
  return Math.max(0, slugs.indexOf(location.hash.slice(1).split('/')[0]))
}
function usePref(key: string) {
  const [v, set] = useState(() => localStorage.getItem('sl3.' + key) === 'true')
  useEffect(() => localStorage.setItem('sl3.' + key, String(v)), [key, v])
  return [v, set] as const
}

function Logo() {
  return (
    <div className="logo row">
      <svg width="34" height="36" viewBox="0 0 36 36" fill="none" aria-hidden>
        <path d="M4 10L18 2L32 10V18L18 26L11 22" stroke="#639fff" strokeWidth="3.8" strokeLinejoin="round" />
        <path
          d="M32 26L18 34L4 26V18L18 10L25 14"
          stroke="var(--logo)"
          strokeWidth="3.8"
          strokeLinejoin="round"
        />
      </svg>
      <span>
        StockLens <b>AI</b>
      </span>
    </div>
  )
}
function App() {
  const [light, setLight] = usePref('light'),
    [pro, setPro] = usePref('pro'),
    [international, setIntl] = usePref('intl')
  const [route, setRoute] = useState<Route>('A'),
    [policy, setPolicy] = useState<Policy>('E1'),
    [capital, setCapital] = useState(() => {
      const value = Number(localStorage.getItem('sl3.capital'))
      return [100000, 200000, 300000].includes(value) ? value : 200000
    })
  useEffect(() => localStorage.setItem('sl3.capital', String(capital)), [capital])
  const [id, setId] = useState(locationId),
    [menu, setMenu] = useState(false),
    [small, collapse] = usePref('rail'),
    [expanded, expand] = useState(false)
  const [drawer, inspect] = useState(''),
    [cmd, showCmd] = useState(false),
    [term, search] = useState('')
  const [session, load] = useState<Session>(),
    [connecting, busy] = useState(false)
  const [highlight, highlightAt] = useState(0)
  const close = useCallback(() => {
    inspect('')
    showCmd(false)
    search('')
    highlightAt(0)
  }, [])
  const toggle = useCallback(() => {
    close()
    showCmd(true)
  }, [close])
  const [release, publish] = useState<Release>()
  const [unavailable, setUnavailable] = useState(false)
  async function changeSource(offline: boolean) {
    setMenu(false)
    close()
    busy(true)
    const pin = 'sl3.pinned'
    sessionStorage.removeItem(pin)
    try {
      const { session: next, r } = offline
        ? { session: await Session.start(true), r: undefined }
        : await openRelease()
      if (r) sessionStorage.setItem(pin, r.release_id)
      publish(r)
      load(next)
      setUnavailable(false)
    } catch {
      setUnavailable(true)
    }
    busy(false)
  }
  useEffect(() => {
    if (!release || connecting || unavailable) return
    let active = true
    const check = () =>
      locationId() !== 7 &&
      latest()
        .then((r) => {
          if (active && r.release_id !== release.release_id) void changeSource(false)
        })
        .catch(() => {
          if (active) setUnavailable(true)
        })
    window.addEventListener('focus', check)
    window.addEventListener('hashchange', check)
    return () => {
      active = false
      window.removeEventListener('focus', check)
      window.removeEventListener('hashchange', check)
    }
  }, [release, connecting, unavailable])
  useEffect(() => {
    changeSource(import.meta.env.MODE === 'offline')
    function change() {
      close()
      setId(locationId())
      window.scrollTo(0, 0)
    }
    function key(e: KeyboardEvent) {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        toggle()
      }
      if (e.key === 'Escape') setMenu(false)
    }
    window.addEventListener('keydown', key)
    window.addEventListener('hashchange', change)
    return () => {
      window.removeEventListener('keydown', key)
      window.removeEventListener('hashchange', change)
    }
  }, [close, toggle])
  useEffect(() => {
    document.documentElement.dataset.theme = light ? 'light' : 'dark'
    document.documentElement.dataset.colors = international ? 'intl' : 'cn'
  }, [light, international])
  const market = useMarket(session)
  const nav = navigation(small, pro, expanded)
  useEffect(() => {
    expand(false)
  }, [pro])
  if (unavailable)
    return (
      <div className="boot">
        <Logo />
        发布清单暂不可用，已停止加载旧行情。
        <button className="link" onClick={() => changeSource(false)}>
          重试连接
        </button>
        <button className="link" onClick={() => changeSource(true)}>
          查看历史小样
        </button>
      </div>
    )
  if (!session)
    return (
      <div className="boot">
        <Logo />
        正在连接研究快照…
      </div>
    )
  const first = session.first
  const key = term.trim().toUpperCase()
  const lookup = new Map(market?.rows.map((q) => [q.symbol, q.name]))
  const choices = Array.from(new Set([...first.cards.map((x) => x.symbol), '600519.SH', ...lookup.keys()]))
  if (/^\d{6}(\.(SH|SZ))?$/.test(key))
    choices.unshift(key.includes('.') ? key : key + (/^[69]/.test(key) ? '.SH' : '.SZ'))
  const results = [
    ...pages.map((p, i) => ({
      name: p,
      go: () => {
        location.hash = slugs[i]
      },
      icon: icons[i],
    })),
    { name: pro ? '切换简洁模式' : '切换专业模式', go: () => setPro(!pro), icon: BookOpen },
    ...Array.from(new Set(choices)).map((s) => ({
      name: s + ' ' + (lookup.get(s) ?? ''),
      go: () => inspect(s),
      icon: CandlestickChart,
    })),
  ]
    .filter((x) => x.name.toUpperCase().includes(key))
    .slice(0, 11)
  function execute(index: number) {
    close()
    results[index]?.go()
  }
  const source = session.offline ? '离线样本' : '实时后端'
  function navItem(page: string, i: number) {
    const Icon = icons[i]
    return (
      <a
        key={page}
        href={'#' + slugs[i]}
        aria-label={page}
        data-tip={page}
        aria-current={id === i ? 'page' : undefined}
      >
        <Icon size={19} />
        <span>{page}</span>
      </a>
    )
  }
  return (
    <Context.Provider
      value={{
        session,
        changeSource,
        pro,
        light,
        international,
        route,
        setRoute,
        policy,
        setPolicy,
        capital,
        setCapital,
        inspect,
      }}
    >
      <PersonalProvider rows={market?.rows ?? []}>
        <div
          className={'shell ' + (small ? 'mini' : '')}
          style={{ '--rail': nav.width + 'px' } as React.CSSProperties}
        >
          <aside>
            <Logo />
            <nav>
              <div className="nav-label">日常决策</div>
              {pages.map((p, i) => i < 3 && navItem(p, i))}
              {navItem(pages[5], 5)}
              {navItem(pages[6], 6)}
              {navItem(pages[7], 7)}
              <button
                className="research-toggle"
                aria-expanded={nav.showResearch}
                aria-label="研究与系统"
                data-tip="研究与系统"
                disabled={pro}
                onClick={() => expand(!expanded)}
              >
                <span>研究与系统</span>
                <ChevronDown size={15} />
              </button>
              <div className="research-links" data-open={nav.showResearch} inert={!nav.showResearch}>
                {pages.map((p, i) => (i === 3 || i === 4) && navItem(p, i))}
              </div>
            </nav>
            <div className="aside-foot">
              <div className="row">
                <ShieldCheck size={17} />
                人工决策辅助
              </div>
              <p>
                历史模拟仅供参考
                <br />
                所有决策由你判断
              </p>
              <div className="between version">
                <span>StockLens AI</span>v{first.contract}
              </div>
            </div>
          </aside>
          <header>
            <button
              className="icon collapse-nav"
              aria-expanded={!small}
              title="收起或展开导航"
              onClick={() => collapse(!small)}
            >
              <PanelLeft size={17} />
            </button>
            <button className="search-btn row" onClick={toggle} aria-label="全局搜索">
              <Search size={16} />
              <span>搜索标的或功能</span>
              <kbd>Ctrl K</kbd>
            </button>
            <div className="grow" />
            {!session.offline && <KeySettings />}
            {id !== 5 && !(release && [0, 1, 6].includes(id)) && (
              <label className="capital row">
                本金
                <select value={capital} onChange={(e) => setCapital(+e.target.value)}>
                  {[100000, 200000, 300000].map((n) => (
                    <option key={n} value={n}>
                      {n / 10000}万
                    </option>
                  ))}
                </select>
              </label>
            )}
            <Seg
              items={['简洁模式', '专业模式']}
              value={pro ? '专业模式' : '简洁模式'}
              set={(v) => setPro(v === '专业模式')}
            />
            <div className="relative">
              <button
                className="source row"
                disabled={connecting}
                aria-expanded={menu}
                onClick={() => setMenu(!menu)}
              >
                <i className={'dot ' + (session.offline ? 'amber' : 'green')} />
                {connecting ? '正在连接' : source}
                <ChevronDown size={13} />
              </button>
              {menu && (
                <>
                  <div className="dismiss" onClick={() => setMenu(false)} />
                  <section className="popover">
                    {[true, false].map((offline) => (
                      <button className="between" key={String(offline)} onClick={() => changeSource(offline)}>
                        {offline ? '离线样本' : '连接实时后端'}
                        {session.offline === offline && <Check size={15} />}
                      </button>
                    ))}
                    <p>
                      当前锁定批次
                      <br />
                      {first.run_id}
                    </p>
                  </section>
                </>
              )}
            </div>
            <div className="sep" />
            <button
              className="icon colors"
              title={international ? '绿涨红跌，切回红涨绿跌' : '红涨绿跌，切换绿涨红跌'}
              onClick={() => setIntl(!international)}
            >
              <ArrowUpDown size={18} />
            </button>
            <button className="icon" title={light ? '切换深色' : '切换浅色'} onClick={() => setLight(!light)}>
              {light ? <Moon size={19} /> : <Sun size={19} />}
            </button>
          </header>
          <main>
            <ReleaseBar r={release} session={session} id={id} operations />
            {id === 5 ? (
              <Suspense fallback={<div role="status">载入 ETF 实盘看板…</div>}>
                <EtfBoard key={first.run_id} offline={session.offline} connect={() => changeSource(false)} />
              </Suspense>
            ) : release && [0, 1, 6].includes(id) ? (
              <div className="page ops stack" key={id + first.run_id}>
                {id === 6 ? (
                  <Replay release={release.release_id} />
                ) : (
                  <Operations ledger={id === 1} release={release.release_id} />
                )}
              </div>
            ) : id === 6 ? (
              <div className="notice">逐日复盘请连接本地后端。</div>
            ) : (
              <>
                <div className="between page-title">
                  <div className="row">
                    <h1>{pages[id]}</h1>
                    <span className="badge blue">
                      <Term termKey="research_only">模拟研究</Term>
                    </span>
                  </div>
                  <span className="row muted">
                    <CalendarDays size={15} />
                    <b>
                      {release ? '全量研究快照' : '历史演示'} · {release?.stocks ?? market?.rows.length} 只
                    </b>
                    {first.dataset === 'pilot' && <span className="badge neutral">历史小样</span>}
                  </span>
                </div>
                <SaveWarning />
                {market?.error && <div className="notice">{market.error}</div>}
                {session.fallback && (
                  <div role="status" className="notice row">
                    <Radio size={16} />
                    后端暂不可用，已切换为完整离线样本。
                    <button className="link" disabled={connecting} onClick={() => changeSource(false)}>
                      重新连接
                    </button>
                  </div>
                )}
                <div className="page stack" key={id + source + first.run_id}>
                  {id === 0 ? (
                    <Today />
                  ) : id === 1 ? (
                    <Account />
                  ) : id === 2 ? (
                    <Screen />
                  ) : id === 3 ? (
                    <Lab />
                  ) : (
                    <Data />
                  )}
                </div>
              </>
            )}
          </main>
          {drawer && (
            <Modal drawer close={close}>
              <Stock initial={drawer} />
            </Modal>
          )}
          {cmd && (
            <Modal close={close}>
              <div className="row command-input">
                <Search size={19} />
                <input
                  placeholder="搜索模块、切换模式或输入股票代码"
                  value={term}
                  onChange={(e) => {
                    search(e.target.value)
                    highlightAt(0)
                  }}
                  onKeyDown={(e) => {
                    if (e.nativeEvent.isComposing || !results.length) return
                    if (e.key === 'Enter') execute(highlight)
                    if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
                      e.preventDefault()
                      const next =
                        (highlight + (e.key === 'ArrowUp' ? -1 : 1) + results.length) % results.length
                      highlightAt(next)
                      document.getElementById('item-' + next)?.scrollIntoView({ block: 'nearest' })
                    }
                  }}
                />
              </div>
              {results.map(({ name, icon: Icon }, i) => (
                <button
                  className="row result"
                  id={'item-' + i}
                  data-selected={highlight === i}
                  key={name}
                  onClick={() => execute(i)}
                >
                  <Icon size={17} />
                  {name}
                  <ArrowUpRight size={15} className="ml-auto" />
                </button>
              ))}
              {!results.length && <div className="empty">请输入六位股票代码或模块名称</div>}
            </Modal>
          )}
        </div>
      </PersonalProvider>
    </Context.Provider>
  )
}
// Blind practice boots without loading a release, today's signals or stock search.
const Sandbox = lazy(() => import('./Sandbox'))
function Workspace() {
  const [practice, choose] = useState(locationId() === 7)
  useEffect(() => {
    function go() {
      choose(locationId() === 7)
    }
    window.addEventListener('hashchange', go)
    return () => window.removeEventListener('hashchange', go)
  }, [])
  return (
    <ChatHost sandbox={practice} key={String(practice)}>
      {practice ? (
        <Suspense fallback={<div className="boot">载入独立演练账本…</div>}>
          <Sandbox />
        </Suspense>
      ) : (
        <App />
      )}
    </ChatHost>
  )
}
createRoot(document.getElementById('root')!).render(<Workspace />)
