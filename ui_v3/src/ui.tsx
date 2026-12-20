import { createContext, useContext, useEffect, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { AlertCircle, LoaderCircle, X } from 'lucide-react'
import glossary from '../../docs/samples_v3/glossary.json'
import { type Query, type S, Session, type Route, type Policy, routes, capitals, policies } from './api'

export const num = (n: number | null | undefined, d = 2) =>
  n == null || !Number.isFinite(n)
    ? '—'
    : n.toLocaleString('zh-CN', { minimumFractionDigits: d, maximumFractionDigits: d })
export const pct = (n: number | null | undefined, d = 2) => (n == null ? '—' : num(n * 100, d) + '%')
export const tone = (v: number | null) => (v == null ? '' : v > 0 ? 'up' : v < 0 ? 'down' : '')
export type Settings = {
  session: Session
  changeSource: (offline: boolean) => void
  pro: boolean
  light: boolean
  international: boolean
  route: Route
  setRoute: (r: Route) => void
  capital: number
  setCapital: (v: number) => void
  policy: Policy
  setPolicy: (p: Policy) => void
  inspect: (symbol: string) => void
}
export const Context = createContext<Settings>(null!)
export const useDesk = () => useContext(Context)
type Term = keyof typeof glossary
export function TermTooltip({ termKey, children }: { termKey: Term; children?: ReactNode }) {
  const [box, setBox] = useState<DOMRect>()
  const ref = useRef<HTMLSpanElement>(null)
  const timer = useRef<number>(undefined)
  function hide() {
    clearTimeout(timer.current)
    setBox(undefined)
  }
  function show() {
    hide()
    timer.current = window.setTimeout(() => setBox(ref.current?.getBoundingClientRect()), 200)
  }
  useEffect(() => {
    window.addEventListener('scroll', hide, true)
    return () => {
      clearTimeout(timer.current)
      window.removeEventListener('scroll', hide, true)
    }
  }, [])
  return (
    <span
      ref={ref}
      className="term"
      tabIndex={0}
      aria-description={glossary[termKey]}
      onMouseEnter={show}
      onMouseLeave={hide}
      onFocus={show}
      onBlur={hide}
    >
      {children ?? termKey}
      {box &&
        createPortal(
          <span
            role="tooltip"
            className="tooltip"
            style={{
              left: Math.min(window.innerWidth - 275, Math.max(8, box.x + box.width / 2 - 130)),
              ...(box.y < 110 ? { top: box.bottom + 9 } : { bottom: window.innerHeight - box.y + 9 }),
            }}
          >
            {glossary[termKey]}
          </span>,
          document.body,
        )}
    </span>
  )
}

export function Seg<T extends string | number>({
  items,
  value,
  set,
  label = String,
  title,
}: {
  items: readonly T[]
  value: T
  set: (v: T) => void
  label?: (v: T) => ReactNode
  title?: string
}) {
  return (
    <div className="seg" role="group" aria-label={title}>
      {items.map((i) => (
        <button key={i} aria-pressed={i === value} onClick={() => set(i)}>
          {label(i)}
        </button>
      ))}
    </div>
  )
}
export function Controls({ lab = false }: { lab?: boolean }) {
  const c = useDesk()
  return (
    <div className="row wrap">
      {!lab && <Seg title="路线" items={routes} value={c.route} set={c.setRoute} />}
      <Seg
        title="执行规则"
        items={policies}
        value={c.policy}
        set={c.setPolicy}
        label={(p) =>
          c.pro ? <TermTooltip termKey={p} /> : { E0: '持有五日', E1: '每日复核', E2: '每周复核' }[p]
        }
      />
      <Seg title="资金" items={capitals} value={c.capital} set={c.setCapital} label={(v) => v / 10000 + '万'} />
    </div>
  )
}

type Payload = S['Today' | 'Stock' | 'Ledger' | 'Lab' | 'DataStatus']
export function useData<T extends Payload>(path: string, q: Query = {}, delay = 0) {
  const { session } = useDesk()
  const key = JSON.stringify(q)
  const [version, retry] = useState(0)
  const id = path + key + version
  const [state, set] = useState<{ id: string; data?: T; error?: string }>()
  useEffect(() => {
    let active = true
    const timer = setTimeout(
      () =>
        session
          .get<T>(path, JSON.parse(key))
          .then((data) => {
            if (active) set({ id, data })
          })
          .catch((err) => {
            if (active) set({ id, error: err.message || '读取失败' })
          }),
      delay,
    )
    return () => {
      active = false
      clearTimeout(timer)
    }
  }, [session, id, path, key, delay])
  return {
    data: state?.id === id ? state.data : undefined,
    error: state?.id === id ? state.error : undefined,
    retry: () => retry((v) => v + 1),
  }
}
export function Pending({ error, retry }: { error?: string; retry: () => void }) {
  const { session, changeSource } = useDesk()
  return (
    <div className="empty row justify-center" role="status">
      {error ? (
        <>
          <AlertCircle size={17} />
          {error}
          <button className="link" onClick={retry}>
            重试
          </button>
          <button className="link" onClick={() => changeSource(!session.offline)}>
            {session.offline ? '连接后端' : '切换离线样本'}
          </button>
        </>
      ) : (
        <>
          <LoaderCircle size={16} className="animate-spin" />
          读取快照…
        </>
      )}
    </div>
  )
}

export function Modal({
  label,
  close,
  children,
  drawer = false,
}: {
  close: () => void
  children: ReactNode
  label?: string
  drawer?: boolean
}) {
  const root = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const last = document.activeElement as HTMLElement
    const lock = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    root.current?.querySelector('input')?.focus()
    function keys(e: KeyboardEvent) {
      if (e.key === 'Escape') close()
      if (e.key === 'Tab') {
        const els = root.current?.querySelectorAll<HTMLElement>(
          'button:not(:disabled),input,select,[tabindex="0"],a[href]',
        )
        if (!els?.length) return
        if (e.shiftKey && document.activeElement === els[0]) {
          e.preventDefault()
          els[els.length - 1].focus()
        }
        if (!e.shiftKey && document.activeElement === els[els.length - 1]) {
          e.preventDefault()
          els[0].focus()
        }
      }
    }
    window.addEventListener('keydown', keys)
    return () => {
      window.removeEventListener('keydown', keys)
      document.body.style.overflow = lock
      last?.focus()
    }
  }, [close])
  return (
    <div
      className="veil"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) close()
      }}
    >
      <div
        className={drawer ? 'drawer' : 'command'}
        ref={root}
        role="dialog"
        aria-label={label?? (drawer ? '个股透视' : '全局命令')}
        aria-modal
      >
        <button className="icon close" aria-label="关闭" onClick={close}>
          <X size={18} />
        </button>
        {children}
      </div>
    </div>
  )
}

export function KPIs({ items }: { items: [ReactNode, ReactNode][] }) {
  return (
    <div className="panel kpis">
      {items.map(([label, val], i) => (
        <div key={i}>
          <div className="muted">{label}</div>
          <strong>{val}</strong>
        </div>
      ))}
    </div>
  )
}
