import { createContext, useContext, useState, useMemo, useEffect, type ReactNode } from 'react'
import { Star } from 'lucide-react'
import { type Session, type S } from './api'
import {
  empty,
  evaluate,
  loadBook,
  rankMarket,
  saveBook,
  star,
  storeKey,
  type Row,
  type Book,
} from './research'
import { useDesk } from './ui'

export function useMarket(session?: Session) {
  const [state, set] = useState<{ session: Session; rows: Row[]; error?: string }>()
  useEffect(() => {
    if (!session) return
    let current = true
    session
      .get<S['Today']>('today', { include_market: 1 })
      .then((d) => {
        if (!d.market) throw Error('该服务未提供行情快照，请重启本地服务或切换离线样本')
        if (current) set({ session, rows: rankMarket(d.market) })
      })
      .catch((e) => {
        if (current) set({ session, rows: [], error: e.message })
      })
    return () => {
      current = false
    }
  }, [session])
  return session && state?.session === session ? state : undefined
}
function usePersonal(rows: Row[]) {
  const { capital } = useDesk()
  const [local, set] = useState(() => {
    try {
      return { book: loadBook(localStorage), error: '' }
    } catch {
      return { book: empty, error: '无法读取持仓备份，已停止自动写入。请检查浏览器存储或重新导入。' }
    }
  })
  const [error, notify] = useState('')
  const { book } = local
  useEffect(() => {
    function sync(e: StorageEvent) {
      if (e.key === storeKey || e.key === null) {
        try {
          set({ book: loadBook(localStorage), error: '' })
        } catch {
          notify('另一页面的记录无法读取，请刷新检查。')
        }
      }
    }
    window.addEventListener('storage', sync)
    return () => window.removeEventListener('storage', sync)
  }, [])
  function save(next: Book, restore = false) {
    try {
      if (local.error && !restore) throw Error(local.error)
      const saved = saveBook(localStorage, next)
      set({ book: saved, error: '' })
      notify('')
      return true
    } catch (e) {
      notify(e instanceof Error ? e.message : '本地保存失败')
      return false
    }
  }
  const quotes = useMemo(() => new Map(rows.map((r) => [r.symbol, r])), [rows])
  const positions = book.positions.map((p) => ({ ...p, ...evaluate(p, quotes.get(p.symbol)?.close, capital) }))
  const used =
    local.error || positions.some((p) => p.value == null) ? null : positions.reduce((v, p) => v + p.value!, 0)
  const name = (s: string) => book.positions.find((p) => p.symbol === s)?.name || quotes.get(s)?.name || ''
  return { book, save, rows, quotes, positions, used, name, error: error || local.error }
}
const Personal = createContext<ReturnType<typeof usePersonal>>(null!)
export const usePersonalBook = () => useContext(Personal)
export function PersonalProvider({ rows, children }: { rows: Row[]; children: ReactNode }) {
  const value = usePersonal(rows)
  return <Personal.Provider value={value}>{children}</Personal.Provider>
}
export function Favorite({ symbol }: { symbol: string }) {
  const { book, save } = usePersonalBook()
  const on = Object.hasOwn(book.stars, symbol)
  return (
    <button
      type="button"
      aria-label={(on ? '取消自选 ' : '加入自选 ') + symbol}
      title={on ? '取消自选' : '加入自选'}
      className={'favorite ' + (on ? 'amber' : 'muted')}
      aria-pressed={on}
      onClick={(e) => {
        e.stopPropagation()
        save(star(book, symbol))
      }}
      onKeyDown={(e) => e.stopPropagation()}
    >
      <Star size={16} fill={on ? 'currentColor' : 'none'} />
    </button>
  )
}
export function Security({ symbol }: { symbol: string }) {
  const { name } = usePersonalBook()
  const { inspect } = useDesk()
  return (
    <span className="row security">
      <Favorite symbol={symbol} />
      <button type="button" className="link" onClick={() => inspect(symbol)}>
        {name(symbol)} {symbol}
      </button>
    </span>
  )
}
export function SaveWarning() {
  const { error } = usePersonalBook()
  return error ? (
    <div className="notice" role="alert">
      {error}
    </div>
  ) : null
}
