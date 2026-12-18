import type { components } from './contract'
import seed from '../../docs/samples_v3/sample_today.json'
import routeC from '../../docs/samples_v3/sample_today_c.json'
import ledger from '../../docs/samples_v3/sample_ledger.json'
import lab from '../../docs/samples_v3/sample_lab.json'
import status from '../../docs/samples_v3/sample_data_status.json'

export type Quote = {
  symbol: string
  name?: string | null
  close: number | null
  change5: number | null
  change20: number | null
  atr_pct: number | null
  amount20: number | null
  scores: Partial<Record<Route, number | null>>
}
export type Market = { rows: Quote[]; states: Partial<Record<Route, string>> }
type Schema = components['schemas']
export type S = Omit<Schema, 'Today'> & { Today: Schema['Today'] & { market?: Market | null } }
export type Route = S['Today']['route']
export type Policy = S['Ledger']['execution']
export const routes: Route[] = ['A', 'B', 'C', 'D']
export const capitals = [100000, 200000, 300000]
export const policies: Policy[] = ['E0', 'E1', 'E2']
export const names = { A: '双引擎', B: '成本约束', C: '竞争风险', D: '行业扩散' }
export const colors = { A: '#548FF6', B: '#2DB9A5', C: '#EBAB4A', D: '#A68BE9' }
export type Query = Record<string, string | number>
type Payload = S['Today' | 'Lab' | 'Ledger' | 'DataStatus' | 'Stock']
export const disabledText = '停用 / 未参评（缺少历史行业数据）'
export function inactive(state: string) {
  return state === 'inactive' || state === 'missing_industry'
}
export function eligible(c: S['Comparison']) {
  return c.state === 'simulated' && c.net != null
}

export function fees(price: number, shares: number, date: string): S['Fee'][] {
  const raw = Math.round(price * 100)
  const buy = Math.floor((raw * 10010 + 5000) / 10000) * shares
  const sell = Math.floor((raw * 9990 + 5000) / 10000) * shares
  // Split at whole millions to keep intermediate integer products exact.
  const charge = (base: number, ppm: number) =>
    Math.floor(base / 1e6) * ppm + Math.floor(((base % 1e6) * ppm + 500000) / 1e6)
  const commission = (base: number) => Math.max(500, charge(base, 300))
  const bc = commission(buy),
    sc = commission(sell)
  const rate = date >= '2022-04-29' ? 10 : 20
  const bt = charge(buy, rate),
    st = charge(sell, rate)
  const stamp = charge(sell, date >= '2023-08-28' ? 500 : 1000)
  const debit = buy + bc + bt
  return capitals.map((capital) => ({
    capital,
    price: raw / 100,
    shares,
    date,
    buy_commission: bc / 100,
    sell_commission: sc / 100,
    transfer: (bt + st) / 100,
    stamp: stamp / 100,
    slippage: (buy - sell) / 100,
    roundtrip_cost: (debit - sell + sc + stamp + st) / 100,
    debit: debit / 100,
    affordable: debit <= capital * 100,
    breaches_limit: raw * shares > capital * 20,
  }))
}

async function supplement<T>(file: string): Promise<T> {
  if (!/^[A-Za-z0-9.-]+$/.test(file) || file.includes('..')) throw Error('无效样本')
  const r = await fetch('/snapshots/' + file + '.bin')
  if (!r.ok || !r.body || r.headers.get('Content-Type')?.includes('html'))
    throw Error('离线样本未收录此项，请选择其他标的或组合')
  return new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).json()
}

async function sample(path: string, q: Query): Promise<Payload> {
  const { route = 'A', execution = 'E1', capital = 200000, offset = 0, limit = 10, adjust = 'qfq' } = q
  const base = capital + '-' + execution
  if (path === 'today' && q.include_market) return supplement('market')
  if (path === 'today')
    return route === 'A'
      ? (seed as S['Today'])
      : route === 'C'
        ? (routeC as S['Today'])
        : supplement(String(route))
  if (path === 'ledger') {
    const d =
      route === 'A' && base === '200000-E1'
        ? (ledger as S['Ledger'])
        : await supplement<S['Ledger']>(route + '-' + base)
    return { ...d, fees: fees(Number(q.price ?? 25), Number(q.shares ?? 1000), d.as_of) }
  }
  if (path === 'lab') {
    if (base === '200000-E1' && +offset === 0 && +limit === 10) return lab as S['Lab']
    const data = await supplement<S['Lab']>('lab-' + base)
    return {
      ...data,
      offset: +offset,
      limit: +limit,
      comparisons: data.comparisons.map((c) => ({ ...c, replay: c.replay.slice(+offset, +offset + +limit) })),
    }
  }
  if (path === 'data/status') return status as S['DataStatus']
  const symbol = path.slice(7)
  if (symbol === '600519.SH') {
    const d =
      adjust === 'raw'
        ? await import('../../docs/samples_v3/sample_stock_raw.json')
        : await import('../../docs/samples_v3/sample_stock.json')
    return d.default as S['Stock']
  }
  return supplement(symbol + '-' + adjust)
}

async function request(path: string, q: Query) {
  const params = new URLSearchParams(Object.entries(q).map(([k, v]) => [k, String(v)]))
  const res = await fetch('/api/v3/' + path + '?' + params, { signal: AbortSignal.timeout(12000) })
  const data = await res.json().catch(() => null)
  if (!res.ok) {
    const info = data?.detail
    throw Error(
      typeof info === 'string'
        ? info
        : Array.isArray(info)
          ? info.map((x) => x.msg).join('、')
          : '本地服务暂不可用',
    )
  }
  return data as Payload
}

function check(d: Payload, anchor?: S['Today']) {
  if (d?.contract !== '3.0.0' || !d.research_only || !/^\d{8}_\d{6}_\d{6}$/.test(d.run_id) || !d.as_of)
    throw Error('研究快照未就绪')
  if (anchor && (d.run_id !== anchor.run_id || d.as_of !== anchor.as_of || d.dataset !== anchor.dataset))
    throw Error('批次或基准日不一致，已阻止混用')
}
export class Session {
  private constructor(
    readonly offline: boolean,
    readonly first: S['Today'],
    readonly fallback = false,
  ) {}
  static async start(offline: boolean, pinned?: string) {
    if (!offline) {
      try {
        const d = (await request(
          'today',
          pinned ? { route: 'A', run_id: pinned } : { route: 'A' },
        )) as S['Today']
        check(d)
        if (pinned && d.run_id !== pinned) throw Error('批次漂移')
        return new Session(false, d)
      } catch {
        return new Session(true, seed as S['Today'], true)
      }
    }
    return new Session(true, seed as S['Today'])
  }
  // Cache successful, immutable charts only within this pinned session.
  private stocks = new Map<string, Promise<Payload>>()
  private async read(path: string, q: Query) {
    const d = this.offline ? await sample(path, q) : await request(path, { ...q, run_id: this.first.run_id })
    check(d, this.first)
    return d
  }
  async get<T extends Payload>(path: string, q: Query = {}): Promise<T> {
    if (path === 'today' && q.route === 'A' && !q.include_market) return this.first as T
    if (!path.startsWith('stocks/')) return this.read(path, q) as Promise<T>
    if (!/^stocks\/\d{6}\.(SH|SZ)$/.test(path)) throw Error('证券代码无效')
    const key = path + ':' + (q.adjust ?? 'qfq')
    let promise = this.stocks.get(key)
    if (!promise) {
      if (this.stocks.size >= 24) this.stocks.delete(this.stocks.keys().next().value!)
      promise = this.read(path, q)
      this.stocks.set(key, promise)
      promise.catch(() => {
        if (this.stocks.get(key) === promise) this.stocks.delete(key)
      })
    }
    return promise as Promise<T>
  }
}
