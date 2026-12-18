import type { S } from './api'
type Values = (number | null)[]
export function ma(v: Values, n: number): Values {
  let count = 0,
    sum = 0
  return v.map((a, i) => {
    if (a == null) {
      count = 0
      sum = 0
      return null
    }
    sum += a
    count++
    if (count > n) sum -= v[i - n]!
    return count < n ? null : sum / n
  })
}
export function boll(v: Values, n = 20) {
  const mid = ma(v, n)
  const width = mid.map((m, i) =>
    m == null
      ? null
      : 2 * Math.sqrt(v.slice(i - n + 1, i + 1).reduce<number>((s, x) => s + (x! - m) ** 2, 0) / n),
  )
  return {
    mid,
    upper: mid.map((x, i) => (x == null ? null : x + width[i]!)),
    lower: mid.map((x, i) => (x == null ? null : x - width[i]!)),
  }
}
function ema(values: Values, n: number): Values {
  let state: number | null = null,
    count = 0,
    sum = 0
  return values.map((v) => {
    if (v == null) {
      state = null
      count = 0
      sum = 0
      return null
    }
    if (state == null) {
      count++
      sum += v
      if (count < n) return null
      state = sum / n
    } else state += ((v - state) * 2) / (n + 1)
    return state
  })
}
export function macd(v: Values) {
  const slow = ema(v, 26)
  const dif = ema(v, 12).map((x, i) => (x == null || slow[i] == null ? null : x - slow[i]!))
  const dea = ema(dif, 9)
  return { dif, dea, hist: dif.map((x, i) => (x == null || dea[i] == null ? null : 2 * (x - dea[i]!))) }
}
export function rsi(v: Values, n = 14): Values {
  let gain = 0,
    loss = 0,
    count = 0
  return v.map((x, i) => {
    const prev = v[i - 1]
    if (prev == null || x == null) {
      gain = 0
      loss = 0
      count = 0
      return null
    }
    const g = Math.max(0, x - prev),
      l = Math.max(0, prev - x)
    if (++count <= n) {
      gain += g / n
      loss += l / n
      if (count < n) return null
    } else {
      gain = (gain * (n - 1) + g) / n
      loss = (loss * (n - 1) + l) / n
    }
    return gain + loss ? (100 * gain) / (gain + loss) : 50
  })
}
export function health(bars: S['Candle'][]) {
  const last = bars.at(-1),
    window = bars.slice(-20)
  const avg =
    ma(
      bars.map((c) => c.close),
      20,
    ).at(-1) ?? null
  const amount =
    ma(
      bars.map((c) => c.amount),
      20,
    ).at(-1) ?? null
  const usable = window.length === 20 && window.every((c) => c.high != null && c.low != null && c.close != null)
  const high = usable ? Math.max(...window.map((c) => c.high!)) : null
  const low = usable ? Math.min(...window.map((c) => c.low!)) : null
  const previous = bars.at(-21)?.close
  const atr =
    ma(
      bars.map((b, i) => {
        const p = bars[i - 1]?.close
        return b.high == null || b.low == null || p == null ? null : Math.max(b.high, p) - Math.min(b.low, p)
      }),
      20,
    ).at(-1) ?? null
  const amplitude = high != null && low != null && previous ? (high - low) / previous : null
  const location =
    high != null && low != null && high > low && last?.close != null ? (last.close - low) / (high - low) : null
  const trend = avg && last?.close ? last.close / avg - 1 : null
  const risk = atr != null && last?.close ? atr / last.close : null
  const activity = amount && last?.amount != null ? last.amount / amount : null
  return { atr, amount, high, low, amplitude, location, trend, risk, activity }
}
