export function pathOf(values: (number | null)[], x: (i: number) => number, y: (v: number) => number) {
  let d = '',
    start = true
  values.forEach((v, i) => {
    if (v == null || !Number.isFinite(v)) {
      start = true
      return
    }
    d += (start ? 'M' : 'L') + x(i).toFixed(2) + ' ' + y(v).toFixed(2)
    start = false
  })
  return d
}
