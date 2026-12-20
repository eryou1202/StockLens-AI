import { spawn } from 'node:child_process'
import { resolve } from 'node:path'
import { setTimeout as sleep } from 'node:timers/promises'
import { createServer } from 'vite'
const etf = process.argv[2] === 'etf'
const live = etf || process.argv[2] === 'live'
let api
function cleanup() {
  if (api && api.exitCode === null) api.kill()
}
process.on('exit', cleanup)
if (process.env.STOCKLENS_HEADLESS) process.stdin.resume().on('end', () => process.exit())
for (const sig of ['SIGINT', 'SIGTERM']) process.on(sig, () => process.exit())
async function ready() {
  try {
    const res = await fetch('http://127.0.0.1:8000/api/v3/today', { signal: AbortSignal.timeout(1500) })
    if ((await res.json()).contract !== '3.0.0') return false
    if (!etf) return true
    return (await fetch('http://127.0.0.1:8000/api/v3/etf-board', { signal: AbortSignal.timeout(4000) })).ok
  } catch {
    return false
  }
}
if (live && !(await ready())) {
  api = spawn(resolve('../.venv/Scripts/python.exe'), ['-B', 'scripts/launch_v2_api.py'], {
    cwd: resolve('..'),
    stdio: ['ignore', 'pipe', 'pipe'],
    windowsHide: true,
  })
  let failed = false
  api.stdout.pipe(process.stdout)
  api.stderr.pipe(process.stderr)
  api.on('error', (e) => {
    failed = true
    console.error(e.message)
  })
  api.on('exit', (code) => console.log('本地 API 已退出', code))
  for (let i = 0; !failed && i < 30 && api.exitCode === null; i++) {
    await sleep(300)
    if (await ready()) break
  }
}
const server = await createServer({
  mode: live ? 'development' : 'offline',
  server: { open: !process.env.STOCKLENS_HEADLESS && (etf ? '/#etf' : true), ...(etf ? { port: 5173, strictPort: true } : {}) },
})
await server.listen()
server.printUrls()
