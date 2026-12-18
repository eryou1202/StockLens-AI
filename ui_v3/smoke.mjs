// Optional local browser checks. Only launch owned child processes.
import { chromium } from 'playwright-core'
import { spawn } from 'node:child_process'
import { resolve, join } from 'node:path'
import { tmpdir } from 'node:os'
import { setTimeout as wait } from 'node:timers/promises'
import assert from 'node:assert/strict'
const mode = process.argv[2] ?? 'offline'
const host = spawn(process.execPath, ['start.mjs', mode], {
  env: { ...process.env, STOCKLENS_HEADLESS: '1', NO_COLOR: '1' },
  stdio: ['pipe', 'pipe', 'inherit'],
})
let browser
const errors = []
try {
  const url = await new Promise((ok, fail) => {
    const timeout = setTimeout(() => fail(Error('No Vite server')), 30000)
    host.stdout.on('data', (buf) => {
      if (String(buf).includes('已退出')) console.log(String(buf))
      const addr = String(buf).match(/http:\/\/127\.0\.0\.1:\d+\//)
      if (addr) {
        clearTimeout(timeout)
        ok(addr[0])
      }
    })
  })
  browser = await chromium.launch({
    executablePath: process.env.CHROME ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    headless: true,
    args: ['--disable-background-networking'],
  })
  const p = await browser.newPage({ viewport: { width: 1440, height: 1020 } })
  p.setDefaultTimeout(8000)
  const seen = []
  p.on('pageerror', (e) => {
    errors.push(e.message)
    console.error(e.message)
  })
  p.on('console', (m) => {
    if (m.type() === 'error') console.error(m.text().slice(0, 250))
  })
  p.on('request', (r) => {
    if (r.url().includes('/api/v3/')) seen.push(new URL(r.url()))
  })
  await p.goto(url)
  const ready = (s) => p.locator(s).first().waitFor()
  const click = (t) => p.getByText(t, { exact: true }).first().click()
  async function snap(name) {
    await wait(330)
    await p.screenshot({ path: join(tmpdir(), 'sl3-' + name + '.png') })
  }
  await ready('.stock-card svg.spark')
  assert.equal(await p.locator('.stock-card').count(), 5)
  assert.ok((await p.locator('.source').textContent()).includes(mode === 'live' ? '实时后端' : '离线样本'))
  await ready('.symbol .row b')
  await p.getByText('亚辉龙', { exact: true }).first().waitFor()
  assert.equal(await p.locator('.research-links').getAttribute('data-open'), 'false')
  await p.locator('.research-toggle').click()
  assert.equal(await p.locator('.research-links').getAttribute('data-open'), 'true')
  await p.locator('.research-toggle').click()
  const widths = await p.evaluate(async () => {
    const aside = document.querySelector('aside')
    const width = () => aside.getBoundingClientRect().width
    const widths = [width()]
    document.querySelector('.collapse-nav').click()
    const start = performance.now()
    while (performance.now() - start < 420) {
      await new Promise(requestAnimationFrame)
      widths.push(width())
    }
    return widths
  })
  assert.ok(widths.some((w) => w > 64 && w < 210) && widths.at(-1) === 64, JSON.stringify(widths))
  await p.locator('nav a').first().hover()
  await snap('rail')
  await p.locator('.collapse-nav').click()
  await snap('today')
  await p.locator('.stock-card .favorite').first().click()
  await p.locator('.stock-card summary').first().click()
  await p.locator('.checks input').first().check()
  await p.locator('.stock-card summary').first().click()
  await click('30 秒录入我的持仓')
  await p.locator('.editor input').first().fill('688575')
  await p.locator('[name=cost]').fill('18')
  await p.locator('[name=shares]').fill('3000')
  await p.locator('[name=stop]').fill('16')
  await p.locator('[name=take]').fill('20')
  await click('保存记录')
  await ready('.holdings td.red')
  await p.locator('input[aria-label^=自选备注]').fill('仅本机测试')
  await p.reload()
  await ready('.holdings td.red')
  assert.equal(await p.locator('input[aria-label^=自选备注]').inputValue(), '仅本机测试')
  await snap('holdings')
  const download = p.waitForEvent('download')
  await click('导出备份')
  const saved = await (await download).path()
  await click('编辑')
  await p.locator('[name=shares]').fill('200')
  await click('保存记录')
  await p.locator('.holdings td.red').waitFor({ state: 'detached' })
  p.once('dialog', (d) => d.accept())
  await click('记录清仓')
  await p.locator('.holdings').waitFor({ state: 'detached' })
  p.once('dialog', (d) => d.accept())
  await p.locator('input[type=file]').setInputFiles(saved)
  await ready('.holdings td.red')
  await p.locator('nav a').first().click()
  await ready('.remind .amber')
  assert.match(await p.locator('.remind').textContent(), /触及预设止损线/)
  await ready('.stock-card svg.spark')
  await p.locator('.stock-card').first().click()
  await ready('.drawer .candles canvas')
  await click('原始价')
  await ready('.drawer .candles canvas')
  await snap('drawer')
  await p.keyboard.press('Escape')
  await click('专业模式')
  assert.equal(await p.locator('.research-links').getAttribute('data-open'), 'true')
  for (const i of [1, 2, 3, 0]) {
    await p.locator('.watch .seg button').nth(i).click()
    await ready(i === 3 ? '.watch .empty.amber' : i === 2 ? '.prob' : '.details')
    if (i === 3) assert.match(await p.locator('.watch').textContent(), /未参评/)
  }
  await p.locator('nav a').nth(1).click()
  await click('模型模拟账本 & 费率试算')
  await ready('.kpis')
  await p.locator('[type=number]').last().fill('15000')
  await p.locator('.capital select').selectOption('100000')
  await ready('.badge.red')
  await snap('ledger')
  await p.locator('nav a').nth(3).click()
  await ready('.plot-area')
  await p.locator('.seg button').filter({ hasText: '回撤' }).click()
  await p.locator('.plot .row').getByText(/%/).first().waitFor()
  await p.locator('[title="下一页"]').click()
  await p.locator('main select').first().selectOption('rejected')
  await p.locator('main select').last().selectOption('buy')
  await ready('td.amber')
  await p.locator('header .icon').last().click()
  await p.evaluate(() => window.scrollTo(0, 0))
  await snap('lab')
  await p.keyboard.press('Control+k')
  await p.locator('.command input').fill('600519')
  await p.keyboard.press('Enter')
  await ready('.drawer .candles canvas')
  await p.keyboard.press('Escape')
  await p.locator('nav a').nth(2).click()
  await ready('.screener tbody tr')
  assert.match(await p.locator('.filters .count').textContent(), /120/)
  await p.locator('.filters select').first().selectOption('2')
  await p.locator('.screener th').nth(2).locator('button').click()
  await snap('screen')
  await click('重置')
  await p.locator('input[type=search]').fill('亚辉龙')
  await p.locator('.screener tbody tr').first().click()
  await ready('.candles canvas')
  await click('MA60')
  await click('布林带 (20, 2)')
  await click('MACD')
  await p.locator('.candles').hover()
  await snap('stock')
  await click('RSI(14)')
  await click('成交量')
  await p.keyboard.press('Escape')
  await p.locator('nav a').nth(4).click()
  await ready('.config')
  await snap('data')
  if (mode === 'live') {
    assert.ok(seen.length > 9)
    const ids = new Set(seen.slice(1).map((u) => u.searchParams.get('run_id')))
    assert.ok(ids.size === 1 && ![...ids].includes(null))
  } else assert.equal(seen.length, 0)
  if (mode === 'live') {
    await p.locator('.source').click()
    await p.locator('.popover button').first().click()
    await ready('.config')
    await p.locator('.source').filter({ hasText: '离线样本' }).waitFor()
    await p.route('**/api/v3/today*', (r) => r.fulfill({ status: 503, json: { detail: 'offline' } }))
    await p.locator('.source').click()
    await p.locator('.popover button').last().click()
    await p.getByText('重新连接').waitFor()
    await p.unroute('**/api/v3/today*')
    await click('重新连接')
    await p.locator('.source').filter({ hasText: '实时后端' }).waitFor()
    await ready('.config')
  }
  assert.deepEqual(errors, [])
  console.log('PASS', mode, seen.length, 'API requests', tmpdir())
} finally {
  await browser?.close()
  host.stdin.end()
  await wait(500)
  if (host.exitCode === null) host.kill()
}
