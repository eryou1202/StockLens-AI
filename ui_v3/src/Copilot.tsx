import { useState, useEffect, useRef } from 'react'
import { Sparkles, KeyRound, X } from 'lucide-react'
import { Modal } from './ui'
import { call, money, type Pool } from './ops'
import './practice.css'

type Config = { configured: boolean; suffix: string; model: string; disabled: boolean; ok?: boolean }
type Reading = { mode: 'local' | 'ai'; notice: string; lines: string[] }

export function KeySettings() {
  const [open, show] = useState(false)
  return (
    <>
      <button
        className="row pilot-trigger"
        title="DeepSeek 配置"
        aria-label="DeepSeek 配置"
        onClick={() => show(true)}
      >
        <KeyRound size={15} />
        <span>DeepSeek</span>
      </button>
      {open && <Settings close={() => show(false)} />}
    </>
  )
}
function Settings({ close }: { close: () => void }) {
  const [cfg, set] = useState<Config>(),
    [msg, note] = useState(''),
    [busy, lock] = useState(false)
  const field = useRef<HTMLInputElement>(null)
  async function request(op: string) {
    const key = field.current?.value.trim()
    if (field.current) field.current.value = ''
    lock(true)
    note('')
    try {
      const result = await call<Config>('ai/config', op === 'save' ? { op, key } : { op })
      set(result)
      note(
        op === 'test'
          ? result.ok
            ? '连接正常，已校验结构化响应。'
            : '暂时无法连通，请检查密钥、网络与模型权限。'
          : op === 'clear'
            ? '已清除本机保存的密钥，并停用外部配置。'
            : op === 'save'
              ? '已保存到本机私密目录。'
              : '',
      )
    } catch {
      note('无法保存或读取配置，请检查密钥格式与本地文件权限。')
    } finally {
      lock(false)
    }
  }
  useEffect(() => {
    void request('status')
  }, [])
  return (
    <Modal close={close} label="DeepSeek 配置">
      <div className="ops stack key-sheet">
        <div className="bar">
          <h2>DeepSeek 配置</h2>
        </div>
        <p>
          {cfg?.configured ? '已配置 · •••• ' + cfg.suffix : '未配置密钥，核心功能正常可用'}　{cfg?.model}
        </p>
        <input
          ref={field}
          type="password"
          aria-label="DeepSeek API Key"
          placeholder="输入新的 API Key"
          autoComplete="off"
          spellCheck={false}
        />
        <small>
          保存在本机私密文件中，未加密。仅在点击解读时向 DeepSeek
          发送本地指标摘要，不上传交割单原件。副驾没有交易权限。
        </small>
        <div className="bar">
          <button disabled={busy} className="primary" onClick={() => request('save')}>
            保存密钥
          </button>
          <button disabled={busy || !cfg?.configured} className="soft" onClick={() => request('test')}>
            测试连通
          </button>
          <button disabled={busy || !cfg?.configured} className="soft" onClick={() => request('clear')}>
            清除密钥
          </button>
          {cfg?.disabled && (
            <button className="soft" disabled={busy} onClick={() => request('restore')}>
              恢复环境配置
            </button>
          )}
        </div>
        <div role="status">{busy ? '核对中…' : msg}</div>
      </div>
    </Modal>
  )
}

export function Copilot({ label, context }: { label: string; context: Record<string, unknown> }) {
  const [result, set] = useState<Reading>(),
    [busy, lock] = useState(false)
  async function ask() {
    lock(true)
    try {
      set(await call<Reading>('ai/explain', context))
    } catch {
      set({ mode: 'local', notice: '证据暂不可用，请刷新后核对。其他功能不受影响。', lines: [] })
    } finally {
      lock(false)
    }
  }
  return (
    <section className="pilot-read">
      <div className="row wrap">
        <button className="row" onClick={ask} disabled={busy}>
          <Sparkles size={16} />
          {busy ? '正在核对证据…' : label}
        </button>
        <small>
          {result?.mode === 'ai'
            ? 'DeepSeek · 本地事实解读'
            : result?.notice || '已配置时发送指标摘要 · 无密钥可本地核对'}
        </small>
        {result && (
          <button className="icon" aria-label="收起解读" onClick={() => set(undefined)}>
            <X size={14} />
          </button>
        )}
      </div>
      {result && (
        <>
          <ol>
            {result.lines.map((s, i) => (
              <li key={i}>{s}</li>
            ))}
          </ol>
          <small>仅供参考，不构成买卖建议。未推断未来涨跌。</small>
        </>
      )}
    </section>
  )
}

export function PoolSwitch({ info, onChange }: { info?: Pool | null; onChange: (enabled: boolean) => void }) {
  if (!info?.original.small) return null
  return (
    <div className="pool-tip">
      <label>
        <input type="checkbox" checked={info.enabled} onChange={(e) => onChange(e.target.checked)} />
        小额集中买入保护
      </label>
      <p>
        原分散 {info.original.count} 笔 ¥{money(info.original.fee)} 佣金　·　集中 {info.pooled.count} 笔 ¥
        {money(info.pooled.fee)} 佣金
      </p>
      <small>单笔不足 1,500 元时优先合并到欠配较大的标的。可能略超单项目标，未用资金留作现金。</small>
    </div>
  )
}
