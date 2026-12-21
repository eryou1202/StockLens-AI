import { useState, useEffect, useRef, useContext } from 'react'
import { Sparkles, KeyRound } from 'lucide-react'
import { Modal } from './ui'
import { call, money, type Pool } from './ops'
import './practice.css'

import { ChatContext, ChatButton, dragCard } from './Chat'
type Config = {
  base: string
  error?: string
  status?: number
  configured: boolean
  suffix: string
  model: string
  disabled: boolean
  ok?: boolean
}
export function KeySettings() {
  const [open, show] = useState(false)
  return (
    <>
      <ChatButton />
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
  const [base, setBase] = useState('https://api.deepseek.com'),
    [model, setModel] = useState('deepseek-chat')
  const field = useRef<HTMLInputElement>(null)
  async function request(op: string) {
    const key = field.current?.value.trim()
    if (field.current) field.current.value = ''
    lock(true)
    note('')
    try {
      const result = await call<Config>('ai/config', op === 'save' ? { op, key, base, model } : { op })
      set(result)
      setBase(result.base)
      setModel(result.model)
      if (!['status', 'test'].includes(op)) window.dispatchEvent(new Event('stocklens-config'))
      note(
        op === 'test'
          ? result.ok
            ? 'HTTP 200 · 模型已返回非空内容。'
            : result.error || '模型未响应'
          : op === 'clear'
            ? '已清除本机保存的密钥，并停用外部配置。'
            : op === 'save'
              ? '已保存到本机私密目录。'
              : '',
      )
    } catch (e) {
      note(String(e))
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
        <label>
          API Base URL
          <input value={base} type="url" onChange={(e) => setBase(e.target.value)} />
        </label>
        <label>
          模型名称
          <input type="text" value={model} onChange={(e) => setModel(e.target.value)} />
        </label>
        <div className="bar">
          {['deepseek-chat', 'deepseek-reasoner'].map((m) => (
            <button className="soft" key={m} onClick={() => setModel(m)}>
              {m}
            </button>
          ))}
        </div>
        <input
          ref={field}
          type="password"
          aria-label="DeepSeek API Key"
          placeholder="输入新的 API Key"
          autoComplete="off"
          spellCheck={false}
        />
        <small>
          更换平台须重新填入匹配密钥。保存后测试。密钥本机明文保存，提问时向该平台
          发送本地指标摘要，不上传交割单原件。副驾没有交易权限。
        </small>
        <div className="bar">
          <button disabled={busy} className="primary" onClick={() => request('save')}>
            保存配置
          </button>
          <button
            disabled={busy || !cfg?.configured || cfg.model !== model || cfg.base !== base}
            className="soft"
            onClick={() => request('test')}
          >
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
  const chat = useContext(ChatContext)
  const chip = {
    ...context,
    kind: String(context.kind),
    label: String(context.label || context.symbol || context.date || label),
  }
  return (
    <section className="pilot-read" data-prompt={JSON.stringify(chip)} {...dragCard(chip)}>
      <div className="row wrap">
        <button
          className="row"
          onClick={() => chat.add(chip, label + '。请结合卡片证据解释风险与依据，给出核对步骤。')}
        >
          <Sparkles size={16} />
          {label}
        </button>
        <small>发送卡片与账户摘要至配置平台 · 无密钥可本地核对</small>
      </div>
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
