import {
  useEffect,
  useRef,
  useState,
  createContext,
  useContext,
  type ReactNode,
  type DragEvent,
  type MouseEvent as ReactMouseEvent,
} from 'react'
import {
  ArrowUp,
  ChevronRight,
  Clipboard,
  MessageSquareText,
  PanelRightClose,
  Pin,
  Plus,
  Sparkles,
  Square,
  Trash2,
  X,
} from 'lucide-react'
import { call } from './ops'
import './chat.css'

export type Chip = { kind: string; label: string; selection?: string; [key: string]: unknown }
type Turn = { role: 'user' | 'assistant'; content: string; reasoning?: string; error?: string }
type Packet = { type: 'answer' | 'reasoning' | 'error' | 'done'; text?: string; error?: string }
type Controls = { open: () => void; add: (chip: Chip, question?: string) => void }
export const ChatContext = createContext<Controls>({ open() {}, add() {} })
const mime = 'application/x-stocklens-card'
export function dragCard(chip: Chip) {
  return {
    draggable: true,
    'data-evidence': JSON.stringify(chip),
    onMouseDown(e: ReactMouseEvent<HTMLElement>) {
      const el = e.target as Element
      // Let Chrome start native text selection on copy. Whitespace, icons and pins remain drag handles.
      const node = e.currentTarget
      node.draggable =
        !el.closest('p,b,span,small,strong,h1,h2,h3,td,th,label,textarea,input,select,summary') ||
        !!el.closest('.pin-card')
      if (!node.draggable)
        window.addEventListener(
          'mouseup',
          () => {
            node.draggable = true
          },
          { once: true },
        )
    },
    onDragStart(e: DragEvent) {
      if (window.getSelection()?.toString().trim() || (e.target as Element).closest('input,textarea')) {
        return
      }
      e.dataTransfer.setData(mime, JSON.stringify(chip))
      e.dataTransfer.effectAllowed = 'copy'
    },
  }
}
export function PinCard({ chip }: { chip: Chip }) {
  const chat = useContext(ChatContext)
  return (
    <button
      type="button"
      className="pin-card"
      title={'加入对话 · ' + chip.label}
      onClick={(e) => {
        e.stopPropagation()
        chat.add(chip)
      }}
    >
      <Pin size={13} />
      加入对话
    </button>
  )
}
export function ChatButton() {
  const chat = useContext(ChatContext)
  return (
    <button type="button" className="ai-open" onClick={chat.open}>
      <MessageSquareText size={16} />
      AI 副驾
    </button>
  )
}

export async function receive(body: ReadableStream<Uint8Array>, event: (x: Packet) => void) {
  const reader = body.getReader(),
    decoder = new TextDecoder()
  let rest = ''
  try {
    while (true) {
      const { done, value } = await reader.read()
      rest += decoder.decode(value, { stream: !done })
      const parts = rest.split(/\r?\n/)
      rest = parts.pop()!
      for (const line of parts) {
        if (!line.startsWith('data:')) continue
        const x: Packet = JSON.parse(line.slice(5))
        event(x)
        if (x.type === 'error' || x.type === 'done') return
      }
      if (done) throw Error('连接中断，回答未完成。')
    }
  } finally {
    await reader.cancel().catch(() => {})
  }
}
export function attach(list: Chip[], chip: Chip) {
  return [...list.filter((c) => JSON.stringify(c) !== JSON.stringify(chip)), chip].slice(-10)
}
const starter = [
  '如果遇到 2022 年那样的行情，我的账户可能回撤多少？',
  '为什么今天不让我买纳指？',
  '本次调仓有哪些容易忽略的费用？',
]
const practiceQs = ['对比我的演练与纪律线，解释目前差异。', '我是否忽略了当前风险提示？']
const mode = () => sessionStorage.getItem('v41.demo') === 'yes'
const page = () => location.hash.slice(1) || 'today'
function selectionChip(el: Element, text: string, sandbox: boolean): Chip {
  const direct =
    el.closest<HTMLElement>('[data-evidence]') ??
    document.querySelector<HTMLElement>(
      '[role=dialog] [data-prompt],main [data-prompt],.practice [data-prompt],main .matrix[data-evidence]',
    )
  const packed = direct?.dataset.evidence || direct?.dataset.prompt
  const ref = packed ? JSON.parse(packed) : { kind: sandbox ? 'sandbox' : 'page' }
  return { ...ref, selection: text.slice(0, 800), label: '“' + text.slice(0, 20) + '”' }
}
export function ChatHost({ children, sandbox }: { children: ReactNode; sandbox: boolean }) {
  const [visible, show] = useState(false),
    [chips, setChips] = useState<Chip[]>([]),
    [turns, update] = useState<Turn[]>([])
  const [model, choose] = useState(''),
    [base, platform] = useState(''),
    [configured, ready] = useState<boolean>()
  const [draft, type] = useState(''),
    [busy, lock] = useState(false),
    [drag, over] = useState(false),
    [scope, allow] = useState(true)
  const [bubble, pop] = useState<{ x: number; y: number; chip: Chip }>(),
    [copy, note] = useState(-1)
  const input = useRef<HTMLTextAreaElement>(null),
    log = useRef<HTMLDivElement>(null),
    pending = useRef<AbortController | null>(null)
  const [savedModel, setSaved] = useState('')
  const [demo, setDemo] = useState(mode)
  const session = useRef('')
  function clear() {
    pending.current?.abort()
    pending.current = null
    lock(false)
    update([])
    setChips([])
    type('')
    note(-1)
  }
  function open() {
    show(true)
    setTimeout(() => input.current?.focus(), 70)
  }
  function add(chip: Chip, question?: string) {
    if ((chip.kind === 'sandbox') !== sandbox) return
    if (question && pending.current) {
      pending.current.abort()
      pending.current = null
    }
    const next = attach(
      chips.filter((c) => !(c.rev !== undefined && chip.rev !== undefined && c.rev !== chip.rev)),
      chip,
    )
    setChips(next)
    open()
    if (question && !pending.current) void send(question, next)
  }
  useEffect(() => {
    function resetConfig() {
      clear()
      choose('')
      ready(undefined)
      platform('')
      setSaved('')
    }
    function select(e: MouseEvent) {
      if (import.meta.env.MODE === 'offline') return
      const el = e.target as HTMLElement
      if (el.closest('.ai-bubble')) return
      pop(undefined)
      const sel = window.getSelection(),
        text = sel?.toString().trim()
      if (
        !sel ||
        !text ||
        !sel.rangeCount ||
        el.closest('input,textarea,button,.key-sheet,.command,.ai-chat')
      )
        return
      const box = sel.getRangeAt(0).getBoundingClientRect()
      pop({
        x: Math.max(6, Math.min(innerWidth - 145, box.right - 65)),
        y: box.top > 52 ? box.top - 44 : box.bottom + 4,
        chip: selectionChip(el, text, sandbox),
      })
    }
    function dismiss() {
      pop(undefined)
    }
    document.addEventListener('mouseup', select)
    window.addEventListener('scroll', dismiss, true)
    window.addEventListener('hashchange', dismiss)
    window.addEventListener('stocklens-config', resetConfig)
    const observer = new MutationObserver(() => {
      const p = document.querySelector<HTMLElement>('[data-scope]')?.dataset.scope
      const next = (sandbox ? 'sandbox' : String(mode())) + (p ?? '')
      if (session.current && next !== session.current && (sandbox || demo !== mode())) {
        clear()
        setDemo(mode())
      }
      session.current = next
    })
    observer.observe(document.body, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ['data-scope'],
    })
    return () => {
      observer.disconnect()
      pending.current?.abort()
      document.removeEventListener('mouseup', select)
      window.removeEventListener('scroll', dismiss, true)
      window.removeEventListener('hashchange', dismiss)
      window.removeEventListener('stocklens-config', resetConfig)
    }
  }, [sandbox, demo])
  useEffect(() => {
    if (!visible) return
    let active = true
    call<{ base: string; model: string; configured: boolean }>('ai/config', { op: 'status' })
      .then((r) => {
        if (active) {
          ready(r.configured)
          platform(new URL(r.base).host)
          setSaved(r.model)
        }
      })
      .catch(() => {
        if (active) ready(false)
      })
    return () => {
      active = false
    }
  }, [visible, configured])
  useEffect(() => {
    if (log.current) log.current.scrollTop = log.current.scrollHeight
  }, [turns, visible])
  async function send(text = draft, items = chips) {
    if (!text.trim() || pending.current) return
    const controller = new AbortController()
    pending.current = controller
    lock(true)
    type('')
    note(-1)
    const before = [...turns, { role: 'user' as const, content: text.trim() }]
    const response: Turn = { role: 'assistant', content: '' }
    const render = () => {
      if (pending.current === controller) update([...before, { ...response }])
    }
    render()
    try {
      const res = await fetch('/api/v3/operations/ai/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          page: page(),
          model,
          panorama: scope && !sandbox,
          sandbox,
          demo: mode(),
          chips: items.map(({ label, ...c }) => c),
          messages: before
            .filter((t) => !t.error && t.content)
            .slice(-16)
            .map(({ role, content }) => ({ role, content })),
        }),
      })
      if (!res.ok || !res.body) throw Error('本机服务 HTTP ' + res.status)
      await receive(res.body, (x) => {
        if (x.type === 'answer') response.content += x.text || ''
        if (x.type === 'reasoning') response.reasoning = (response.reasoning || '') + (x.text || '')
        if (x.type === 'error') response.error = x.error
        render()
      })
    } catch (e) {
      response.error = controller.signal.aborted
        ? '已停止回答'
        : e instanceof Error
          ? e.message
          : '本机服务无法连接'
      render()
    } finally {
      if (pending.current === controller) {
        pending.current = null
        lock(false)
      }
    }
  }
  const requiresAccount = chips.some((c) => ['today', 'fund', 'ledger'].includes(c.kind))
  const custom = savedModel && !['deepseek-chat', 'deepseek-reasoner'].includes(savedModel)
  const active = model || savedModel || 'deepseek-chat'
  return (
    <ChatContext.Provider value={{ open, add }}>
      {children}
      {bubble && (
        <button
          className="ai-bubble"
          style={{ left: bubble.x, top: bubble.y }}
          onMouseDown={(e) => e.preventDefault()}
          onClick={() => {
            add(bubble.chip)
            pop(undefined)
            window.getSelection()?.removeAllRanges()
          }}
        >
          <Sparkles size={14} />问 DeepSeek
        </button>
      )}
      {visible && (
        <div
          className="ai-chat"
          role="complementary"
          aria-label="AI 副驾"
          onDragOver={(e) => {
            if (e.dataTransfer.types.includes(mime)) {
              e.preventDefault()
              over(true)
            }
          }}
          onDragLeave={(e) => {
            if (!e.currentTarget.contains(e.relatedTarget as Node)) over(false)
          }}
          onDrop={(e) => {
            e.preventDefault()
            over(false)
            const raw = e.dataTransfer.getData(mime)
            if (raw) {
              try {
                const c = JSON.parse(raw)
                if (typeof c.label === 'string') add(c)
              } catch {
                /* Ignore external drops. */
              }
            }
          }}
        >
          <div className="ai-title">
            <Sparkles size={19} />
            <b>AI 副驾</b>
            <small>只读</small>
            <button title="清空会话" onClick={clear}>
              <Trash2 size={16} />
            </button>
            <button aria-label="收起副驾" onClick={() => show(false)}>
              <PanelRightClose size={18} />
            </button>
          </div>
          <div className="ai-modes">
            {[
              ['deepseek-chat', '快问'],
              ['deepseek-reasoner', '深度推演'],
              ...(custom ? [[savedModel, '自定义']] : []),
            ].map(([id, label]) => (
              <button
                key={id}
                disabled={busy}
                aria-pressed={active === id}
                onClick={() => choose(id)}
                title={id}
              >
                {label}
              </button>
            ))}
          </div>
          <div className="ai-thread" ref={log}>
            {configured === false && (
              <div className="ai-info">
                未配置 DeepSeek 或配置不可用。请在顶栏核对密钥，其他功能仍可正常使用。
              </div>
            )}
            {!turns.length && (
              <div className="ai-intro">
                <Sparkles size={28} />
                <h2>{sandbox ? '复盘这段演练' : '从手边的数据开始'}</h2>
                <p>拖入卡片或选中一段文字，结合真实指标追问。</p>
                {(sandbox ? practiceQs : starter).map((q) => (
                  <button
                    key={q}
                    onClick={() => {
                      type(q)
                      input.current?.focus()
                    }}
                  >
                    {q}
                    <ChevronRight size={15} />
                  </button>
                ))}
              </div>
            )}
            {turns.map((t, i) => (
              <div key={i} className={'ai-msg ' + t.role}>
                {t.role === 'assistant' && <b>DeepSeek</b>}
                {t.reasoning && (
                  <details>
                    <summary>思考过程 · 模型返回</summary>
                    {t.reasoning}
                  </details>
                )}
                {t.content}
                {t.error && <p role="alert">{t.error}</p>}
                {busy && i === turns.length - 1 && <span className="ai-cursor">▍</span>}
                {t.role === 'assistant' && t.content && (
                  <button
                    onClick={() =>
                      navigator.clipboard
                        .writeText(t.content)
                        .then(() => note(i))
                        .catch(() => note(-2))
                    }
                  >
                    <Clipboard size={13} />
                    {copy === i ? '已复制' : copy === -2 ? '请手动复制' : '复制回答'}
                  </button>
                )}
              </div>
            ))}
          </div>
          <div className="ai-compose">
            {sandbox ? (
              <small>仅限当前演练日及之前的记录</small>
            ) : (
              <label>
                <input
                  type="checkbox"
                  disabled={requiresAccount}
                  checked={scope || requiresAccount}
                  onChange={(e) => allow(e.target.checked)}
                />{' '}
                {requiresAccount ? '所选卡片包含' : '附带'}
                {demo ? '模拟' : '真实'}账户摘要与四档战绩
              </label>
            )}
            <div className={'ai-drop' + (drag ? ' active' : '')}>
              <span>
                <Plus size={14} />
                拖入数据卡片
              </span>
              {chips.map((c, i) => (
                <button
                  key={i}
                  title={'移除 ' + c.label}
                  onClick={() => setChips(chips.filter((_, j) => i !== j))}
                >
                  {c.label}
                  <X size={12} />
                </button>
              ))}
            </div>
            <textarea
              aria-label="向副驾提问"
              maxLength={5000}
              ref={input}
              placeholder="输入问题，Enter 发送"
              value={draft}
              onChange={(e) => type(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                  e.preventDefault()
                  void send()
                }
              }}
            />
            <div className="ai-bottom">
              <small>
                {base || '本机后端'} · {active}
              </small>
              <button
                aria-label={busy ? '停止回答' : '发送问题'}
                disabled={!busy && !draft.trim()}
                onClick={() => (busy ? pending.current?.abort() : void send())}
              >
                {busy ? <Square size={13} /> : <ArrowUp size={18} />}
              </button>
            </div>
            <small>发送时将对话与所选数据交给配置平台。仅供核对，不构成投资建议。</small>
          </div>
        </div>
      )}
    </ChatContext.Provider>
  )
}
