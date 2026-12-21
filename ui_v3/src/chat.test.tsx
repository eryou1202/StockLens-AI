import { it, expect } from 'vitest'
import { renderToStaticMarkup as render } from 'react-dom/server'
import { PinCard, attach, receive, ChatButton } from './Chat'

it('accepts split UTF-8 and multiple SSE packets without mixing reasoning and answers', async () => {
  const wire = new TextEncoder().encode(
    'data: {"type":"reasoning","text":"摘要"}\r\n\r\ndata: {"type":"answer","text":"到账"}\n\ndata: {"type":"done"}\n\n',
  )
  const events: unknown[] = []
  await receive(
    new ReadableStream({
      start(c) {
        for (const v of wire) c.enqueue(new Uint8Array([v]))
        c.close()
      },
    }),
    (e) => events.push(e),
  )
  expect(events).toEqual([
    { type: 'reasoning', text: '摘要' },
    { type: 'answer', text: '到账' },
    { type: 'done' },
  ])
})
it('keeps real error codes and detects an interrupted stream', async () => {
  const s = new ReadableStream<Uint8Array>({
    start(c) {
      c.enqueue(new TextEncoder().encode('data: {"type":"error","error":"HTTP 401"}\n\n'))
      c.close()
    },
  })
  let error = ''
  await receive(s, (e) => (error = e.error ?? ''))
  expect(error).toContain('401')
  await expect(
    receive(
      new ReadableStream({
        start(c) {
          c.close()
        },
      }),
      () => {},
    ),
  ).rejects.toThrow('连接中断')
})
it('pins cards once and preserves different quoted passages', () => {
  const chip = { kind: 'today', label: '今日' }
  expect(attach([chip], chip)).toEqual([chip])
  expect(attach([chip], { ...chip, selection: '金额' })).toHaveLength(2)
  expect(render(<PinCard chip={chip} />)).toContain('加入对话')
  expect(render(<ChatButton />)).toContain('AI 副驾')
})
