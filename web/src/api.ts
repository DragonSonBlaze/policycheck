import type { ClauseDetail, CompareRow, EventMap, EventName, Policy, Setup } from './types'

export interface AskBody {
  policy_id: string
  scenario: string
  setup: Setup
  nocache?: boolean
}

export async function fetchPolicies(): Promise<Policy[]> {
  const res = await fetch('/api/policies')
  if (!res.ok) throw new Error(`Could not load policies (HTTP ${res.status})`)
  return res.json() as Promise<Policy[]>
}

export async function fetchClause(id: string): Promise<ClauseDetail> {
  const res = await fetch(`/api/clause/${encodeURIComponent(id)}`)
  if (!res.ok) throw new Error(`Clause not found (HTTP ${res.status})`)
  return res.json() as Promise<ClauseDetail>
}

export async function runCompare(body: { policy_ids: string[]; scenario: string; setup: Setup }): Promise<CompareRow[]> {
  const res = await fetch('/api/compare', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!res.ok) throw new Error(`Compare failed (HTTP ${res.status})`)
  return res.json() as Promise<CompareRow[]>
}

// Parses one SSE block ("event: x" and "data: {...}" lines). Returns null for blocks without both.
function parseBlock(block: string): { name: string; data: string } | null {
  let name: string | null = null
  const data: string[] = []
  for (const line of block.split('\n')) {
    if (line.startsWith('event:')) name = line.slice(6).trim()
    else if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /, ''))
  }
  return name !== null && data.length > 0 ? { name, data: data.join('\n') } : null
}

// POST /api/ask is read with fetch and a ReadableStream, since EventSource cannot send a POST body.
export async function streamAsk(
  body: AskBody,
  onEvent: (name: EventName, data: EventMap[EventName]) => void,
  signal: AbortSignal,
): Promise<void> {
  const res = await fetch('/api/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
  if (!res.ok || !res.body) throw new Error(`Request failed (HTTP ${res.status})`)
  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    let end = buffer.indexOf('\n\n')
    while (end >= 0) {
      const block = buffer.slice(0, end)
      buffer = buffer.slice(end + 2)
      const parsed = parseBlock(block)
      if (parsed) onEvent(parsed.name as EventName, JSON.parse(parsed.data) as EventMap[EventName])
      end = buffer.indexOf('\n\n')
    }
  }
}
