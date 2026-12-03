const VERDICT_LABELS: Record<string, string> = {
  covered: 'Covered',
  not_covered: 'Not covered',
  partly_covered: 'Partly covered',
  insufficient_information: 'Insufficient information',
}

export function verdictLabel(verdict: string): string {
  return VERDICT_LABELS[verdict] ?? verdict
}

export function VerdictBadge({ verdict }: { verdict: string }) {
  return <span className={`badge verdict-${verdict}`}>{verdictLabel(verdict)}</span>
}

export function ConfidencePill({ level, reason }: { level: string; reason?: string }) {
  return (
    <span className={`pill conf-${level.toLowerCase()}`} title={reason}>
      Confidence: {level}
    </span>
  )
}

export function ClauseChip({ id, label, onOpen }: { id: string; label?: string; onOpen: (id: string) => void }) {
  return (
    <button type="button" className="chip" title={id} onClick={() => onOpen(id)}>
      {label ?? shortId(id)}
    </button>
  )
}

// "hdfc-optima-secure:wording:Excl02" -> "Excl02"
export function shortId(id: string): string {
  const parts = id.split(':')
  return parts[parts.length - 1] || id
}

const INR = new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR', maximumFractionDigits: 0 })

export function inr(value: number | null | undefined): string {
  return value === null || value === undefined ? 'not computed' : INR.format(value)
}

export function factValue(value: unknown): string {
  if (value === null || value === undefined || value === '') return '-'
  if (Array.isArray(value)) return value.length ? value.join(', ') : '-'
  if (typeof value === 'boolean') return value ? 'yes' : 'no'
  return String(value)
}
