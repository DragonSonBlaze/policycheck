// Shapes of the API responses and of the /api/ask stage events (see src/policycheck/api/ask.py).

export type Setup = 'a0' | 'a' | 'b' | 'c' | 'd' | 's'

export const SETUPS: { value: Setup; label: string }[] = [
  { value: 'a0', label: 'a0: raw scenario, no facets' },
  { value: 'a', label: 'a: facets + dense' },
  { value: 'b', label: 'b: a + BM25 (RRF)' },
  { value: 'c', label: 'c: b + reranker' },
  { value: 'd', label: 'd: c + dependency expansion' },
  { value: 's', label: 's: d + sufficiency check and typed repair' },
]

export interface Policy {
  policy_id: string
  insurer: string
  product: string
  uin: string
}

export interface Facts {
  age: number | null
  sex: string | null
  procedure_or_diagnosis: string | null
  planned: boolean | null
  months_since_policy_start: number | null
  pre_existing_conditions: string[]
  ped_declared: boolean | null
  room_type: string | null
  room_rent_per_day_inr: number | null
  sum_insured_inr: number | null
  hospital_city: string | null
  network_hospital: boolean | null
  total_bill_inr: number | null
  other_facts: string[]
}

export interface Facet {
  facet_type: string
  query: string
}

export interface FactsEvent {
  facts: Facts | null
  facets: Facet[]
}

export interface ClauseItem {
  rank: number
  clause_id: string
  heading: string | null
  page_start: number | null
  page_end: number | null
  score: number | null
}

export interface ExpansionItem {
  clause_id: string
  heading: string | null
  page_start: number | null
  via_type: string
  via: string
  direction: 'out' | 'in'
  hop: number
  evidence: string
  score: number
}

export interface InlineNote {
  clause_id: string
  sentence: string
}

export interface ExpansionsEvent {
  items: ExpansionItem[]
  inline_notes: InlineNote[]
}

// S1-S2: the sufficiency check. Pre-checks are deterministic; the rater's gaps are typed (fact gaps are never blocking).
export interface SufficiencyMissing {
  type: 'primary' | 'definition' | 'exception' | 'table' | 'list_item' | 'fact'
  what: string
  search_query: string
  hint_clause_ids: string[]
}

export interface PreCheckItem {
  name: string
  evaluated: boolean
  ok: boolean
  detail: string
  clause_ids: string[]
  missing: SufficiencyMissing[]
}

export interface RaterOutput {
  sufficient: boolean
  missing: SufficiencyMissing[]
  reason: string
}

export interface RepairItem {
  type: string
  clause_id: string
  route: string
  via: string
  tokens: number
  query: string
  what: string
  heading: string | null
  page_start: number | null
}

export interface SufficiencyEvent {
  mode: string
  repair: boolean
  sufficient: boolean
  prechecks: PreCheckItem[]
  round0: RaterOutput | null
  repairs: RepairItem[]
  repair_tokens: number
  prechecks_after: PreCheckItem[] | null
  round1: RaterOutput | null
  gaps: SufficiencyMissing[]
  facts_missing: SufficiencyMissing[]
  gate: Gate
}

export interface ReasoningStep {
  step: string
  clause_ids: string[]
  note: string
}

export interface ReasoningEvent {
  enabled: boolean
  skipped: boolean
  steps: ReasoningStep[]
}

export interface Confidence {
  level: 'High' | 'Medium' | 'Low'
  points: number
  reason: string
  reasons: string[]
}

export interface Finding {
  facet_type: string
  clause_id: string
  effect: string
  quote: string
  explanation: string
  heading: string | null
  status: 'verified' | 'partial' | 'failed'
  score: number
  supporting: boolean
}

export interface Gate {
  name: string
  evaluated: boolean
  fired: boolean
  reason: string
}

export interface VerdictEvent {
  verdict: string
  model_verdict: string | null
  summary: string
  confidence: Confidence
  findings: Finding[]
  dropped_findings: number
  missing_facts: string[]
  gates: Gate[]
}

export interface CostStep {
  name: string
  formula: string
  value: number | null
}

export interface Params {
  room_rent_cap_pct_of_si: number | null
  room_rent_cap_inr_per_day: number | null
  copay_pct: number | null
  applicable_waiting_months: number | null
  sublimit_inr: number | null
  notes: string[]
}

export interface CostEvent {
  payable_inr: number | null
  deduction_inr?: number | null
  steps: CostStep[]
  assumptions: string[]
  missing: string[]
  reason: string | null
  params: Params | null
}

export interface DoneEvent {
  timings_ms: Record<string, number>
  prompt_versions: Record<string, string>
  model_ids: Record<string, string>
  config_hash: string
  cached: boolean
  cache_key: string
}

export interface ErrorEvent {
  stage: string
  message: string
}

export interface ClauseDetail {
  id: string
  heading: string
  section_path: string
  pages: [number, number]
  clause_type: string
  text: string
}

export interface CompareRow {
  policy_id: string
  verdict: string | null
  confidence: string | null
  payable_inr: number | null
  key_clauses: string[]
  error: string | null
}

// The event name to payload map of /api/ask.
export interface EventMap {
  facts: FactsEvent
  clauses: { items: ClauseItem[] }
  expansions: ExpansionsEvent
  sufficiency: SufficiencyEvent
  reasoning: ReasoningEvent
  verdict: VerdictEvent
  cost: CostEvent
  done: DoneEvent
  error: ErrorEvent
}

export type EventName = keyof EventMap
