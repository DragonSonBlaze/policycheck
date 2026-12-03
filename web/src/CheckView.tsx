import { useEffect, useMemo, useRef, useState } from 'react'
import { fetchPolicies, streamAsk } from './api'
import ClauseDrawer from './ClauseDrawer'
import type {
  ClauseItem,
  ErrorEvent,
  EventMap,
  Facet,
  EventName,
  ExpansionsEvent,
  SufficiencyEvent,
  SufficiencyMissing,
  Facts,
  Policy,
  Setup,
} from './types'
import { SETUPS } from './types'
import { ClauseChip, ConfidencePill, VerdictBadge, factValue, inr } from './ui'

const EXAMPLES: { label: string; text: string }[] = [
  {
    label: 'Knee replacement',
    text:
      'My father is 62, admitted for knee replacement 18 months after we bought the policy, took a private room at 7000 per day, sum insured 5 lakh',
  },
  {
    label: 'Room rent',
    text:
      'Admitted for 3 days for appendicitis surgery in a private room at 6000 per day. Sum insured 3 lakh. Hospital bill 90000. The policy started 5 months ago.',
  },
]

// Stages in the order the API emits them. A stage ticks when its event arrives.
const STAGES: { key: EventName; label: string }[] = [
  { key: 'facts', label: 'Facts and facets' },
  { key: 'clauses', label: 'Retrieve policy clauses' },
  { key: 'expansions', label: 'Follow dependencies' },
  { key: 'sufficiency', label: 'Check sufficiency' },
  { key: 'reasoning', label: 'Reasoning steps' },
  { key: 'verdict', label: 'Verdict' },
  { key: 'cost', label: 'Cost math' },
  { key: 'done', label: 'Done' },
]

// The API's error stage names mapped onto the stage list.
const ERROR_STAGE: Record<string, EventName> = { facets: 'facts', retrieval: 'clauses', verdict: 'verdict' }

type Result = Partial<EventMap>

export default function CheckView() {
  const [policies, setPolicies] = useState<Policy[]>([])
  const [policyError, setPolicyError] = useState<string | null>(null)
  const [policyId, setPolicyId] = useState('')
  const [scenario, setScenario] = useState('')
  const [setup, setSetup] = useState<Setup>('d')
  const [nocache, setNocache] = useState(false)
  const [running, setRunning] = useState(false)
  const [received, setReceived] = useState<EventName[]>([])
  const [result, setResult] = useState<Result>({})
  const [error, setError] = useState<ErrorEvent | null>(null)
  const [drawer, setDrawer] = useState<string | null>(null)
  const controller = useRef<AbortController | null>(null)

  useEffect(() => {
    fetchPolicies()
      .then((list) => {
        setPolicies(list)
        const preferred = list.find((p) => p.policy_id === 'hdfc-optima-secure') ?? list[0]
        if (preferred) setPolicyId(preferred.policy_id)
      })
      .catch((err: unknown) => setPolicyError(String(err)))
    return () => controller.current?.abort()
  }, [])

  const stageStatus = useMemo(() => {
    const failedStage = error ? ERROR_STAGE[error.stage] : undefined
    const firstPending = STAGES.find((s) => !received.includes(s.key))
    return (key: EventName): 'done' | 'running' | 'error' | 'pending' => {
      if (received.includes(key)) return 'done'
      if (failedStage === key) return 'error'
      if (running && firstPending?.key === key) return 'running'
      return 'pending'
    }
  }, [received, error, running])

  async function check() {
    controller.current?.abort()
    const ctrl = new AbortController()
    controller.current = ctrl
    setRunning(true)
    setReceived([])
    setResult({})
    setError(null)
    try {
      await streamAsk({ policy_id: policyId, scenario: scenario.trim(), setup, nocache }, (name, data) => {
        if (name === 'error') {
          setError(data as ErrorEvent)
          return
        }
        setResult((r) => ({ ...r, [name]: data }) as Result)
        setReceived((list) => (list.includes(name) ? list : [...list, name]))
      }, ctrl.signal)
    } catch (err: unknown) {
      if (!ctrl.signal.aborted) setError({ stage: 'request', message: String(err) })
    } finally {
      if (controller.current === ctrl) setRunning(false)
    }
  }

  const verdict = result.verdict
  const factsEvent = result.facts
  const cost = result.cost
  const done = result.done
  const canCheck = !running && scenario.trim().length > 0 && policyId !== ''

  return (
    <div className="check">
      <section className="card form-card">
        <div className="grid-2">
          <label className="field">
            <span>Policy</span>
            <select value={policyId} onChange={(e) => setPolicyId(e.target.value)} disabled={running}>
              {policies.map((p) => (
                <option key={p.policy_id} value={p.policy_id}>
                  {p.insurer}: {p.product}
                </option>
              ))}
            </select>
            {policyError && <span className="field-error">{policyError}</span>}
          </label>
          <label className="field">
            <span>Setup</span>
            <select value={setup} onChange={(e) => setSetup(e.target.value as Setup)} disabled={running}>
              {SETUPS.map((s) => (
                <option key={s.value} value={s.value}>
                  {s.label}
                </option>
              ))}
            </select>
          </label>
        </div>
        <label className="field">
          <span>Your claim, in plain English</span>
          <textarea
            rows={4}
            value={scenario}
            onChange={(e) => setScenario(e.target.value)}
            placeholder="Describe the hospital stay, the policy, and the amounts."
            disabled={running}
          />
        </label>
        <div className="row-between">
          <div className="examples">
            {EXAMPLES.map((ex) => (
              <button key={ex.label} type="button" className="ghost" onClick={() => setScenario(ex.text)} disabled={running}>
                Example: {ex.label}
              </button>
            ))}
          </div>
          <div className="actions">
            <label className="check-inline small">
              <input type="checkbox" checked={nocache} onChange={(e) => setNocache(e.target.checked)} /> Bypass cache
            </label>
            <button type="button" className="primary" onClick={check} disabled={!canCheck}>
              {running ? 'Checking...' : 'Check'}
            </button>
          </div>
        </div>
      </section>

      {(running || received.length > 0 || error) && (
        <section className="card">
          <h2>Progress</h2>
          <ol className="stages">
            {STAGES.map((s) => {
              const status = stageStatus(s.key)
              return (
                <li key={s.key} className={`stage stage-${status}`}>
                  <span className="stage-label">{s.label}</span>
                  <span className="stage-status">{status === 'pending' ? '' : status}</span>
                </li>
              )
            })}
          </ol>
        </section>
      )}

      {error && (
        <div className="banner error" role="alert">
          <strong>{error.stage === 'verdict' ? 'Verdict stage' : `${error.stage} stage`}:</strong> {error.message}
        </div>
      )}

      {verdict && (
        <section className="card">
          <div className="verdict-head">
            <VerdictBadge verdict={verdict.verdict} />
            <ConfidencePill level={verdict.confidence.level} reason={verdict.confidence.reason} />
          </div>
          <p className="summary">{verdict.summary}</p>
          <p className="muted small">Confidence reason: {verdict.confidence.reason}</p>
          {verdict.model_verdict && verdict.model_verdict !== verdict.verdict && (
            <p className="muted small">
              The model said {verdict.model_verdict}; a check on its answer changed the verdict to abstain.
            </p>
          )}
          {verdict.missing_facts.length > 0 && (
            <div>
              <h3>Facts the policy needs but the claim does not state</h3>
              <ul>
                {verdict.missing_facts.map((m) => (
                  <li key={m}>{m}</li>
                ))}
              </ul>
            </div>
          )}
        </section>
      )}

      {verdict && (
        <section className="card">
          <h2>Findings</h2>
          {verdict.findings.length === 0 && <p className="muted">No clause supports a finding.</p>}
          <ul className="findings">
            {verdict.findings.map((f, i) => (
              <li key={`${f.clause_id}-${i}`} className={f.supporting ? '' : 'dropped'}>
                <div className="finding-head">
                  <span className="effect">{f.effect}</span>
                  <span className={`mark mark-${f.status}`}>
                    {f.status === 'verified' ? 'Quote verified' : f.status === 'partial' ? 'Quote partly matches' : 'Quote not found'}
                  </span>
                  <ClauseChip id={f.clause_id} onOpen={setDrawer} />
                  <span className="muted small">{f.heading}</span>
                </div>
                <blockquote>{f.quote}</blockquote>
                <p className="small">{f.explanation}</p>
                {!f.supporting && <p className="muted small">Dropped from the answer: the quote does not match the clause.</p>}
              </li>
            ))}
          </ul>
        </section>
      )}

      {result.clauses && (
        <section className="card">
          <h2>Clauses retrieved</h2>
          <ul className="plain-list">
            {result.clauses.items.map((c: ClauseItem) => (
              <li key={c.clause_id}>
                <ClauseChip id={c.clause_id} onOpen={setDrawer} /> <span>{c.heading}</span>{' '}
                <span className="muted small">
                  p.{c.page_start ?? '?'}
                  {c.score !== null ? ` | reranker ${c.score.toFixed(3)}` : ''}
                </span>
              </li>
            ))}
          </ul>
        </section>
      )}

      {result.expansions && result.expansions.items.length > 0 && (
        <ExpansionsCard data={result.expansions} onOpen={setDrawer} />
      )}

      {result.sufficiency && <SufficiencyCard data={result.sufficiency} onOpen={setDrawer} />}

      {result.reasoning && (
        <details className="card collapsible">
          <summary>Reasoning steps</summary>
          {result.reasoning.skipped && <p className="muted">Not run: the verdict call was skipped by the retrieval gate.</p>}
          {!result.reasoning.enabled && <p className="muted">Off (reasoning disabled in config).</p>}
          <ol className="steps">
            {result.reasoning.steps.map((s, i) => (
              <li key={i}>
                <strong>{s.step.replace(/_/g, ' ')}</strong>{' '}
                {s.clause_ids.map((id) => (
                  <ClauseChip key={id} id={id} onOpen={setDrawer} />
                ))}
                <p className="small">{s.note}</p>
              </li>
            ))}
          </ol>
        </details>
      )}

      {cost && (
        <section className="card">
          <h2>Cost math</h2>
          {cost.steps.length > 0 ? (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Step</th>
                    <th>Formula</th>
                    <th className="num">Value</th>
                  </tr>
                </thead>
                <tbody>
                  {cost.steps.map((s, i) => (
                    <tr key={i}>
                      <td>{s.name.replace(/_/g, ' ')}</td>
                      <td className="mono">{s.formula}</td>
                      <td className="num">{s.value === null ? '-' : String(s.value)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="muted">No cost steps (the answer is not a payable amount).</p>
          )}
          <p className="payable">
            Payable: <strong>{inr(cost.payable_inr)}</strong>
            {cost.deduction_inr ? <span className="muted small"> | room-rent deduction {inr(cost.deduction_inr)}</span> : null}
          </p>
          {cost.reason && <p className="muted small">Reason: {cost.reason}</p>}
          {cost.missing.length > 0 && (
            <div>
              <h3>Missing inputs</h3>
              <ul>
                {cost.missing.map((m) => (
                  <li key={m}>{m}</li>
                ))}
              </ul>
            </div>
          )}
          {cost.assumptions.length > 0 && (
            <div>
              <h3>Assumptions</h3>
              <ul>
                {cost.assumptions.map((a) => (
                  <li key={a}>{a}</li>
                ))}
              </ul>
            </div>
          )}
          {cost.params && (
            <p className="muted small">
              Limits as written:{' '}
              {[
                cost.params.room_rent_cap_pct_of_si !== null && `room rent ${cost.params.room_rent_cap_pct_of_si}% of sum insured`,
                cost.params.room_rent_cap_inr_per_day !== null && `room rent ${inr(cost.params.room_rent_cap_inr_per_day)} per day`,
                cost.params.copay_pct !== null && `co-pay ${cost.params.copay_pct}%`,
                cost.params.applicable_waiting_months !== null && `waiting ${cost.params.applicable_waiting_months} months`,
                cost.params.sublimit_inr !== null && `sub-limit ${inr(cost.params.sublimit_inr)}`,
              ]
                .filter(Boolean)
                .join(', ') || 'none stated'}
            </p>
          )}
        </section>
      )}

      {factsEvent && factsEvent.facts && <FactsCard facts={factsEvent.facts} facets={factsEvent.facets} />}

      {done && (
        <p className="muted small footnote">
          {done.cached ? 'Replayed from the answer cache. ' : ''}
          Timings (ms): {Object.entries(done.timings_ms).map(([k, v]) => `${k} ${v}`).join(', ')}.
          {' '}Prompts: {Object.entries(done.prompt_versions).map(([k, v]) => `${k} ${v}`).join(', ')}.
        </p>
      )}

      <ClauseDrawer key={drawer ?? ''} clauseId={drawer} onClose={() => setDrawer(null)} />
    </div>
  )
}

function ExpansionsCard({ data, onOpen }: { data: ExpansionsEvent; onOpen: (id: string) => void }) {
  return (
    <section className="card">
      <h2>Added because of dependencies</h2>
      <ul className="findings">
        {data.items.map((e) => (
          <li key={e.clause_id}>
            <div className="finding-head">
              <span className="via">{e.via_type}</span>
              <ClauseChip id={e.clause_id} onOpen={onOpen} />
              <span className="muted small">{e.heading}</span>
            </div>
            <p className="small mono-wrap">via {e.via}</p>
            <blockquote>{e.evidence}</blockquote>
          </li>
        ))}
      </ul>
      {data.inline_notes.length > 0 && (
        <div>
          <h3>Exception cues inside retrieved clauses</h3>
          <ul>
            {data.inline_notes.map((n) => (
              <li key={n.clause_id + n.sentence} className="small">
                <ClauseChip id={n.clause_id} onOpen={onOpen} />: {n.sentence}
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  )
}

function SufficiencyCard({ data, onOpen }: { data: SufficiencyEvent; onOpen: (id: string) => void }) {
  const flagged = data.prechecks.filter((c) => c.evaluated && !c.ok)
  return (
    <section className="card">
      <h2>Sufficiency check</h2>
      <p className="small muted">
        mode {data.mode}, repair {data.repair ? 'on' : 'off'}. Gate 4: {data.gate.fired ? 'abstained' : 'passed'}.
      </p>
      <h3>Pre-checks (no model call)</h3>
      <ul className="plain-list">
        {data.prechecks.map((c) => (
          <li key={c.name} className="small">
            <strong>{c.name.replace(/_/g, ' ')}</strong>: {!c.evaluated ? 'not evaluated' : c.ok ? 'ok' : 'flagged'}. {c.detail}
          </li>
        ))}
      </ul>
      {data.round0 && (
        <>
          <h3>Rater, round 0: {data.round0.sufficient ? 'sufficient' : 'insufficient'}</h3>
          <p className="small">{data.round0.reason}</p>
          {data.round0.missing.length > 0 && <MissingList items={data.round0.missing} />}
        </>
      )}
      {data.repairs.length > 0 && (
        <>
          <h3>Repairs ({data.repairs.length} clause(s), {data.repair_tokens} tokens)</h3>
          <ul className="findings">
            {data.repairs.map((r) => (
              <li key={r.clause_id + r.route}>
                <div className="finding-head">
                  <span className="via">{r.via}</span>
                  <ClauseChip id={r.clause_id} onOpen={onOpen} />
                  <span className="muted small">{r.heading}</span>
                </div>
                <p className="small mono-wrap">route {r.route} for {r.type}</p>
              </li>
            ))}
          </ul>
        </>
      )}
      {data.round1 && (
        <>
          <h3>Rater, round 1 (after repair): {data.round1.sufficient ? 'sufficient' : 'insufficient'}</h3>
          <p className="small">{data.round1.reason}</p>
        </>
      )}
      {data.gaps.length > 0 ? (
        <>
          <h3>Still missing</h3>
          <MissingList items={data.gaps} />
        </>
      ) : (
        <p className="small">No clause gap left.</p>
      )}
      {data.facts_missing.length > 0 && (
        <>
          <h3>Facts the user has not stated</h3>
          <MissingList items={data.facts_missing} />
        </>
      )}
      {flagged.length === 0 && data.prechecks.length > 0 && <p className="muted small">All deterministic checks passed.</p>}
      <p className="small mono-wrap">{data.gate.reason}</p>
    </section>
  )
}

function MissingList({ items }: { items: SufficiencyMissing[] }) {
  return (
    <ul className="plain-list small">
      {items.map((m, i) => (
        <li key={i}>
          <span className="via">{m.type}</span> {m.what}
          {m.search_query && <span className="muted"> (query: {m.search_query})</span>}
        </li>
      ))}
    </ul>
  )
}

function FactsCard({ facts, facets }: { facts: Facts; facets: Facet[] }) {
  const rows = Object.entries(facts) as [keyof Facts, unknown][]
  return (
    <details className="card collapsible">
      <summary>Facts and search facets</summary>
      <div className="table-wrap">
        <table>
          <tbody>
            {rows.map(([k, v]) => (
              <tr key={k}>
                <th>{k.replace(/_/g, ' ')}</th>
                <td>{factValue(v)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {facets.length > 0 && (
        <ul className="small">
          {facets.map((f) => (
            <li key={f.query}>
              <strong>{f.facet_type}</strong>: {f.query}
            </li>
          ))}
        </ul>
      )}
    </details>
  )
}

