import { useEffect, useState } from 'react'
import { fetchPolicies, runCompare } from './api'
import ClauseDrawer from './ClauseDrawer'
import type { CompareRow, Policy, Setup } from './types'
import { SETUPS } from './types'
import { ClauseChip, ConfidencePill, VerdictBadge, inr, verdictLabel } from './ui'

// One answer per selected policy (POST /api/compare, run one after another on the server).
export default function CompareView() {
  const [policies, setPolicies] = useState<Policy[]>([])
  const [loadError, setLoadError] = useState<string | null>(null)
  const [picked, setPicked] = useState<string[]>([])
  const [scenario, setScenario] = useState('')
  const [setup, setSetup] = useState<Setup>('d')
  const [running, setRunning] = useState(false)
  const [rows, setRows] = useState<CompareRow[] | null>(null)
  const [runError, setRunError] = useState<string | null>(null)
  const [drawer, setDrawer] = useState<string | null>(null)

  useEffect(() => {
    fetchPolicies()
      .then(setPolicies)
      .catch((err: unknown) => setLoadError(String(err)))
  }, [])

  function toggle(id: string) {
    setPicked((list) => (list.includes(id) ? list.filter((x) => x !== id) : [...list, id]))
  }

  async function compare() {
    setRunning(true)
    setRows(null)
    setRunError(null)
    try {
      // Keep the order of the policy list in the table.
      const ids = policies.map((p) => p.policy_id).filter((id) => picked.includes(id))
      setRows(await runCompare({ policy_ids: ids, scenario: scenario.trim(), setup }))
    } catch (err: unknown) {
      setRunError(String(err))
    } finally {
      setRunning(false)
    }
  }

  const nameOf = (id: string) => {
    const p = policies.find((x) => x.policy_id === id)
    return p ? `${p.insurer}: ${p.product}` : id
  }

  const canCompare = !running && picked.length > 0 && scenario.trim().length > 0

  return (
    <div className="compare">
      <section className="card form-card">
        {loadError && <div className="banner error">{loadError}</div>}
        <fieldset className="policy-picks" disabled={running}>
          <legend>Policies to compare</legend>
          {policies.map((p) => (
            <label key={p.policy_id} className="check-inline">
              <input type="checkbox" checked={picked.includes(p.policy_id)} onChange={() => toggle(p.policy_id)} />
              {p.insurer}: {p.product}
            </label>
          ))}
        </fieldset>
        <div className="grid-2">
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
          <span>The claim, in plain English</span>
          <textarea rows={4} value={scenario} onChange={(e) => setScenario(e.target.value)} disabled={running} />
        </label>
        <div className="row-between">
          <span className="muted small">{picked.length} selected</span>
          <button type="button" className="primary" onClick={compare} disabled={!canCompare}>
            {running ? 'Comparing...' : 'Compare policies'}
          </button>
        </div>
      </section>

      {runError && <div className="banner error">{runError}</div>}

      {rows && (
        <section className="card">
          <h2>Results</h2>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Policy</th>
                  <th>Verdict</th>
                  <th>Confidence</th>
                  <th className="num">Payable</th>
                  <th>Key clauses</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.policy_id}>
                    <td>{nameOf(r.policy_id)}</td>
                    <td>
                      {r.error ? (
                        <span className="muted">no answer</span>
                      ) : r.verdict ? (
                        <VerdictBadge verdict={r.verdict} />
                      ) : (
                        '-'
                      )}
                    </td>
                    <td>{r.confidence ? <ConfidencePill level={r.confidence} /> : '-'}</td>
                    <td className="num">{r.error ? '-' : inr(r.payable_inr)}</td>
                    <td>
                      {r.key_clauses.map((id) => (
                        <ClauseChip key={id} id={id} onOpen={setDrawer} />
                      ))}
                      {r.error && <div className="banner error small">{r.error}</div>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="muted small">
            Verdicts: {rows.filter((r) => r.verdict).map((r) => `${nameOf(r.policy_id)} ${verdictLabel(r.verdict ?? '')}`).join('; ') || 'none'}
          </p>
        </section>
      )}

      <ClauseDrawer key={drawer ?? ''} clauseId={drawer} onClose={() => setDrawer(null)} />
    </div>
  )
}
