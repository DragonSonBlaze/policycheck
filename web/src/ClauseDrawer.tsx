import { useEffect, useState } from 'react'
import { fetchClause } from './api'
import type { ClauseDetail } from './types'
import { shortId } from './ui'

type State =
  | { status: 'loading' }
  | { status: 'ready'; clause: ClauseDetail }
  | { status: 'error'; message: string }

// Side drawer with the full wording of one clause (GET /api/clause/{id}).
export default function ClauseDrawer({ clauseId, onClose }: { clauseId: string | null; onClose: () => void }) {
  const [state, setState] = useState<State>({ status: 'loading' })

  useEffect(() => {
    if (clauseId === null) return
    let cancelled = false
    fetchClause(clauseId)
      .then((clause) => !cancelled && setState({ status: 'ready', clause }))
      .catch((err: unknown) => !cancelled && setState({ status: 'error', message: String(err) }))
    return () => {
      cancelled = true
    }
  }, [clauseId])

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  if (clauseId === null) return null
  const loading = state.status === 'loading'
  return (
    <div className="drawer-layer">
      <div className="drawer-backdrop" onClick={onClose} />
      <aside className="drawer" role="dialog" aria-label="Clause text">
        <div className="drawer-head">
          <div>
            <div className="drawer-title">{state.status === 'ready' ? state.clause.heading : shortId(clauseId)}</div>
            <div className="muted small">{clauseId}</div>
          </div>
          <button type="button" className="ghost" onClick={onClose} aria-label="Close">
            Close
          </button>
        </div>
        {loading && <p className="muted">Loading clause...</p>}
        {state.status === 'error' && <div className="banner error">{state.message}</div>}
        {state.status === 'ready' && (
          <>
            <p className="muted small">
              {state.clause.section_path} | pages {state.clause.pages[0]}
              {state.clause.pages[1] !== state.clause.pages[0] ? `-${state.clause.pages[1]}` : ''} |{' '}
              {state.clause.clause_type}
            </p>
            <pre className="clause-text">{state.clause.text}</pre>
          </>
        )}
      </aside>
    </div>
  )
}
