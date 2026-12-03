import { useState } from 'react'
import CheckView from './CheckView'
import CompareView from './CompareView'
import './App.css'

type Tab = 'check' | 'compare'

const TABS: { key: Tab; label: string }[] = [
  { key: 'check', label: 'Check a claim' },
  { key: 'compare', label: 'Compare policies' },
]

export default function App() {
  const [tab, setTab] = useState<Tab>('check')
  return (
    <div className="shell">
      <header className="top">
        <div className="brand">PolicyCheck</div>
        <nav className="tabs" aria-label="Views">
          {TABS.map((t) => (
            <button
              key={t.key}
              type="button"
              className={tab === t.key ? 'tab active' : 'tab'}
              aria-pressed={tab === t.key}
              onClick={() => setTab(t.key)}
            >
              {t.label}
            </button>
          ))}
        </nav>
      </header>
      <main>{tab === 'check' ? <CheckView /> : <CompareView />}</main>
      <footer className="foot">Informational only, not a claim decision.</footer>
    </div>
  )
}
