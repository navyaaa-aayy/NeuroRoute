
import { useEffect, useState } from 'react'
import { getHealth, getMetrics, getInferenceHistory } from './api.js'
import InferencePage from './InferencePage.jsx'
import ModelRegistryPage from './ModelRegistryPage.jsx'
import KnowledgeBasePage from './KnowledgeBasePage.jsx'
import BenchmarkPage from './BenchmarkPage.jsx'
import './App.css'

const PAGE_SIZE = 10

const navigation = [
  {
    section: 'WORKSPACE',
    items: [
      { id: 'overview', icon: '◫', label: 'Overview' },
      { id: 'inference', icon: '⌁', label: 'Inference' },
      { id: 'models', icon: '◈', label: 'Model Registry' },
      { id: 'documents', icon: '▤', label: 'Knowledge Base' },
    ],
  },
  {
    section: 'INTELLIGENCE',
    items: [
      { id: 'benchmarks', icon: '▥', label: 'Benchmarks' },
      { id: 'history', icon: '◷', label: 'Execution History' },
      { id: 'observability', icon: '⌘', label: 'Observability' },
    ],
  },
]

const pageNames = {
  overview: 'Overview',
  inference: 'Inference',
  models: 'Model Registry',
  documents: 'Knowledge Base',
  benchmarks: 'Benchmarks',
  history: 'Execution History',
  observability: 'Observability',
}

const providerNames = {
  ollama: 'Ollama',
  openai: 'OpenAI',
  anthropic: 'Anthropic',
}

const formatNumber = (value) =>
  Number(value ?? 0).toLocaleString()

const formatPercentage = (value) =>
  `${(Number(value ?? 0) * 100).toFixed(1)}%`

const formatDuration = (value) =>
  `${Number(value ?? 0).toFixed(1)} ms`

function formatRelativeTime(timestamp) {
  if (!timestamp) return 'Unknown'

  const date = new Date(timestamp)
  if (Number.isNaN(date.getTime())) return 'Unknown'

  const seconds = Math.max(
    0,
    Math.floor((Date.now() - date.getTime()) / 1000)
  )

  if (seconds < 60) return 'Just now'
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min ago`
  if (seconds < 86400) return `${Math.floor(seconds / 3600)} hr ago`
  if (seconds < 604800) return `${Math.floor(seconds / 86400)} days ago`

  return date.toLocaleDateString()
}

function getRecordStatus(record) {
  if (!record.success) {
    return { label: 'Failed', color: '#ed7777' }
  }

  if (record.fallback_used) {
    return { label: 'Fallback', color: '#d5a55e' }
  }

  return { label: 'Success', color: '#43c99d' }
}

function StatusLabel({ record }) {
  const status = getRecordStatus(record)

  return (
    <span className="success-status" style={{ color: status.color }}>
      <i style={{ background: status.color }} />
      {status.label}
    </span>
  )
}

function App() {
  const [activePage, setActivePage] = useState('overview')
  const [metrics, setMetrics] = useState(null)
  const [historyRecords, setHistoryRecords] = useState([])
  const [historyError, setHistoryError] = useState('')
  const [historyLoading, setHistoryLoading] = useState(false)
  const [historyPage, setHistoryPage] = useState(0)
  const [connectionStatus, setConnectionStatus] = useState('connecting')
  const [apiError, setApiError] = useState('')
  const [lastUpdated, setLastUpdated] = useState(null)
  const [historyRefreshKey, setHistoryRefreshKey] = useState(0)

  useEffect(() => {
    let active = true

    const refreshMetrics = async () => {
      const [healthResult, metricsResult] = await Promise.allSettled([
        getHealth(),
        getMetrics(),
      ])

      if (!active) return

      if (metricsResult.status === 'fulfilled') {
        setMetrics(metricsResult.value)
        setLastUpdated(new Date())
      }

      if (
        healthResult.status === 'fulfilled' &&
        metricsResult.status === 'fulfilled'
      ) {
        setConnectionStatus('connected')
        setApiError('')
      } else {
        setConnectionStatus('offline')

        const failedResult =
          metricsResult.status === 'rejected'
            ? metricsResult.reason
            : healthResult.reason

        setApiError(
          failedResult?.message || 'Unable to reach the NeuroRoute API.'
        )
      }
    }

    refreshMetrics()
    const interval = window.setInterval(refreshMetrics, 15000)

    return () => {
      active = false
      window.clearInterval(interval)
    }
  }, [])

  useEffect(() => {
    let active = true

    const loadHistory = async () => {
      setHistoryLoading(true)
      setHistoryError('')

      const offset =
        activePage === 'history' ? historyPage * PAGE_SIZE : 0

      try {
        const response = await getInferenceHistory(PAGE_SIZE, offset)

        if (!active) return

        setHistoryRecords(response.records ?? [])
      } catch (error) {
        if (!active) return

        setHistoryError(
          error?.message || 'Unable to load inference history.'
        )
      } finally {
        if (active) {
          setHistoryLoading(false)
        }
      }
    }

    loadHistory()

    const interval = window.setInterval(loadHistory, 15000)

    return () => {
      active = false
      window.clearInterval(interval)
    }
  }, [activePage, historyPage, historyRefreshKey])

  const totalTokens =
    (metrics?.total_input_tokens ?? 0) +
    (metrics?.total_output_tokens ?? 0)

  const metricCards = [
    {
      label: 'Total requests',
      value: metrics ? formatNumber(metrics.total_requests) : '—',
      change: metrics
        ? `${formatNumber(metrics.successful_requests)} successful`
        : 'Waiting for API',
      detail: metrics
        ? `${formatNumber(metrics.failed_requests)} failed`
        : 'Backend metrics',
      icon: '↗',
    },
    {
      label: 'Success rate',
      value: metrics ? formatPercentage(metrics.success_rate) : '—',
      change: metrics
        ? `${formatNumber(metrics.successful_requests)} successful`
        : 'Waiting for API',
      detail: 'Of all recorded requests',
      icon: '✓',
    },
    {
      label: 'Average latency',
      value: metrics
        ? formatDuration(metrics.average_execution_duration_ms)
        : '—',
      change: 'Successful requests',
      detail: 'Average execution duration',
      icon: '◷',
    },
    {
      label: 'Total tokens',
      value: metrics ? formatNumber(totalTokens) : '—',
      change: metrics
        ? `${formatNumber(metrics.total_input_tokens)} input`
        : 'Waiting for API',
      detail: metrics
        ? `${formatNumber(metrics.total_output_tokens)} output`
        : 'Token usage',
      icon: '◇',
    },
  ]

  const providerEntries = Object.entries(metrics?.providers ?? {})

  const openPage = (page) => {
    setActivePage(page)

    if (page === 'history') {
      setHistoryPage(0)
      setHistoryRefreshKey((current) => current + 1)
    }
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">N</div>
          <div>
            <div className="brand-name">NeuroRoute</div>
            <div className="brand-caption">AI ORCHESTRATION</div>
          </div>
        </div>

        <div className="workspace-label">WORKSPACE</div>

        <div className="workspace-switcher">
          <div className="workspace-avatar">N</div>
          <div className="workspace-info">
            <strong>Personal Workspace</strong>
            <span>Local environment</span>
          </div>
          <span className="switcher-arrow">⌄</span>
        </div>

        <nav className="navigation">
          {navigation.map((group) => (
            <div className="nav-group" key={group.section}>
              <div className="nav-heading">{group.section}</div>

              {group.items.map((item) => (
                <button
                  key={item.id}
                  className={`nav-item ${activePage === item.id ? 'active' : ''}`}
                  onClick={() => openPage(item.id)}
                  type="button"
                >
                  <span className="nav-icon">{item.icon}</span>
                  {item.label}
                  {item.id === 'observability' && <span className="nav-dot" />}
                </button>
              ))}
            </div>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="environment-card">
            <div className="environment-top">
              <span
                className="status-indicator"
                style={{
                  background:
                    connectionStatus === 'connected'
                      ? '#43c99d'
                      : connectionStatus === 'offline'
                        ? '#ed7777'
                        : '#d5a55e',
                }}
              />
              <strong>
                {connectionStatus === 'connected'
                  ? 'API connected'
                  : connectionStatus === 'offline'
                    ? 'API unavailable'
                    : 'Connecting to API'}
              </strong>
            </div>
            <span>NeuroRoute API</span>
            <span className="environment-url">localhost:8000</span>
          </div>

          <div className="profile">
            <div className="profile-avatar">NR</div>
            <div className="profile-info">
              <strong>Administrator</strong>
              <span>Developer account</span>
            </div>
            <span className="profile-menu">···</span>
          </div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumbs">
            <span>Workspace</span>
            <span className="breadcrumb-separator">/</span>
            <strong>{pageNames[activePage]}</strong>
          </div>

          <div className="topbar-actions">
            <div className="system-status">
              <span
                className="status-indicator"
                style={{
                  background:
                    connectionStatus === 'connected'
                      ? '#43c99d'
                      : connectionStatus === 'offline'
                        ? '#ed7777'
                        : '#d5a55e',
                }}
              />
              {connectionStatus === 'connected'
                ? 'API connected'
                : connectionStatus === 'offline'
                  ? 'API unavailable'
                  : 'Connecting...'}
            </div>

            <button
              className="icon-button"
              type="button"
              aria-label="Notifications"
            >
              ♧
            </button>
            <button className="help-button" type="button">Help ↗</button>
          </div>
        </header>

        <div className="page-container">
          {activePage === 'inference' ? (
            <InferencePage />
          ) : activePage === 'models' ? (
            <ModelRegistryPage />
          ) : activePage === 'documents' ? (
            <KnowledgeBasePage />
          ) : activePage === 'benchmarks' ? (
            <BenchmarkPage />
          ) : activePage === 'history' ? (
            <>
              <section className="welcome-section">
                <div>
                  <div className="eyebrow">NEUROROUTE INTELLIGENCE</div>
                  <h1>Execution History</h1>
                  <p>
                    Review inference requests stored in your NeuroRoute database.
                  </p>
                </div>

                <button
                  className="primary-button"
                  type="button"
                  onClick={() => openPage('inference')}
                >
                  <span>＋</span> New inference
                </button>
              </section>

              <section className="metrics-grid">
                <article className="metric-card">
                  <div className="metric-card-top">
                    <span>Records on this page</span>
                    <span className="metric-icon">▤</span>
                  </div>
                  <div className="metric-value">
                    {formatNumber(historyRecords.length)}
                  </div>
                  <div className="metric-footer">
                    <span className="metric-change">Page {historyPage + 1}</span>
                    <span>Latest database records</span>
                  </div>
                </article>

                <article className="metric-card">
                  <div className="metric-card-top">
                    <span>Successful</span>
                    <span className="metric-icon">✓</span>
                  </div>
                  <div className="metric-value">
                    {formatNumber(
                      historyRecords.filter((record) => record.success).length
                    )}
                  </div>
                  <div className="metric-footer">
                    <span>On this page</span>
                  </div>
                </article>

                <article className="metric-card">
                  <div className="metric-card-top">
                    <span>Failed</span>
                    <span className="metric-icon">!</span>
                  </div>
                  <div className="metric-value">
                    {formatNumber(
                      historyRecords.filter((record) => !record.success).length
                    )}
                  </div>
                  <div className="metric-footer">
                    <span>On this page</span>
                  </div>
                </article>

                <article className="metric-card">
                  <div className="metric-card-top">
                    <span>Fallbacks</span>
                    <span className="metric-icon">↪</span>
                  </div>
                  <div className="metric-value">
                    {formatNumber(
                      historyRecords.filter((record) => record.fallback_used).length
                    )}
                  </div>
                  <div className="metric-footer">
                    <span>On this page</span>
                  </div>
                </article>
              </section>

              <section className="panel activity-panel">
                <div className="panel-header">
                  <div>
                    <h2>Inference records</h2>
                    <p>
                      Page {historyPage + 1} · {PAGE_SIZE} records per page
                    </p>
                  </div>

                  <button
                    className="text-button"
                    type="button"
                    onClick={() => setHistoryRefreshKey((current) => current + 1)}
                  >
                    Refresh ↻
                  </button>
                </div>

                {historyError && (
                  <div
                    role="alert"
                    style={{
                      padding: '12px 15px',
                      color: '#f0a6ad',
                      fontSize: 12,
                    }}
                  >
                    {historyError}
                  </div>
                )}

                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>ID</th>
                        <th>PROMPT</th>
                        <th>MODEL</th>
                        <th>PROVIDER</th>
                        <th>CREATED</th>
                        <th>LATENCY</th>
                        <th>TOKENS</th>
                        <th>STATUS</th>
                      </tr>
                    </thead>

                    <tbody>
                      {historyLoading && historyRecords.length === 0 ? (
                        <tr>
                          <td colSpan="8" style={{ textAlign: 'center', padding: 28 }}>
                            Loading execution history...
                          </td>
                        </tr>
                      ) : historyRecords.length === 0 ? (
                        <tr>
                          <td colSpan="8" style={{ textAlign: 'center', padding: 28 }}>
                            No execution records found on this page.
                          </td>
                        </tr>
                      ) : (
                        historyRecords.map((record) => (
                          <tr key={record.id}>
                            <td>{record.id}</td>
                            <td className="activity-prompt" title={record.prompt}>
                              {record.prompt}
                            </td>
                            <td>
                              <span className="model-id">
                                {record.selected_model || 'Unknown'}
                              </span>
                            </td>
                            <td>
                              {providerNames[record.provider] || record.provider || '—'}
                            </td>
                            <td>
                              {record.created_at
                                ? new Date(record.created_at).toLocaleString()
                                : 'Unknown'}
                            </td>
                            <td>{formatDuration(record.execution_duration_ms)}</td>
                            <td>
                              {formatNumber(record.input_tokens)} /{' '}
                              {formatNumber(record.output_tokens)}
                            </td>
                            <td><StatusLabel record={record} /></td>
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                </div>

                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: 12,
                    padding: '18px 20px',
                    flexWrap: 'wrap',
                  }}
                >
                  <span style={{ color: '#858b9e', fontSize: 12 }}>
                    Showing {historyRecords.length} records · Page {historyPage + 1}
                  </span>

                  <div style={{ display: 'flex', gap: 10 }}>
                    <button
                      className="text-button"
                      type="button"
                      disabled={historyPage === 0 || historyLoading}
                      onClick={() => setHistoryPage((page) => Math.max(0, page - 1))}
                    >
                      ← Previous
                    </button>

                    <button
                      className="text-button"
                      type="button"
                      disabled={
                        historyRecords.length < PAGE_SIZE || historyLoading
                      }
                      onClick={() => setHistoryPage((page) => page + 1)}
                    >
                      Next →
                    </button>
                  </div>
                </div>
              </section>

              <div className="chart-note">
                History is loaded from the protected database API. The Next
                button is enabled when the current page contains 10 records.
              </div>
            </>
          ) : (
            <>
              <section className="welcome-section">
                <div>
                  <div className="eyebrow">NEUROROUTE WORKSPACE</div>
                  <h1>
                    {activePage === 'overview'
                      ? 'Good to see you.'
                      : pageNames[activePage]}
                  </h1>
                  <p>
                    {activePage === 'overview'
                      ? 'Here is what is happening across your AI infrastructure.'
                      : `Explore and manage your NeuroRoute ${pageNames[activePage].toLowerCase()} workspace.`}
                  </p>
                </div>

                <button
                  className="primary-button"
                  onClick={() => openPage('inference')}
                  type="button"
                >
                  <span>＋</span> New inference
                </button>
              </section>

              {activePage !== 'overview' && (
                <section className="panel" style={{ padding: 24 }}>
                  <h2>{pageNames[activePage]}</h2>
                  <p className="chart-note">
                    This workspace page is planned for a later implementation
                    step. The Overview, Inference, Model Registry, Knowledge
                    Base and Execution History pages are available now.
                  </p>
                </section>
              )}

              {apiError && (
                <div
                  role="alert"
                  style={{
                    marginBottom: 18,
                    padding: '12px 15px',
                    borderRadius: 8,
                    border: '1px solid #633d48',
                    background: '#291b24',
                    color: '#f0a6ad',
                    fontSize: 12,
                  }}
                >
                  {apiError} Metrics will refresh automatically when the API
                  becomes available.
                </div>
              )}

              {activePage === 'overview' && (
                <>
                  <section className="metrics-grid">
                    {metricCards.map((metric) => (
                      <article className="metric-card" key={metric.label}>
                        <div className="metric-card-top">
                          <span>{metric.label}</span>
                          <span className="metric-icon">{metric.icon}</span>
                        </div>
                        <div className="metric-value">{metric.value}</div>
                        <div className="metric-footer">
                          <span className="metric-change">{metric.change}</span>
                          <span>{metric.detail}</span>
                        </div>
                      </article>
                    ))}
                  </section>

                  <section className="content-grid">
                    <article className="panel performance-panel">
                      <div className="panel-header">
                        <div>
                          <h2>Inference performance</h2>
                          <p>Request volume over time</p>
                        </div>
                        <span className="live-label">
                          <i />
                          {metrics ? 'LIVE METRICS' : 'WAITING'}
                        </span>
                      </div>

                      <div className="chart-legend">
                        <span><i className="legend-dot requests" /> Requests</span>
                        <span><i className="legend-dot successful" /> Successful</span>
                      </div>

                      <div className="chart">
                        <div className="chart-y-labels">
                          <span>400</span>
                          <span>300</span>
                          <span>200</span>
                          <span>100</span>
                          <span>0</span>
                        </div>

                        <div className="chart-plot">
                          <div className="chart-grid-lines">
                            <i /><i /><i /><i /><i />
                          </div>

                          <svg
                            viewBox="0 0 700 210"
                            preserveAspectRatio="none"
                            role="img"
                            aria-label="Illustrative inference performance trend"
                          >
                            <defs>
                              <linearGradient
                                id="chartFill"
                                x1="0"
                                x2="0"
                                y1="0"
                                y2="1"
                              >
                                <stop offset="0%" stopColor="#7c6cf2" stopOpacity=".25" />
                                <stop offset="100%" stopColor="#7c6cf2" stopOpacity="0" />
                              </linearGradient>
                            </defs>

                            <path
                              d="M0 160 C40 145 55 130 100 140 S160 110 200 120 S260 80 300 105 S360 65 400 85 S460 55 500 70 S560 35 600 55 S660 25 700 35 L700 210 L0 210 Z"
                              fill="url(#chartFill)"
                            />
                            <path
                              d="M0 160 C40 145 55 130 100 140 S160 110 200 120 S260 80 300 105 S360 65 400 85 S460 55 500 70 S560 35 600 55 S660 25 700 35"
                              fill="none"
                              stroke="#8878ff"
                              strokeWidth="3"
                              vectorEffect="non-scaling-stroke"
                            />
                            <path
                              d="M0 178 C40 170 55 158 100 165 S160 140 200 150 S260 118 300 132 S360 100 400 115 S460 85 500 98 S560 70 600 84 S660 60 700 68"
                              fill="none"
                              stroke="#39b99a"
                              strokeWidth="2.5"
                              vectorEffect="non-scaling-stroke"
                            />
                          </svg>

                          <div className="chart-x-labels">
                            <span>Mon</span><span>Tue</span><span>Wed</span>
                            <span>Thu</span><span>Fri</span><span>Sat</span><span>Sun</span>
                          </div>
                        </div>
                      </div>

                      <div className="chart-note">
                        Historical chart visualization is illustrative;
                        time-series data is not yet available from the metrics API.
                      </div>
                    </article>

                    <article className="panel routing-panel">
                      <div className="panel-header">
                        <div>
                          <h2>Provider distribution</h2>
                          <p>Recorded requests by provider</p>
                        </div>
                        <span className="live-label"><i /> LIVE</span>
                      </div>

                      {providerEntries.length > 0 ? (
                        <div className="routing-legend" style={{ marginTop: 24 }}>
                          {providerEntries.map(([provider, data]) => (
                            <div key={provider}>
                              <span className="route-color balanced" />
                              <span>{providerNames[provider] || provider}</span>
                              <strong>
                                {formatNumber(data.total_requests)} requests
                              </strong>
                            </div>
                          ))}
                        </div>
                      ) : (
                        <div
                          style={{
                            minHeight: 175,
                            display: 'grid',
                            placeItems: 'center',
                            textAlign: 'center',
                            color: '#858b9e',
                            fontSize: 11,
                            padding: 20,
                          }}
                        >
                          No provider metrics recorded yet.
                          <br />
                          Run an inference to populate this section.
                        </div>
                      )}

                      <div className="chart-note">
                        Fallback requests: {formatNumber(metrics?.fallback_requests)}
                      </div>
                    </article>
                  </section>

                  <section className="panel models-panel">
                    <div className="panel-header">
                      <div>
                        <h2>Provider metrics</h2>
                        <p>Performance by inference provider</p>
                      </div>
                    </div>

                    <div className="model-list">
                      {providerEntries.length > 0 ? (
                        providerEntries.map(([provider, data]) => (
                          <div className="model-row" key={provider}>
                            <div className="model-symbol green">◈</div>
                            <div className="model-details">
                              <strong>{providerNames[provider] || provider}</strong>
                              <span>
                                {formatNumber(data.total_requests)} recorded requests
                              </span>
                            </div>
                            <span className="tier-badge balanced">
                              {formatPercentage(data.success_rate)} success
                            </span>
                            <span className="model-status green">
                              <i />
                              {formatDuration(data.average_execution_duration_ms)}
                            </span>
                          </div>
                        ))
                      ) : (
                        <div className="chart-note">
                          Provider metrics will appear after the first recorded inference.
                        </div>
                      )}
                    </div>
                  </section>

                  <section className="panel activity-panel">
                    <div className="panel-header">
                      <div>
                        <h2>Recent activity</h2>
                        <p>Latest inference executions from database history</p>
                      </div>
                      <button
                        className="text-button"
                        onClick={() => openPage('history')}
                        type="button"
                      >
                        View history →
                      </button>
                    </div>

                    {historyError && (
                      <div
                        role="alert"
                        style={{
                          padding: '12px 15px',
                          color: '#f0a6ad',
                          fontSize: 12,
                        }}
                      >
                        History unavailable: {historyError}
                      </div>
                    )}

                    <div className="table-wrap">
                      <table>
                        <thead>
                          <tr>
                            <th>REQUEST</th>
                            <th>MODEL</th>
                            <th>TIME</th>
                            <th>LATENCY</th>
                            <th>STATUS</th>
                          </tr>
                        </thead>
                        <tbody>
                          {historyRecords.length > 0 ? (
                            historyRecords.map((record) => (
                              <tr key={record.id}>
                                <td
                                  className="activity-prompt"
                                  title={record.prompt}
                                >
                                  {record.prompt}
                                </td>
                                <td>
                                  <span className="model-id">
                                    {record.selected_model || 'Unknown'}
                                  </span>
                                </td>
                                <td>{formatRelativeTime(record.created_at)}</td>
                                <td>{formatDuration(record.execution_duration_ms)}</td>
                                <td><StatusLabel record={record} /></td>
                              </tr>
                            ))
                          ) : (
                            <tr>
                              <td
                                colSpan="5"
                                style={{ textAlign: 'center', padding: 24 }}
                              >
                                {historyError
                                  ? 'Unable to load execution records.'
                                  : 'No inference history found.'}
                              </td>
                            </tr>
                          )}
                        </tbody>
                      </table>
                    </div>

                    <div className="table-note">
                      Showing {historyRecords.length} most recent database
                      records · Automatically refreshed every 15 seconds
                    </div>
                  </section>
                </>
              )}
            </>
          )}

          <footer className="page-footer">
            <span>
              NeuroRoute <span className="footer-separator">·</span>
              Adaptive AI Inference & Compute Orchestration
            </span>
            <span>
              {lastUpdated
                ? `Metrics updated ${lastUpdated.toLocaleTimeString()}`
                : 'Waiting for metrics'}
            </span>
          </footer>
        </div>
      </main>
    </div>
  )
}

export default App
