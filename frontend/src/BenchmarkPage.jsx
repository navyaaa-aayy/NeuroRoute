
import { useCallback, useEffect, useState } from 'react'
import {
  getBenchmarkHistory,
  getBenchmarkRun,
  getModels,
  runBenchmark,
} from './api.js'

const PAGE_SIZE = 10

const initialCase = {
  case_id: 'case-1',
  prompt: '',
  expected_answer: '',
  category: 'general',
  metadata: '{}',
}

const formatNumber = (value) =>
  Number(value ?? 0).toLocaleString()

const formatLatency = (value) =>
  `${Number(value ?? 0).toFixed(1)} ms`

const formatCost = (value) =>
  `$${Number(value ?? 0).toFixed(6)}`

const formatQuality = (value) =>
  value === null || value === undefined
    ? 'N/A'
    : `${(Number(value) * 100).toFixed(1)}%`

function StatCard({ label, value, detail }) {
  return (
    <article className="metric-card">
      <div className="metric-card-top">
        <span>{label}</span>
        <span className="metric-icon">◈</span>
      </div>
      <div className="metric-value">{value}</div>
      <div className="metric-footer">
        <span>{detail}</span>
      </div>
    </article>
  )
}

function BenchmarkPage() {
  const [models, setModels] = useState([])
  const [modelsLoading, setModelsLoading] = useState(true)
  const [modelsError, setModelsError] = useState('')

  const [selectedModels, setSelectedModels] = useState([])
  const [qualityLevel, setQualityLevel] = useState('balanced')
  const [cases, setCases] = useState([
    { ...initialCase },
  ])

  const [benchmarkResult, setBenchmarkResult] = useState(null)
  const [running, setRunning] = useState(false)
  const [runError, setRunError] = useState('')
  const [runSuccess, setRunSuccess] = useState('')

  const [history, setHistory] = useState([])
  const [historyLoading, setHistoryLoading] = useState(true)
  const [historyError, setHistoryError] = useState('')
  const [historyPage, setHistoryPage] = useState(0)
  const [selectedRun, setSelectedRun] = useState(null)
  const [detailLoading, setDetailLoading] = useState(false)

  const loadModels = useCallback(async () => {
    setModelsLoading(true)
    setModelsError('')

    try {
      const response = await getModels()
      const availableModels = (response.models ?? []).filter(
        (model) => model.is_available
      )

      setModels(response.models ?? [])
      setSelectedModels((current) => {
        const validSelections = current.filter((id) =>
          availableModels.some((model) => model.model_id === id)
        )

        if (validSelections.length > 0) {
          return validSelections
        }

        return availableModels.length > 0
          ? [availableModels[0].model_id]
          : []
      })
    } catch (error) {
      setModelsError(
        error?.message || 'Unable to load registered models.'
      )
    } finally {
      setModelsLoading(false)
    }
  }, [])

  const loadHistory = useCallback(async () => {
    setHistoryLoading(true)
    setHistoryError('')

    try {
      const response = await getBenchmarkHistory(
        PAGE_SIZE,
        historyPage * PAGE_SIZE
      )

      setHistory(response.runs ?? [])
    } catch (error) {
      setHistoryError(
        error?.message || 'Unable to load benchmark history.'
      )
    } finally {
      setHistoryLoading(false)
    }
  }, [historyPage])

  // Initial model loading. State updates happen after the API request resolves.
  useEffect(() => {
    let active = true

    async function fetchInitialModels() {
      try {
        const response = await getModels()

        if (!active) return

        const availableModels = (response.models ?? []).filter(
          (model) => model.is_available
        )

        setModels(response.models ?? [])
        setSelectedModels((current) => {
          const validSelections = current.filter((id) =>
            availableModels.some((model) => model.model_id === id)
          )

          if (validSelections.length > 0) {
            return validSelections
          }

          return availableModels.length > 0
            ? [availableModels[0].model_id]
            : []
        })
      } catch (error) {
        if (active) {
          setModelsError(
            error?.message || 'Unable to load registered models.'
          )
        }
      } finally {
        if (active) {
          setModelsLoading(false)
        }
      }
    }

    fetchInitialModels()

    return () => {
      active = false
    }
  }, [])

  // Load the selected history page.
  useEffect(() => {
    let active = true

    async function fetchHistory() {
      try {
        const response = await getBenchmarkHistory(
          PAGE_SIZE,
          historyPage * PAGE_SIZE
        )

        if (active) {
          setHistory(response.runs ?? [])
          setHistoryError('')
        }
      } catch (error) {
        if (active) {
          setHistoryError(
            error?.message || 'Unable to load benchmark history.'
          )
        }
      } finally {
        if (active) {
          setHistoryLoading(false)
        }
      }
    }

    fetchHistory()

    return () => {
      active = false
    }
  }, [historyPage])

  const updateCase = (index, field, value) => {
    setCases((current) =>
      current.map((item, itemIndex) =>
        itemIndex === index
          ? { ...item, [field]: value }
          : item
      )
    )
  }

  const addCase = () => {
    if (cases.length >= 20) return

    setCases((current) => [
      ...current,
      {
        ...initialCase,
        case_id: `case-${current.length + 1}`,
      },
    ])
  }

  const removeCase = (index) => {
    if (cases.length <= 1) return

    setCases((current) =>
      current.filter((_, itemIndex) => itemIndex !== index)
    )
  }

  const toggleModel = (modelId) => {
    setSelectedModels((current) =>
      current.includes(modelId)
        ? current.filter((id) => id !== modelId)
        : current.length < 4
          ? [...current, modelId]
          : current
    )
  }

  const handleRunBenchmark = async (event) => {
    event.preventDefault()

    setRunError('')
    setRunSuccess('')
    setBenchmarkResult(null)
    setSelectedRun(null)

    if (selectedModels.length === 0) {
      setRunError('Select at least one available model.')
      return
    }

    if (cases.length === 0 || cases.length > 20) {
      setRunError('Provide between 1 and 20 benchmark cases.')
      return
    }

    const caseIds = cases.map((item) => item.case_id.trim())

    if (caseIds.some((id) => !id)) {
      setRunError('Every benchmark case needs a case ID.')
      return
    }

    if (new Set(caseIds).size !== caseIds.length) {
      setRunError('Benchmark case IDs must be unique.')
      return
    }

    const preparedCases = []

    for (let index = 0; index < cases.length; index += 1) {
      const item = cases[index]

      if (!item.prompt.trim()) {
        setRunError(
          `Enter a prompt for ${item.case_id || `case ${index + 1}`}.`
        )
        return
      }

      let metadata

      try {
        metadata = JSON.parse(item.metadata || '{}')
      } catch {
        setRunError(
          `Metadata for ${item.case_id} must contain valid JSON.`
        )
        return
      }

      if (
        metadata === null ||
        Array.isArray(metadata) ||
        typeof metadata !== 'object'
      ) {
        setRunError(
          `Metadata for ${item.case_id} must be a JSON object.`
        )
        return
      }

      preparedCases.push({
        case_id: item.case_id.trim(),
        prompt: item.prompt.trim(),
        expected_answer: item.expected_answer.trim() || null,
        category: item.category.trim() || 'general',
        metadata,
      })
    }

    if (preparedCases.length * selectedModels.length > 100) {
      setRunError(
        'A benchmark request cannot exceed 100 executions.'
      )
      return
    }

    setRunning(true)

    try {
      const response = await runBenchmark({
        cases: preparedCases,
        model_ids: selectedModels,
        quality_level: qualityLevel,
      })

      setBenchmarkResult(response)
      setRunSuccess(
        response.history_persisted
          ? `Benchmark completed and saved as run #${response.benchmark_run_id}.`
          : 'Benchmark completed, but its history could not be saved.'
      )

      setHistoryPage(0)

      const historyResponse = await getBenchmarkHistory(
        PAGE_SIZE,
        0
      )

      setHistory(historyResponse.runs ?? [])
      setHistoryError('')
    } catch (error) {
      setRunError(
        error?.message || 'Benchmark execution failed.'
      )
    } finally {
      setRunning(false)
      setHistoryLoading(false)
    }
  }

  const openBenchmarkRun = async (runId) => {
    setSelectedRun(null)
    setDetailLoading(true)
    setHistoryError('')

    try {
      const response = await getBenchmarkRun(runId)
      setSelectedRun(response)
    } catch (error) {
      setHistoryError(
        error?.message || 'Unable to retrieve benchmark details.'
      )
    } finally {
      setDetailLoading(false)
    }
  }

  const availableModels = models.filter(
    (model) => model.is_available
  )

  const summary = benchmarkResult?.summary
  const resultRows = benchmarkResult?.results ?? []

  return (
    <div>
      <section className="welcome-section">
        <div>
          <div className="eyebrow">NEUROROUTE INTELLIGENCE</div>
          <h1>Benchmark Dashboard</h1>
          <p>
            Compare model performance, latency, throughput, cost,
            and answer quality.
          </p>
        </div>

        <button
          className="primary-button"
          type="button"
          onClick={() => {
            loadModels()
            loadHistory()
          }}
          disabled={modelsLoading || historyLoading || running}
        >
          Refresh ↻
        </button>
      </section>

      <section className="metrics-grid">
        <StatCard
          label="Available models"
          value={modelsLoading ? '—' : formatNumber(availableModels.length)}
          detail="Ready for benchmarking"
        />
        <StatCard
          label="Selected models"
          value={formatNumber(selectedModels.length)}
          detail="Maximum 4 models"
        />
        <StatCard
          label="Benchmark cases"
          value={formatNumber(cases.length)}
          detail="Maximum 20 cases"
        />
        <StatCard
          label="Saved benchmark runs"
          value={historyLoading ? '—' : formatNumber(history.length)}
          detail="Runs on this page"
        />
      </section>

      <section className="panel" style={{ marginBottom: 22 }}>
        <div className="panel-header">
          <div>
            <h2>Model selection</h2>
            <p>Select the available models to compare.</p>
          </div>
          <span className="live-label">
            <i />
            MODEL REGISTRY
          </span>
        </div>

        {modelsError && (
          <div role="alert" className="chart-note">
            {modelsError}
          </div>
        )}

        {modelsLoading ? (
          <div className="chart-note">Loading registered models...</div>
        ) : models.length === 0 ? (
          <div className="chart-note">No registered models found.</div>
        ) : (
          <div className="model-list">
            {models.map((model) => {
              const available = model.is_available
              const checked = selectedModels.includes(model.model_id)

              return (
                <label
                  key={model.model_id}
                  className="model-row"
                  style={{
                    opacity: available ? 1 : 0.5,
                    cursor: available ? 'pointer' : 'not-allowed',
                  }}
                >
                  <input
                    type="checkbox"
                    checked={checked}
                    disabled={!available || running}
                    onChange={() => toggleModel(model.model_id)}
                  />

                  <div className="model-details">
                    <strong>{model.display_name}</strong>
                    <span>
                      {model.model_id} · {model.provider}
                    </span>
                  </div>

                  <span className="tier-badge balanced">
                    {available ? 'Available' : 'Unavailable'}
                  </span>
                </label>
              )
            })}
          </div>
        )}

        <div className="chart-note">
          Selected models: {selectedModels.length} / 4
        </div>
      </section>

      <section className="panel" style={{ marginBottom: 22 }}>
        <div className="panel-header">
          <div>
            <h2>Benchmark configuration</h2>
            <p>
              Configure test prompts and optional reference answers.
            </p>
          </div>
        </div>

        <form onSubmit={handleRunBenchmark}>
          <div
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              alignItems: 'center',
              gap: 12,
              marginBottom: 20,
            }}
          >
            <label className="model-details">
              <strong>Quality level</strong>
              <select
                value={qualityLevel}
                onChange={(event) => setQualityLevel(event.target.value)}
                disabled={running}
                style={{
                  display: 'block',
                  marginTop: 8,
                  padding: 10,
                  borderRadius: 7,
                  background: '#171a27',
                  color: '#e5e7ef',
                  border: '1px solid #34394c',
                }}
              >
                <option value="economy">Economy</option>
                <option value="balanced">Balanced</option>
                <option value="premium">Premium</option>
              </select>
            </label>

            <div style={{ marginLeft: 'auto' }}>
              <button
                className="text-button"
                type="button"
                onClick={addCase}
                disabled={cases.length >= 20 || running}
              >
                ＋ Add test case
              </button>
            </div>
          </div>

          {cases.map((item, index) => (
            <article
              key={index}
              style={{
                border: '1px solid #303548',
                borderRadius: 10,
                padding: 16,
                marginBottom: 16,
                background: '#171a27',
              }}
            >
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 12,
                  marginBottom: 14,
                }}
              >
                <strong>Test case {index + 1}</strong>
                <button
                  className="text-button"
                  type="button"
                  onClick={() => removeCase(index)}
                  disabled={cases.length <= 1 || running}
                >
                  Remove
                </button>
              </div>

              <div className="form-grid">
                <label className="form-field">
                  <span>Case ID</span>
                  <input
                    value={item.case_id}
                    onChange={(event) =>
                      updateCase(index, 'case_id', event.target.value)
                    }
                    maxLength={128}
                    required
                    disabled={running}
                    placeholder="case-1"
                  />
                </label>

                <label className="form-field">
                  <span>Category</span>
                  <input
                    value={item.category}
                    onChange={(event) =>
                      updateCase(index, 'category', event.target.value)
                    }
                    maxLength={100}
                    required
                    disabled={running}
                    placeholder="general"
                  />
                </label>
              </div>

              <label
                className="form-field"
                style={{ display: 'block', marginTop: 14 }}
              >
                <span>Prompt</span>
                <textarea
                  value={item.prompt}
                  onChange={(event) =>
                    updateCase(index, 'prompt', event.target.value)
                  }
                  maxLength={20000}
                  rows={4}
                  required
                  disabled={running}
                  placeholder="Enter the benchmark prompt..."
                />
              </label>

              <label
                className="form-field"
                style={{ display: 'block', marginTop: 14 }}
              >
                <span>Expected answer (optional)</span>
                <textarea
                  value={item.expected_answer}
                  onChange={(event) =>
                    updateCase(index, 'expected_answer', event.target.value)
                  }
                  maxLength={20000}
                  rows={3}
                  disabled={running}
                  placeholder="Provide a reference answer to calculate a relevance score..."
                />
              </label>

              <label
                className="form-field"
                style={{ display: 'block', marginTop: 14 }}
              >
                <span>Metadata (JSON object)</span>
                <textarea
                  value={item.metadata}
                  onChange={(event) =>
                    updateCase(index, 'metadata', event.target.value)
                  }
                  rows={2}
                  disabled={running}
                  placeholder='{"topic":"reasoning"}'
                />
              </label>
            </article>
          ))}

          {runError && (
            <div
              role="alert"
              style={{
                color: '#f0a6ad',
                background: '#291b24',
                padding: 12,
                borderRadius: 8,
                marginBottom: 14,
              }}
            >
              {runError}
            </div>
          )}

          {runSuccess && (
            <div
              role="status"
              style={{
                color: '#72d8b6',
                background: '#172b29',
                padding: 12,
                borderRadius: 8,
                marginBottom: 14,
              }}
            >
              {runSuccess}
            </div>
          )}

          <button
            className="primary-button"
            type="submit"
            disabled={
              running ||
              modelsLoading ||
              selectedModels.length === 0
            }
          >
            {running ? 'Running benchmark...' : '▶ Run Benchmark'}
          </button>

          <p className="chart-note">
            Maximum 100 model executions per request. Benchmark
            runs are processed sequentially by the backend.
          </p>
        </form>
      </section>

      {summary && (
        <>
          <section className="welcome-section">
            <div>
              <div className="eyebrow">LATEST EXECUTION</div>
              <h1>Benchmark Results</h1>
              <p>
                Run #{benchmarkResult.benchmark_run_id ?? 'Not persisted'}
              </p>
            </div>
          </section>

          <section className="metrics-grid">
            <StatCard
              label="Total executions"
              value={formatNumber(summary.total_cases)}
              detail="Model and case combinations"
            />
            <StatCard
              label="Successful"
              value={formatNumber(summary.successful_cases)}
              detail={`${formatNumber(summary.failed_cases)} failed`}
            />
            <StatCard
              label="Average latency"
              value={formatLatency(summary.average_latency_ms)}
              detail="Across all executions"
            />
            <StatCard
              label="Throughput"
              value={`${Number(summary.total_tokens_per_second ?? 0).toFixed(2)} tok/s`}
              detail={`Cost ${formatCost(summary.total_estimated_cost_usd)}`}
            />
          </section>

          <section className="panel" style={{ marginBottom: 22 }}>
            <div className="panel-header">
              <div>
                <h2>Execution results</h2>
                <p>
                  Quality score: {formatQuality(summary.average_quality_score)}
                </p>
              </div>
            </div>

            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>CASE</th>
                    <th>MODEL</th>
                    <th>PROVIDER</th>
                    <th>STATUS</th>
                    <th>LATENCY</th>
                    <th>TOKENS</th>
                    <th>THROUGHPUT</th>
                    <th>COST</th>
                    <th>QUALITY</th>
                  </tr>
                </thead>
                <tbody>
                  {resultRows.map((result, index) => (
                    <tr key={`${result.case_id}-${result.model_id}-${index}`}>
                      <td>{result.case_id}</td>
                      <td>{result.model_id}</td>
                      <td>{result.provider}</td>
                      <td>
                        <span
                          className="success-status"
                          style={{
                            color: result.success ? '#43c99d' : '#ed7777',
                          }}
                        >
                          <i
                            style={{
                              background: result.success ? '#43c99d' : '#ed7777',
                            }}
                          />
                          {result.success ? 'Success' : 'Failed'}
                        </span>
                      </td>
                      <td>{formatLatency(result.execution_duration_ms)}</td>
                      <td>
                        {formatNumber(result.input_tokens)} /{' '}
                        {formatNumber(result.output_tokens)}
                      </td>
                      <td>
                        {Number(result.tokens_per_second ?? 0).toFixed(2)}
                      </td>
                      <td>{formatCost(result.estimated_cost_usd)}</td>
                      <td>{formatQuality(result.quality_score)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}

      <section className="panel" style={{ marginBottom: 22 }}>
        <div className="panel-header">
          <div>
            <h2>Benchmark history</h2>
            <p>Previously executed and persisted benchmark runs.</p>
          </div>
          <button
            className="text-button"
            type="button"
            onClick={loadHistory}
            disabled={historyLoading}
          >
            Refresh ↻
          </button>
        </div>

        {historyError && (
          <div role="alert" className="chart-note">
            {historyError}
          </div>
        )}

        {historyLoading ? (
          <div className="chart-note">Loading benchmark history...</div>
        ) : history.length === 0 ? (
          <div className="chart-note">
            No saved benchmark runs found.
          </div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>RUN ID</th>
                  <th>STATUS</th>
                  <th>QUALITY LEVEL</th>
                  <th>EXECUTIONS</th>
                  <th>SUCCESSFUL</th>
                  <th>FAILED</th>
                  <th>AVG LATENCY</th>
                  <th>COST</th>
                  <th>QUALITY</th>
                  <th>CREATED</th>
                  <th>ACTION</th>
                </tr>
              </thead>
              <tbody>
                {history.map((run) => (
                  <tr key={run.id}>
                    <td>#{run.id}</td>
                    <td>{run.status}</td>
                    <td>{run.quality_level}</td>
                    <td>{formatNumber(run.total_cases)}</td>
                    <td>{formatNumber(run.successful_cases)}</td>
                    <td>{formatNumber(run.failed_cases)}</td>
                    <td>{formatLatency(run.average_latency_ms)}</td>
                    <td>{formatCost(run.total_estimated_cost_usd)}</td>
                    <td>{formatQuality(run.average_quality_score)}</td>
                    <td>
                      {run.created_at
                        ? new Date(run.created_at).toLocaleString()
                        : 'Unknown'}
                    </td>
                    <td>
                      <button
                        className="text-button"
                        type="button"
                        onClick={() => openBenchmarkRun(run.id)}
                        disabled={detailLoading}
                      >
                        View
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            padding: '16px 20px',
            gap: 12,
          }}
        >
          <span className="chart-note">
            Page {historyPage + 1} · {history.length} runs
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
              disabled={history.length < PAGE_SIZE || historyLoading}
              onClick={() => setHistoryPage((page) => page + 1)}
            >
              Next →
            </button>
          </div>
        </div>
      </section>

      {detailLoading && (
        <section className="panel" style={{ padding: 20 }}>
          Loading benchmark details...
        </section>
      )}

      {selectedRun && (
        <section className="panel" style={{ marginBottom: 22 }}>
          <div className="panel-header">
            <div>
              <h2>Benchmark run #{selectedRun.id}</h2>
              <p>
                {selectedRun.quality_level} · {selectedRun.status}
              </p>
            </div>
            <button
              className="text-button"
              type="button"
              onClick={() => setSelectedRun(null)}
            >
              Close ×
            </button>
          </div>

          <div className="metrics-grid">
            <StatCard
              label="Executions"
              value={formatNumber(selectedRun.total_cases)}
              detail="Total"
            />
            <StatCard
              label="Successful"
              value={formatNumber(selectedRun.successful_cases)}
              detail="Completed executions"
            />
            <StatCard
              label="Failed"
              value={formatNumber(selectedRun.failed_cases)}
              detail="Failed executions"
            />
            <StatCard
              label="Average quality"
              value={formatQuality(selectedRun.average_quality_score)}
              detail="Reference-answer relevance"
            />
          </div>

          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>CASE</th>
                  <th>MODEL</th>
                  <th>PROVIDER</th>
                  <th>STATUS</th>
                  <th>LATENCY</th>
                  <th>TOKENS</th>
                  <th>COST</th>
                  <th>QUALITY</th>
                </tr>
              </thead>
              <tbody>
                {(selectedRun.results ?? []).map((result) => (
                  <tr key={result.id}>
                    <td>{result.case_id}</td>
                    <td>{result.model_id}</td>
                    <td>{result.provider}</td>
                    <td>{result.success ? 'Success' : 'Failed'}</td>
                    <td>{formatLatency(result.execution_duration_ms)}</td>
                    <td>
                      {formatNumber(result.input_tokens)} /{' '}
                      {formatNumber(result.output_tokens)}
                    </td>
                    <td>{formatCost(result.estimated_cost_usd)}</td>
                    <td>{formatQuality(result.quality_score)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  )
}

export default BenchmarkPage
