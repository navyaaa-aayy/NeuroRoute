
import { useState } from 'react'
import { runInference } from './api.js'

const initialForm = {
  prompt: '',
  task_type: 'general',
  quality_level: 'balanced',
  max_latency_ms: 10000,
  max_cost_usd: 0.05,
  use_retrieval: false,
  require_verification: true,
}

const panelStyle = {
  background: '#171a28',
  border: '1px solid #292d40',
  borderRadius: 12,
  padding: 22,
  marginBottom: 20,
}

const labelStyle = {
  display: 'block',
  color: '#aeb3c5',
  fontSize: 12,
  marginBottom: 8,
}

const inputStyle = {
  width: '100%',
  boxSizing: 'border-box',
  background: '#101321',
  color: '#edf0fa',
  border: '1px solid #34394e',
  borderRadius: 7,
  padding: '11px 12px',
  fontSize: 13,
  outline: 'none',
}

const detailStyle = {
  color: '#9299ad',
  fontSize: 12,
}

function Detail({ label, value }) {
  return (
    <div style={{ minWidth: 0 }}>
      <div style={detailStyle}>{label}</div>
      <strong
        style={{
          display: 'block',
          color: '#edf0fa',
          fontSize: 14,
          marginTop: 6,
          overflowWrap: 'anywhere',
        }}
      >
        {value ?? '—'}
      </strong>
    </div>
  )
}

function InferencePage() {
  const [form, setForm] = useState(initialForm)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  const updateField = (field, value) => {
    setForm((current) => ({
      ...current,
      [field]: value,
    }))
  }

  const handleSubmit = async (event) => {
    event.preventDefault()

    if (!form.prompt.trim()) {
      setError('Please enter a prompt before running inference.')
      return
    }

    setLoading(true)
    setError('')
    setResult(null)

    const inferenceRequest = {
      prompt: form.prompt.trim(),
      task_type: form.task_type,
      quality_level: form.quality_level,
      max_latency_ms: Number(form.max_latency_ms),
      max_cost_usd: Number(form.max_cost_usd),
      use_retrieval: form.use_retrieval,
      require_verification: form.require_verification,
    }

    // Temporary diagnostic logging to verify the submitted RAG setting.
    console.log('NeuroRoute inference request:', inferenceRequest)
    console.log('RAG enabled:', inferenceRequest.use_retrieval)

    try {
      const response = await runInference(inferenceRequest)
      setResult(response)

      console.log('NeuroRoute inference response:', response)
      console.log('Retrieval result:', response.retrieval)
    } catch (requestError) {
      setError(
        requestError?.message || 'Inference failed. Please try again.'
      )
    } finally {
      setLoading(false)
    }
  }

  const routing = result?.routing
  const execution = result?.execution
  const retrieval = result?.retrieval
  const complexity = result?.complexity

  return (
    <>
      <section className="welcome-section">
        <div>
          <div className="eyebrow">NEUROROUTE INTELLIGENCE</div>
          <h1>Inference</h1>
          <p>
            Submit a prompt and let NeuroRoute select and execute an AI model.
          </p>
        </div>
      </section>

      <section style={panelStyle}>
        <div style={{ marginBottom: 20 }}>
          <h2 style={{ margin: '0 0 7px', color: '#edf0fa', fontSize: 17 }}>
            Configure inference
          </h2>
          <p style={{ ...detailStyle, margin: 0 }}>
            Set your prompt, routing preferences and execution constraints.
          </p>
        </div>

        <form onSubmit={handleSubmit}>
          <div style={{ marginBottom: 20 }}>
            <label htmlFor="inference-prompt" style={labelStyle}>
              Prompt
            </label>

            <textarea
              id="inference-prompt"
              value={form.prompt}
              onChange={(event) => updateField('prompt', event.target.value)}
              placeholder="Enter the question or task you want NeuroRoute to process..."
              maxLength={20000}
              required
              rows={6}
              style={{
                ...inputStyle,
                resize: 'vertical',
                lineHeight: 1.6,
              }}
            />

            <div
              style={{
                ...detailStyle,
                textAlign: 'right',
                marginTop: 5,
              }}
            >
              {form.prompt.length.toLocaleString()} / 20,000 characters
            </div>
          </div>

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))',
              gap: 18,
              marginBottom: 20,
            }}
          >
            <div>
              <label htmlFor="inference-task" style={labelStyle}>
                Task type
              </label>

              <select
                id="inference-task"
                value={form.task_type}
                onChange={(event) =>
                  updateField('task_type', event.target.value)
                }
                style={inputStyle}
              >
                <option value="general">General</option>
                <option value="reasoning">Reasoning</option>
                <option value="coding">Coding</option>
                <option value="knowledge">Knowledge</option>
                <option value="summarization">Summarization</option>
              </select>
            </div>

            <div>
              <label htmlFor="inference-quality" style={labelStyle}>
                Quality level
              </label>

              <select
                id="inference-quality"
                value={form.quality_level}
                onChange={(event) =>
                  updateField('quality_level', event.target.value)
                }
                style={inputStyle}
              >
                <option value="economy">Economy</option>
                <option value="balanced">Balanced</option>
                <option value="premium">Premium</option>
              </select>
            </div>

            <div>
              <label htmlFor="inference-latency" style={labelStyle}>
                Maximum latency (ms)
              </label>

              <input
                id="inference-latency"
                type="number"
                min="100"
                max="120000"
                step="100"
                required
                value={form.max_latency_ms}
                onChange={(event) =>
                  updateField('max_latency_ms', event.target.value)
                }
                style={inputStyle}
              />
            </div>

            <div>
              <label htmlFor="inference-cost" style={labelStyle}>
                Maximum cost (USD)
              </label>

              <input
                id="inference-cost"
                type="number"
                min="0.000001"
                max="10"
                step="any"
                required
                value={form.max_cost_usd}
                onChange={(event) =>
                  updateField('max_cost_usd', event.target.value)
                }
                style={inputStyle}
              />
            </div>
          </div>

          <div
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              gap: 24,
              marginBottom: 22,
            }}
          >
            <label
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 9,
                color: '#c6cada',
                fontSize: 13,
                cursor: 'pointer',
              }}
            >
              <input
                type="checkbox"
                checked={form.use_retrieval}
                onChange={(event) =>
                  updateField('use_retrieval', event.target.checked)
                }
              />
              Use knowledge retrieval (RAG)
            </label>

            <label
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 9,
                color: '#c6cada',
                fontSize: 13,
                cursor: 'pointer',
              }}
            >
              <input
                type="checkbox"
                checked={form.require_verification}
                onChange={(event) =>
                  updateField('require_verification', event.target.checked)
                }
              />
              Require verification
            </label>
          </div>

          {error && (
            <div
              role="alert"
              style={{
                background: '#291b24',
                border: '1px solid #633d48',
                borderRadius: 7,
                color: '#f0a6ad',
                padding: 12,
                fontSize: 12,
                marginBottom: 16,
              }}
            >
              {error}
            </div>
          )}

          <button
            className="primary-button"
            type="submit"
            disabled={loading || !form.prompt.trim()}
          >
            {loading ? 'Running inference...' : '▶ Run inference'}
          </button>
        </form>
      </section>

      {loading && (
        <section style={panelStyle} aria-live="polite">
          <p style={{ color: '#c6cada', margin: 0 }}>
            NeuroRoute is analyzing your prompt, selecting a model and
            executing inference. This may take a little while.
          </p>
        </section>
      )}

      {result && (
        <>
          <section style={panelStyle}>
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                flexWrap: 'wrap',
                gap: 12,
                marginBottom: 16,
              }}
            >
              <div>
                <h2 style={{ color: '#edf0fa', fontSize: 17, margin: 0 }}>
                  Generated response
                </h2>

                <p style={{ ...detailStyle, marginTop: 6 }}>
                  Request ID: {result.request_id}
                </p>
              </div>

              <span style={{ color: '#43c99d', fontSize: 12 }}>
                ● {result.status}
              </span>
            </div>

            <div
              style={{
                color: '#dce0ee',
                fontSize: 13,
                lineHeight: 1.8,
                whiteSpace: 'pre-wrap',
                overflowWrap: 'anywhere',
              }}
            >
              {result.answer}
            </div>
          </section>

          <section style={panelStyle}>
            <h2 style={{ color: '#edf0fa', fontSize: 17, marginTop: 0 }}>
              Routing details
            </h2>

            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fit, minmax(145px, 1fr))',
                gap: 20,
              }}
            >
              <Detail label="Selected model" value={routing?.selected_model} />
              <Detail label="Provider" value={routing?.provider} />
              <Detail label="Strategy" value={routing?.strategy} />
              <Detail label="Complexity" value={complexity?.level} />

              <Detail
                label="Complexity score"
                value={complexity?.score?.toFixed?.(3) ?? complexity?.score}
              />

              <Detail
                label="Estimated cost"
                value={
                  routing?.estimated_cost_usd != null
                    ? `$${Number(routing.estimated_cost_usd).toFixed(6)}`
                    : '—'
                }
              />
            </div>

            {routing?.reason && (
              <p style={{ ...detailStyle, marginTop: 20, lineHeight: 1.6 }}>
                <strong style={{ color: '#c6cada' }}>
                  Routing reason:{' '}
                </strong>
                {routing.reason}
              </p>
            )}
          </section>

          <section style={panelStyle}>
            <h2 style={{ color: '#edf0fa', fontSize: 17, marginTop: 0 }}>
              Execution metrics
            </h2>

            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fit, minmax(145px, 1fr))',
                gap: 20,
              }}
            >
              <Detail label="Runtime model" value={execution?.runtime_model} />

              <Detail
                label="Latency"
                value={
                  execution?.latency_ms != null
                    ? `${Number(execution.latency_ms).toFixed(1)} ms`
                    : '—'
                }
              />

              <Detail label="Input tokens" value={execution?.input_tokens} />
              <Detail label="Output tokens" value={execution?.output_tokens} />
              <Detail label="Total tokens" value={execution?.total_tokens} />
              <Detail label="Attempts" value={execution?.attempts} />

              <Detail
                label="Fallback used"
                value={execution?.fallback_used ? 'Yes' : 'No'}
              />

              <Detail
                label="Retrieval requested"
                value={retrieval?.requested ? 'Yes' : 'No'}
              />

              <Detail label="Retrieval used" value={retrieval?.used ? 'Yes' : 'No'} />
              <Detail label="Retrieval status" value={retrieval?.status} />
            </div>

            {retrieval?.requested && (
              <p style={{ ...detailStyle, marginTop: 18 }}>
                Relevant documents: {retrieval.relevant_documents ?? 0}
                {' · '}
                Retrieval quality: {retrieval.quality_score ?? 0}
              </p>
            )}
          </section>
        </>
      )}
    </>
  )
}

export default InferencePage
