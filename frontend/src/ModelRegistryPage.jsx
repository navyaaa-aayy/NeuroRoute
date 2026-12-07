
import { useEffect, useState } from 'react'
import { getModels } from './api.js'

const panelStyle = {
  background: '#171a28',
  border: '1px solid #292d40',
  borderRadius: 12,
  padding: 22,
  marginBottom: 20,
}

const labelStyle = {
  display: 'block',
  color: '#9299ad',
  fontSize: 11,
  marginBottom: 8,
}

const selectStyle = {
  width: '100%',
  boxSizing: 'border-box',
  background: '#101321',
  color: '#edf0fa',
  border: '1px solid #34394e',
  borderRadius: 7,
  padding: '10px 12px',
  fontSize: 12,
}

const formatNumber = (value) =>
  Number(value ?? 0).toLocaleString()

const formatCost = (value) =>
  `$${Number(value ?? 0).toFixed(6)}`

const formatQuality = (value) =>
  `${(Number(value ?? 0) * 100).toFixed(0)}%`

function SummaryCard({ label, value, detail, icon }) {
  return (
    <article className="metric-card">
      <div className="metric-card-top">
        <span>{label}</span>
        <span className="metric-icon">{icon}</span>
      </div>

      <div className="metric-value">{value}</div>

      <div className="metric-footer">
        <span>{detail}</span>
      </div>
    </article>
  )
}

function AvailabilityLabel({ available }) {
  const color = available ? '#43c99d' : '#ed7777'

  return (
    <span
      style={{
        display: 'inline-flex',
        alignItems: 'center',
        gap: 7,
        color,
        fontSize: 11,
        fontWeight: 600,
        whiteSpace: 'nowrap',
      }}
    >
      <span
        style={{
          width: 7,
          height: 7,
          borderRadius: '50%',
          background: color,
          flexShrink: 0,
        }}
      />
      {available ? 'Available' : 'Unavailable'}
    </span>
  )
}

function CapabilityBadges({ capabilities = [] }) {
  return (
    <div
      style={{
        display: 'flex',
        flexWrap: 'wrap',
        alignItems: 'center',
        gap: 8,
        rowGap: 8,
        marginTop: 16,
      }}
    >
      {capabilities.length > 0 ? (
        capabilities.map((item) => (
          <span
            key={item}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              padding: '6px 10px',
              background: '#252944',
              border: '1px solid #39375e',
              color: '#c4bbff',
              borderRadius: 6,
              fontSize: 10,
              lineHeight: 1.4,
              fontWeight: 500,
              whiteSpace: 'nowrap',
            }}
          >
            {item}
          </span>
        ))
      ) : (
        <span style={{ color: '#858b9e', fontSize: 11 }}>
          No capabilities listed
        </span>
      )}
    </div>
  )
}

function ModelRegistryPage() {
  const [models, setModels] = useState([])
  const [summary, setSummary] = useState({
    total_models: 0,
    available_models: 0,
    unavailable_models: 0,
  })

  const [provider, setProvider] = useState('all')
  const [availability, setAvailability] = useState('all')
  const [capability, setCapability] = useState('all')

  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [refreshKey, setRefreshKey] = useState(0)

  useEffect(() => {
    let active = true

    async function loadModels() {
      setLoading(true)
      setError('')

      const filters = {}

      if (provider !== 'all') {
        filters.provider = provider
      }

      if (availability !== 'all') {
        filters.available = availability === 'true'
      }

      if (capability !== 'all') {
        filters.capability = capability
      }

      try {
        const response = await getModels(filters)

        if (!active) return

        setModels(response.models ?? [])
        setSummary({
          total_models: response.total_models ?? 0,
          available_models: response.available_models ?? 0,
          unavailable_models: response.unavailable_models ?? 0,
        })
      } catch (requestError) {
        if (!active) return

        setError(
          requestError?.message || 'Unable to load the model registry.'
        )
      } finally {
        if (active) {
          setLoading(false)
        }
      }
    }

    loadModels()

    return () => {
      active = false
    }
  }, [provider, availability, capability, refreshKey])

  const resetFilters = () => {
    setProvider('all')
    setAvailability('all')
    setCapability('all')
  }

  return (
    <>
      <section className="welcome-section">
        <div>
          <div className="eyebrow">NEUROROUTE INTELLIGENCE</div>
          <h1>Model Registry</h1>
          <p>
            Explore registered AI models, provider availability,
            capabilities and execution characteristics.
          </p>
        </div>

        <button
          className="primary-button"
          type="button"
          onClick={() => setRefreshKey((current) => current + 1)}
          disabled={loading}
        >
          ↻ Refresh models
        </button>
      </section>

      <section className="metrics-grid">
        <SummaryCard
          label="Registered models"
          value={formatNumber(summary.total_models)}
          detail="Models in registry"
          icon="◈"
        />

        <SummaryCard
          label="Available models"
          value={formatNumber(summary.available_models)}
          detail="Ready for routing"
          icon="✓"
        />

        <SummaryCard
          label="Unavailable models"
          value={formatNumber(summary.unavailable_models)}
          detail="Not currently eligible"
          icon="!"
        />

        <SummaryCard
          label="Providers"
          value={formatNumber(
            new Set(models.map((model) => model.provider)).size
          )}
          detail="Providers in current results"
          icon="◇"
        />
      </section>

      <section style={panelStyle}>
        <div style={{ marginBottom: 20 }}>
          <h2 style={{ color: '#edf0fa', fontSize: 17, margin: '0 0 7px' }}>
            Filter models
          </h2>

          <p style={{ color: '#9299ad', fontSize: 12, margin: 0 }}>
            Narrow the registry by provider, availability or supported task.
          </p>
        </div>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))',
            gap: 16,
          }}
        >
          <div>
            <label htmlFor="model-provider" style={labelStyle}>
              Provider
            </label>

            <select
              id="model-provider"
              value={provider}
              onChange={(event) => setProvider(event.target.value)}
              style={selectStyle}
            >
              <option value="all">All providers</option>
              <option value="ollama">Ollama</option>
              <option value="openai">OpenAI</option>
              <option value="anthropic">Anthropic</option>
            </select>
          </div>

          <div>
            <label htmlFor="model-availability" style={labelStyle}>
              Availability
            </label>

            <select
              id="model-availability"
              value={availability}
              onChange={(event) => setAvailability(event.target.value)}
              style={selectStyle}
            >
              <option value="all">All models</option>
              <option value="true">Available</option>
              <option value="false">Unavailable</option>
            </select>
          </div>

          <div>
            <label htmlFor="model-capability" style={labelStyle}>
              Capability
            </label>

            <select
              id="model-capability"
              value={capability}
              onChange={(event) => setCapability(event.target.value)}
              style={selectStyle}
            >
              <option value="all">All capabilities</option>
              <option value="general">General</option>
              <option value="reasoning">Reasoning</option>
              <option value="coding">Coding</option>
              <option value="knowledge">Knowledge</option>
              <option value="summarization">Summarization</option>
            </select>
          </div>
        </div>

        <button
          type="button"
          onClick={resetFilters}
          style={{
            marginTop: 16,
            background: 'transparent',
            border: 'none',
            color: '#9a8cff',
            cursor: 'pointer',
            fontSize: 12,
            padding: 0,
          }}
        >
          Reset filters
        </button>
      </section>

      <section style={panelStyle}>
        <div className="panel-header">
          <div>
            <h2>Registered models</h2>
            <p>
              Live information retrieved from the NeuroRoute Model Registry API.
            </p>
          </div>

          <span className="live-label">
            <i />
            LIVE REGISTRY
          </span>
        </div>

        {error && (
          <div
            role="alert"
            style={{
              padding: 14,
              marginBottom: 16,
              borderRadius: 8,
              background: '#291b24',
              border: '1px solid #633d48',
              color: '#f0a6ad',
              fontSize: 12,
            }}
          >
            {error}
          </div>
        )}

        {loading && (
          <p style={{ color: '#9299ad', fontSize: 12, padding: 20 }}>
            Loading registered models...
          </p>
        )}

        {!loading && !error && models.length === 0 && (
          <p style={{ color: '#9299ad', fontSize: 12, padding: 20 }}>
            No models match the selected filters.
          </p>
        )}

        {!loading && !error && models.length > 0 && (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>MODEL</th>
                  <th>PROVIDER</th>
                  <th>STATUS</th>
                  <th>QUALITY</th>
                  <th>LATENCY</th>
                  <th>CONTEXT</th>
                </tr>
              </thead>

              <tbody>
                {models.map((model) => (
                  <tr key={model.model_id}>
                    <td>
                      <div>
                        <strong style={{ color: '#edf0fa', fontSize: 12 }}>
                          {model.display_name}
                        </strong>

                        <div className="model-id" style={{ marginTop: 5 }}>
                          {model.model_id}
                        </div>
                      </div>
                    </td>

                    <td>
                      <span style={{ color: '#c6cada', fontSize: 12 }}>
                        {model.provider}
                      </span>
                    </td>

                    <td>
                      <AvailabilityLabel available={model.is_available} />
                    </td>

                    <td>
                      <span style={{ color: '#c6cada', fontSize: 12 }}>
                        {formatQuality(model.quality_score)}
                      </span>
                    </td>

                    <td>
                      <span style={{ color: '#c6cada', fontSize: 12 }}>
                        {formatNumber(model.estimated_latency_ms)} ms
                      </span>
                    </td>

                    <td>
                      <span style={{ color: '#c6cada', fontSize: 12 }}>
                        {formatNumber(model.max_context_tokens)}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {!loading && !error && models.length > 0 && (
        <section style={panelStyle}>
          <div style={{ marginBottom: 18 }}>
            <h2 style={{ color: '#edf0fa', fontSize: 17, margin: '0 0 7px' }}>
              Model specifications
            </h2>

            <p style={{ color: '#9299ad', fontSize: 12, margin: 0 }}>
              Capabilities and estimated token pricing for each returned model.
            </p>
          </div>

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(250px, 1fr))',
              gap: 14,
            }}
          >
            {models.map((model) => (
              <article
                key={model.model_id}
                style={{
                  background: '#101321',
                  border: '1px solid #292d40',
                  borderRadius: 9,
                  padding: 17,
                  minWidth: 0,
                }}
              >
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'flex-start',
                    gap: 10,
                  }}
                >
                  <div style={{ minWidth: 0 }}>
                    <strong style={{ color: '#edf0fa', fontSize: 13 }}>
                      {model.display_name}
                    </strong>

                    <p
                      style={{
                        color: '#858b9e',
                        fontSize: 11,
                        overflowWrap: 'anywhere',
                        margin: '6px 0 0',
                      }}
                    >
                      {model.model_id}
                    </p>
                  </div>

                  <AvailabilityLabel available={model.is_available} />
                </div>

                <CapabilityBadges capabilities={model.capabilities} />

                <div
                  style={{
                    display: 'grid',
                    gridTemplateColumns: '1fr 1fr',
                    gap: 15,
                    borderTop: '1px solid #292d40',
                    marginTop: 17,
                    paddingTop: 15,
                  }}
                >
                  <div>
                    <span style={labelStyle}>Input / 1K tokens</span>
                    <strong style={{ color: '#edf0fa', fontSize: 12 }}>
                      {formatCost(model.input_cost_per_1k_tokens)}
                    </strong>
                  </div>

                  <div>
                    <span style={labelStyle}>Output / 1K tokens</span>
                    <strong style={{ color: '#edf0fa', fontSize: 12 }}>
                      {formatCost(model.output_cost_per_1k_tokens)}
                    </strong>
                  </div>

                  <div>
                    <span style={labelStyle}>Provider</span>
                    <strong style={{ color: '#edf0fa', fontSize: 12 }}>
                      {model.provider}
                    </strong>
                  </div>

                  <div>
                    <span style={labelStyle}>Quality score</span>
                    <strong style={{ color: '#edf0fa', fontSize: 12 }}>
                      {formatQuality(model.quality_score)}
                    </strong>
                  </div>
                </div>
              </article>
            ))}
          </div>
        </section>
      )}

      <div className="chart-note">
        Model specifications and availability are supplied by the backend
        registry. Availability may change when runtime or provider
        configuration changes.
      </div>
    </>
  )
}

export default ModelRegistryPage
