
import { useCallback, useEffect, useState } from 'react'
import {
  deleteDocument,
  getDocuments,
  getDocumentStats,
  indexDocuments,
} from './api.js'

const styles = {
  page: {
    display: 'flex',
    flexDirection: 'column',
    gap: '24px',
    color: 'var(--text-primary, #f1f5f9)',
  },
  header: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: '16px',
  },
  title: { fontSize: '25px', fontWeight: 700, margin: 0 },
  subtitle: { color: '#94a3b8', fontSize: '14px', marginTop: '7px' },
  button: {
    border: '1px solid #334155',
    borderRadius: '8px',
    padding: '10px 15px',
    background: '#1e293b',
    color: '#e2e8f0',
    cursor: 'pointer',
    fontWeight: 600,
    fontSize: '13px',
  },
  primaryButton: {
    background: '#2563eb',
    border: '1px solid #2563eb',
    color: '#ffffff',
    borderRadius: '8px',
    padding: '11px 17px',
    cursor: 'pointer',
    fontWeight: 600,
    fontSize: '13px',
  },
  disabledButton: { opacity: 0.55, cursor: 'not-allowed' },
  statsGrid: {
    display: 'grid',
    gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))',
    gap: '16px',
  },
  statCard: {
    background: '#111c2e',
    border: '1px solid #263449',
    borderRadius: '12px',
    padding: '20px',
  },
  statLabel: { color: '#94a3b8', fontSize: '13px', marginBottom: '12px' },
  statValue: { fontSize: '27px', fontWeight: 700 },
  panel: {
    background: '#111c2e',
    border: '1px solid #263449',
    borderRadius: '12px',
    padding: '22px',
  },
  panelTitle: { fontSize: '17px', fontWeight: 650, margin: '0 0 18px' },
  fieldGroup: {
    display: 'flex',
    flexDirection: 'column',
    gap: '7px',
    marginBottom: '16px',
  },
  label: { color: '#cbd5e1', fontSize: '13px', fontWeight: 600 },
  input: {
    width: '100%',
    boxSizing: 'border-box',
    background: '#0b1423',
    border: '1px solid #334155',
    borderRadius: '7px',
    padding: '11px 12px',
    color: '#e2e8f0',
    fontSize: '13px',
    outline: 'none',
  },
  textarea: {
    width: '100%',
    boxSizing: 'border-box',
    minHeight: '125px',
    resize: 'vertical',
    background: '#0b1423',
    border: '1px solid #334155',
    borderRadius: '7px',
    padding: '12px',
    color: '#e2e8f0',
    fontSize: '13px',
    lineHeight: 1.6,
    outline: 'none',
    fontFamily: 'inherit',
  },
  muted: { color: '#94a3b8', fontSize: '12px', lineHeight: 1.5 },
  tableWrapper: { width: '100%', overflowX: 'auto' },
  table: {
    width: '100%',
    borderCollapse: 'collapse',
    minWidth: '650px',
    fontSize: '13px',
  },
  th: {
    textAlign: 'left',
    color: '#94a3b8',
    fontWeight: 600,
    padding: '13px 12px',
    borderBottom: '1px solid #334155',
    whiteSpace: 'nowrap',
  },
  td: {
    padding: '14px 12px',
    borderBottom: '1px solid #263449',
    color: '#cbd5e1',
    verticalAlign: 'top',
  },
  message: {
    borderRadius: '8px',
    padding: '12px 14px',
    fontSize: '13px',
    lineHeight: 1.5,
  },
  empty: {
    padding: '35px 15px',
    textAlign: 'center',
    color: '#94a3b8',
    fontSize: '13px',
  },
}

function StatCard({ label, value, description }) {
  return (
    <div style={styles.statCard}>
      <div style={styles.statLabel}>{label}</div>
      <div style={styles.statValue}>{value}</div>
      <div style={{ ...styles.muted, marginTop: '7px' }}>
        {description}
      </div>
    </div>
  )
}

function formatMetadata(metadata) {
  if (!metadata || Object.keys(metadata).length === 0) {
    return 'No metadata'
  }

  try {
    return JSON.stringify(metadata)
  } catch {
    return 'Metadata unavailable'
  }
}

export default function KnowledgeBasePage() {
  const [documents, setDocuments] = useState([])
  const [stats, setStats] = useState(null)
  const [loading, setLoading] = useState(true)
  const [submitting, setSubmitting] = useState(false)
  const [deletingId, setDeletingId] = useState(null)
  const [error, setError] = useState('')
  const [success, setSuccess] = useState('')
  const [source, setSource] = useState('')
  const [content, setContent] = useState('')
  const [metadataText, setMetadataText] = useState('{}')
  const [nextOffset, setNextOffset] = useState(null)
  const [offsetStack, setOffsetStack] = useState([])
  const [currentOffset, setCurrentOffset] = useState(null)

  const loadData = useCallback(async (offset = null) => {
    setLoading(true)
    setError('')

    try {
      const [documentData, statsData] = await Promise.all([
        getDocuments(20, offset),
        getDocumentStats(),
      ])

      setDocuments(documentData.documents || [])
      setNextOffset(documentData.next_page_offset || null)
      setStats(statsData)
    } catch (err) {
      setError(err.message || 'Unable to load the Knowledge Base.')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    let cancelled = false

    Promise.resolve().then(() => {
      if (!cancelled) {
        loadData(currentOffset)
      }
    })

    return () => {
      cancelled = true
    }
  }, [currentOffset, loadData])

  async function handleRefresh() {
    setOffsetStack([])
    setCurrentOffset(null)
    setSuccess('')
    await loadData(null)
  }

  async function handleSubmit(event) {
    event.preventDefault()
    setError('')
    setSuccess('')

    const trimmedSource = source.trim()
    const trimmedContent = content.trim()

    if (!trimmedSource || !trimmedContent) {
      setError('Please provide both a document source and its content.')
      return
    }

    if (trimmedSource.length > 500) {
      setError('The document source cannot exceed 500 characters.')
      return
    }

    if (trimmedContent.length > 20000) {
      setError('Document content cannot exceed 20,000 characters.')
      return
    }

    let metadata

    try {
      metadata = JSON.parse(metadataText)

      if (
        metadata === null ||
        Array.isArray(metadata) ||
        typeof metadata !== 'object'
      ) {
        setError('Metadata must be a valid JSON object.')
        return
      }
    } catch {
      setError('Metadata contains invalid JSON.')
      return
    }

    setSubmitting(true)

    try {
      const result = await indexDocuments([
        {
          source: trimmedSource,
          content: trimmedContent,
          metadata,
        },
      ])

      setSource('')
      setContent('')
      setMetadataText('{}')
      setOffsetStack([])
      setCurrentOffset(null)

      setSuccess(
        `${result.indexed_documents} document(s) indexed successfully.`
      )

      await loadData(null)
    } catch (err) {
      setError(err.message || 'Document indexing failed.')
    } finally {
      setSubmitting(false)
    }
  }

  async function handleDelete(document) {
    const confirmed = window.confirm(
      `Delete "${document.source}" from the Knowledge Base? This action cannot be undone.`
    )

    if (!confirmed) return

    setError('')
    setSuccess('')
    setDeletingId(document.id)

    try {
      await deleteDocument(document.id)
      setSuccess(`Document "${document.source}" deleted successfully.`)
      await loadData(currentOffset)
    } catch (err) {
      setError(err.message || 'Unable to delete the document.')
    } finally {
      setDeletingId(null)
    }
  }

  function handleNextPage() {
    if (!nextOffset) return

    setOffsetStack((previous) => [...previous, currentOffset])
    setCurrentOffset(nextOffset)
  }

  function handlePreviousPage() {
    if (offsetStack.length === 0) return

    const previousOffset = offsetStack[offsetStack.length - 1]

    setOffsetStack((previous) => previous.slice(0, -1))
    setCurrentOffset(previousOffset)
  }

  const inputStyle = styles.input
  const textareaStyle = styles.textarea

  return (
    <div style={styles.page}>
      <div style={styles.header}>
        <div>
          <h1 style={styles.title}>Knowledge Base</h1>
          <p style={styles.subtitle}>
            Manage indexed documents and retrieval data stored in Qdrant.
          </p>
        </div>

        <button
          type="button"
          style={styles.button}
          onClick={handleRefresh}
          disabled={loading}
        >
          {loading ? 'Refreshing...' : '↻ Refresh'}
        </button>
      </div>

      {error && (
        <div
          role="alert"
          style={{
            ...styles.message,
            background: 'rgba(239, 68, 68, 0.12)',
            border: '1px solid rgba(239, 68, 68, 0.35)',
            color: '#fca5a5',
          }}
        >
          {error}
        </div>
      )}

      {success && (
        <div
          role="status"
          style={{
            ...styles.message,
            background: 'rgba(34, 197, 94, 0.10)',
            border: '1px solid rgba(34, 197, 94, 0.3)',
            color: '#86efac',
          }}
        >
          {success}
        </div>
      )}

      <div style={styles.statsGrid}>
        <StatCard
          label="Total Documents"
          value={stats ? stats.total_documents : '—'}
          description="Indexed document points"
        />
        <StatCard
          label="Collection"
          value={stats ? 'Active' : '—'}
          description={stats?.collection_name || 'Checking collection'}
        />
        <StatCard
          label="Visible Documents"
          value={loading ? '—' : documents.length}
          description="Documents on the current page"
        />
      </div>

      <section style={styles.panel}>
        <h2 style={styles.panelTitle}>Add a Document</h2>
        <p style={{ ...styles.muted, marginTop: '-8px', marginBottom: '20px' }}>
          Add text content to the retrieval index. The document will be
          embedded and stored in Qdrant.
        </p>

        <form onSubmit={handleSubmit}>
          <div style={styles.fieldGroup}>
            <label htmlFor="document-source" style={styles.label}>
              Document Source
            </label>
            <input
              id="document-source"
              style={inputStyle}
              type="text"
              placeholder="e.g. architecture.md"
              value={source}
              onChange={(event) => setSource(event.target.value)}
              maxLength={500}
              required
            />
            <span style={styles.muted}>Maximum 500 characters.</span>
          </div>

          <div style={styles.fieldGroup}>
            <label htmlFor="document-content" style={styles.label}>
              Document Content
            </label>
            <textarea
              id="document-content"
              style={textareaStyle}
              placeholder="Paste the document text you want to index..."
              value={content}
              onChange={(event) => setContent(event.target.value)}
              maxLength={20000}
              required
            />
            <span style={styles.muted}>
              {content.length.toLocaleString()} / 20,000 characters
            </span>
          </div>

          <div style={styles.fieldGroup}>
            <label htmlFor="document-metadata" style={styles.label}>
              Metadata (JSON)
            </label>
            <textarea
              id="document-metadata"
              style={{ ...textareaStyle, minHeight: '75px' }}
              value={metadataText}
              onChange={(event) => setMetadataText(event.target.value)}
              spellCheck={false}
            />
            <span style={styles.muted}>
              Optional structured information. Must be a valid JSON object.
            </span>
          </div>

          <button
            type="submit"
            style={{
              ...styles.primaryButton,
              ...(submitting ? styles.disabledButton : {}),
            }}
            disabled={submitting}
          >
            {submitting ? 'Indexing Document...' : '+ Index Document'}
          </button>
        </form>
      </section>

      <section style={styles.panel}>
        <div style={styles.header}>
          <div>
            <h2 style={styles.panelTitle}>Indexed Documents</h2>
            <p style={{ ...styles.muted, marginTop: '-10px' }}>
              Browse and manage documents in your retrieval collection.
            </p>
          </div>
          <span style={styles.muted}>
            {stats ? `${stats.total_documents} total` : 'Loading count'}
          </span>
        </div>

        {loading ? (
          <div style={styles.empty}>Loading indexed documents...</div>
        ) : documents.length === 0 ? (
          <div style={styles.empty}>
            <div style={{ fontSize: '30px', marginBottom: '12px' }}>◫</div>
            <strong>No documents found</strong>
            <p>Index your first document using the form above.</p>
          </div>
        ) : (
          <div style={styles.tableWrapper}>
            <table style={styles.table}>
              <thead>
                <tr>
                  <th style={styles.th}>Source</th>
                  <th style={styles.th}>Content Preview</th>
                  <th style={styles.th}>Metadata</th>
                  <th style={styles.th}>Document ID</th>
                  <th style={styles.th}>Action</th>
                </tr>
              </thead>
              <tbody>
                {documents.map((document) => (
                  <tr key={document.id}>
                    <td style={styles.td}>
                      <strong style={{ color: '#e2e8f0' }}>
                        {document.source}
                      </strong>
                    </td>
                    <td style={{ ...styles.td, maxWidth: '280px' }}>
                      <span
                        title={document.content}
                        style={{
                          display: 'block',
                          overflowWrap: 'anywhere',
                          lineHeight: 1.5,
                        }}
                      >
                        {document.content.length > 140
                          ? `${document.content.slice(0, 140)}...`
                          : document.content}
                      </span>
                    </td>
                    <td style={{ ...styles.td, maxWidth: '180px' }}>
                      <span
                        title={formatMetadata(document.metadata)}
                        style={{
                          display: 'block',
                          overflowWrap: 'anywhere',
                        }}
                      >
                        {formatMetadata(document.metadata)}
                      </span>
                    </td>
                    <td style={styles.td}>
                      <code style={{ fontSize: '11px', color: '#94a3b8' }}>
                        {document.id}
                      </code>
                    </td>
                    <td style={styles.td}>
                      <button
                        type="button"
                        onClick={() => handleDelete(document)}
                        disabled={deletingId === document.id}
                        style={{
                          ...styles.button,
                          color: '#fca5a5',
                          borderColor: '#7f1d1d',
                          background: 'rgba(127, 29, 29, 0.2)',
                          ...(deletingId === document.id
                            ? styles.disabledButton
                            : {}),
                        }}
                      >
                        {deletingId === document.id ? 'Deleting...' : 'Delete'}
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
            flexWrap: 'wrap',
            gap: '12px',
            marginTop: '20px',
          }}
        >
          <span style={styles.muted}>Page {offsetStack.length + 1}</span>
          <div style={{ display: 'flex', gap: '9px' }}>
            <button
              type="button"
              style={{
                ...styles.button,
                ...(offsetStack.length === 0 || loading
                  ? styles.disabledButton
                  : {}),
              }}
              onClick={handlePreviousPage}
              disabled={offsetStack.length === 0 || loading}
            >
              ← Previous
            </button>
            <button
              type="button"
              style={{
                ...styles.button,
                ...(!nextOffset || loading ? styles.disabledButton : {}),
              }}
              onClick={handleNextPage}
              disabled={!nextOffset || loading}
            >
              Next →
            </button>
          </div>
        </div>
      </section>
    </div>
  )
}
