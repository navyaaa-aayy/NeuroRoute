
const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api/v1'

async function apiRequest(endpoint, options = {}) {
  let response

  try {
    response = await fetch(`${API_BASE_URL}${endpoint}`, {
      ...options,
      headers: {
        Accept: 'application/json',
        ...options.headers,
      },
    })
  } catch {
    throw new Error(
      'Unable to connect to the NeuroRoute API. Check that the backend is running.'
    )
  }

  if (!response.ok) {
    let message = `API request failed with status ${response.status}.`

    try {
      const errorData = await response.json()
      const detail = errorData.detail

      if (typeof detail === 'string') {
        message = detail
      } else if (detail?.error?.message) {
        message = detail.error.message
      } else if (detail?.message) {
        message = detail.message
      }
    } catch {
      // Keep the default HTTP error message.
    }

    if (response.status === 401 || response.status === 403) {
      throw new Error(
        'API access was rejected. Check the backend API-key configuration.'
      )
    }

    throw new Error(message)
  }

  return response.json()
}

export async function getHealth() {
  return apiRequest('/health')
}

export async function getMetrics() {
  return apiRequest('/metrics')
}

export async function getApplicationInfo() {
  return apiRequest('/info')
}

export async function getModels(filters = {}) {
  const params = new URLSearchParams()

  if (filters.provider) {
    params.set('provider', filters.provider)
  }

  if (typeof filters.available === 'boolean') {
    params.set('available', String(filters.available))
  }

  if (filters.capability) {
    params.set('capability', filters.capability)
  }

  const query = params.toString()

  return apiRequest(`/models${query ? `?${query}` : ''}`)
}

export async function getInferenceHistory(limit = 10, offset = 0) {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  })

  return apiRequest(`/history/inferences?${params.toString()}`)
}

export async function getBenchmarkHistory(limit = 10, offset = 0) {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  })

  return apiRequest(`/history/benchmarks?${params.toString()}`)
}

export async function getBenchmarkRun(runId) {
  return apiRequest(`/history/benchmarks/${encodeURIComponent(runId)}`)
}

export async function runBenchmark(benchmarkRequest) {
  return apiRequest('/benchmark/run', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(benchmarkRequest),
  })
}

export async function runInference(inferenceRequest) {
  return apiRequest('/infer', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(inferenceRequest),
  })
}

// Knowledge Base API

export async function getDocuments(limit = 20, offset = null) {
  const params = new URLSearchParams({
    limit: String(limit),
  })

  if (offset !== null && offset !== undefined) {
    params.set('offset', String(offset))
  }

  return apiRequest(`/documents?${params.toString()}`)
}

export async function getDocumentStats() {
  return apiRequest('/documents/stats')
}

export async function indexDocuments(documents) {
  return apiRequest('/documents/index', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ documents }),
  })
}

export async function deleteDocument(documentId) {
  return apiRequest(`/documents/${encodeURIComponent(documentId)}`, {
    method: 'DELETE',
  })
}
