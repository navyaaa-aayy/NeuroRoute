# NeuroRoute API Reference

## 1. Overview

NeuroRoute provides a REST API built with FastAPI.

**Base URL (local development):**

```text
http://localhost:8000
```

**API prefix:**

```text
/api/v1
```

Interactive API documentation is available during local development at:

```text
http://localhost:8000/docs
```

In the production Docker deployment, the frontend accesses API endpoints through the same-origin Nginx proxy:

```text
http://localhost:3000/api/v1
```

The production Nginx configuration proxies `/api/v1/` requests to FastAPI. It does not currently proxy the Swagger documentation route.

## 2. Authentication

Protected endpoints use API key authentication through the `X-API-Key` request header.

Example:

```http
X-API-Key: YOUR_API_KEY
```

Keep the API key in the local environment configuration. Do not expose it in frontend source code, browser bundles, or version control.

In production, Nginx forwards the configured key to the backend server-side. During local frontend development, the Vite development proxy handles the key for configured protected endpoints.

Authentication behavior:

| Condition | HTTP status |
|---|---|
| Valid API key | Request proceeds |
| Missing API key | 401 Unauthorized |
| Invalid API key | 401 Unauthorized |
| API key not configured on server | 503 Service Unavailable |

Protected endpoint authentication is enforced by the backend. Refer to the route implementation for the current authentication requirements of individual endpoints.

## 3. Health and Metrics

### GET `/api/v1/health`

Returns application health information.

### GET `/api/v1/metrics`

Returns available operational metrics.

These endpoints are also used by the frontend dashboard and deployment health checks.

## 4. Request Analysis and Routing

### POST `/api/v1/analyze`

Analyzes an inference request and provides request complexity information.

### POST `/api/v1/route`

Evaluates a request and selects an appropriate model.

Routing decisions consider:

- Task type and complexity.
- Quality preference.
- Latency constraints.
- Cost limits.
- Model capabilities and availability.

## 5. Inference

### POST `/api/v1/infer`

Executes an inference request using the adaptive routing and inference execution services.

Example request:

```json
{
  "prompt": "Explain adaptive AI model routing.",
  "task_type": "reasoning",
  "quality_level": "balanced",
  "max_latency_ms": 10000,
  "max_cost_usd": 0.05,
  "use_retrieval": false,
  "require_verification": true
}
```

### Request fields

| Field | Type | Description |
|---|---|---|
| `prompt` | string | Required input prompt; 1–20,000 characters |
| `task_type` | string | Requested task category |
| `quality_level` | string | Model quality preference |
| `max_latency_ms` | integer | Maximum latency constraint; 100–120,000 ms |
| `max_cost_usd` | number | Positive cost limit, up to 10 USD |
| `use_retrieval` | boolean or null | Whether retrieval should be used |
| `require_verification` | boolean | Whether verification is requested |

### Supported task types

- `general`
- `reasoning`
- `coding`
- `knowledge`
- `summarization`

### Supported quality levels

- `economy`
- `balanced`
- `premium`

Defaults:

| Field | Default |
|---|---|
| `task_type` | `general` |
| `quality_level` | `balanced` |
| `max_latency_ms` | `10000` |
| `max_cost_usd` | `0.05` |
| `use_retrieval` | `null` |
| `require_verification` | `true` |

The response includes inference output and execution information, such as routing and provider details, according to the response schema.

## 6. Model Registry

### GET `/api/v1/models`

Returns registered model information, including available model metadata, capabilities, and provider details.

## 7. Knowledge Base

### POST `/api/v1/documents/index`

Indexes a document for retrieval.

### GET `/api/v1/documents`

Lists indexed documents.

### GET `/api/v1/documents/stats`

Returns document and vector-storage statistics.

### DELETE `/api/v1/documents/{document_id}`

Deletes an indexed document using its identifier.

The retrieval subsystem uses embeddings and Qdrant vector storage to retrieve relevant document content for inference.

## 8. Tool Execution

### POST `/api/v1/tools/execute`

Executes a registered tool through the tool execution service.

Python execution uses the configured Docker-based sandbox.

Tool arguments are validated against registered schemas before execution. Tool operations are protected by API-key authentication and rate limiting.

The configured tool rate limit is 30 requests per client within a 60-second window.

## 9. Benchmarking

### POST `/api/v1/benchmark/run`

Starts a benchmark run.

Benchmark execution evaluates configured models against benchmark cases and records execution results.

### GET `/api/v1/history/benchmarks`

Returns persisted benchmark history.

### GET `/api/v1/history/benchmarks/{run_id}`

Returns details for a specific benchmark run.

Benchmark execution is protected by API-key authentication and rate limiting. The configured benchmark rate limit is 5 requests per client within a 60-second window.

## 10. Inference History

### GET `/api/v1/history/inferences`

Returns persisted inference records.

### GET `/api/v1/history/inferences/{record_id}`

Returns details for a specific inference record.

Inference history endpoints require API-key authentication.

Inference history records may contain prompts and generated responses. Treat access to these records as access to potentially sensitive application data.

## 11. Root and Application Information

### GET `/`

Returns basic application information.

### GET `/info`

Returns application and environment information.

## 12. Error Handling

The API uses standard HTTP status codes. Response details depend on the endpoint and error condition.

Common status codes include:

| Status | Meaning |
|---|---|
| 200 | Request completed successfully |
| 400 | Invalid request |
| 401 | Missing or invalid authentication |
| 404 | Requested resource not found |
| 413 | Request body exceeds the configured size limit |
| 422 | Request validation failed or operation cannot be completed |
| 429 | Rate limit exceeded |
| 500 | Internal server error |
| 502 | Inference execution failure |
| 503 | Required service or provider unavailable |

Error responses are designed to avoid exposing internal exception details.

Some inference errors use structured responses containing a request identifier, error code, and message.

## 13. Testing the API

Start the backend locally from the project root:

```powershell
python -m uvicorn backend.main:app --reload
```

Open the interactive API documentation:

```text
http://localhost:8000/docs
```

For production Docker deployment, API requests are available through:

```text
http://localhost:3000/api/v1
```

The current Nginx configuration does not expose FastAPI's Swagger documentation at `http://localhost:3000/docs`. Use the local development server's `/docs` route when interactive Swagger documentation is needed.

The API documentation provides an interactive way to inspect endpoint schemas and test supported operations.