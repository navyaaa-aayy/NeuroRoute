# NeuroRoute Architecture

## 1. Overview

NeuroRoute is an adaptive AI inference and compute orchestration platform. It evaluates incoming requests and selects an appropriate AI model based on task requirements, quality preferences, latency constraints, estimated cost, and model availability.

The platform combines:

- Adaptive model routing.
- Multi-provider inference.
- Retrieval-augmented generation (RAG).
- Controlled tool execution.
- Benchmarking and evaluation.
- Application monitoring and observability.
- Persistent inference and benchmark history.

The architecture separates application concerns into dedicated components to support maintainability, provider extensibility, and controlled execution.

## 2. High-Level Architecture

```text
                       User
                        |
                        v
               React Web Dashboard
                        |
                        v
                      Nginx
                        |
                        v
                  FastAPI Backend
                        |
          +-------------+-------------+
          |             |             |
          v             v             v
      Routing       Retrieval     Tool Execution
      Engine        Service       Service
          |             |             |
          v             v             v
    Model Registry    Qdrant      Docker Sandbox
          |
          v
    Adaptive Router
          |
          v
   Inference Execution
          |
    +-----+------+ 
    |     |      |
    v     v      v
 Ollama OpenAI Anthropic
 Provider Provider Provider
    |
    v
 Local AI Models

Additional backend capabilities:
- Benchmarking and evaluation
- SQLite persistence
- Request validation and security middleware
- Metrics and observability
```

## 3. Frontend Layer

**Technology:** React 19 and Vite.

The frontend provides six primary application areas:

- **Dashboard:** Displays service health and operational metrics.
- **Model Registry:** Displays available models and their capabilities.
- **Knowledge Base:** Supports document indexing, listing, and deletion.
- **Benchmark Dashboard:** Runs and displays model benchmark results.
- **Inference:** Submits prompts and displays inference results.
- **Inference History:** Displays persisted inference records.

The frontend communicates with the backend through the `/api/v1` API.

During local development, Vite provides the frontend development server and proxies API requests to the backend.

In production, Nginx serves the compiled frontend and proxies API requests to FastAPI. Protected API requests receive their API key through server-side proxy configuration rather than browser-side secret exposure.

## 4. API Layer

**Technology:** FastAPI.

The API layer handles incoming HTTP requests, validates request schemas, applies security middleware, and delegates operations to backend services.

Main API areas:

| Route | Responsibility |
|---|---|
| `/api/v1/health` | Health checks |
| `/api/v1/metrics` | Operational metrics |
| `/api/v1/analyze` | Request analysis |
| `/api/v1/route` | Model routing |
| `/api/v1/infer` | AI inference |
| `/api/v1/models` | Model registry |
| `/api/v1/documents` | Knowledge base operations |
| `/api/v1/tools/execute` | Tool execution |
| `/api/v1/benchmark` | Benchmark execution |
| `/api/v1/history` | Persisted execution history |

The API layer also handles request identifiers, structured error responses, request-size enforcement, and authentication dependencies for protected routes.

## 5. Adaptive Routing Engine

The routing engine evaluates inference requests and selects a suitable model.

Routing considerations include:

- Task type and complexity.
- Requested quality level.
- Maximum permitted latency.
- Maximum permitted cost.
- Model availability.
- Model capabilities.

The platform supports three quality preferences:

| Quality | Intended behavior |
|---|---|
| Economy | Prioritize lower-cost inference |
| Balanced | Balance quality, latency, and cost |
| Premium | Prioritize higher-quality model capabilities |

The model registry maintains model metadata, provider information, capabilities, and availability.

The adaptive router uses request requirements and registry information to identify eligible models and select a suitable candidate. Routing fallback behavior supports alternative eligible models when execution cannot proceed with the initial selection.

## 6. Inference Provider Layer

The inference execution service coordinates requests with the selected provider.

Implemented provider integrations:

- **Ollama:** Local model inference.
- **OpenAI:** Hosted model provider integration.
- **Anthropic:** Hosted model provider integration.

Provider-specific adapters separate provider communication from routing and application logic.

This abstraction allows provider-specific request handling and response normalization while keeping the orchestration layer independent of individual provider APIs.

**Integration verification:**

- Ollama local inference has been exercised successfully.
- OpenAI and Anthropic integrations have been tested using mocked provider responses.
- Live OpenAI and Anthropic execution requires valid provider credentials and configuration.

## 7. Retrieval-Augmented Generation

The retrieval subsystem allows inference requests to use indexed documents as supporting context.

The general workflow is:

1. Receive a document.
2. Process and prepare its content.
3. Generate embeddings.
4. Store document vectors and associated metadata in Qdrant.
5. Retrieve relevant content for an inference query.
6. Supply retrieved context to the inference workflow.

**Vector storage:** Qdrant local storage.

**Embedding provider:** Ollama embedding integration.

The retrieval service separates document indexing, embedding generation, vector storage, and retrieval operations.

Retrieved content is treated as reference material rather than trusted instructions. The inference workflow uses retrieved context to support responses while retaining the original request as the controlling task.

Retrieval failures are handled separately from the primary inference workflow so that unavailable retrieval context can be reported without exposing internal exception details.

## 8. Tool Execution and Isolation

NeuroRoute supports controlled tool execution through a dedicated tool registry and execution service.

The tool registry maintains registered tool definitions, input schemas, handlers, and enabled status.

Before execution, the tool execution service validates arguments against the registered schema.

Supported validation features include:

- Required properties.
- Unexpected-property rejection.
- Nested object validation.
- Array item validation.
- String length constraints.
- Numeric minimum and maximum constraints.
- String pattern validation.
- Enum validation.
- Schema-definition validation.

Python execution uses a Docker-based sandbox rather than directly executing untrusted code in the main API process.

The sandbox provides an isolated execution environment and separates tool workloads from the application runtime.

Tool execution also uses API-key authentication and request rate limiting at the API layer. Execution errors are returned using sanitized messages rather than exposing internal exception details.

## 9. Data Persistence

**Relational database:** SQLite with SQLAlchemy.

Persistent application records include:

- Inference history.
- Benchmark history.

**Vector storage:** Qdrant.

Qdrant stores document embeddings and associated retrieval metadata.

In Docker deployment, the `neuroroute_data` named volume persists the SQLite database and Qdrant local-storage data across container restarts and container recreation.

The persistent volume is separate from the container filesystem. Removing the volume explicitly can delete stored application data.

## 10. Benchmarking and Evaluation

The benchmarking subsystem supports model performance evaluation.

It provides the foundation for comparing inference behavior using metrics such as:

- Execution latency.
- Estimated execution cost.
- Throughput.
- Quality-related evaluation results.
- Execution outcomes.

Benchmark execution uses the inference and provider layers to evaluate configured models against benchmark cases.

Benchmark results are persisted and made available through the API and frontend.

Execution failures are handled per benchmark case where possible, allowing useful results from other cases to remain available.

## 11. Observability

The observability subsystem exposes operational metrics and service health information.

It supports:

- API health monitoring.
- Application metrics.
- Request identifiers.
- Structured application logging.
- Inference execution tracking.
- Benchmark execution history.

The dashboard uses API health and metrics information to present operational status.

Sensitive request headers and request bodies are not intentionally included in request logging.

## 12. Security Architecture

Security measures include:

- Environment-based configuration.
- API-key protection for restricted endpoints.
- Constant-time API-key comparison.
- Request body size limits.
- CORS origin validation.
- Trusted-proxy-aware client identification.
- Rate limiting for protected tool and benchmark execution.
- Docker-based isolated Python execution.
- Non-root backend container execution.
- Localhost-only host port bindings in the default Compose deployment.
- Server-side API key injection through Nginx.
- Sanitized error responses for unexpected execution failures.

Secrets should be stored in the local `.env` file and must never be committed to version control or exposed in frontend build variables.

The default production Compose deployment binds the published backend and frontend ports to localhost. Additional network exposure requires an appropriately secured reverse proxy and deployment configuration.

## 13. Production Deployment

The production deployment uses Docker Compose with two primary services:

| Service | Responsibility |
|---|---|
| `neuroroute-api` | Runs the FastAPI backend |
| `neuroroute-frontend` | Serves the React build through Nginx |

The backend container:

- Runs FastAPI through Uvicorn.
- Uses a non-root application user.
- Exposes a container health check.
- Uses a persistent Docker volume for application data.

The frontend container:

- Builds the React application using Node.js.
- Serves the production build through Nginx.
- Proxies API requests to the backend.
- Forwards the configured API key server-side for API requests.

Ollama runs on the host machine and is accessed from the backend container through `host.docker.internal`.

The Compose configuration includes a backend health dependency for frontend startup.

## 14. Design Principles

NeuroRoute follows these architectural principles:

1. **Separation of concerns:** Routing, inference, retrieval, tools, and persistence are maintained as distinct components.
2. **Provider abstraction:** Multiple inference providers can be integrated through a common provider interface.
3. **Adaptive orchestration:** Model selection considers request requirements and model characteristics.
4. **Controlled execution:** Tool arguments are validated and potentially unsafe workloads run in an isolated environment.
5. **Persistent operations:** Inference, benchmark, and knowledge-base data are stored for continued use.
6. **Defensive error handling:** Internal exception details are not unnecessarily exposed through API responses.
7. **Extensibility:** New providers, models, evaluation methods, and tools can be added without redesigning the entire application.
```