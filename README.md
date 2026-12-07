# NeuroRoute – Adaptive AI Inference & Compute Orchestration Platform

NeuroRoute is an adaptive AI inference and compute orchestration platform designed to route AI workloads across multiple model providers based on task requirements, quality preferences, latency constraints, and estimated execution costs.

The platform combines intelligent model selection, multi-provider inference, retrieval-augmented generation (RAG), controlled tool execution, benchmarking, and observability in a unified application.

## Key Features

### Adaptive Model Routing
- Analyzes incoming requests and task complexity.
- Selects suitable models based on routing requirements.
- Supports economy, balanced, and premium quality preferences.
- Considers latency and cost constraints.
- Supports routing fallback behavior.

### Multi-Provider Inference
- Ollama integration for local model inference.
- OpenAI provider integration.
- Anthropic provider integration.
- Unified provider execution interface.
- Provider availability and capability tracking.

### Retrieval-Augmented Generation
- Document indexing and management.
- Vector-based retrieval using Qdrant.
- Embedding generation through Ollama.
- Retrieval quality evaluation.
- Context-aware inference.

### Tool Execution
- Tool registry and orchestration.
- Schema-based tool argument validation.
- Sandboxed Python execution using Docker.
- Tool authentication and request protection.
- Execution monitoring and error handling.

### Benchmarking and Evaluation
- Benchmark execution and history.
- Model performance evaluation.
- Cost and latency measurements.
- Execution metrics.

### Observability
- API health monitoring.
- Application metrics.
- Inference history.
- Benchmark history.
- Request tracking and execution monitoring.

### Web Dashboard

The React frontend provides six main application areas:

1. Dashboard – system health and performance metrics.
2. Model Registry – available models and capabilities.
3. Knowledge Base – document indexing and management.
4. Benchmark Dashboard – benchmark execution and results.
5. Inference – interactive AI inference workflow.
6. Inference History – previously executed inference records.

## Technology Stack

| Layer | Technologies |
|---|---|
| Backend | Python 3.11, FastAPI |
| Frontend | React 19, Vite |
| Database | SQLite, SQLAlchemy |
| Vector Database | Qdrant |
| Local AI Runtime | Ollama |
| AI Providers | Ollama, OpenAI, Anthropic |
| Containerization | Docker, Docker Compose |
| Web Server | Nginx |
| Testing | Pytest |
| Frontend Quality | Oxlint |

## Architecture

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
     AI Routing     Retrieval     Tool Execution
          |             |             |
          v             v             v
    Model Registry   Qdrant      Docker Sandbox
          |
          v
   Provider Selection
          |
    +-----+------+ 
    |     |      |
    v     v      v
 Ollama OpenAI Anthropic
    |
    v
 Inference Execution
    |
    v
 Evaluation and Observability
    |
    v
 SQLite / Application Metrics
```

## Project Structure

```text
NeuroRoute/
│
├── backend/
│   ├── api/
│   │   ├── middleware/
│   │   └── routes/
│   ├── benchmarking/
│   ├── core/
│   ├── database/
│   ├── evaluation/
│   ├── inference/
│   │   ├── adapters/
│   │   └── providers/
│   ├── observability/
│   ├── orchestration/
│   ├── retrieval/
│   ├── schemas/
│   ├── tools/
│   └── main.py
│
├── frontend/
│   ├── public/
│   ├── src/
│   ├── Dockerfile
│   └── nginx.conf.template
│
├── deployment/
│   ├── Dockerfile
│   └── docker-compose.yml
│
├── benchmarks/
├── docs/
│   ├── architecture.md
│   ├── api-reference.md
│   ├── deployment.md
│   └── testing.md
│
├── tests/
├── .dockerignore
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
└── smoke_test_ollama.py
```

## Prerequisites

For local development:

- Python 3.11+
- Node.js 22+
- npm
- Git
- Ollama (for local model inference)
- Docker Desktop (for containerized deployment and sandbox execution)

## Local Development Setup

### 1. Clone the repository

```bash
git clone <repository-url>
cd NeuroRoute
```

### 2. Create a Python virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install backend dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a root `.env` file using `.env.example` as a reference.

Configure the required settings, including:

```env
APP_ENV=development
DEBUG=true
TOOL_API_KEY=<your-secure-api-key>
MAX_REQUEST_BODY_SIZE=10485760
```

Generate a secure API key locally. Do not commit `.env` or expose API keys in frontend code.

### 5. Start Ollama

Install and start Ollama separately.

Example local models:

```powershell
ollama pull qwen2.5:1.5b
ollama pull nomic-embed-text
```

Ensure Ollama is accessible at:

```text
http://localhost:11434
```

### 6. Start the backend

From the project root:

```powershell
python -m uvicorn backend.main:app --reload
```

Backend:

```text
http://localhost:8000
```

API documentation:

```text
http://localhost:8000/docs
```

### 7. Start the frontend

Open another PowerShell terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Frontend:

```text
http://localhost:5173
```

## Production Deployment with Docker

NeuroRoute includes a Docker Compose deployment with separate backend and frontend containers.

### 1. Configure environment variables

Ensure the root `.env` file contains a valid `TOOL_API_KEY`.

Use `.env.example` as the configuration reference. Keep actual credentials in `.env`.

### 2. Validate the Compose configuration

Run from the project root:

```powershell
docker compose --env-file .env -f deployment/docker-compose.yml config --quiet
```

### 3. Build the containers

```powershell
docker compose --env-file .env -f deployment/docker-compose.yml build
```

### 4. Start the application

```powershell
docker compose --env-file .env -f deployment/docker-compose.yml up -d
```

### 5. Check container health

```powershell
docker compose --env-file .env -f deployment/docker-compose.yml ps
```

Both services should report healthy after their health checks pass.

### 6. Access the application

| Component | URL |
|---|---|
| Frontend | http://localhost:3000 |
| Backend API | http://localhost:8000 |
| API documentation | http://localhost:8000/docs |
| Health endpoint through frontend | http://localhost:3000/api/v1/health |

The Docker deployment binds published ports to localhost by default. The frontend uses Nginx to serve the application and proxy API requests to the backend.

### 7. Stop the application

```powershell
docker compose --env-file .env -f deployment/docker-compose.yml down
```

The named `neuroroute_data` volume is retained when containers are stopped this way.

Do not use `docker compose down -v` unless you intentionally want to delete persistent application data.

## API Endpoints

The API prefix is `/api/v1`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Health status |
| GET | `/metrics` | Application metrics |
| POST | `/analyze` | Request analysis |
| POST | `/route` | Model routing |
| POST | `/infer` | Execute inference |
| GET | `/models` | List registered models |
| POST | `/documents/index` | Index documents |
| GET | `/documents` | List documents |
| GET | `/documents/stats` | Document statistics |
| DELETE | `/documents/{document_id}` | Delete a document |
| POST | `/tools/execute` | Execute a registered tool |
| POST | `/benchmark/run` | Run benchmarks |
| GET | `/history/inferences` | Inference history |
| GET | `/history/inferences/{record_id}` | Inference details |
| GET | `/history/benchmarks` | Benchmark history |
| GET | `/history/benchmarks/{run_id}` | Benchmark details |

Protected endpoints require API-key authentication. In the Docker deployment, Nginx forwards the configured key server-side for API requests. The development Vite proxy also handles the key server-side for its protected routes.

## Testing

Run the complete backend test suite from the project root:

```powershell
python -m pytest
```

Run with detailed output:

```powershell
python -m pytest -v
```

Run Python compilation checks:

```powershell
python -m compileall -q backend tests
```

Run frontend linting:

```powershell
cd frontend
npm run lint
```

Run the frontend production build:

```powershell
npm run build
```

## Security Considerations

- API keys must be stored in environment variables.
- Never commit `.env` files.
- Frontend JavaScript must not contain private API keys.
- Protected API routes enforce API-key authentication.
- Python tool execution uses a Docker-based sandbox.
- Tool arguments are validated against registered schemas.
- Backend containers run as a non-root user.
- Docker services use localhost-only port bindings by default.
- Request-size limits help protect the API against oversized requests.
- Persistent application data is stored separately from container filesystems.

## Current Implementation Status

The project has been implemented and locally validated across its backend, frontend, inference, retrieval, and containerized deployment workflows.

Latest verified development results:

- Backend test suite: **907 tests passed**.
- Python compilation: successful.
- Frontend lint: zero warnings and zero errors.
- Frontend production build: successful.
- Docker backend health check: healthy.
- Docker frontend health check: healthy.
- All six frontend areas manually verified.
- Protected inference history verified through the Nginx proxy.
- Local Ollama inference and document retrieval workflows verified.
- Docker deployment rebuilt and health-checked after the latest backend changes.

OpenAI and Anthropic integrations have been implemented and tested with mocked provider tests. Real provider execution requires the corresponding credentials and configuration.

## Future Improvements

- Expand real-provider integration testing.
- Improve model-quality evaluation and routing decisions.
- Add authentication and user management for multi-user deployments.
- Introduce advanced benchmarking datasets and comparative reports.
- Add deployment automation and continuous integration.
- Expand operational monitoring and alerting.

## License

Choose and add an appropriate open-source or proprietary license before public distribution.
```