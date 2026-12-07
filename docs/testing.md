# NeuroRoute Testing and Quality Assurance

## 1. Overview

NeuroRoute uses automated backend tests, frontend linting, production builds, Python compilation checks, and manual application verification to validate functionality and reliability.

The testing strategy covers:

- API behavior and request validation.
- Model registry and provider integrations.
- Adaptive routing and inference execution.
- Retrieval and document indexing.
- Tool registration, schema validation, and execution.
- Docker-based Python sandbox execution.
- Database persistence.
- Benchmarking and evaluation.
- Security configuration and middleware.
- Observability and metrics.
- Frontend functionality and production deployment.

## 2. Backend Testing

**Framework:** Pytest

Run the complete backend test suite from the project root:

```powershell
python -m pytest
```

Use `python -m pytest` rather than the standalone `pytest` command to ensure the project root is included in Python's module search path.

Run tests with detailed output:

```powershell
python -m pytest -v
```

Run a specific test module:

```powershell
python -m pytest tests/test_main.py -v
```

Run tests matching a keyword:

```powershell
python -m pytest -k "routing" -v
```

## 3. Backend Test Coverage Areas

The backend test suite covers the following areas:

- API routes and request validation.
- Model registry and provider integration.
- Adaptive routing decisions.
- Inference execution and error handling.
- Retrieval and document indexing.
- Embedding and vector-storage behavior.
- Tool registration and recursive input schema validation.
- Docker-based Python execution.
- Benchmarking and evaluation.
- Database persistence.
- Configuration and security middleware.
- Authentication and trusted-proxy handling.
- Request-size enforcement and rate limiting.
- Logging and metrics.

External provider behavior can be tested with mocked responses without requiring live provider credentials.

Docker integration tests require an available Docker runtime. Tests that explicitly check Docker availability may be skipped when Docker is unavailable.

## 4. Python Compilation and Dependency Checks

Run Python compilation checks from the project root:

```powershell
python -m compileall -q backend tests
```

A successful command completes without compilation errors.

Check installed dependency consistency:

```powershell
python -m pip check
```

A successful dependency check reports:

```text
No broken requirements found.
```

## 5. Frontend Quality Checks

**Framework:** React and Vite

Run commands from the frontend directory:

```powershell
cd frontend
```

Install dependencies:

```powershell
npm ci
```

Run linting:

```powershell
npm run lint
```

Build the production frontend:

```powershell
npm run build
```

A successful production build generates the `dist` directory.

Return to the project root when running backend or Docker commands:

```powershell
cd ..
```

## 6. Production Deployment Checks

After starting Docker Compose, inspect service health:

```powershell
docker compose --env-file .env -f deployment/docker-compose.yml ps
```

Both services should report healthy status after their health checks succeed.

Verify backend health:

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/api/v1/health"
```

Verify frontend availability:

```powershell
Invoke-WebRequest -Uri "http://localhost:3000" -UseBasicParsing
```

Verify API access through Nginx:

```powershell
Invoke-RestMethod -Uri "http://localhost:3000/api/v1/health"
```

Inspect deployment logs if a check fails:

```powershell
docker compose --env-file .env -f deployment/docker-compose.yml logs --tail 100
```

## 7. Manual Frontend Verification

The following application areas should be checked:

1. Dashboard health and metrics.
2. Model Registry and available model information.
3. Knowledge Base document indexing, listing, and deletion.
4. Benchmark Dashboard and benchmark history.
5. Inference submission and result display.
6. Inference History persistence after page refresh.

Verify that the frontend communicates with the backend through the configured API endpoints and that protected operations work through the production Nginx proxy.

## 8. Local Inference Verification

Ensure Ollama is running and the required models are available:

```powershell
ollama list
```

The local setup uses:

- `qwen2.5:1.5b` for chat and generation.
- `nomic-embed-text` for embeddings.

Run an inference request through the application and verify that:

- The request is accepted.
- A suitable model is selected.
- The configured provider executes the request.
- A response is returned.
- Execution details are recorded where applicable.
- Retrieval works when enabled and relevant documents are indexed.

OpenAI and Anthropic integrations have mocked test coverage. Live execution requires valid provider credentials.

## 9. Test Isolation and Data Safety

Tests that interact with databases, vector storage, Docker, or external providers should use isolated test resources or controlled mocks where appropriate.

Avoid running tests against production data.

Do not manually delete active Qdrant storage, database files, or Docker volumes to resolve test failures.

When integration tests use external services, verify that the required service is available before running them.

## 10. Recording Test Results

Record the following information when validating a release:

| Check | Result to record |
|---|---|
| Backend tests | Passed/failed/skipped count |
| Python compilation | Success/failure |
| Dependency check | Success/failure |
| Frontend lint | Warnings and errors |
| Frontend build | Success/failure |
| Docker Compose | Service health |
| API health | Response status |
| Manual frontend checks | Verified areas |
| Local inference | Provider and execution outcome |

### Previously verified project results

The following results were confirmed during the latest recorded validation cycle:

| Check | Verified result |
|---|---|
| Backend test suite | 907 passed |
| Python compilation | Successful |
| Frontend lint | 0 warnings, 0 errors |
| Frontend production build | Successful |
| Docker backend | Healthy |
| Docker frontend | Healthy |
| API health through Nginx | Healthy |
| Protected inference history through Nginx | Successful |
| Manual frontend verification | All six primary areas checked |
| Local Ollama inference | Successful |

These are historical verification results, not a guarantee of the current state after subsequent code changes. Rerun relevant checks before publishing a release.

## 11. Release Readiness

Before publishing a release:

- Run the complete backend test suite.
- Run Python compilation checks.
- Check dependency consistency.
- Run frontend linting.
- Run the frontend production build.
- Validate Docker Compose configuration.
- Rebuild and start production containers.
- Verify backend and frontend health.
- Verify protected API access through Nginx.
- Perform manual checks of the main application workflows.
- Verify local inference and retrieval where applicable.
- Review secrets, generated files, and repository exclusions.
- Confirm that documentation matches the actual implementation.

A release should only be considered ready after the relevant checks have been executed successfully against the final code.