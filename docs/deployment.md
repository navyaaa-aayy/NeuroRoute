# NeuroRoute Deployment Guide

## 1. Overview

NeuroRoute supports local development and containerized production deployment using Docker Compose.

The production setup contains:

- FastAPI backend.
- React frontend served by Nginx.
- Persistent Docker volume for application data.
- Host-based Ollama integration for local inference.
- Server-side API key forwarding through Nginx.

The default Docker deployment publishes frontend and backend ports on localhost.

## 2. Prerequisites

Install the following tools:

- Python 3.11
- Node.js 22 and npm
- Docker Desktop with Docker Compose
- Ollama
- Git

Verify the installations:

```powershell
python --version
node --version
npm --version
docker --version
docker compose version
ollama --version
```

Ensure Docker Desktop is running before executing Docker commands.

## 3. Environment Configuration

The project includes an `.env.example` template.

From the project root, create the local environment file:

```powershell
Copy-Item .env.example .env
```

Open `.env` and replace the placeholder API key with a securely generated value.

The configuration includes:

```env
APP_ENV=production
DEBUG=false
LOG_LEVEL=INFO
TOOL_API_KEY=replace-with-a-secure-generated-key
MAX_REQUEST_BODY_SIZE=10485760
CORS_ORIGINS=http://localhost:3000,http://localhost:5173
OLLAMA_BASE_URL=http://localhost:11434
```

The Docker Compose deployment requires `TOOL_API_KEY` to be configured.

Keep the actual API key in the local `.env` file. Never commit `.env` or share its contents.

**Important:** Do not overwrite an existing working `.env` file when updating the project. Preserve its configured secrets and environment values.

## 4. Prepare Ollama

Start Ollama on the host machine and download the models used by the local setup:

```powershell
ollama pull qwen2.5:1.5b
ollama pull nomic-embed-text
```

Verify that the models are available:

```powershell
ollama list
```

The backend container accesses the host Ollama service through:

```text
http://host.docker.internal:11434
```

Ollama must remain running on the host for local inference and embedding operations.

## 5. Validate Docker Compose Configuration

Run commands from the project root:

```powershell
docker compose --env-file .env -f deployment/docker-compose.yml config --quiet
```

A successful command validates the Compose configuration without printing the resolved configuration.

Use `--env-file .env` with Compose commands because the Compose file is stored in the `deployment` directory while the environment file is in the project root.

## 6. Build Production Images

From the project root:

```powershell
docker compose --env-file .env -f deployment/docker-compose.yml build
```

This builds:

- The FastAPI backend image.
- The React frontend production build.
- The Nginx frontend image.

## 7. Start the Application

Run:

```powershell
docker compose --env-file .env -f deployment/docker-compose.yml up -d
```

Check service status:

```powershell
docker compose --env-file .env -f deployment/docker-compose.yml ps
```

Both services should report healthy status after their health checks succeed.

## 8. Access the Application

| Component | URL |
|---|---|
| Frontend | http://localhost:3000 |
| Backend API | http://localhost:8000 |
| Backend API docs | http://localhost:8000/docs |
| Frontend API proxy | http://localhost:3000/api/v1 |

The default deployment binds published ports to localhost.

The production Nginx configuration proxies `/api/v1/` requests to FastAPI. It does not currently expose Swagger documentation through the frontend port.

## 9. Verify Deployment

Check backend health directly:

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/api/v1/health"
```

Check frontend availability:

```powershell
Invoke-WebRequest -Uri "http://localhost:3000" -UseBasicParsing
```

Check API health through the frontend proxy:

```powershell
Invoke-RestMethod -Uri "http://localhost:3000/api/v1/health"
```

Inspect service logs:

```powershell
docker compose --env-file .env -f deployment/docker-compose.yml logs --tail 100
```

Inspect only backend logs:

```powershell
docker compose --env-file .env -f deployment/docker-compose.yml logs --tail 100 neuroroute-api
```

Inspect only frontend logs:

```powershell
docker compose --env-file .env -f deployment/docker-compose.yml logs --tail 100 neuroroute-frontend
```

## 10. Stop and Restart Services

Stop services without deleting persistent data:

```powershell
docker compose --env-file .env -f deployment/docker-compose.yml down
```

Start them again:

```powershell
docker compose --env-file .env -f deployment/docker-compose.yml up -d
```

Restart services:

```powershell
docker compose --env-file .env -f deployment/docker-compose.yml restart
```

**Important:** Do not use `docker compose down -v` for normal shutdown. The `-v` option removes named volumes and can permanently delete persisted application data.

## 11. Rebuild After Code Changes

Rebuild and recreate the services:

```powershell
docker compose --env-file .env -f deployment/docker-compose.yml up -d --build
```

Check the service status afterward:

```powershell
docker compose --env-file .env -f deployment/docker-compose.yml ps
```

## 12. Persistent Data

The Compose deployment defines the named volume:

```text
neuroroute_data
```

It stores:

- SQLite application database at `/app/data/neuroroute.db`.
- Qdrant vector-storage data at `/app/data/qdrant_storage`.

The volume allows application data to survive ordinary container recreation and restart operations.

Inspect the volume:

```powershell
docker volume inspect neuroroute_data
```

Do not manually remove Qdrant storage or database files while the application is running.

For backups, stop or otherwise quiesce the application before copying its persistent data, and verify that the backup can be restored. Do not delete the volume as a routine maintenance operation.

## 13. Security Considerations

- Keep `.env` outside version control.
- Use a strong API key.
- Do not expose secrets through frontend build variables.
- Keep production ports bound to localhost unless external access is deliberately configured.
- Review CORS settings before exposing the application.
- Keep Docker images and dependencies updated.
- Review logs before sharing them because they may contain operational information.
- Back up persistent data before performing maintenance.
- Restrict access to the Docker daemon and host machine.

## 14. Troubleshooting

### Backend container is unhealthy

Inspect backend logs:

```powershell
docker compose --env-file .env -f deployment/docker-compose.yml logs neuroroute-api
```

Check whether the configured port is already occupied and verify the application health endpoint.

### Frontend cannot reach the API

Inspect Nginx logs:

```powershell
docker compose --env-file .env -f deployment/docker-compose.yml logs neuroroute-frontend
```

Verify that the backend container is healthy and that the Compose service name and proxy configuration are correct.

### API authentication fails through Nginx

Verify that `TOOL_API_KEY` is configured in the project root `.env` file and that the frontend container was recreated after environment changes.

Do not share the API key when troubleshooting.

### Ollama connection fails

Verify that Ollama is running on the host:

```powershell
ollama list
```

Confirm that the backend uses:

```text
http://host.docker.internal:11434
```

Also verify that the required chat and embedding models are installed.

### Application data appears unavailable

Check that the `neuroroute_data` volume is mounted and that the backend uses the configured persistent paths.

Avoid deleting or recreating the volume as a troubleshooting shortcut.