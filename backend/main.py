
from contextlib import asynccontextmanager
from uuid import uuid4

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.api.routes import (
    analyze,
    benchmark,
    documents,
    health,
    history,
    infer,
    models,
    routing,
    tools,
)
from backend.core.config import settings
from backend.core.logging_config import configure_logging
from backend.core.middleware import (
    RequestLoggingMiddleware,
    RequestSizeLimitMiddleware,
)
from backend.database.init import initialize_database


configure_logging()

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(
        "application_startup",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
    )

    try:
        initialize_database()

        logger.info("database_initialized")

        yield

    finally:
        try:
            infer.qdrant_client.close()
            logger.info("qdrant_client_closed")
        except Exception:
            logger.exception("qdrant_client_close_failed")

        logger.info("application_shutdown")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Adaptive AI inference and compute orchestration platform.",
    debug=False,
    lifespan=lifespan,
)


@app.exception_handler(Exception)
async def global_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None)

    if not request_id:
        request_id = str(uuid4())

    logger.error(
        "unhandled_application_exception",
        request_id=request_id,
        path=request.url.path,
        method=request.method,
        error_type=type(exc).__name__,
        exc_info=(
            type(exc),
            exc,
            exc.__traceback__,
        ),
    )

    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "error": {
                "code": "INTERNAL_SERVER_ERROR",
                "message": "An unexpected server error occurred.",
            },
            "request_id": request_id,
        },
        headers={
            "X-Request-ID": request_id,
        },
    )


app.add_middleware(
    RequestSizeLimitMiddleware,
    max_body_size=settings.MAX_REQUEST_BODY_SIZE,
)

app.add_middleware(RequestLoggingMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in settings.CORS_ORIGINS.split(",")
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# API routers
app.include_router(health.router, prefix="/api/v1")
app.include_router(analyze.router, prefix="/api/v1")
app.include_router(routing.router, prefix="/api/v1")
app.include_router(infer.router, prefix="/api/v1")
app.include_router(models.router, prefix="/api/v1")
app.include_router(documents.router, prefix="/api/v1")
app.include_router(tools.router, prefix="/api/v1")
app.include_router(benchmark.router, prefix="/api/v1")
app.include_router(history.router, prefix="/api/v1")


@app.get("/")
async def root():
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "running",
    }


@app.get("/info")
async def application_info():
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "environment": settings.APP_ENV,
        "api_prefix": "/api/v1",
        "features": [
            "complexity_analysis",
            "dynamic_model_routing",
            "provider_agnostic_inference",
            "retry_and_fallback",
            "retrieval_augmented_generation",
            "document_indexing",
            "tool_registry",
            "isolated_python_execution",
            "controlled_tool_execution",
            "request_size_protection",
            "inference_observability",
            "model_benchmarking",
            "database_persistence",
            "execution_history",
            "model_registry",
        ],
        "endpoints": [
            "/api/v1/health",
            "/api/v1/metrics",
            "/api/v1/analyze",
            "/api/v1/routing",
            "/api/v1/infer",
            "/api/v1/models",
            "/api/v1/documents/index",
            "/api/v1/tools/execute",
            "/api/v1/benchmark/run",
            "/api/v1/history/inferences",
            "/api/v1/history/inferences/{record_id}",
            "/api/v1/history/benchmarks",
            "/api/v1/history/benchmarks/{run_id}",
        ],
    }
