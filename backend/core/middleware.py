
import logging
import time
from uuid import uuid4

import structlog
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response


logger = logging.getLogger("neuroroute.middleware")


class RequestSizeLimitMiddleware:
    """
    ASGI middleware that limits incoming HTTP request body size.

    Requests exceeding the configured limit receive HTTP 413.
    """

    def __init__(self, app, max_body_size: int = 10 * 1024 * 1024):
        if max_body_size < 1:
            raise ValueError("max_body_size must be at least 1 byte.")

        self.app = app
        self.max_body_size = max_body_size

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        content_length = None

        for header_name, header_value in scope.get("headers", []):
            if header_name.lower() == b"content-length":
                try:
                    content_length = int(header_value)
                except ValueError:
                    response = JSONResponse(
                        status_code=400,
                        content={
                            "detail": "Invalid Content-Length header."
                        },
                    )
                    await response(scope, receive, send)
                    return
                break

        if content_length is not None:
            if content_length < 0:
                response = JSONResponse(
                    status_code=400,
                    content={
                        "detail": "Invalid Content-Length header."
                    },
                )
                await response(scope, receive, send)
                return

            if content_length > self.max_body_size:
                response = JSONResponse(
                    status_code=413,
                    content={
                        "detail": "Request body exceeds the maximum allowed size."
                    },
                )
                await response(scope, receive, send)
                return

        body_chunks = []
        total_size = 0

        while True:
            message = await receive()

            if message["type"] == "http.disconnect":
                return

            if message["type"] != "http.request":
                continue

            chunk = message.get("body", b"")
            total_size += len(chunk)

            if total_size > self.max_body_size:
                response = JSONResponse(
                    status_code=413,
                    content={
                        "detail": "Request body exceeds the maximum allowed size."
                    },
                )
                await response(scope, receive, send)
                return

            body_chunks.append(chunk)

            if not message.get("more_body", False):
                break

        request_body = b"".join(body_chunks)
        body_sent = False

        async def receive_with_body():
            nonlocal body_sent

            if not body_sent:
                body_sent = True
                return {
                    "type": "http.request",
                    "body": request_body,
                    "more_body": False,
                }

            return {"type": "http.disconnect"}

        await self.app(scope, receive_with_body, send)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """
    Adds request IDs and structured request logging.
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        request_id = str(uuid4())
        request.state.request_id = request_id

        start_time = time.perf_counter()

        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            request_id=request_id,
        )

        try:
            response = await call_next(request)

            duration_ms = (
                time.perf_counter() - start_time
            ) * 1000

            logger.info(
                "http_request_completed",
                extra={
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": round(duration_ms, 2),
                },
            )

            response.headers["X-Request-ID"] = request_id

            return response

        except Exception:
            duration_ms = (
                time.perf_counter() - start_time
            ) * 1000

            logger.exception(
                "http_request_failed",
                extra={
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "duration_ms": round(duration_ms, 2),
                },
            )

            raise

        finally:
            structlog.contextvars.clear_contextvars()
