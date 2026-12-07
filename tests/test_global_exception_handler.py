
from fastapi.testclient import TestClient

from backend.main import app


client = TestClient(
    app,
    raise_server_exceptions=False,
)


def test_unexpected_exception_returns_safe_500_response():
    @app.get("/test-unexpected-error")
    async def trigger_unexpected_error():
        raise RuntimeError("Sensitive internal diagnostic information")

    try:
        response = client.get("/test-unexpected-error")

        assert response.status_code == 500

        data = response.json()

        assert data["status"] == "error"
        assert data["error"]["code"] == "INTERNAL_SERVER_ERROR"
        assert data["error"]["message"] == (
            "An unexpected server error occurred."
        )

        assert data["request_id"]
        assert data["request_id"] == response.headers["X-Request-ID"]

        assert "Sensitive internal diagnostic information" not in (
            response.text
        )

    finally:
        app.router.routes[:] = [
            route
            for route in app.router.routes
            if getattr(route, "path", None) != "/test-unexpected-error"
        ]
