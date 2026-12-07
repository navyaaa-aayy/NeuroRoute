
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.responses import JSONResponse

from backend.core.middleware import RequestSizeLimitMiddleware


@pytest.fixture
def client():
    app = FastAPI()

    @app.post("/upload")
    async def upload():
        return JSONResponse(
            status_code=200,
            content={"message": "Request accepted"},
        )

    app.add_middleware(
        RequestSizeLimitMiddleware,
        max_body_size=100,
    )

    return TestClient(app)


def test_request_within_size_limit_is_accepted(client):
    response = client.post(
        "/upload",
        content=b"x" * 100,
    )

    assert response.status_code == 200
    assert response.json()["message"] == "Request accepted"


def test_request_exceeding_size_limit_returns_413(client):
    response = client.post(
        "/upload",
        content=b"x" * 101,
    )

    assert response.status_code == 413
    assert response.json()["detail"] == (
        "Request body exceeds the maximum allowed size."
    )


def test_invalid_content_length_returns_400(client):
    async def send_request(scope, receive, send):
        await client.app(scope, receive, send)

    response = client.post(
        "/upload",
        content=b"x",
        headers={"Content-Length": "invalid"},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Invalid Content-Length header."
    )


def test_negative_content_length_returns_400(client):
    response = client.post(
        "/upload",
        content=b"",
        headers={"Content-Length": "-1"},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Invalid Content-Length header."
    )


def test_request_without_content_length_is_checked(client):
    response = client.post(
        "/upload",
        content=b"x" * 101,
        headers={"Transfer-Encoding": "chunked"},
    )

    assert response.status_code == 413


def test_non_http_scope_passes_through():
    called = {"value": False}

    async def downstream_app(scope, receive, send):
        called["value"] = True

    middleware = RequestSizeLimitMiddleware(
        downstream_app,
        max_body_size=100,
    )

    async def receive():
        return {"type": "websocket.connect"}

    async def send(message):
        pass

    import asyncio

    asyncio.run(
        middleware(
            {"type": "websocket"},
            receive,
            send,
        )
    )

    assert called["value"] is True


def test_invalid_size_configuration_is_rejected():
    with pytest.raises(ValueError):
        RequestSizeLimitMiddleware(
            lambda scope, receive, send: None,
            max_body_size=0,
        )
