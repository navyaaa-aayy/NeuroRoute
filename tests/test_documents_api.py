
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.api.routes import documents as documents_route


TEST_API_KEY = "test-neuroroute-api-key"


@pytest.fixture(autouse=True)
def configure_test_authentication(monkeypatch):
    """Configure an isolated API key for document API tests."""

    from backend.core.config import settings

    monkeypatch.setattr(
        settings,
        "TOOL_API_KEY",
        TEST_API_KEY,
    )


@pytest.fixture
def authenticated_client():
    return TestClient(
        app,
        headers={"X-API-Key": TEST_API_KEY},
    )


@pytest.fixture
def mock_document_services(monkeypatch):
    mock_initialize = AsyncMock()
    mock_index_documents = AsyncMock(return_value=2)

    monkeypatch.setattr(
        documents_route.qdrant_store,
        "initialize",
        mock_initialize,
    )

    monkeypatch.setattr(
        documents_route.document_indexer,
        "index_documents",
        mock_index_documents,
    )

    return mock_initialize, mock_index_documents


def test_index_documents_success(
    authenticated_client,
    mock_document_services,
):
    mock_initialize, mock_index_documents = mock_document_services

    payload = {
        "documents": [
            {
                "content": "NeuroRoute uses adaptive model routing.",
                "source": "architecture.md",
                "metadata": {"category": "architecture"},
            },
            {
                "content": "NeuroRoute supports retrieval augmented generation.",
                "source": "rag.md",
                "metadata": {"category": "retrieval"},
            },
        ]
    }

    response = authenticated_client.post(
        "/api/v1/documents/index",
        json=payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"
    assert data["indexed_documents"] == 2
    assert data["message"] == "Documents indexed successfully."
    assert data["request_id"]

    assert response.headers["X-Request-ID"] == data["request_id"]

    mock_initialize.assert_awaited_once()
    mock_index_documents.assert_awaited_once()


def test_index_documents_passes_correct_document_data(
    authenticated_client,
    mock_document_services,
):
    _, mock_index_documents = mock_document_services

    payload = {
        "documents": [
            {
                "content": "NeuroRoute dynamically selects models.",
                "source": "routing.md",
                "metadata": {"topic": "routing"},
            }
        ]
    }

    response = authenticated_client.post(
        "/api/v1/documents/index",
        json=payload,
    )

    assert response.status_code == 200

    indexed_documents = mock_index_documents.await_args.args[0]

    assert len(indexed_documents) == 1

    document = indexed_documents[0]

    assert document.content == (
        "NeuroRoute dynamically selects models."
    )
    assert document.source == "routing.md"
    assert document.score == 1.0
    assert document.metadata == {"topic": "routing"}


def test_index_documents_initialization_failure(
    authenticated_client,
    monkeypatch,
):
    mock_initialize = AsyncMock(
        side_effect=RuntimeError("Qdrant unavailable")
    )
    mock_index_documents = AsyncMock()

    monkeypatch.setattr(
        documents_route.qdrant_store,
        "initialize",
        mock_initialize,
    )

    monkeypatch.setattr(
        documents_route.document_indexer,
        "index_documents",
        mock_index_documents,
    )

    response = authenticated_client.post(
        "/api/v1/documents/index",
        json={
            "documents": [
                {
                    "content": "Test document",
                    "source": "test.md",
                }
            ]
        },
    )

    assert response.status_code == 503

    data = response.json()["detail"]

    assert data["status"] == "error"
    assert data["error"]["code"] == "DOCUMENT_INDEXING_FAILED"
    assert data["request_id"]

    assert response.headers["X-Request-ID"] == data["request_id"]

    mock_initialize.assert_awaited_once()
    mock_index_documents.assert_not_awaited()


def test_index_documents_indexing_failure(
    authenticated_client,
    monkeypatch,
):
    mock_initialize = AsyncMock()
    mock_index_documents = AsyncMock(
        side_effect=RuntimeError("Embedding service unavailable")
    )

    monkeypatch.setattr(
        documents_route.qdrant_store,
        "initialize",
        mock_initialize,
    )

    monkeypatch.setattr(
        documents_route.document_indexer,
        "index_documents",
        mock_index_documents,
    )

    response = authenticated_client.post(
        "/api/v1/documents/index",
        json={
            "documents": [
                {
                    "content": "Test document",
                    "source": "test.md",
                }
            ]
        },
    )

    assert response.status_code == 503

    data = response.json()["detail"]

    assert data["status"] == "error"
    assert data["error"]["code"] == "DOCUMENT_INDEXING_FAILED"
    assert data["error"]["message"] == (
        "Documents could not be indexed. "
        "Check the embedding and retrieval services."
    )

    mock_initialize.assert_awaited_once()
    mock_index_documents.assert_awaited_once()


def test_index_documents_rejects_empty_document_list(
    authenticated_client,
):
    response = authenticated_client.post(
        "/api/v1/documents/index",
        json={"documents": []},
    )

    assert response.status_code == 422


def test_documents_endpoint_rejects_missing_api_key():
    unauthenticated_client = TestClient(app)

    response = unauthenticated_client.get(
        "/api/v1/documents"
    )

    assert response.status_code == 401


def test_list_documents_success(
    authenticated_client,
    monkeypatch,
):
    mock_initialize = AsyncMock()
    mock_list_documents = AsyncMock(
        return_value={
            "documents": [
                {
                    "id": "document-1",
                    "content": "NeuroRoute uses adaptive routing.",
                    "source": "architecture.md",
                    "metadata": {"category": "architecture"},
                }
            ],
            "next_page_offset": None,
        }
    )
    mock_count_documents = AsyncMock(return_value=5)

    monkeypatch.setattr(
        documents_route.qdrant_store,
        "initialize",
        mock_initialize,
    )
    monkeypatch.setattr(
        documents_route.qdrant_store,
        "list_documents",
        mock_list_documents,
    )
    monkeypatch.setattr(
        documents_route.qdrant_store,
        "count_documents",
        mock_count_documents,
    )

    response = authenticated_client.get(
        "/api/v1/documents?limit=20"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"
    assert data["total_documents"] == 5
    assert data["returned_documents"] == 1
    assert data["limit"] == 20
    assert data["next_page_offset"] is None
    assert data["documents"][0]["source"] == "architecture.md"

    mock_initialize.assert_awaited_once()
    mock_list_documents.assert_awaited_once_with(
        limit=20,
        offset=None,
    )
    mock_count_documents.assert_awaited_once()


def test_list_documents_passes_pagination(
    authenticated_client,
    monkeypatch,
):
    mock_initialize = AsyncMock()
    mock_list_documents = AsyncMock(
        return_value={
            "documents": [],
            "next_page_offset": None,
        }
    )
    mock_count_documents = AsyncMock(return_value=0)

    monkeypatch.setattr(
        documents_route.qdrant_store,
        "initialize",
        mock_initialize,
    )
    monkeypatch.setattr(
        documents_route.qdrant_store,
        "list_documents",
        mock_list_documents,
    )
    monkeypatch.setattr(
        documents_route.qdrant_store,
        "count_documents",
        mock_count_documents,
    )

    response = authenticated_client.get(
        "/api/v1/documents?limit=10&offset=cursor-123"
    )

    assert response.status_code == 200

    mock_list_documents.assert_awaited_once_with(
        limit=10,
        offset="cursor-123",
    )


def test_list_documents_rejects_invalid_limit(
    authenticated_client,
):
    response = authenticated_client.get(
        "/api/v1/documents?limit=101"
    )

    assert response.status_code == 422


def test_list_documents_qdrant_failure(
    authenticated_client,
    monkeypatch,
):
    monkeypatch.setattr(
        documents_route.qdrant_store,
        "initialize",
        AsyncMock(),
    )
    monkeypatch.setattr(
        documents_route.qdrant_store,
        "list_documents",
        AsyncMock(
            side_effect=RuntimeError("Qdrant unavailable")
        ),
    )

    response = authenticated_client.get(
        "/api/v1/documents"
    )

    assert response.status_code == 503
    assert response.json()["detail"]["status"] == "error"


def test_document_stats_success(
    authenticated_client,
    monkeypatch,
):
    mock_initialize = AsyncMock()
    mock_count_documents = AsyncMock(return_value=12)

    monkeypatch.setattr(
        documents_route.qdrant_store,
        "initialize",
        mock_initialize,
    )
    monkeypatch.setattr(
        documents_route.qdrant_store,
        "count_documents",
        mock_count_documents,
    )

    response = authenticated_client.get(
        "/api/v1/documents/stats"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"
    assert data["collection_name"] == "neuroroute_documents"
    assert data["total_documents"] == 12
    assert data["collection_available"] is True

    mock_initialize.assert_awaited_once()
    mock_count_documents.assert_awaited_once()


def test_document_stats_qdrant_failure(
    authenticated_client,
    monkeypatch,
):
    monkeypatch.setattr(
        documents_route.qdrant_store,
        "initialize",
        AsyncMock(
            side_effect=RuntimeError("Qdrant unavailable")
        ),
    )

    response = authenticated_client.get(
        "/api/v1/documents/stats"
    )

    assert response.status_code == 503
    assert response.json()["detail"]["status"] == "error"


def test_delete_document_success(
    authenticated_client,
    monkeypatch,
):
    mock_initialize = AsyncMock()
    mock_delete_document = AsyncMock(return_value=True)

    monkeypatch.setattr(
        documents_route.qdrant_store,
        "initialize",
        mock_initialize,
    )
    monkeypatch.setattr(
        documents_route.qdrant_store,
        "delete_document",
        mock_delete_document,
    )

    document_id = "document-123"

    response = authenticated_client.delete(
        f"/api/v1/documents/{document_id}"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"
    assert data["deleted_document_id"] == document_id
    assert data["message"] == "Document deleted successfully."

    mock_initialize.assert_awaited_once()
    mock_delete_document.assert_awaited_once_with(document_id)


def test_delete_document_not_found(
    authenticated_client,
    monkeypatch,
):
    monkeypatch.setattr(
        documents_route.qdrant_store,
        "initialize",
        AsyncMock(),
    )
    monkeypatch.setattr(
        documents_route.qdrant_store,
        "delete_document",
        AsyncMock(return_value=False),
    )

    response = authenticated_client.delete(
        "/api/v1/documents/missing-document"
    )

    assert response.status_code == 404
    assert response.json()["detail"]["message"] == "Document not found."


def test_delete_document_qdrant_failure(
    authenticated_client,
    monkeypatch,
):
    monkeypatch.setattr(
        documents_route.qdrant_store,
        "initialize",
        AsyncMock(),
    )
    monkeypatch.setattr(
        documents_route.qdrant_store,
        "delete_document",
        AsyncMock(
            side_effect=RuntimeError("Qdrant unavailable")
        ),
    )

    response = authenticated_client.delete(
        "/api/v1/documents/document-123"
    )

    assert response.status_code == 503
    assert response.json()["detail"]["status"] == "error"
