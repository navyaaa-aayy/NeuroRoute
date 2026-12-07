
import pytest
from qdrant_client import AsyncQdrantClient

from backend.retrieval.document import RetrievedDocument
from backend.retrieval.embeddings import EmbeddingProvider
from backend.retrieval.indexer import QdrantDocumentIndexer
from backend.retrieval.qdrant_provider import QdrantRetrievalProvider
from backend.retrieval.qdrant_store import QdrantStore
from backend.retrieval.service import ConditionalRetrievalService


class FakeEmbeddingProvider(EmbeddingProvider):
    async def embed(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]


@pytest.mark.asyncio
async def test_qdrant_index_and_retrieve():
    client = AsyncQdrantClient(location=":memory:")

    try:
        store = QdrantStore(
            client=client,
            collection_name="test_documents",
            vector_size=4,
        )

        await store.initialize()
        assert await store.health_check() is True

        embeddings = FakeEmbeddingProvider()

        indexer = QdrantDocumentIndexer(
            client,
            "test_documents",
            embeddings,
        )

        count = await indexer.index_documents([
            RetrievedDocument(
                content="NeuroRoute dynamically selects AI models.",
                source="test-source",
                score=1.0,
            )
        ])

        assert count == 1

        provider = QdrantRetrievalProvider(
            client,
            "test_documents",
            embeddings,
        )

        service = ConditionalRetrievalService(provider)
        result = await service.retrieve("NeuroRoute model routing")

        assert result.quality.accepted is True
        assert len(result.documents) == 1
        assert "dynamically selects AI models" in result.context

    finally:
        await client.close()


@pytest.mark.asyncio
async def test_qdrant_count_documents():
    client = AsyncQdrantClient(location=":memory:")

    try:
        store = QdrantStore(
            client=client,
            collection_name="test_document_count",
            vector_size=4,
        )

        await store.initialize()

        assert await store.count_documents() == 0

        indexer = QdrantDocumentIndexer(
            client,
            "test_document_count",
            FakeEmbeddingProvider(),
        )

        await indexer.index_documents([
            RetrievedDocument(
                content="First indexed document.",
                source="first.md",
                score=1.0,
            ),
            RetrievedDocument(
                content="Second indexed document.",
                source="second.md",
                score=1.0,
            ),
        ])

        assert await store.count_documents() == 2

    finally:
        await client.close()


@pytest.mark.asyncio
async def test_qdrant_list_documents():
    client = AsyncQdrantClient(location=":memory:")

    try:
        store = QdrantStore(
            client=client,
            collection_name="test_document_list",
            vector_size=4,
        )

        await store.initialize()

        indexer = QdrantDocumentIndexer(
            client,
            "test_document_list",
            FakeEmbeddingProvider(),
        )

        await indexer.index_documents([
            RetrievedDocument(
                content="NeuroRoute architecture documentation.",
                source="architecture.md",
                score=1.0,
                metadata={"category": "architecture"},
            ),
            RetrievedDocument(
                content="NeuroRoute retrieval documentation.",
                source="retrieval.md",
                score=1.0,
                metadata={"category": "retrieval"},
            ),
        ])

        result = await store.list_documents(limit=10)

        assert len(result["documents"]) == 2
        assert result["next_page_offset"] is None

        sources = {
            document["source"]
            for document in result["documents"]
        }

        assert sources == {
            "architecture.md",
            "retrieval.md",
        }

        architecture_document = next(
            document
            for document in result["documents"]
            if document["source"] == "architecture.md"
        )

        assert architecture_document["id"]
        assert (
            architecture_document["content"]
            == "NeuroRoute architecture documentation."
        )
        assert architecture_document["metadata"] == {
            "category": "architecture"
        }

    finally:
        await client.close()


@pytest.mark.asyncio
async def test_qdrant_delete_document():
    client = AsyncQdrantClient(location=":memory:")

    try:
        store = QdrantStore(
            client=client,
            collection_name="test_document_delete",
            vector_size=4,
        )

        await store.initialize()

        indexer = QdrantDocumentIndexer(
            client,
            "test_document_delete",
            FakeEmbeddingProvider(),
        )

        await indexer.index_documents([
            RetrievedDocument(
                content="Document to delete.",
                source="delete-me.md",
                score=1.0,
            )
        ])

        result = await store.list_documents()

        assert len(result["documents"]) == 1

        document_id = result["documents"][0]["id"]

        deleted = await store.delete_document(document_id)

        assert deleted is True
        assert await store.count_documents() == 0

        deleted_again = await store.delete_document(document_id)

        assert deleted_again is False

    finally:
        await client.close()


@pytest.mark.asyncio
async def test_qdrant_rejects_invalid_document_list_limit():
    client = AsyncQdrantClient(location=":memory:")

    try:
        store = QdrantStore(
            client=client,
            collection_name="test_invalid_limit",
            vector_size=4,
        )

        await store.initialize()

        with pytest.raises(ValueError, match="Limit must be between 1 and 100"):
            await store.list_documents(limit=0)

    finally:
        await client.close()


@pytest.mark.asyncio
async def test_qdrant_rejects_empty_document_id():
    client = AsyncQdrantClient(location=":memory:")

    try:
        store = QdrantStore(
            client=client,
            collection_name="test_empty_document_id",
            vector_size=4,
        )

        await store.initialize()

        with pytest.raises(ValueError, match="Document ID cannot be empty"):
            await store.delete_document(" ")

    finally:
        await client.close()
