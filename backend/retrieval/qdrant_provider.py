
import inspect

from qdrant_client import AsyncQdrantClient, QdrantClient

from backend.retrieval.base import RetrievalProvider
from backend.retrieval.document import RetrievedDocument
from backend.retrieval.embeddings import EmbeddingProvider


class QdrantRetrievalProvider(RetrievalProvider):
    """Retrieve relevant document chunks from Qdrant."""

    def __init__(
        self,
        client: QdrantClient | AsyncQdrantClient,
        collection_name: str,
        embedding_provider: EmbeddingProvider,
    ):
        if not collection_name.strip():
            raise ValueError("Collection name cannot be empty")

        self.client = client
        self.collection_name = collection_name
        self.embedding_provider = embedding_provider

    async def retrieve(
        self,
        query: str,
        limit: int = 5,
    ) -> list[RetrievedDocument]:
        if not query.strip():
            raise ValueError("Query cannot be empty")

        if limit < 1:
            raise ValueError("Limit must be at least 1")

        query_vector = await self.embedding_provider.embed(query)

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
            with_payload=True,
        )

        if inspect.isawaitable(results):
            results = await results

        documents = []

        for point in results.points:
            payload = point.payload or {}

            content = payload.get("content")
            source = payload.get("source", "unknown")
            metadata = payload.get("metadata", {})

            if not isinstance(content, str) or not content.strip():
                continue

            if not isinstance(source, str) or not source.strip():
                source = "unknown"

            if not isinstance(metadata, dict):
                metadata = {}

            documents.append(
                RetrievedDocument(
                    content=content,
                    source=source,
                    score=float(point.score),
                    metadata=metadata,
                )
            )

        return documents
