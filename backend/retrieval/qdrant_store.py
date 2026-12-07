
import inspect
from typing import Any

from qdrant_client import AsyncQdrantClient, QdrantClient, models


class QdrantStore:
    """Manage the persistent Qdrant collection used by NeuroRoute."""

    def __init__(
        self,
        client: QdrantClient | AsyncQdrantClient,
        collection_name: str = "neuroroute_documents",
        vector_size: int = 768,
    ):
        if not collection_name.strip():
            raise ValueError("Collection name cannot be empty")

        if vector_size <= 0:
            raise ValueError("Vector size must be positive")

        self.client = client
        self.collection_name = collection_name
        self.vector_size = vector_size

    async def _resolve(self, result: Any) -> Any:
        """Support both synchronous and asynchronous Qdrant clients."""
        if inspect.isawaitable(result):
            return await result
        return result

    async def initialize(self) -> None:
        """Create the collection if it does not exist."""

        result = await self._resolve(self.client.get_collections())

        exists = any(
            collection.name == self.collection_name
            for collection in result.collections
        )

        if not exists:
            await self._resolve(
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.vector_size,
                        distance=models.Distance.COSINE,
                    ),
                )
            )

    async def health_check(self) -> bool:
        """Check whether the collection exists."""

        result = await self._resolve(self.client.get_collections())

        return any(
            collection.name == self.collection_name
            for collection in result.collections
        )

    async def count_documents(self) -> int:
        """Return the exact number of indexed document points."""

        result = await self._resolve(
            self.client.count(
                collection_name=self.collection_name,
                exact=True,
            )
        )

        return result.count

    async def list_documents(
        self,
        limit: int = 20,
        offset: str | int | None = None,
    ) -> dict:
        """Retrieve indexed documents using Qdrant cursor pagination."""

        if limit < 1 or limit > 100:
            raise ValueError("Limit must be between 1 and 100")

        result = await self._resolve(
            self.client.scroll(
                collection_name=self.collection_name,
                limit=limit,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
        )

        points, next_page_offset = result

        documents = []

        for point in points:
            payload = point.payload or {}

            documents.append(
                {
                    "id": str(point.id),
                    "content": payload.get("content", ""),
                    "source": payload.get("source", ""),
                    "metadata": payload.get("metadata") or {},
                }
            )

        return {
            "documents": documents,
            "next_page_offset": (
                str(next_page_offset)
                if next_page_offset is not None
                else None
            ),
        }

    async def delete_document(self, document_id: str) -> bool:
        """Delete a document by its Qdrant point ID."""

        if not document_id.strip():
            raise ValueError("Document ID cannot be empty")

        existing = await self._resolve(
            self.client.retrieve(
                collection_name=self.collection_name,
                ids=[document_id],
                with_payload=False,
                with_vectors=False,
            )
        )

        if not existing:
            return False

        await self._resolve(
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.PointIdsList(
                    points=[document_id],
                ),
                wait=True,
            )
        )

        return True
