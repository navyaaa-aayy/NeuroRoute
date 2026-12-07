
import inspect
from uuid import uuid4

from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.models import PointStruct

from backend.retrieval.document import RetrievedDocument
from backend.retrieval.embeddings import EmbeddingProvider


class QdrantDocumentIndexer:
    """Generate embeddings and store document chunks in Qdrant."""

    def __init__(
        self,
        client: QdrantClient | AsyncQdrantClient,
        collection_name: str,
        embedding_provider: EmbeddingProvider,
    ):
        self.client = client
        self.collection_name = collection_name
        self.embedding_provider = embedding_provider

    async def index_documents(
        self,
        documents: list[RetrievedDocument],
    ) -> int:
        if not documents:
            return 0

        points = []

        for document in documents:
            vector = await self.embedding_provider.embed(
                document.content
            )

            points.append(
                PointStruct(
                    id=str(uuid4()),
                    vector=vector,
                    payload={
                        "content": document.content,
                        "source": document.source,
                        "metadata": document.metadata,
                    },
                )
            )

        result = self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

        if inspect.isawaitable(result):
            await result

        return len(points)
