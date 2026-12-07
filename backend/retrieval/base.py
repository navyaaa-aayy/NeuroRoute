
from abc import ABC, abstractmethod

from backend.retrieval.document import RetrievedDocument


class RetrievalProvider(ABC):
    """Interface for document retrieval providers."""

    @abstractmethod
    async def retrieve(
        self,
        query: str,
        limit: int = 5,
    ) -> list[RetrievedDocument]:
        """Retrieve relevant document chunks for a query."""
        raise NotImplementedError
