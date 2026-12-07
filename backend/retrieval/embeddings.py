
from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    """Interface for text embedding providers."""

    @abstractmethod
    async def embed(self, text: str) -> list[float]:
        """Convert text into a numerical embedding vector."""
        raise NotImplementedError
