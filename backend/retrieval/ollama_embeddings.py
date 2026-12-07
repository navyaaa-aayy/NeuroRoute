
import httpx

from backend.core.config import settings
from backend.retrieval.embeddings import EmbeddingProvider


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Generate text embeddings using a local Ollama model."""

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str | None = None,
        timeout: float = 60.0,
    ):
        self.model = model
        self.base_url = (
            base_url or settings.OLLAMA_BASE_URL
        ).rstrip("/")
        self.timeout = timeout

    async def embed(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Text cannot be empty")

        url = f"{self.base_url}/api/embeddings"

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                url,
                json={
                    "model": self.model,
                    "prompt": text,
                },
            )
            response.raise_for_status()
            data = response.json()

        embedding = data.get("embedding")

        if not isinstance(embedding, list) or not embedding:
            raise ValueError("Ollama returned an invalid embedding")

        if any(
            not isinstance(value, (int, float))
            for value in embedding
        ):
            raise ValueError("Embedding contains invalid values")

        return [float(value) for value in embedding]
