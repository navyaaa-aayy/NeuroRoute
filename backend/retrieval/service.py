
from dataclasses import dataclass

from backend.retrieval.base import RetrievalProvider
from backend.retrieval.document import RetrievedDocument
from backend.retrieval.quality import (
    RetrievalQualityEvaluator,
    RetrievalQualityResult,
)


@dataclass(frozen=True)
class RetrievalResult:
    documents: list[RetrievedDocument]
    quality: RetrievalQualityResult
    context: str


class ConditionalRetrievalService:
    """Retrieve context only when retrieval quality is sufficient."""

    def __init__(
        self,
        provider: RetrievalProvider,
        evaluator: RetrievalQualityEvaluator | None = None,
    ):
        self.provider = provider
        self.evaluator = evaluator or RetrievalQualityEvaluator()

    async def retrieve(
        self,
        query: str,
        limit: int = 5,
    ) -> RetrievalResult:
        if not query.strip():
            raise ValueError("Query cannot be empty")

        if limit < 1:
            raise ValueError("Limit must be at least 1")

        documents = await self.provider.retrieve(
            query=query,
            limit=limit,
        )

        quality = self.evaluator.evaluate(
            [document.score for document in documents]
        )

        if not quality.accepted:
            return RetrievalResult(
                documents=[],
                quality=quality,
                context="",
            )

        context = "\n\n".join(
            f"Source: {document.source}\n{document.content}"
            for document in documents
            if document.score >= self.evaluator.minimum_score
        )

        return RetrievalResult(
            documents=[
                document for document in documents
                if document.score >= self.evaluator.minimum_score
            ],
            quality=quality,
            context=context,
        )
