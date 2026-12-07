
from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalQualityResult:
    accepted: bool
    score: float
    relevant_chunks: int
    reason: str


class RetrievalQualityEvaluator:
    """Evaluate whether retrieved context is useful enough for inference."""

    def __init__(
        self,
        minimum_score: float = 0.65,
        minimum_relevant_chunks: int = 1,
    ):
        if not 0 <= minimum_score <= 1:
            raise ValueError("minimum_score must be between 0 and 1")

        if minimum_relevant_chunks < 1:
            raise ValueError("minimum_relevant_chunks must be at least 1")

        self.minimum_score = minimum_score
        self.minimum_relevant_chunks = minimum_relevant_chunks

    def evaluate(self, scores: list[float]) -> RetrievalQualityResult:
        """Evaluate similarity scores returned by a retriever."""

        if not scores:
            return RetrievalQualityResult(
                accepted=False,
                score=0.0,
                relevant_chunks=0,
                reason="No documents were retrieved.",
            )

        if any(not 0 <= score <= 1 for score in scores):
            raise ValueError("All retrieval scores must be between 0 and 1")

        relevant_scores = [
            score for score in scores
            if score >= self.minimum_score
        ]

        average_score = sum(relevant_scores) / len(relevant_scores) if (
            relevant_scores
        ) else 0.0

        if len(relevant_scores) < self.minimum_relevant_chunks:
            return RetrievalQualityResult(
                accepted=False,
                score=round(average_score, 4),
                relevant_chunks=len(relevant_scores),
                reason="Insufficient relevant documents.",
            )

        return RetrievalQualityResult(
            accepted=True,
            score=round(average_score, 4),
            relevant_chunks=len(relevant_scores),
            reason="Retrieval quality is sufficient.",
        )
