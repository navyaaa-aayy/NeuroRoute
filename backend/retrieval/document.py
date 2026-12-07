
from dataclasses import dataclass, field


@dataclass(frozen=True)
class RetrievedDocument:
    """A document chunk returned by a retrieval provider."""

    content: str
    source: str
    score: float
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.content.strip():
            raise ValueError("Document content cannot be empty")

        if not self.source.strip():
            raise ValueError("Document source cannot be empty")

        if not 0 <= self.score <= 1:
            raise ValueError("Document score must be between 0 and 1")
