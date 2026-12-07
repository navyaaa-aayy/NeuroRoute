
from typing import Any

from pydantic import BaseModel, Field, field_validator


class DocumentInput(BaseModel):
    """A document submitted for indexing."""

    content: str = Field(
        min_length=1,
        max_length=20000,
        description="Text content to embed and index.",
    )
    source: str = Field(
        min_length=1,
        max_length=500,
        description="Document name or source identifier.",
    )
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("content", "source")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Value cannot contain only whitespace.")
        return value.strip()


class IndexDocumentsRequest(BaseModel):
    """Batch request for document indexing."""

    documents: list[DocumentInput] = Field(
        min_length=1,
        max_length=50,
        description="Documents to add to the retrieval index.",
    )
