
import pytest

from backend.retrieval.base import RetrievalProvider
from backend.retrieval.document import RetrievedDocument
from backend.retrieval.service import ConditionalRetrievalService


class FakeRetrievalProvider(RetrievalProvider):
    def __init__(self, documents):
        self.documents = documents

    async def retrieve(self, query, limit=5):
        return self.documents[:limit]


@pytest.mark.asyncio
async def test_accepts_good_retrieval_context():
    provider = FakeRetrievalProvider([
        RetrievedDocument("Relevant content", "doc1", 0.90),
        RetrievedDocument("Related content", "doc2", 0.80),
    ])

    service = ConditionalRetrievalService(provider)
    result = await service.retrieve("test query")

    assert result.quality.accepted is True
    assert len(result.documents) == 2
    assert "Relevant content" in result.context


@pytest.mark.asyncio
async def test_rejects_poor_retrieval_context():
    provider = FakeRetrievalProvider([
        RetrievedDocument("Unrelated content", "doc1", 0.30),
    ])

    service = ConditionalRetrievalService(provider)
    result = await service.retrieve("test query")

    assert result.quality.accepted is False
    assert result.documents == []
    assert result.context == ""


@pytest.mark.asyncio
async def test_handles_no_documents():
    provider = FakeRetrievalProvider([])

    service = ConditionalRetrievalService(provider)
    result = await service.retrieve("test query")

    assert result.quality.accepted is False
    assert result.context == ""


@pytest.mark.asyncio
async def test_rejects_empty_query():
    service = ConditionalRetrievalService(FakeRetrievalProvider([]))

    with pytest.raises(ValueError):
        await service.retrieve("   ")


@pytest.mark.asyncio
async def test_context_excludes_low_scoring_documents():
    provider = FakeRetrievalProvider([
        RetrievedDocument("Useful content", "doc1", 0.90),
        RetrievedDocument("Weak content", "doc2", 0.30),
    ])

    service = ConditionalRetrievalService(provider)
    result = await service.retrieve("test query")

    assert len(result.documents) == 1
    assert "Useful content" in result.context
    assert "Weak content" not in result.context
