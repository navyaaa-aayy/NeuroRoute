
import pytest

from backend.retrieval.quality import RetrievalQualityEvaluator


def test_accepts_relevant_documents():
    evaluator = RetrievalQualityEvaluator()

    result = evaluator.evaluate([0.82, 0.74, 0.31])

    assert result.accepted is True
    assert result.relevant_chunks == 2
    assert result.score == 0.78


def test_rejects_low_quality_documents():
    evaluator = RetrievalQualityEvaluator()

    result = evaluator.evaluate([0.30, 0.42, 0.50])

    assert result.accepted is False
    assert result.relevant_chunks == 0


def test_rejects_empty_results():
    evaluator = RetrievalQualityEvaluator()

    result = evaluator.evaluate([])

    assert result.accepted is False
    assert result.score == 0.0
    assert result.relevant_chunks == 0


def test_rejects_invalid_scores():
    evaluator = RetrievalQualityEvaluator()

    with pytest.raises(ValueError):
        evaluator.evaluate([0.8, 1.2])


def test_custom_quality_threshold():
    evaluator = RetrievalQualityEvaluator(minimum_score=0.8)

    result = evaluator.evaluate([0.85, 0.75])

    assert result.accepted is True
    assert result.relevant_chunks == 1


def test_invalid_threshold_is_rejected():
    with pytest.raises(ValueError):
        RetrievalQualityEvaluator(minimum_score=1.5)
