
import math

import pytest

from backend.evaluation.models import (
    EvaluationCase,
    EvaluationResult,
    EvaluationSummary,
)


@pytest.fixture
def evaluation_case():
    return EvaluationCase(
        case_id="case-001",
        prompt="Explain artificial intelligence.",
        expected_answer="AI enables machines to perform tasks requiring intelligence.",
    )


@pytest.fixture
def evaluation_result():
    return EvaluationResult(
        case_id="case-001",
        actual_answer="AI enables machines to perform intelligent tasks.",
        relevance_score=0.85,
        exact_match=False,
        passed=True,
        execution_duration_ms=120.5,
        provider="ollama",
    )


def test_evaluation_case_accepts_valid_data(evaluation_case):
    assert evaluation_case.case_id == "case-001"
    assert evaluation_case.category == "general"
    assert evaluation_case.metadata == {}


@pytest.mark.parametrize(
    "field,value",
    [
        ("case_id", ""),
        ("case_id", " "),
        ("case_id", None),
        ("prompt", ""),
        ("prompt", " "),
        ("prompt", None),
        ("expected_answer", ""),
        ("expected_answer", " "),
        ("expected_answer", None),
        ("category", ""),
        ("category", " "),
        ("category", None),
    ],
)
def test_evaluation_case_rejects_invalid_required_fields(field, value):
    values = {
        "case_id": "case-001",
        "prompt": "Explain AI.",
        "expected_answer": "AI is a field of computer science.",
        "category": "general",
    }
    values[field] = value

    with pytest.raises(ValueError):
        EvaluationCase(**values)


@pytest.mark.parametrize("metadata", [None, [], "metadata", 123])
def test_evaluation_case_rejects_non_dictionary_metadata(metadata):
    with pytest.raises(ValueError, match="metadata"):
        EvaluationCase(
            case_id="case-001",
            prompt="Explain AI.",
            expected_answer="AI is a field of computer science.",
            metadata=metadata,
        )


def test_evaluation_case_accepts_custom_category_and_metadata():
    case = EvaluationCase(
        case_id="case-002",
        prompt="What is machine learning?",
        expected_answer="Machine learning is a subset of AI.",
        category="technical",
        metadata={"difficulty": "medium", "source": "test"},
    )

    assert case.category == "technical"
    assert case.metadata["difficulty"] == "medium"


def test_evaluation_case_is_immutable(evaluation_case):
    with pytest.raises(AttributeError):
        evaluation_case.case_id = "changed"


def test_evaluation_result_accepts_valid_data(evaluation_result):
    assert evaluation_result.case_id == "case-001"
    assert evaluation_result.relevance_score == 0.85
    assert evaluation_result.passed is True
    assert evaluation_result.provider == "ollama"


@pytest.mark.parametrize(
    "score",
    [
        -0.01,
        1.01,
        float("nan"),
        float("inf"),
        float("-inf"),
        "0.5",
        True,
        None,
    ],
)
def test_evaluation_result_rejects_invalid_relevance_score(score):
    with pytest.raises(ValueError, match="relevance_score"):
        EvaluationResult(
            case_id="case-001",
            actual_answer="An answer.",
            relevance_score=score,
            exact_match=False,
            passed=True,
        )


@pytest.mark.parametrize("value", [1, 0, "true", None])
def test_evaluation_result_rejects_non_boolean_exact_match(value):
    with pytest.raises(ValueError, match="exact_match"):
        EvaluationResult(
            case_id="case-001",
            actual_answer="An answer.",
            relevance_score=0.5,
            exact_match=value,
            passed=True,
        )


@pytest.mark.parametrize("value", [1, 0, "true", None])
def test_evaluation_result_rejects_non_boolean_passed(value):
    with pytest.raises(ValueError, match="passed"):
        EvaluationResult(
            case_id="case-001",
            actual_answer="An answer.",
            relevance_score=0.5,
            exact_match=False,
            passed=value,
        )


@pytest.mark.parametrize(
    "duration",
    [
        -1,
        float("nan"),
        float("inf"),
        float("-inf"),
        "120",
        True,
        None,
    ],
)
def test_evaluation_result_rejects_invalid_execution_duration(duration):
    with pytest.raises(ValueError, match="execution_duration_ms"):
        EvaluationResult(
            case_id="case-001",
            actual_answer="An answer.",
            relevance_score=0.5,
            exact_match=False,
            passed=True,
            execution_duration_ms=duration,
        )


@pytest.mark.parametrize("provider", ["", " ", 123, True])
def test_evaluation_result_rejects_invalid_provider(provider):
    with pytest.raises(ValueError, match="provider"):
        EvaluationResult(
            case_id="case-001",
            actual_answer="An answer.",
            relevance_score=0.5,
            exact_match=False,
            passed=True,
            provider=provider,
        )


@pytest.mark.parametrize("error", [123, True, [], {}])
def test_evaluation_result_rejects_non_string_error(error):
    with pytest.raises(ValueError, match="error"):
        EvaluationResult(
            case_id="case-001",
            actual_answer="An answer.",
            relevance_score=0.5,
            exact_match=False,
            passed=False,
            error=error,
        )


@pytest.mark.parametrize("case_id", ["", " ", None])
def test_evaluation_result_rejects_invalid_case_id(case_id):
    with pytest.raises(ValueError, match="case_id"):
        EvaluationResult(
            case_id=case_id,
            actual_answer="An answer.",
            relevance_score=0.5,
            exact_match=False,
            passed=True,
        )


@pytest.mark.parametrize("answer", [None, 123, [], {}])
def test_evaluation_result_rejects_non_string_answer(answer):
    with pytest.raises(ValueError, match="actual_answer"):
        EvaluationResult(
            case_id="case-001",
            actual_answer=answer,
            relevance_score=0.5,
            exact_match=False,
            passed=True,
        )


def test_evaluation_result_accepts_zero_duration_and_no_provider():
    result = EvaluationResult(
        case_id="case-001",
        actual_answer="Answer.",
        relevance_score=1.0,
        exact_match=True,
        passed=True,
    )

    assert result.execution_duration_ms == 0.0
    assert result.provider is None
    assert result.error is None


def test_evaluation_result_is_immutable(evaluation_result):
    with pytest.raises(AttributeError):
        evaluation_result.passed = False


def test_evaluation_summary_accepts_valid_data(evaluation_result):
    summary = EvaluationSummary(
        total_cases=1,
        passed_cases=1,
        failed_cases=0,
        average_relevance_score=0.85,
        exact_match_rate=0.0,
        average_execution_duration_ms=120.5,
        results=(evaluation_result,),
    )

    assert summary.total_cases == 1
    assert summary.passed_cases == 1
    assert summary.failed_cases == 0
    assert summary.results[0] == evaluation_result


@pytest.mark.parametrize(
    "field,value",
    [
        ("total_cases", -1),
        ("total_cases", 1.5),
        ("total_cases", True),
        ("passed_cases", -1),
        ("passed_cases", 1.5),
        ("passed_cases", True),
        ("failed_cases", -1),
        ("failed_cases", 1.5),
        ("failed_cases", True),
    ],
)
def test_evaluation_summary_rejects_invalid_counts(field, value):
    values = {
        "total_cases": 0,
        "passed_cases": 0,
        "failed_cases": 0,
        "average_relevance_score": 0.0,
        "exact_match_rate": 0.0,
        "average_execution_duration_ms": 0.0,
    }
    values[field] = value

    with pytest.raises(ValueError):
        EvaluationSummary(**values)


def test_evaluation_summary_rejects_inconsistent_counts():
    with pytest.raises(ValueError, match="must equal total_cases"):
        EvaluationSummary(
            total_cases=3,
            passed_cases=2,
            failed_cases=0,
            average_relevance_score=0.5,
            exact_match_rate=0.5,
            average_execution_duration_ms=100.0,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("average_relevance_score", -0.1),
        ("average_relevance_score", 1.1),
        ("average_relevance_score", math.nan),
        ("average_relevance_score", math.inf),
        ("average_relevance_score", True),
        ("exact_match_rate", -0.1),
        ("exact_match_rate", 1.1),
        ("exact_match_rate", math.nan),
        ("exact_match_rate", math.inf),
        ("exact_match_rate", True),
    ],
)
def test_evaluation_summary_rejects_invalid_rates(field, value):
    values = {
        "total_cases": 0,
        "passed_cases": 0,
        "failed_cases": 0,
        "average_relevance_score": 0.0,
        "exact_match_rate": 0.0,
        "average_execution_duration_ms": 0.0,
    }
    values[field] = value

    with pytest.raises(ValueError):
        EvaluationSummary(**values)


@pytest.mark.parametrize(
    "duration",
    [-1, math.nan, math.inf, -math.inf, "100", True, None],
)
def test_evaluation_summary_rejects_invalid_average_duration(duration):
    with pytest.raises(ValueError, match="average_execution_duration_ms"):
        EvaluationSummary(
            total_cases=0,
            passed_cases=0,
            failed_cases=0,
            average_relevance_score=0.0,
            exact_match_rate=0.0,
            average_execution_duration_ms=duration,
        )


def test_evaluation_summary_rejects_non_tuple_results():
    with pytest.raises(ValueError, match="results must be a tuple"):
        EvaluationSummary(
            total_cases=0,
            passed_cases=0,
            failed_cases=0,
            average_relevance_score=0.0,
            exact_match_rate=0.0,
            average_execution_duration_ms=0.0,
            results=[],
        )


def test_evaluation_summary_rejects_wrong_result_count():
    with pytest.raises(ValueError, match="results length"):
        EvaluationSummary(
            total_cases=1,
            passed_cases=1,
            failed_cases=0,
            average_relevance_score=0.5,
            exact_match_rate=0.0,
            average_execution_duration_ms=100.0,
            results=(),
        )


def test_evaluation_summary_rejects_invalid_result_objects():
    with pytest.raises(ValueError, match="EvaluationResult"):
        EvaluationSummary(
            total_cases=1,
            passed_cases=1,
            failed_cases=0,
            average_relevance_score=0.5,
            exact_match_rate=0.0,
            average_execution_duration_ms=100.0,
            results=("invalid",),
        )
