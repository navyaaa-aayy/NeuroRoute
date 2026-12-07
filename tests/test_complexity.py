
import pytest

from backend.core.complexity import (
    ComplexityEstimator,
    ComplexityLevel,
)


@pytest.fixture
def estimator():
    return ComplexityEstimator()


def test_simple_prompt_has_low_complexity(estimator):
    result = estimator.estimate("What is Python?")

    assert result.level == ComplexityLevel.LOW
    assert 0 <= result.score <= 100


def test_reasoning_prompt_has_higher_score(estimator):
    simple = estimator.estimate("What is Python?")

    complex_result = estimator.estimate(
        "Compare and contrast two distributed system "
        "architectures, derive their trade-offs, and "
        "explain how to optimize reliability step-by-step."
    )

    assert complex_result.score > simple.score


def test_coding_prompt_detects_code(estimator):
    result = estimator.estimate(
        "Debug this code:\n"
        "```python\n"
        "def calculate_total(items):\n"
        "    return sum(items)\n"
        "```",
        task_type="coding",
    )

    assert result.signals["code_structure"] > 0
    assert "code_structure" in result.factors


def test_task_hint_affects_estimation(estimator):
    general = estimator.estimate(
        "Explain this problem",
        task_type="general",
    )

    reasoning = estimator.estimate(
        "Explain this problem",
        task_type="reasoning",
    )

    assert reasoning.score > general.score


def test_empty_prompt_is_rejected(estimator):
    with pytest.raises(ValueError):
        estimator.estimate("   ")


def test_score_never_exceeds_100(estimator):
    prompt = (
        "Compare, derive, prove, optimize, and explain "
        "the architecture step-by-step. "
    ) * 100

    result = estimator.estimate(prompt, task_type="coding")

    assert result.score <= 100


def test_estimation_returns_explanation(estimator):
    result = estimator.estimate(
        "Compare two database architectures."
    )

    assert isinstance(result.factors, list)
    assert isinstance(result.signals, dict)
    assert "prompt_length" in result.signals
