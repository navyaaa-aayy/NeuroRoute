
import math
import re
from collections import Counter


def _validate_answer(value: str, name: str) -> None:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string.")


def _tokenize(text: str) -> list[str]:
    """Normalize text into lowercase alphanumeric tokens."""
    return re.findall(r"\b\w+\b", text.casefold())


def exact_match_score(actual: str, expected: str) -> bool:
    """Return whether two answers match after basic normalization."""
    _validate_answer(actual, "actual")
    _validate_answer(expected, "expected")

    normalized_actual = " ".join(_tokenize(actual))
    normalized_expected = " ".join(_tokenize(expected))

    return normalized_actual == normalized_expected


def token_precision_recall_f1(
    actual: str,
    expected: str,
) -> tuple[float, float, float]:
    """
    Calculate token precision, recall, and F1 using multiset overlap.

    Repeated tokens are counted, so a generated answer cannot gain
    extra credit by repeating the same relevant word.
    """
    _validate_answer(actual, "actual")
    _validate_answer(expected, "expected")

    actual_tokens = Counter(_tokenize(actual))
    expected_tokens = Counter(_tokenize(expected))

    actual_count = sum(actual_tokens.values())
    expected_count = sum(expected_tokens.values())

    if actual_count == 0 and expected_count == 0:
        return 1.0, 1.0, 1.0

    if actual_count == 0 or expected_count == 0:
        return 0.0, 0.0, 0.0

    overlap = sum((actual_tokens & expected_tokens).values())

    precision = overlap / actual_count
    recall = overlap / expected_count

    if precision + recall == 0:
        f1_score = 0.0
    else:
        f1_score = 2 * precision * recall / (precision + recall)

    return precision, recall, f1_score


def relevance_score(actual: str, expected: str) -> float:
    """Return token-overlap F1 as a normalized relevance score."""
    _, _, f1_score = token_precision_recall_f1(actual, expected)
    return f1_score


def evaluate_answer(
    actual: str,
    expected: str,
    minimum_relevance: float = 0.5,
) -> dict[str, bool | float]:
    """
    Evaluate an answer using exact match and token-overlap metrics.

    An answer passes when its relevance score meets the configured
    minimum threshold.
    """
    _validate_answer(actual, "actual")
    _validate_answer(expected, "expected")

    if (
        isinstance(minimum_relevance, bool)
        or not isinstance(minimum_relevance, (int, float))
        or not math.isfinite(minimum_relevance)
        or not 0.0 <= minimum_relevance <= 1.0
    ):
        raise ValueError(
            "minimum_relevance must be a finite number between 0.0 and 1.0."
        )

    precision, recall, f1_score = token_precision_recall_f1(
        actual,
        expected,
    )

    is_exact_match = exact_match_score(actual, expected)

    return {
        "exact_match": is_exact_match,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "relevance_score": f1_score,
        "passed": f1_score >= minimum_relevance,
    }
