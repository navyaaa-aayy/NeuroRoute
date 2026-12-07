
import math

import pytest

from backend.evaluation.metrics import (
    evaluate_answer,
    exact_match_score,
    relevance_score,
    token_precision_recall_f1,
)


def test_exact_match_for_identical_answers():
    assert exact_match_score("AI is useful.", "AI is useful.") is True


def test_exact_match_ignores_capitalization():
    assert exact_match_score("Artificial Intelligence", "artificial intelligence")


def test_exact_match_ignores_punctuation():
    assert exact_match_score(
        "AI is useful!",
        "AI is useful",
    )


def test_exact_match_ignores_extra_whitespace():
    assert exact_match_score(
        "AI   is useful",
        "AI is useful",
    )


def test_exact_match_detects_different_answers():
    assert exact_match_score("AI is useful", "AI is dangerous") is False


def test_exact_match_handles_empty_answers():
    assert exact_match_score("", "") is True


@pytest.mark.parametrize(
    "actual,expected",
    [
        (None, "answer"),
        ("answer", None),
        (123, "answer"),
        ("answer", 123),
        ([], "answer"),
        ("answer", {}),
    ],
)
def test_exact_match_rejects_non_string_inputs(actual, expected):
    with pytest.raises(ValueError):
        exact_match_score(actual, expected)


def test_precision_recall_f1_for_identical_answers():
    precision, recall, f1 = token_precision_recall_f1(
        "AI helps people",
        "AI helps people",
    )

    assert precision == 1.0
    assert recall == 1.0
    assert f1 == 1.0


def test_precision_recall_f1_for_partial_overlap():
    precision, recall, f1 = token_precision_recall_f1(
        "AI helps people",
        "AI helps society",
    )

    assert precision == pytest.approx(2 / 3)
    assert recall == pytest.approx(2 / 3)
    assert f1 == pytest.approx(2 / 3)


def test_precision_and_recall_differ_for_extra_generated_tokens():
    precision, recall, f1 = token_precision_recall_f1(
        "AI helps people every day",
        "AI helps people",
    )

    assert precision == pytest.approx(3 / 5)
    assert recall == 1.0
    assert f1 == pytest.approx(0.75)


def test_precision_and_recall_differ_for_missing_generated_tokens():
    precision, recall, f1 = token_precision_recall_f1(
        "AI helps",
        "AI helps people",
    )

    assert precision == 1.0
    assert recall == pytest.approx(2 / 3)
    assert f1 == pytest.approx(0.8)


def test_precision_recall_f1_for_no_overlap():
    precision, recall, f1 = token_precision_recall_f1(
        "weather forecast",
        "artificial intelligence",
    )

    assert precision == 0.0
    assert recall == 0.0
    assert f1 == 0.0


def test_precision_recall_f1_for_both_empty_answers():
    assert token_precision_recall_f1("", "") == (1.0, 1.0, 1.0)


def test_precision_recall_f1_for_empty_generated_answer():
    assert token_precision_recall_f1(
        "",
        "AI helps people",
    ) == (0.0, 0.0, 0.0)


def test_precision_recall_f1_for_empty_expected_answer():
    assert token_precision_recall_f1(
        "AI helps people",
        "",
    ) == (0.0, 0.0, 0.0)


def test_precision_recall_f1_counts_repeated_tokens():
    precision, recall, f1 = token_precision_recall_f1(
        "AI AI AI helps",
        "AI helps",
    )

    assert precision == 0.5
    assert recall == 1.0
    assert f1 == pytest.approx(2 / 3)


def test_precision_recall_f1_is_case_insensitive():
    assert token_precision_recall_f1(
        "Artificial Intelligence",
        "artificial intelligence",
    ) == (1.0, 1.0, 1.0)


def test_precision_recall_f1_ignores_punctuation():
    assert token_precision_recall_f1(
        "AI, helps!",
        "AI helps",
    ) == (1.0, 1.0, 1.0)


@pytest.mark.parametrize(
    "actual,expected",
    [
        (None, "answer"),
        ("answer", None),
        (123, "answer"),
        ("answer", 123),
        ([], "answer"),
        ("answer", {}),
    ],
)
def test_precision_recall_f1_rejects_non_string_inputs(actual, expected):
    with pytest.raises(ValueError):
        token_precision_recall_f1(actual, expected)


def test_relevance_score_for_identical_answers():
    assert relevance_score("AI helps people", "AI helps people") == 1.0


def test_relevance_score_for_unrelated_answers():
    assert relevance_score("weather forecast", "artificial intelligence") == 0.0


def test_evaluate_answer_returns_all_metrics():
    result = evaluate_answer(
        actual="AI helps people",
        expected="AI helps society",
    )

    assert result["exact_match"] is False
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["f1_score"] == pytest.approx(2 / 3)
    assert result["relevance_score"] == pytest.approx(2 / 3)
    assert result["passed"] is True


def test_evaluate_answer_passes_at_exact_threshold():
    result = evaluate_answer(
        actual="AI helps",
        expected="AI helps people",
        minimum_relevance=0.8,
    )

    assert result["relevance_score"] == pytest.approx(0.8)
    assert result["passed"] is True


def test_evaluate_answer_fails_below_threshold():
    result = evaluate_answer(
        actual="AI helps",
        expected="AI helps people",
        minimum_relevance=0.9,
    )

    assert result["passed"] is False


def test_evaluate_answer_accepts_zero_threshold():
    result = evaluate_answer(
        actual="unrelated",
        expected="AI helps",
        minimum_relevance=0.0,
    )

    assert result["passed"] is True


def test_evaluate_answer_accepts_maximum_threshold():
    result = evaluate_answer(
        actual="AI helps",
        expected="AI helps",
        minimum_relevance=1.0,
    )

    assert result["passed"] is True


@pytest.mark.parametrize(
    "threshold",
    [
        -0.01,
        1.01,
        math.nan,
        math.inf,
        -math.inf,
        "0.5",
        True,
        None,
    ],
)
def test_evaluate_answer_rejects_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="minimum_relevance"):
        evaluate_answer(
            actual="AI helps",
            expected="AI helps",
            minimum_relevance=threshold,
        )


@pytest.mark.parametrize(
    "actual,expected",
    [
        (None, "answer"),
        ("answer", None),
        (123, "answer"),
        ("answer", 123),
    ],
)
def test_evaluate_answer_rejects_non_string_answers(actual, expected):
    with pytest.raises(ValueError):
        evaluate_answer(actual, expected)
