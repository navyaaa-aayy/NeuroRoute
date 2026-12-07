
import pytest

from backend.inference.default_models import create_default_registry
from backend.orchestration.cost_estimator import CostEstimator


@pytest.fixture
def estimator():
    return CostEstimator()


@pytest.fixture
def cloud_model():
    registry = create_default_registry()
    return registry.get("advanced-openai")


def test_input_token_estimation(estimator):
    tokens = estimator.estimate_input_tokens(
        "This is a simple test prompt."
    )

    assert tokens > 0


def test_empty_prompt_has_zero_tokens(estimator):
    assert estimator.estimate_input_tokens("") == 0


def test_balanced_cost_estimation(estimator, cloud_model):
    result = estimator.estimate(
        model=cloud_model,
        prompt="Explain artificial intelligence.",
        quality_level="balanced",
    )

    assert result.input_tokens > 0
    assert result.expected_output_tokens == 512
    assert result.total_estimated_cost_usd > 0


def test_economy_uses_smaller_output_budget(
    estimator,
    cloud_model,
):
    result = estimator.estimate(
        model=cloud_model,
        prompt="Hello",
        quality_level="economy",
    )

    assert result.expected_output_tokens == 256


def test_premium_uses_larger_output_budget(
    estimator,
    cloud_model,
):
    result = estimator.estimate(
        model=cloud_model,
        prompt="Explain neural networks.",
        quality_level="premium",
    )

    assert result.expected_output_tokens == 1024


def test_local_model_has_zero_cost(estimator):
    registry = create_default_registry()
    local_model = registry.get("economy-local")

    result = estimator.estimate(
        model=local_model,
        prompt="Hello",
    )

    assert result.total_estimated_cost_usd == 0


def test_negative_output_tokens_rejected(
    estimator,
    cloud_model,
):
    with pytest.raises(ValueError):
        estimator.estimate(
            model=cloud_model,
            prompt="Test",
            expected_output_tokens=-10,
        )
