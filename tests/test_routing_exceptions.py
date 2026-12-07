
from backend.orchestration.routing_exceptions import (
    RoutingError,
    NoEligibleModelError,
)


def test_routing_error_is_base_exception():
    error = RoutingError("Routing failed")

    assert isinstance(error, Exception)


def test_no_eligible_model_error_stores_reasons():
    reasons = [
        "economy-local: insufficient quality",
        "advanced-cloud: cost budget exceeded",
    ]

    error = NoEligibleModelError(reasons)

    assert error.reasons == reasons


def test_no_eligible_model_error_has_readable_message():
    error = NoEligibleModelError(
        ["No models are available."]
    )

    assert "No eligible model found" in str(error)
    assert "No models are available." in str(error)
