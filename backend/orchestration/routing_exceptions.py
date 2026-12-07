
class RoutingError(Exception):
    """Base exception for routing failures."""


class NoEligibleModelError(RoutingError):
    """Raised when no model satisfies routing constraints."""

    def __init__(self, reasons: list[str]):
        self.reasons = reasons

        message = (
            "No eligible model found. "
            + " ".join(reasons)
        )

        super().__init__(message)
