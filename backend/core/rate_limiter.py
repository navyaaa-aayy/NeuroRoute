
import threading
import time
from collections import defaultdict, deque


class RateLimiter:
    """
    Thread-safe in-memory sliding-window rate limiter.

    Limits requests per client within a configurable time window.
    """

    def __init__(
        self,
        max_requests: int = 60,
        window_seconds: int = 60,
    ) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be at least 1.")

        if window_seconds < 1:
            raise ValueError("window_seconds must be at least 1.")

        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._requests: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def is_allowed(self, client_id: str) -> bool:
        if not client_id:
            raise ValueError("client_id cannot be empty.")

        current_time = time.monotonic()
        cutoff = current_time - self.window_seconds

        with self._lock:
            client_requests = self._requests[client_id]

            while client_requests and client_requests[0] <= cutoff:
                client_requests.popleft()

            if len(client_requests) >= self.max_requests:
                return False

            client_requests.append(current_time)
            return True

    def remaining_requests(self, client_id: str) -> int:
        if not client_id:
            raise ValueError("client_id cannot be empty.")

        current_time = time.monotonic()
        cutoff = current_time - self.window_seconds

        with self._lock:
            client_requests = self._requests[client_id]

            while client_requests and client_requests[0] <= cutoff:
                client_requests.popleft()

            return max(0, self.max_requests - len(client_requests))

    def reset(self, client_id: str | None = None) -> None:
        with self._lock:
            if client_id is None:
                self._requests.clear()
            else:
                self._requests.pop(client_id, None)
