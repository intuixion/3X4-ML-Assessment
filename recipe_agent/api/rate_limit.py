"""Token-bucket rate limiting per authenticated user, per
recipe_agent_architecture.md §5.3. In-memory for the demo; the doc's own
production note is Redis for anything real, since this obviously doesn't hold
across multiple app instances.
"""

import threading
import time

from fastapi import HTTPException, status

from recipe_agent.config import settings


class TokenBucketLimiter:
    def __init__(self, capacity: int, refill_period_seconds: float = 60.0):
        self._capacity = capacity
        self._refill_period = refill_period_seconds
        self._buckets: dict[str, tuple[float, float]] = {}  # username -> (tokens, last_refill)
        self._lock = threading.Lock()

    def check(self, username: str) -> None:
        now = time.monotonic()
        with self._lock:
            tokens, last_refill = self._buckets.get(username, (float(self._capacity), now))
            elapsed = now - last_refill
            refill_rate = self._capacity / self._refill_period
            tokens = min(self._capacity, tokens + elapsed * refill_rate)
            if tokens < 1:
                self._buckets[username] = (tokens, now)
                raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Rate limit exceeded")
            self._buckets[username] = (tokens - 1, now)


rate_limiter = TokenBucketLimiter(capacity=settings.rate_limit_per_minute)
