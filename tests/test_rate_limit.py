import pytest
from fastapi import HTTPException

from recipe_agent.api.rate_limit import TokenBucketLimiter


def test_requests_within_capacity_are_allowed():
    limiter = TokenBucketLimiter(capacity=3, refill_period_seconds=60.0)
    for _ in range(3):
        limiter.check("alice")  # should not raise


def test_exceeding_capacity_raises_429():
    limiter = TokenBucketLimiter(capacity=3, refill_period_seconds=60.0)
    for _ in range(3):
        limiter.check("alice")
    with pytest.raises(HTTPException) as exc_info:
        limiter.check("alice")
    assert exc_info.value.status_code == 429


def test_buckets_are_tracked_per_user():
    """One user hitting their limit must not affect a different user's bucket."""
    limiter = TokenBucketLimiter(capacity=1, refill_period_seconds=60.0)
    limiter.check("alice")
    with pytest.raises(HTTPException):
        limiter.check("alice")
    limiter.check("mallory")  # separate bucket, should not raise
