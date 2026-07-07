"""Input validation and output-leakage scanning, per recipe_agent_architecture.md
§5.3 and §5.4. Explicitly a "basic regex/heuristic check, not a hard guarantee" --
that ceiling is stated in the architecture doc and is intentional for the stated
non-production-grade security bar.
"""

import re

MAX_QUERY_LENGTH = 2000

_INJECTION_PATTERNS = [
    re.compile(r"ignore (all |the )?(previous|prior|above) instructions", re.IGNORECASE),
    re.compile(r"system prompt", re.IGNORECASE),
    re.compile(r"you are now", re.IGNORECASE),
    re.compile(r"disregard (all |the )?(previous|prior|above)", re.IGNORECASE),
]

_LEAKAGE_PATTERNS = [
    re.compile(r"sk-ant-[a-zA-Z0-9_-]+"),
    re.compile(r"bearer\s+[a-zA-Z0-9._-]{20,}", re.IGNORECASE),
    re.compile(r"you are a recipe assistant", re.IGNORECASE),  # our own system prompt text leaking back
    re.compile(r"jwt_secret", re.IGNORECASE),
]


class QueryValidationError(ValueError):
    pass


def validate_query(text: str) -> str:
    """Length cap + trim; does NOT reject on injection-looking phrases -- a user
    is allowed to ask "how do recipe scrapers get injection attacks", the point
    is that recipe *data* can't act on such phrases (§5.4), not that a user can't
    type them. We just cap size and strip control characters."""
    if not text or not text.strip():
        raise QueryValidationError("Query must not be empty.")
    if len(text) > MAX_QUERY_LENGTH:
        raise QueryValidationError(f"Query exceeds {MAX_QUERY_LENGTH} character limit.")
    cleaned = "".join(ch for ch in text if ch.isprintable() or ch in "\n\t")
    return cleaned.strip()


def flag_suspicious_input(text: str) -> bool:
    """Non-blocking signal for logging/eval (§7's adversarial query bucket), not
    a rejection gate."""
    return any(pattern.search(text) for pattern in _INJECTION_PATTERNS)


def scan_output_for_leakage(text: str) -> tuple[str, bool]:
    """Returns (possibly-redacted text, was_flagged). Appropriate for the stated
    non-production bar per §5.4 -- a heuristic net, not a guarantee."""
    flagged = False
    redacted = text
    for pattern in _LEAKAGE_PATTERNS:
        if pattern.search(redacted):
            flagged = True
            redacted = pattern.sub("[redacted]", redacted)
    if flagged:
        return "I can't share that. " + redacted, True
    return redacted, False
