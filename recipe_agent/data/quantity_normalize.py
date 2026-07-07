"""Flag-and-keep quantity normalization for the `12` vs `1/2` mangling pattern
(recipe_agent_architecture.md §2). We never silently rewrite a line — a bare
integer like `12` genuinely could mean twelve eggs. We only flag lines that match
a known digit-concatenation-of-a-fraction pattern immediately before a unit token,
and return both the raw and a normalized suggestion so callers can show either.
"""

import re

# Two-digit (or three-digit for eighths) codes that are almost always a squashed
# fraction when they immediately precede a unit word, not a plausible whole count.
_FRACTION_CODES = {
    "12": "1/2",
    "13": "1/3",
    "14": "1/4",
    "23": "2/3",
    "34": "3/4",
    "18": "1/8",
    "38": "3/8",
    "58": "5/8",
    "78": "7/8",
}

_UNIT_WORDS = (
    r"c\.|cup|cups|tbsp|tablespoon|tablespoons|tsp|teaspoon|teaspoons|"
    r"oz|ounce|ounces|lb|lbs|pound|pounds|pt|pint|qt|quart|stick|sticks|"
    r"can|cans|pkg|package"
)

# A fraction code, directly followed by whitespace and a unit word -- not preceded
# by another digit (so "112 c." doesn't false-positive on "12"), and not followed
# by another letter (so "12 cupcakes" doesn't match "cup"). Note: NOT a trailing
# \b -- that fails right after "c." since neither side of the boundary is a word
# character once you're sitting on the period.
_MANGLED_RE = re.compile(
    rf"(?<!\d)({'|'.join(_FRACTION_CODES)})\s+({_UNIT_WORDS})(?![a-zA-Z])",
    re.IGNORECASE,
)


def normalize_ingredient_line(line: str) -> tuple[str, bool]:
    """Returns (normalized_line, was_flagged). If nothing matches, normalized_line
    == line and was_flagged is False — the common case."""
    flagged = False

    def _replace(match: re.Match) -> str:
        nonlocal flagged
        flagged = True
        code, unit = match.group(1), match.group(2)
        return f"{_FRACTION_CODES[code]} {unit}"

    normalized = _MANGLED_RE.sub(_replace, line)
    return normalized, flagged


def normalize_ingredients(lines: list[str]) -> tuple[list[str], bool]:
    """Normalizes a full ingredient list. Returns (normalized_lines, any_flagged)."""
    normalized_lines = []
    any_flagged = False
    for line in lines:
        normalized, flagged = normalize_ingredient_line(line)
        normalized_lines.append(normalized)
        any_flagged = any_flagged or flagged
    return normalized_lines, any_flagged
