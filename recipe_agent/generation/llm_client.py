"""LLM backend abstraction. `mock` needs no API key and is deterministic enough
for tests and offline demoing; `anthropic` is the real backend. Both the
generation call and the §3 query-rewrite call go through this same interface, so
neither one is a special "trusted" path.
"""

import re
from abc import ABC, abstractmethod

from recipe_agent.config import settings
from recipe_agent.generation.types import Turn

_STOPWORDS = {
    "a", "an", "the", "is", "are", "do", "does", "how", "what", "i", "you", "your",
    "to", "of", "for", "and", "or", "in", "that", "this", "make", "recipe", "with",
    "version", "there", "instead", "on", "at", "have", "has",
}


def _significant_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2 and w not in _STOPWORDS}


class LLMClient(ABC):
    @abstractmethod
    def complete(self, system: str, user: str) -> str:
        ...


class MockLLMClient(LLMClient):
    """Deterministic, template-based stand-in. Good enough to exercise the full
    request path (retrieval -> generation -> citation enforcement) without a
    network call or API key — this is what CI and local dev run against."""

    def complete(self, system: str, user: str) -> str:
        # generate.py hands the mock a machine-readable task marker so it can
        # produce plausible, checkable output without an actual model.
        if "TASK: rewrite_query" in system:
            return self._rewrite(user)
        return self._answer(system, user)

    @staticmethod
    def _rewrite(user: str) -> str:
        lines = [line for line in user.splitlines() if line.strip()]
        prior = next((l.split(":", 1)[1].strip() for l in lines if l.startswith("PRIOR_TURN:")), "")
        current = next((l.split(":", 1)[1].strip() for l in lines if l.startswith("CURRENT:")), user)
        if not prior:
            return current
        return f"{current} (in the context of: {prior})"

    @staticmethod
    def _answer(system: str, user: str) -> str:
        recipe_blocks = re.findall(r'<RECIPE id="([^"]+)">(.*?)</RECIPE>', user, re.DOTALL)
        if not recipe_blocks:
            return "I don't have a recipe for that in this corpus."

        question_match = re.search(r"Question:\s*(.+)", user)
        question = question_match.group(1).strip() if question_match else user

        rid, text = recipe_blocks[0]
        # The mock has no real language understanding, so it approximates the
        # system prompt's "does this actually answer the question" judgment call
        # (rule 2) with plain word overlap instead of semantic reasoning.
        if not _significant_words(question) & _significant_words(text):
            return "I don't have a recipe for that in this corpus."

        title_match = re.search(r"Title:\s*(.+)", text)
        title = title_match.group(1).strip() if title_match else "this recipe"
        return (
            f"Based on the corpus, {title} is a good match. [[cite:{rid}]] "
            f"Follow the ingredients and directions listed for that recipe to make it. [[cite:{rid}]]"
        )


class AnthropicLLMClient(LLMClient):
    def __init__(self, api_key: str, model: str):
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model

    def complete(self, system: str, user: str) -> str:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in response.content if block.type == "text")


def get_llm_client() -> LLMClient:
    if settings.llm_provider == "anthropic":
        if not settings.anthropic_api_key:
            raise RuntimeError("LLM_PROVIDER=anthropic requires ANTHROPIC_API_KEY to be set")
        return AnthropicLLMClient(settings.anthropic_api_key, settings.anthropic_model)
    return MockLLMClient()
