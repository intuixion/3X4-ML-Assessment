"""Orchestrates one chat turn: rewrite -> retrieve -> trim to context budget ->
generate -> enforce citations -> scan for leakage. This is the concrete
implementation of recipe_agent_architecture.md §3-4-5.4 wired together.
"""

import re

from recipe_agent.config import settings
from recipe_agent.generation.llm_client import LLMClient
from recipe_agent.generation.prompts import GENERATION_SYSTEM_PROMPT, build_generation_user_prompt
from recipe_agent.generation.types import ChatResult, Citation, Turn
from recipe_agent.retrieval.hybrid import RetrievedRecipe, retrieve
from recipe_agent.retrieval.index_store import IndexStore
from recipe_agent.retrieval.rewrite import rewrite_query
from recipe_agent.security import scan_output_for_leakage, validate_query

_CITE_RE = re.compile(r"\[\[cite:([^\]]+)\]\]")
# Matches a sentence *together with* any citation tokens trailing it, so
# "sentence. [[cite:r1]]" stays one grounded unit instead of splitting apart on
# the sentence-ending period and leaving the token orphaned on its own.
_GROUNDED_UNIT_RE = re.compile(r".+?[.!?](?:\s*\[\[cite:[^\]]+\]\])*", re.DOTALL)
_REFUSAL_TEXT = "I don't have a recipe for that in this corpus."


def _split_into_grounded_units(text: str) -> list[str]:
    units = []
    pos = 0
    for match in _GROUNDED_UNIT_RE.finditer(text):
        units.append(match.group(0).strip())
        pos = match.end()
    remainder = text[pos:].strip()
    if remainder:
        units.append(remainder)
    return units


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)  # rough chars-per-token heuristic, no tokenizer dependency


def trim_to_budget(
    candidates: list[RetrievedRecipe], token_budget: int, k_min: int, k_max: int
) -> list[RetrievedRecipe]:
    """§4 context budget: start at k_max, drop down toward k_min if the
    concatenated recipe text would blow the token budget."""
    trimmed = candidates[:k_max]
    while len(trimmed) > k_min and sum(
        _estimate_tokens(c.recipe.retrieval_text) for c in trimmed
    ) > token_budget:
        trimmed = trimmed[:-1]
    return trimmed


def enforce_citations(
    raw_answer: str, retrieved: list[RetrievedRecipe]
) -> tuple[str, list[Citation], int]:
    """§4: any sentence that can't be attributed to a retrieved recipe id is cut,
    not just discouraged by prompting. Citation tokens pointing at ids that were
    never retrieved are treated as ungrounded too -- that's the same check that
    keeps `directions`-field injection from smuggling a fake citation through."""
    if raw_answer.strip() == _REFUSAL_TEXT:
        return raw_answer.strip(), [], 0

    retrieved_by_id = {r.recipe.id: r.recipe for r in retrieved}
    sentences = _split_into_grounded_units(raw_answer)

    kept_sentences = []
    used_citations: dict[str, RetrievedRecipe] = {}
    dropped = 0
    for sentence in sentences:
        if not sentence.strip():
            continue
        cited_ids = _CITE_RE.findall(sentence)
        valid_ids = [rid for rid in cited_ids if rid in retrieved_by_id]
        if not valid_ids:
            dropped += 1
            continue
        clean_sentence = re.sub(r"\s+", " ", _CITE_RE.sub("", sentence)).strip()
        if clean_sentence:
            kept_sentences.append(clean_sentence)
        for rid in valid_ids:
            used_citations[rid] = retrieved_by_id[rid]

    if not kept_sentences:
        return _REFUSAL_TEXT, [], dropped

    answer_text = " ".join(kept_sentences)
    citations = [
        Citation(recipe_id=rid, title=recipe.title, link=recipe.link)
        for rid, recipe in used_citations.items()
    ]
    if citations:
        sources = " ".join(f"[{c.title}]({c.link})" for c in citations)
        answer_text = f"{answer_text}\n\nSources: {sources}"
    return answer_text, citations, dropped


def generate_chat_response(
    query: str, history: list[Turn], index_store: IndexStore, llm_client: LLMClient
) -> ChatResult:
    clean_query = validate_query(query)
    rewritten = rewrite_query(clean_query, history, llm_client)

    candidates = retrieve(
        index_store,
        rewritten,
        candidate_pool=settings.fusion_candidate_pool,
        top_k=settings.top_k_max,
        score_floor=settings.retrieval_score_floor,
    )
    trimmed = trim_to_budget(
        candidates, settings.context_token_budget, settings.top_k_min, settings.top_k_max
    )

    if not trimmed:
        raw_answer = _REFUSAL_TEXT
    else:
        user_prompt = build_generation_user_prompt(rewritten, trimmed)
        raw_answer = llm_client.complete(GENERATION_SYSTEM_PROMPT, user_prompt)

    answer, citations, dropped = enforce_citations(raw_answer, trimmed)
    answer, _leaked = scan_output_for_leakage(answer)

    return ChatResult(
        answer=answer,
        citations=citations,
        rewritten_query=rewritten,
        dropped_uncited_sentences=dropped,
        retrieval_was_empty=not trimmed,
    )
