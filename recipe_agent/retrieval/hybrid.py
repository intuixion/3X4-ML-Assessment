"""Fusion of dense + BM25 candidates, per recipe_agent_architecture.md §3 item 3:
reciprocal rank fusion, then a light NER-tag boost as the cross-encoder stand-in
(a real cross-encoder rerank is listed in §8 as a future upgrade, not required to
demonstrate the retrieval-quality point this architecture is making).
"""

from dataclasses import dataclass

from recipe_agent.data.schema import Recipe
from recipe_agent.retrieval.index_store import IndexStore
from recipe_agent.retrieval.index_store import _tokenize as _tokenize_list


@dataclass
class RetrievedRecipe:
    recipe: Recipe
    score: float


def _tokenize(text: str) -> set[str]:
    # Reuses index_store's tokenizer (stopword filtering included) rather than
    # keeping a second, independent copy -- an earlier version of this function
    # had its own unfiltered regex, and a query sharing only "and" with a title,
    # or "all" with the NER tag "all-purpose" (hyphen-split), was enough to
    # incorrectly pass this gate for a completely unrelated adversarial query.
    return set(_tokenize_list(text))


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]], k: int = 60
) -> dict[str, float]:
    """Standard RRF: score(id) = sum over lists of 1 / (k + rank_in_list)."""
    fused: dict[str, float] = {}
    for ranked_ids in ranked_lists:
        for rank, rid in enumerate(ranked_ids):
            fused[rid] = fused.get(rid, 0.0) + 1.0 / (k + rank + 1)
    return fused


def _has_ner_overlap(query: str, recipe: Recipe) -> bool:
    """True if the query literally names an ingredient that's in this recipe's NER
    tags -- an absolute lexical signal, used only as a gate condition (§3's "NER-tag
    filtering" alternative to a cross-encoder). Deliberately NOT folded into the
    ranking score: an earlier version added a flat per-token bonus there, and it
    was large enough to override genuine dense+BM25 agreement -- e.g. a "cheddar
    cheese" tag match outranked the actual best-matching recipe just for sharing
    the word "cheese". Gating on overlap (getting a recipe considered at all) and
    ranking by it (deciding it's the *best* one) are different questions with
    different right answers."""
    query_tokens = _tokenize(query)
    tag_tokens: set[str] = set()
    for tag in recipe.ner_tags:
        tag_tokens |= _tokenize(tag)
    return bool(query_tokens & tag_tokens)


def retrieve(
    index_store: IndexStore,
    query: str,
    candidate_pool: int = 30,
    top_k: int = 8,
    score_floor: float = 0.4,
) -> list[RetrievedRecipe]:
    """Note on the floor check: it deliberately does NOT run on a score normalized
    by the max within this query's own candidate batch. Doing that (dividing by
    `max(fused.values())`) makes the top hit for *any* query look equally
    "confident," however irrelevant the whole batch is, since the best-of-a-bad-
    batch always normalizes to ~1.0 -- which defeats the point of a floor. Instead
    the floor is checked against dense cosine similarity (an absolute distance
    measure) or a real NER-tag token overlap (an absolute lexical match), neither
    of which is relative to what else got retrieved this query."""
    dense_hits = index_store.dense_search(query, k=candidate_pool)
    bm25_hits = index_store.bm25_search(query, k=candidate_pool)

    dense_by_id = dict(dense_hits)
    bm25_by_id = dict(bm25_hits)  # bm25_search already drops zero-score entries
    dense_ranked_ids = [rid for rid, _ in dense_hits]
    bm25_ranked_ids = [rid for rid, _ in bm25_hits]

    fused = reciprocal_rank_fusion([dense_ranked_ids, bm25_ranked_ids])
    if not fused:
        return []

    candidates = []
    for rid, fused_score in fused.items():
        recipe = index_store.get(rid)
        if recipe is None:
            continue
        dense_similarity = dense_by_id.get(rid, 0.0)
        has_ner_overlap = _has_ner_overlap(query, recipe)
        has_lexical_match = rid in bm25_by_id  # genuine non-zero title/NER term overlap
        grounded_enough = dense_similarity >= score_floor or has_ner_overlap or has_lexical_match
        if not grounded_enough:
            continue
        candidates.append((fused_score, RetrievedRecipe(recipe=recipe, score=fused_score)))

    candidates.sort(key=lambda c: -c[0])
    return [c[1] for c in candidates[:top_k]]
