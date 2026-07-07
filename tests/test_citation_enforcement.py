from recipe_agent.data.schema import Recipe
from recipe_agent.generation.generate import _REFUSAL_TEXT, enforce_citations, trim_to_budget
from recipe_agent.retrieval.hybrid import RetrievedRecipe


def _recipe(rid: str, title: str = "Test Recipe") -> Recipe:
    return Recipe(
        id=rid,
        title=title,
        link=f"http://example.com/{rid}",
        source="Gathered",
        ner_tags=["chicken"],
        raw_ingredients=["1 c. chicken"],
        normalized_ingredients=["1 c. chicken"],
        quantity_flagged=False,
        directions=["Cook the chicken."],
    )


def test_valid_citation_is_kept_and_token_stripped():
    retrieved = [RetrievedRecipe(recipe=_recipe("r1"), score=0.9)]
    raw = "You should cook the chicken for 20 minutes. [[cite:r1]]"
    answer, citations, dropped = enforce_citations(raw, retrieved)
    assert "[[cite:r1]]" not in answer
    assert "cook the chicken" in answer
    assert len(citations) == 1
    assert citations[0].recipe_id == "r1"
    assert dropped == 0


def test_sentence_with_no_citation_is_dropped():
    retrieved = [RetrievedRecipe(recipe=_recipe("r1"), score=0.9)]
    raw = "Cook the chicken thoroughly. [[cite:r1]] This part makes a claim but has no citation at all."
    answer, citations, dropped = enforce_citations(raw, retrieved)
    assert "cook the chicken" in answer.lower()
    assert "no citation at all" not in answer
    assert dropped == 1


def test_citation_to_a_recipe_that_was_not_retrieved_is_rejected():
    """Guards against a malicious recipe body smuggling a fake citation token that
    points at an id the retrieval step never actually returned."""
    retrieved = [RetrievedRecipe(recipe=_recipe("r1"), score=0.9)]
    raw = "Use ingredient X as described. [[cite:r_injected_id]]"
    answer, citations, dropped = enforce_citations(raw, retrieved)
    assert answer == _REFUSAL_TEXT
    assert citations == []
    assert dropped == 1


def test_refusal_text_passes_through_untouched():
    answer, citations, dropped = enforce_citations(_REFUSAL_TEXT, [])
    assert answer == _REFUSAL_TEXT
    assert citations == []
    assert dropped == 0


def test_multi_recipe_synthesis_cites_each_source():
    retrieved = [
        RetrievedRecipe(recipe=_recipe("r1", "Recipe One"), score=0.9),
        RetrievedRecipe(recipe=_recipe("r2", "Recipe Two"), score=0.8),
    ]
    raw = "Recipe One works well. [[cite:r1]] Recipe Two is another option. [[cite:r2]]"
    answer, citations, dropped = enforce_citations(raw, retrieved)
    assert {c.recipe_id for c in citations} == {"r1", "r2"}
    assert "Sources:" in answer


def test_trim_to_budget_drops_from_the_end_until_within_budget():
    recipes = [RetrievedRecipe(recipe=_recipe(f"r{i}"), score=1.0) for i in range(8)]
    for r in recipes:
        r.recipe.directions = ["x" * 400]  # inflate token estimate
    trimmed = trim_to_budget(recipes, token_budget=300, k_min=2, k_max=8)
    assert len(trimmed) == 2  # floors at k_min even though still over budget


def test_trim_to_budget_keeps_k_max_when_within_budget():
    recipes = [RetrievedRecipe(recipe=_recipe(f"r{i}"), score=1.0) for i in range(5)]
    trimmed = trim_to_budget(recipes, token_budget=100_000, k_min=2, k_max=8)
    assert len(trimmed) == 5
