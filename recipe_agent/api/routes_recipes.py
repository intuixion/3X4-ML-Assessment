import logging

from fastapi import APIRouter, Depends, HTTPException, status

from recipe_agent.api.auth import CurrentUser, get_current_user
from recipe_agent.api.deps import get_index_store
from recipe_agent.api.rate_limit import rate_limiter
from recipe_agent.api.schemas import RecipeOut
from recipe_agent.retrieval.index_store import IndexStore

logger = logging.getLogger("recipe_agent.recipes")

router = APIRouter(tags=["recipes"])


@router.get("/recipes/{recipe_id}", response_model=RecipeOut)
def get_recipe(
    recipe_id: str,
    user: CurrentUser = Depends(get_current_user),
    index_store: IndexStore = Depends(get_index_store),
) -> RecipeOut:
    """Same authz as /chat (§5 API table): any authenticated viewer can fetch any
    recipe, since the corpus is uniformly public data (§5.2)."""
    rate_limiter.check(user.username)
    recipe = index_store.get(recipe_id)
    logger.info(
        "recipe_fetch user=%s recipe_id=%s found=%s", user.username, recipe_id, recipe is not None
    )
    if recipe is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Recipe not found")
    return RecipeOut(
        id=recipe.id,
        title=recipe.title,
        link=recipe.link,
        source=recipe.source,
        ingredients=recipe.normalized_ingredients,
        directions=recipe.directions,
        ner_tags=recipe.ner_tags,
        quantity_flagged=recipe.quantity_flagged,
    )
