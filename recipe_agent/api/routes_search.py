import logging
import time

from fastapi import APIRouter, Depends, HTTPException, status

from recipe_agent.api.auth import CurrentUser, get_current_user
from recipe_agent.api.deps import get_index_store
from recipe_agent.api.rate_limit import rate_limiter
from recipe_agent.api.schemas import SearchResultOut
from recipe_agent.config import settings
from recipe_agent.retrieval.hybrid import retrieve
from recipe_agent.retrieval.index_store import IndexStore
from recipe_agent.security import QueryValidationError, validate_query

logger = logging.getLogger("recipe_agent.search")

router = APIRouter(tags=["search"])


@router.get("/search", response_model=list[SearchResultOut])
def search(
    q: str,
    k: int = 8,
    user: CurrentUser = Depends(get_current_user),
    index_store: IndexStore = Depends(get_index_store),
) -> list[SearchResultOut]:
    """Raw retrieval only, no generation -- for debugging/eval (§5 API table)."""
    rate_limiter.check(user.username)
    try:
        clean_query = validate_query(q)
    except QueryValidationError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc))

    start = time.monotonic()
    results = retrieve(
        index_store,
        clean_query,
        candidate_pool=settings.fusion_candidate_pool,
        top_k=min(k, settings.top_k_max),
        score_floor=settings.retrieval_score_floor,
    )
    latency_ms = round((time.monotonic() - start) * 1000, 1)

    logger.info(
        "search_request user=%s retrieved_ids=%s latency_ms=%s",
        user.username,
        [r.recipe.id for r in results],
        latency_ms,
    )

    return [
        SearchResultOut(recipe_id=r.recipe.id, title=r.recipe.title, link=r.recipe.link, score=r.score)
        for r in results
    ]
