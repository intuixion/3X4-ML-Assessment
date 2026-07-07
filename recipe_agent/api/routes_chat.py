import logging
import time

from fastapi import APIRouter, Depends, HTTPException, status

from recipe_agent.api.auth import CurrentUser, get_current_user
from recipe_agent.api.deps import get_index_store, get_llm_client
from recipe_agent.api.rate_limit import rate_limiter
from recipe_agent.api.schemas import ChatRequest, ChatResponse, CitationOut
from recipe_agent.api.sessions import session_store
from recipe_agent.generation.generate import generate_chat_response
from recipe_agent.generation.llm_client import LLMClient
from recipe_agent.generation.types import Turn
from recipe_agent.retrieval.index_store import IndexStore
from recipe_agent.security import QueryValidationError, flag_suspicious_input

logger = logging.getLogger("recipe_agent.chat")

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(
    body: ChatRequest,
    user: CurrentUser = Depends(get_current_user),
    index_store: IndexStore = Depends(get_index_store),
    llm_client: LLMClient = Depends(get_llm_client),
) -> ChatResponse:
    rate_limiter.check(user.username)

    # Session ownership check (recipe_agent_architecture.md §5.2): a session id is
    # only ever usable by the user it was minted for.
    if body.session_id is None:
        session = session_store.create(user.username)
    else:
        session = session_store.get_owned(body.session_id, user.username)

    start = time.monotonic()
    try:
        result = generate_chat_response(body.query, session.history, index_store, llm_client)
    except QueryValidationError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc))
    latency_ms = round((time.monotonic() - start) * 1000, 1)

    session_store.append_turn(session.session_id, user.username, Turn("user", body.query))
    session_store.append_turn(session.session_id, user.username, Turn("assistant", result.answer))

    logger.info(
        "chat_request user=%s session=%s suspicious_input=%s retrieved_ids=%s dropped_sentences=%d latency_ms=%s",
        user.username,
        session.session_id,
        flag_suspicious_input(body.query),
        [c.recipe_id for c in result.citations],
        result.dropped_uncited_sentences,
        latency_ms,
    )

    return ChatResponse(
        answer=result.answer,
        citations=[CitationOut(recipe_id=c.recipe_id, title=c.title, link=c.link) for c in result.citations],
        session_id=session.session_id,
        rewritten_query=result.rewritten_query,
    )
