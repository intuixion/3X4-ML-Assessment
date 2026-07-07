from fastapi import Request

from recipe_agent.generation.llm_client import LLMClient
from recipe_agent.retrieval.index_store import IndexStore


def get_index_store(request: Request) -> IndexStore:
    return request.app.state.index_store


def get_llm_client(request: Request) -> LLMClient:
    return request.app.state.llm_client
