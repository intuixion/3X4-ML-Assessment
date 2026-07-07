"""Multi-turn query contextualization, per recipe_agent_architecture.md §3.
Only runs when there's history; a first turn is already standalone."""

from recipe_agent.generation.llm_client import LLMClient
from recipe_agent.generation.prompts import REWRITE_SYSTEM_PROMPT, build_rewrite_user_prompt
from recipe_agent.generation.types import Turn


def rewrite_query(current_query: str, history: list[Turn], llm_client: LLMClient) -> str:
    if not history:
        return current_query
    user_prompt = build_rewrite_user_prompt(current_query, history)
    rewritten = llm_client.complete(REWRITE_SYSTEM_PROMPT, user_prompt).strip()
    return rewritten or current_query
