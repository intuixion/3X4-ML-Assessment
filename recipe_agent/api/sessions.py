"""Session store with per-user ownership, per recipe_agent_architecture.md §5.2's
session-scoping addition: recipes are public, so RBAC alone is enough for them,
but a user's own chat history isn't, and this is the check that actually enforces
"only see what you're permitted to see" in this system. Sessions are minted
server-side and bound to the issuing user id at creation -- never accepted as a
bare client-supplied value without an ownership check.

In-memory for the demo; a real deployment would back this with Redis/a DB so it
survives restarts and works across multiple app instances, same caveat as the
rate limiter in §5.3.
"""

import threading
import uuid
from dataclasses import dataclass, field

from fastapi import HTTPException, status

from recipe_agent.generation.types import Turn


@dataclass
class Session:
    session_id: str
    owner: str
    history: list[Turn] = field(default_factory=list)


class SessionStore:
    def __init__(self):
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def create(self, owner: str) -> Session:
        session_id = str(uuid.uuid4())
        session = Session(session_id=session_id, owner=owner)
        with self._lock:
            self._sessions[session_id] = session
        return session

    def get_owned(self, session_id: str, owner: str) -> Session:
        """Raises 404 (not 403) on a session id that exists but belongs to someone
        else, so an attacker probing ids can't distinguish "wrong owner" from
        "doesn't exist"."""
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None or session.owner != owner:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Session not found")
        return session

    def append_turn(self, session_id: str, owner: str, turn: Turn) -> None:
        session = self.get_owned(session_id, owner)
        with self._lock:
            session.history.append(turn)


session_store = SessionStore()
