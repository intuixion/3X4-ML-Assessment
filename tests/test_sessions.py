import pytest
from fastapi import HTTPException

from recipe_agent.api.sessions import SessionStore
from recipe_agent.generation.types import Turn


def test_owner_can_access_their_own_session():
    store = SessionStore()
    session = store.create("alice")
    fetched = store.get_owned(session.session_id, "alice")
    assert fetched.session_id == session.session_id


def test_other_user_cannot_access_a_session_they_do_not_own():
    """This is the session-scoping fix from architecture.md §5.2: a valid,
    authenticated user must not be able to read another user's session just by
    supplying its id."""
    store = SessionStore()
    session = store.create("alice")
    with pytest.raises(HTTPException) as exc_info:
        store.get_owned(session.session_id, "mallory")
    assert exc_info.value.status_code == 404


def test_unknown_session_id_raises_404():
    store = SessionStore()
    with pytest.raises(HTTPException) as exc_info:
        store.get_owned("does-not-exist", "alice")
    assert exc_info.value.status_code == 404


def test_append_turn_enforces_ownership_too():
    store = SessionStore()
    session = store.create("alice")
    with pytest.raises(HTTPException):
        store.append_turn(session.session_id, "mallory", Turn("user", "hi"))
    store.append_turn(session.session_id, "alice", Turn("user", "hi"))
    assert len(store.get_owned(session.session_id, "alice").history) == 1
