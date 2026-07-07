import time

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from jose import jwt

from recipe_agent.api.auth import CurrentUser, create_access_token, get_current_user
from recipe_agent.config import settings


def _bearer(token: str) -> HTTPAuthorizationCredentials:
    return HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)


def test_valid_token_round_trips_to_the_same_user():
    token = create_access_token(CurrentUser(username="alice", role="viewer"))
    user = get_current_user(_bearer(token))
    assert user.username == "alice"
    assert user.role == "viewer"


def test_missing_credentials_is_401():
    with pytest.raises(HTTPException) as exc_info:
        get_current_user(None)
    assert exc_info.value.status_code == 401


def test_expired_token_is_rejected():
    payload = {
        "sub": "alice",
        "role": "viewer",
        "iat": int(time.time()) - 120,
        "exp": int(time.time()) - 60,  # expired one minute ago
    }
    expired_token = jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)
    with pytest.raises(HTTPException) as exc_info:
        get_current_user(_bearer(expired_token))
    assert exc_info.value.status_code == 401


def test_tampered_token_is_rejected():
    token = create_access_token(CurrentUser(username="alice", role="viewer"))
    # Flip a character in the signature segment -- this must fail verification,
    # not just be "different" or silently accepted.
    tampered = token[:-4] + ("a" if token[-4] != "a" else "b") + token[-3:]
    with pytest.raises(HTTPException) as exc_info:
        get_current_user(_bearer(tampered))
    assert exc_info.value.status_code == 401


def test_token_signed_with_a_different_secret_is_rejected():
    forged_payload = {
        "sub": "admin",
        "role": "admin",
        "iat": int(time.time()),
        "exp": int(time.time()) + 3600,
    }
    forged_token = jwt.encode(forged_payload, "not-the-real-secret", algorithm=settings.jwt_algorithm)
    with pytest.raises(HTTPException) as exc_info:
        get_current_user(_bearer(forged_token))
    assert exc_info.value.status_code == 401
