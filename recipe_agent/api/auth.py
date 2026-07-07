"""JWT bearer authn + role-based authz, per recipe_agent_architecture.md §5.1-5.2.
User store is a small local JSON file with bcrypt hashes -- seeded once via
scripts/seed_users.py, no self-service account creation or promotion (that's the
"no privilege-escalation surface" note added to §5.1).
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path

import bcrypt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt

from recipe_agent.config import PROJECT_ROOT, settings

USERS_FILE = PROJECT_ROOT / "data" / "users.json"

_bearer_scheme = HTTPBearer(auto_error=False)


@dataclass
class CurrentUser:
    username: str
    role: str


def _load_users() -> dict:
    if not USERS_FILE.exists():
        return {}
    with open(USERS_FILE) as f:
        return json.load(f)


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_credentials(username: str, password: str) -> CurrentUser | None:
    users = _load_users()
    record = users.get(username)
    if not record or not bcrypt.checkpw(
        password.encode("utf-8"), record["password_hash"].encode("utf-8")
    ):
        return None
    return CurrentUser(username=username, role=record["role"])


def create_access_token(user: CurrentUser) -> str:
    now = int(time.time())
    payload = {
        "sub": user.username,
        "role": user.role,
        "iat": now,
        "exp": now + settings.jwt_expiry_minutes * 60,
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> CurrentUser:
    if credentials is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing bearer token")
    try:
        payload = jwt.decode(
            credentials.credentials, settings.jwt_secret, algorithms=[settings.jwt_algorithm]
        )
    except JWTError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token")
    return CurrentUser(username=payload["sub"], role=payload["role"])
