"""Seeds data/users.json with demo accounts. No self-service signup or role
promotion exists in the API on purpose (recipe_agent_architecture.md §5.1) --
this script is the only way accounts get created, and it's meant to be run once
by whoever operates the demo, not exposed to callers.

Usage: python scripts/seed_users.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recipe_agent.api.auth import USERS_FILE, hash_password

DEMO_USERS = {
    "alice": {"password": "alice-demo-pw", "role": "viewer"},
    "admin": {"password": "admin-demo-pw", "role": "admin"},
}


def main() -> None:
    USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    users = {
        username: {"password_hash": hash_password(info["password"]), "role": info["role"]}
        for username, info in DEMO_USERS.items()
    }
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)
    print(f"Seeded {len(users)} users at {USERS_FILE}")
    for username, info in DEMO_USERS.items():
        print(f"  {username} / {info['password']} ({info['role']})")


if __name__ == "__main__":
    main()
