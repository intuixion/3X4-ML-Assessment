import logging

from fastapi import APIRouter, HTTPException, status

from recipe_agent.api.auth import create_access_token, verify_credentials
from recipe_agent.api.schemas import TokenRequest, TokenResponse

logger = logging.getLogger("recipe_agent.auth")

router = APIRouter(tags=["auth"])


@router.post("/auth/token", response_model=TokenResponse)
def issue_token(body: TokenRequest) -> TokenResponse:
    # Username only -- never the password, per §5.5's "no raw credentials logged."
    # This is the one route where the log is arguably more important than the
    # others: a record of failed attempts per username is the audit trail that
    # would actually catch a brute-force or credential-stuffing attempt.
    user = verify_credentials(body.username, body.password)
    logger.info("auth_attempt username=%s success=%s", body.username, user is not None)
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid username or password")
    return TokenResponse(access_token=create_access_token(user))
