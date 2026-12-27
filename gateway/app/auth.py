import hashlib
import secrets
from typing import Any

from fastapi import Header, HTTPException, status

from app.db import get_team_by_key_hash


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key() -> tuple[str, str, str]:
    raw_key = f"tmt_live_{secrets.token_urlsafe(24)}"
    return raw_key, hash_api_key(raw_key), raw_key[:14]


async def require_team(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"error": {"message": "Missing or invalid Authorization header", "type": "auth_error"}},
        )
    raw_key = authorization.removeprefix("Bearer ").strip()
    if not raw_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"error": {"message": "Empty API key", "type": "auth_error"}},
        )
    team = await get_team_by_key_hash(hash_api_key(raw_key))
    if not team:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"error": {"message": "Invalid or inactive API key", "type": "auth_error"}},
        )
    return team
