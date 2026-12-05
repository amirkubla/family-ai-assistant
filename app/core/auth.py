"""
Caller auth for the endpoints the family-os app hits directly (/voice/*,
/telegram/generate-code).

The app sends the user's family-os JWT as `Authorization: Bearer <jwt>`. We
don't hold the JWT secret (and shouldn't — it'd widen the blast radius of a
leak); instead we ask family-os who the token belongs to via `GET
/v1/auth/me`. A short in-memory cache keeps that to one round-trip per token
per few minutes, so a burst of voice uploads doesn't pay it every time.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass

import httpx
from fastapi import Header, HTTPException, status

from app.core.config import get_settings

logger = logging.getLogger(__name__)

_CACHE_TTL_S = 300
_CACHE_MAX = 1000
_cache: dict[str, tuple[float, "Caller"]] = {}


@dataclass(frozen=True)
class Caller:
    user_id: str
    family_id: str


def _unauthorized(detail: str = "Unauthorized") -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


async def require_family_user(authorization: str | None = Header(default=None)) -> Caller:
    """FastAPI dependency: resolve the bearer JWT to a family-os user or 401."""
    if not authorization or not authorization.lower().startswith("bearer "):
        raise _unauthorized()
    token = authorization[7:].strip()
    if not token:
        raise _unauthorized()

    key = hashlib.sha256(token.encode()).hexdigest()
    now = time.monotonic()
    hit = _cache.get(key)
    if hit and hit[0] > now:
        return hit[1]

    url = f"{get_settings().family_os_api_url.rstrip('/')}/v1/auth/me"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            res = await client.get(url, headers={"Authorization": f"Bearer {token}"})
    except httpx.HTTPError as e:
        logger.warning("auth: family-os /auth/me unreachable: %s", e)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Auth service unavailable")

    if res.status_code in (401, 403, 404):
        raise _unauthorized()
    if res.status_code != 200:
        logger.warning("auth: family-os /auth/me returned %s", res.status_code)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Auth service unavailable")

    body = res.json()
    user_id, family_id = body.get("id"), body.get("familyId")
    if not user_id or not family_id:
        # A user who hasn't joined a family yet has nothing to act on.
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="No family")

    caller = Caller(user_id=str(user_id), family_id=str(family_id))
    if len(_cache) >= _CACHE_MAX:
        _cache.clear()
    _cache[key] = (now + _CACHE_TTL_S, caller)
    return caller
