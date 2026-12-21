"""Authentication and authorisation.

Two ways to call the API:
  * server-to-server: an API key in `X-API-Key` (or `Authorization: Bearer <key>`). Keep it on a server.
  * browser: the logged-in user's JWT from the ProCTTH backend in `Authorization: Bearer <jwt>`, verified here with
    the shared secret / public key. The role claim decides whether the caller may manage documents and models.

Scopes: "client" may run checks, read documents and chat. "admin" may also upload / delete protocol documents and
read model configuration and metrics."""
from __future__ import annotations

import hmac
from dataclasses import dataclass
from typing import Optional

import jwt
from fastapi import Depends, Request

from ai_api.errors import ApiError
from ai_api.settings import ApiSettings, get_settings


@dataclass(frozen=True)
class Principal:
    name: str
    scope: str            # "client" | "admin"
    kind: str             # "api_key" | "jwt" | "anonymous"
    role: Optional[str] = None

    @property
    def is_admin(self) -> bool:
        return self.scope == "admin"


def _match_key(token: str, settings: ApiSettings) -> Optional[Principal]:
    found: Optional[Principal] = None
    # Compare against every key (no early exit) so timing does not reveal which one matched.
    for admin in (True, False):
        for name, key in settings.parsed_keys(admin=admin):
            if hmac.compare_digest(token.encode(), key.encode()) and found is None:
                found = Principal(name=name, scope="admin" if admin else "client", kind="api_key")
    return found


def _from_jwt(token: str, settings: ApiSettings) -> Principal:
    try:
        claims = jwt.decode(
            token, settings.jwt_secret, algorithms=[a.strip() for a in settings.jwt_algorithms.split(",") if a.strip()],
            audience=settings.jwt_audience or None, issuer=settings.jwt_issuer or None,
            options={"verify_aud": bool(settings.jwt_audience), "verify_iss": bool(settings.jwt_issuer), "require": ["exp"]})
    except jwt.ExpiredSignatureError:
        raise ApiError(401, "token_expired", "The access token has expired.", headers={"WWW-Authenticate": "Bearer"})
    except jwt.PyJWTError:
        raise ApiError(401, "invalid_token", "The access token is not valid.", headers={"WWW-Authenticate": "Bearer"})
    role = str(claims.get(settings.jwt_role_claim) or "") or None
    allowed = [r.strip().lower() for r in settings.jwt_allowed_roles.split(",") if r.strip()]
    if allowed and (role or "").lower() not in allowed:
        raise ApiError(403, "role_not_allowed", "This role may not use the AI service.")
    admin_roles = [r.strip().lower() for r in settings.jwt_admin_roles.split(",") if r.strip()]
    return Principal(name=str(claims.get(settings.jwt_subject_claim) or "user"),
                     scope="admin" if (role or "").lower() in admin_roles else "client", kind="jwt", role=role)


def authenticate(request: Request) -> Principal:
    settings = getattr(request.app.state, "settings", None) or get_settings()
    if settings.auth_disabled and not settings.is_production:
        return Principal(name="anonymous", scope="admin", kind="anonymous")
    token = request.headers.get("x-api-key", "").strip()
    bearer = request.headers.get("authorization", "")
    if not token and bearer.lower().startswith("bearer "):
        token = bearer[7:].strip()
    if not token:
        raise ApiError(401, "unauthorized", "Missing credentials: send X-API-Key or Authorization: Bearer <token>.",
                       headers={"WWW-Authenticate": "Bearer"})
    principal = _match_key(token, settings)
    if principal is None and settings.jwt_enabled and token.count(".") == 2:
        principal = _from_jwt(token, settings)
    if principal is None:
        raise ApiError(401, "invalid_credentials", "The API key or token is not valid.", headers={"WWW-Authenticate": "Bearer"})
    request.state.principal = principal
    return principal


def require_client(principal: Principal = Depends(authenticate)) -> Principal:
    return principal


def require_admin(principal: Principal = Depends(authenticate)) -> Principal:
    if not principal.is_admin:
        raise ApiError(403, "forbidden", "This operation needs an administrator key or role.")
    return principal
