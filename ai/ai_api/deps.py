from __future__ import annotations

from fastapi import Depends, Request

from ai_api.context import AppContext
from ai_api.ratelimit import limiter
from ai_api.security import Principal, require_client


def get_ctx(request: Request) -> AppContext:
    return request.app.state.ctx


def heavy(request: Request, principal: Principal = Depends(require_client)) -> Principal:
    """Endpoints that call the model count against a stricter per-caller limit."""
    s = request.app.state.ctx.settings
    limiter.check(principal.name, "all", s.rate_limit_per_minute)
    limiter.check(principal.name, "heavy", s.rate_limit_heavy_per_minute)
    return principal


def light(request: Request, principal: Principal = Depends(require_client)) -> Principal:
    limiter.check(principal.name, "all", request.app.state.ctx.settings.rate_limit_per_minute)
    return principal


def sid(value: str) -> str:
    """Validated id from the URL or a form field (never lets a path leave the data folder)."""
    from ai_api.errors import ApiError
    from ai_api.storage import safe_id
    try:
        return safe_id(value)
    except ValueError:
        raise ApiError(422, "invalid_id", "Ids use letters, digits, '-' and '_' (6-64 characters).") from None
