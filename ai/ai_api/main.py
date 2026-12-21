"""ProCTTH AI Service HTTP API. Run: uvicorn ai_api.main:app --host 0.0.0.0 --port 8080"""
from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse

from ai_service.common import reqctx
from ai_api import errors
from ai_api.activity import activity, is_work
from ai_api.context import AppContext
from ai_api.routers import chat, check, documents, forms, models, sdv, suggest, system
from ai_api.settings import API_VERSION, ApiSettings, get_settings

log = logging.getLogger("ai_api")

DESCRIPTION = """
Direct AI-service API for the ProCTTH frontend and backend.

**Authentication** - send `X-API-Key: <key>` (server-to-server) or `Authorization: Bearer <JWT>` (browser, signed with the shared secret).
Admin-only endpoints (documents upload/delete, models, metrics) need an admin key or an admin role in the JWT.

**Errors** always look like `{"error": {"code", "message", "details", "requestId"}}`.
"""


class JsonFormatter(logging.Formatter):
    RESERVED = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime"}

    def format(self, r: logging.LogRecord) -> str:
        d = {"time": self.formatTime(r, "%Y-%m-%dT%H:%M:%S%z"), "level": r.levelname, "logger": r.name, "message": r.getMessage()}
        d.update({k: v for k, v in r.__dict__.items() if k not in self.RESERVED})
        if r.exc_info:
            d["exception"] = self.formatException(r.exc_info)
        return json.dumps(d, default=str)


class _QuietProbes(logging.Filter):
    """Drops the uvicorn access line of a SUCCESSFUL GET /health or /ready (the container health check calls it from 127.0.0.1 every 60 s).
    Failures are still logged."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return not (('"GET /health' in msg or '"GET /ready' in msg) and " 200" in msg)


def setup_logging(s: ApiSettings) -> None:
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(JsonFormatter() if s.log_json else logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    h.addFilter(reqctx.RequestIdFilter())
    logging.getLogger("uvicorn.access").addFilter(_QuietProbes())      # Docker / Kubernetes probes are not worth a log line each          # every log line carries the request id (also those of the checker)
    root = logging.getLogger()
    root.handlers[:] = [h]
    root.setLevel(s.log_level.upper())


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    s = settings or get_settings()
    setup_logging(s)
    problems = s.production_problems()
    if s.is_production and problems:
        raise RuntimeError("Refusing to start in production: " + "; ".join(problems))
    for p in problems:
        log.warning("configuration warning: %s", p)
    # Say how the service authenticates (names and lengths only, never the keys): the first thing to check on a 401.
    env_file = Path(".env").resolve()
    log.info("auth: working dir %s | .env %s | admin keys %s | client keys %s | jwt %s | auth_disabled %s",
             Path.cwd(), "found" if env_file.exists() else "NOT FOUND here (settings come only from the OS environment)",
             [(n, len(k)) for n, k in s.parsed_keys(admin=True)], [(n, len(k)) for n, k in s.parsed_keys(admin=False)],
             s.jwt_enabled, s.auth_disabled)
    if not s.result_signing_key:
        log.warning("AI_RESULT_SIGNING_KEY is not set: %s", "verdict reuse and reviewer rejections are DISABLED (production)." if s.is_production
                    else "unsigned verdict reuse is allowed (development only).")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ctx = AppContext.build(s)
        app.state.ctx = ctx
        log.info("recovered interrupted work", extra={"documents": ctx.documents.fail_interrupted(), "jobs": ctx.jobs.fail_interrupted(),
                                                       "purged_jobs": ctx.jobs.purge_older_than(s.sdv_job_ttl_hours, ctx.root / "uploads")})
        from ai_service.observability import configure_tracing
        configure_tracing()
        from ai_service.config import settings as ai
        if ai.ocr_preload:
            import asyncio
            import importlib.util
            if importlib.util.find_spec("paddleocr"):
                from ai_service.ocr.ocr_service import preload_ocr
                asyncio.get_running_loop().run_in_executor(None, preload_ocr)
        log.info("started", extra={"version": API_VERSION, "env": s.env})
        yield

    app = FastAPI(title="ProCTTH AI Service API", version=API_VERSION, description=DESCRIPTION, lifespan=lifespan, root_path=s.root_path,
                  docs_url="/docs" if s.docs_on else None, redoc_url=None, openapi_url="/openapi.json" if s.docs_on else None,
                  redirect_slashes=False)
    app.state.settings = s
    errors.install(app, s.is_production)
    if s.cors_origin_list:
        app.add_middleware(CORSMiddleware, allow_origins=s.cors_origin_list, allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
                           allow_headers=["Authorization", "X-API-Key", "Content-Type", "X-Request-Id"], expose_headers=["X-Request-Id", "Retry-After"],
                           max_age=600)

    @app.middleware("http")
    async def request_guard(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.request_id = rid
        reqctx.request_id.set(rid)
        limit = (s.max_upload_mb if request.url.path.endswith(("/documents", "/sdv/jobs")) else s.max_json_body_mb) * 1024 * 1024
        try:
            too_big = int(request.headers.get("content-length", "0")) > limit + 1024 * 64
        except ValueError:
            too_big = True
        started = time.perf_counter()
        if too_big:
            resp = JSONResponse({"error": {"code": "payload_too_large", "message": "Request body is too large.", "details": None, "requestId": rid}}, status_code=413)
        else:
            work = is_work(request.method, request.url.path)
            if work:
                activity.begin()
            try:
                resp = await call_next(request)
            finally:
                if work:
                    activity.end()
        resp.headers["X-Request-Id"] = rid
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Cache-Control"] = "no-store"
        if request.url.path not in ("/health", "/ready"):
            log.info("request", extra={"method": request.method, "path": request.url.path, "status": resp.status_code, "requestId": rid,
                                       "ms": int((time.perf_counter() - started) * 1000)})
        return resp

    for r in (system, check, forms, documents, sdv, chat, models, suggest):
        app.include_router(r.router)
    return app


app = create_app()
