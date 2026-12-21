from __future__ import annotations

import importlib.util
import tempfile
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Query

from ai_service.checker.ai_checker import PROMPT_VERSION
from ai_service.common import metrics
from ai_service.config import settings as ai_settings
from ai_service.observability import tracing_enabled
from ai_api.context import AppContext
from ai_api.deps import get_ctx, light
from ai_api.schemas import CheckStatus, HealthResponse, MetricsResponse, ReadyResponse, VersionResponse
from ai_api.security import require_admin
from ai_api.settings import API_VERSION

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse, summary="Liveness probe (no authentication)")
def health():
    return HealthResponse(version=API_VERSION, time=datetime.now(timezone.utc).isoformat())


@router.get("/ready", response_model=ReadyResponse, summary="Readiness probe (no authentication)",
            description="Checks that storage is writable and rule packs load. With `deep=true` it also contacts the model server.")
async def ready(deep: bool = Query(default=False), ctx: AppContext = Depends(get_ctx)):
    checks: dict[str, CheckStatus] = {}
    try:
        with tempfile.NamedTemporaryFile(dir=ctx.root, prefix=".ready-", delete=True):
            pass
        checks["storage"] = CheckStatus(ok=True, detail=str(ctx.root))
    except OSError as e:
        checks["storage"] = CheckStatus(ok=False, detail=str(e))
    from ai_service.validation.rulebook import load_packs
    packs = load_packs()
    checks["rulePacks"] = CheckStatus(ok=True, detail=f"{len(packs)} loaded")
    checks["ocr"] = CheckStatus(ok=importlib.util.find_spec("paddleocr") is not None,
                                detail="PaddleOCR installed" if importlib.util.find_spec("paddleocr") else "PaddleOCR not installed: AI-SDV document reading is unavailable")
    if deep:
        from ai_service.llm.registry import list_available_models
        try:
            models = await list_available_models()
            checks["modelServer"] = CheckStatus(ok=True, detail=f"{len(models)} models")
        except Exception as e:  # noqa: BLE001
            checks["modelServer"] = CheckStatus(ok=False, detail=f"{type(e).__name__}: {str(e)[:160]}")
        from ai_service.llm.registry import get_embedding_provider
        try:
            vec = await get_embedding_provider().embed_query("ready")
            checks["embeddingServer"] = CheckStatus(ok=bool(vec), detail=f"{len(vec)} dimensions")
        except Exception as e:  # noqa: BLE001
            checks["embeddingServer"] = CheckStatus(ok=False, detail=f"{type(e).__name__}: {str(e)[:160]}")
    critical = ("storage", "rulePacks", "modelServer", "embeddingServer")
    degraded = any(not c.ok for n, c in checks.items() if n in critical)
    return ReadyResponse(status="degraded" if degraded else "ready", checks=checks)


@router.get("/v1/version", response_model=VersionResponse, summary="Service and prompt version", dependencies=[Depends(light)])
def version(ctx: AppContext = Depends(get_ctx)):
    return VersionResponse(version=API_VERSION, prompt_version=PROMPT_VERSION, environment=ctx.settings.env)


@router.get("/v1/activity", summary="Is the AI doing work? (admin)", dependencies=[Depends(require_admin)],
            description="`idleSeconds` = time since the last real AI work (probes, metrics and document-list reads do not count). The idle watcher of the on-demand GPU "
                        "instance polls this and powers the instance off after 10 idle minutes. `busy` is true while a request, a background job (SDV, indexing) or queued model work exists.")
def get_activity(ctx: AppContext = Depends(get_ctx)):
    from ai_api.activity import activity
    from ai_service.llm import resilience
    return activity.snapshot(background_tasks=len(ctx.background), queued=resilience._waiting)


@router.get("/v1/metrics", response_model=MetricsResponse, summary="Counters and timings (admin)", dependencies=[Depends(require_admin)])
def get_metrics():
    return MetricsResponse(metrics={**metrics.snapshot(), "langsmithTracing": tracing_enabled(), "llmProvider": ai_settings.llm_provider})
