from __future__ import annotations

from fastapi import APIRouter, Depends

from ai_service.config import settings as s
from ai_service.llm.registry import get_model_settings, list_available_models, llm_base_url
from ai_service.observability import tracing_enabled
from ai_service.ocr.vision_service import vision_available, vision_target
from ai_api.schemas import ModelConfigResponse, ModelProbeResponse, VisionConfig
from ai_api.security import require_admin

router = APIRouter(prefix="/v1/models", tags=["Models (admin)"], dependencies=[Depends(require_admin)])


@router.get("/config", response_model=ModelConfigResponse, summary="Effective model configuration (read-only; change it in .env)")
def config():
    ms = get_model_settings()
    try:
        t = vision_target()
    except ValueError:
        t = {}
    return ModelConfigResponse(
        llm_provider=ms.llm_provider, llm_model=ms.llm_model, llm_base_url=llm_base_url(ms), temperature=ms.temperature,
        context_window=ms.context_window, max_output_tokens=s.llm_max_output_tokens, embedding_provider=ms.embedding_provider,
        embedding_model=ms.embedding_model,
        vision=VisionConfig(enabled=vision_available(), mode=s.ocr_vision_mode, provider=t.get("provider"), model=t.get("model"),
                            base_url=t.get("base_url"), own_server=bool(t.get("own_server"))),
        ocr_detection_model=s.ocr_det_model, ocr_recognition_model=s.ocr_rec_model, langsmith_tracing=tracing_enabled())


@router.get("/probe", response_model=ModelProbeResponse, summary="Contact the model server and list its models")
async def probe(target: str = "llm", provider: str | None = None, base_url: str | None = None):
    try:
        if provider:
            models = await list_available_models(provider, base_url)
        elif target == "vision":
            t = vision_target()
            models = await list_available_models(t["provider"], t["base_url"])
        else:
            models = await list_available_models()
        return ModelProbeResponse(reachable=True, models=[m["name"] for m in models], context_window_reported=get_model_settings().context_window)
    except Exception as e:  # noqa: BLE001
        return ModelProbeResponse(reachable=False, detail=f"{type(e).__name__}: {str(e)[:200]}")


@router.post("/ping", summary="One tiny real model call with the configured model")
async def ping():
    import time

    from ai_service.llm.provider import ChatMessage
    from ai_service.llm.registry import get_llm_provider
    t0 = time.perf_counter()
    try:
        p = get_llm_provider()
        reply = await p.chat([ChatMessage(role="user", content="Reply with the single word: ready")])
        return {"ok": True, "reply": (reply or "").strip()[:80], "model": p.model, "latencyMs": round((time.perf_counter() - t0) * 1000), "error": None}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "reply": "", "model": get_model_settings().llm_model, "latencyMs": None, "error": f"{type(e).__name__}: {str(e)[:200]}"}
