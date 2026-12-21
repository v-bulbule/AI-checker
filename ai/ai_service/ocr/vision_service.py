"""
Vision-model second opinion for handwritten / low-quality documents.

PaddleOCR is a printed-text engine; on handwriting it produces confident-looking
garbage ("Jai ae", "45-Oct-2023"). When a document is flagged (or OCR_VISION_MODE=always)
and a vision-capable model is configured, the page image is sent to that model to be
transcribed instead. The transcript is plain "Label: value" lines, so the normal
extraction and mapping steps work unchanged.

The result is still treated as UNRELIABLE (handwriting_suspected stays on): a vision
model can misread handwriting too, so the verdict logic never raises an automatic
query from such a document. This only makes the extracted text far more useful.

Vision-capable setups:
  * OCR_VISION_PROVIDER empty (same server as chat):
      - LLM_PROVIDER = ollama + OCR_VISION_MODEL (e.g. medgemma1.5, qwen2.5vl:3b, gemma3:4b)
      - LLM_PROVIDER = llamacpp | vllm + OCR_VISION_MODEL set (the SERVED chat model must be multimodal)
  * OCR_VISION_PROVIDER set: the vision model runs on its own server, independent of the chat model
    (e.g. chat on vLLM + MedGemma on Ollama). OCR_VISION_MODEL is the model name sent to that server.
"""
import io
import logging

from ai_service.config import settings
from ai_service.llm.registry import get_model_settings
from ai_service.observability import traceable

log = logging.getLogger("app")


VISION_SYSTEM = (
    "You transcribe scanned forms and reports, including handwriting, exactly as written. "
    "Never guess or complete a value: write [illegible] for anything you cannot read."
)
VISION_PROMPT = (
    "Transcribe ALL the text on this document. Write one fact per line as `Label: value` "
    "(for table rows use `Row label: value`; for checkboxes `Label: Yes` or `Label: No`). "
    "Keep dates, numbers and units exactly as written. Put headings on their own line. "
    "Output only the transcription, nothing else."
)


def vision_available() -> bool:
    ms = get_model_settings()
    if settings.ocr_vision_mode == "off":
        return False
    return bool(settings.ocr_vision_model.strip())


def should_use_vision(handwriting_suspected: bool, reliability: int | None) -> bool:
    mode = settings.ocr_vision_mode
    if mode == "off" or not vision_available():
        return False
    if mode == "always":
        return True
    return bool(handwriting_suspected) or (reliability is not None and reliability < 75)


def _prepare_images(path: str, mime_type: str) -> list[bytes]:
    """JPEG bytes per page (up to ocr_vision_max_pages), longest side capped at ocr_vision_max_side."""
    from PIL import Image

    def shrink(img) -> bytes:
        img = img.convert("RGB")
        side = settings.ocr_vision_max_side
        if max(img.size) > side:
            img.thumbnail((side, side))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        return buf.getvalue()

    if mime_type == "application/pdf":
        try:
            import pypdfium2 as pdfium
        except ImportError:
            raise RuntimeError("Reading a scanned PDF with a vision model needs: pip install pypdfium2")
        pdf = pdfium.PdfDocument(path)
        pages = []
        for i in range(min(len(pdf), settings.ocr_vision_max_pages)):
            pages.append(shrink(pdf[i].render(scale=2.0).to_pil()))
        return pages
    with Image.open(path) as img:
        return [shrink(img)]


def vision_target() -> dict:
    """Where the vision call goes: {"provider", "model", "base_url", "own_server"}. Pure configuration, no network.

    OCR_VISION_PROVIDER empty -> the chat provider (legacy behaviour; for vLLM / llama.cpp the served chat model is
    used and OCR_VISION_MODEL is only the on-switch). OCR_VISION_PROVIDER set -> its own server and model."""
    from ai_service.llm.registry import PROVIDERS, default_base_url, llm_base_url

    ms = get_model_settings()
    own = (settings.ocr_vision_provider or "").strip().lower()
    if own and own not in PROVIDERS:
        raise ValueError(f"OCR_VISION_PROVIDER must be one of: {', '.join(PROVIDERS)} (got {own!r})")
    provider = own or ms.llm_provider
    explicit_url = (settings.ocr_vision_base_url or "").strip().rstrip("/")
    if explicit_url:
        base = explicit_url
    elif provider == ms.llm_provider:
        base = llm_base_url(ms)
    else:
        base = default_base_url(provider).rstrip("/")
    model = settings.ocr_vision_model.strip() if (own or provider == "ollama") else ms.llm_model
    return {"provider": provider, "model": model, "base_url": base, "own_server": bool(own or explicit_url)}


async def _call_vision(images: list[bytes]) -> str:
    target = vision_target()
    if target["provider"] == "ollama":
        from ai_service.llm.ollama_native import OllamaChatProvider

        provider = OllamaChatProvider(
            model=target["model"], base_url=target["base_url"], temperature=0.0,
            context_window=settings.ocr_vision_context_window, think=False, keep_alive=settings.ollama_keep_alive,
            max_tokens=settings.ocr_vision_max_output_tokens, timeout=settings.ocr_vision_timeout_seconds)
        return await provider.describe_images(VISION_SYSTEM, VISION_PROMPT, images, model=target["model"])

    import base64

    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import ChatOpenAI

    from ai_service.llm.registry import _api_key

    client = ChatOpenAI(
        model=target["model"], temperature=0.0, base_url=target["base_url"],
        api_key=(settings.ocr_vision_api_key or _api_key(target["provider"]) or "no-key"),
        timeout=settings.ocr_vision_timeout_seconds, max_retries=1, max_tokens=settings.ocr_vision_max_output_tokens)
    content = [{"type": "text", "text": VISION_PROMPT}] + [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode("ascii")}}
        for b in images
    ]
    result = await client.ainvoke([SystemMessage(content=VISION_SYSTEM), HumanMessage(content=content)])
    raw = result.content
    return raw if isinstance(raw, str) else "\n".join(p.get("text", "") for p in raw if isinstance(p, dict))


@traceable(run_type="chain", name="vision.transcribe")
async def transcribe_with_vision(path: str, mime_type: str) -> str:
    """Returns the transcript, or "" when the vision call is unavailable/fails (never raises)."""
    if not vision_available():
        return ""
    try:
        text = await _call_vision(_prepare_images(path, mime_type))
        return (text or "").strip()
    except Exception as e:  # vision is a bonus; the OCR text still stands
        log.warning("Vision transcription failed (%s); keeping the OCR text", e)
        return ""
