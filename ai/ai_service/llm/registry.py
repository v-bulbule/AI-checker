from ai_service.contracts import CamelModel
from ai_service.config import settings
from ai_service.llm.provider import LLMProvider, EmbeddingProvider
from ai_service.llm.langchain_provider import LangChainChatProvider, LangChainEmbeddingProvider

# The only supported providers: all three run locally / on your own server.
PROVIDERS = ("ollama", "llamacpp", "vllm")

# Providers whose served models are arbitrary: structured output goes through the JSON-schema
# constrained fallback (llama.cpp grammar / vLLM guided decoding, see langchain_provider.py).
# Ollama talks through app/llm/ollama_native.py (JSON-schema `format`).
NATIVE_STRUCTURED = {
    "ollama": lambda model: any(
        model.lower().startswith(m)
        for m in ["qwen2.5", "qwen3", "llama3.1", "llama3.2", "mistral-nemo", "gemma2"]
    ),
    "llamacpp": lambda model: False,
    "vllm": lambda model: False,
}


def default_base_url(provider: str, embedding: bool = False) -> str:
    """The base URL each provider uses when the AI Settings screen leaves it empty (from .env)."""
    if provider == "ollama":
        return settings.ollama_base_url
    if provider == "llamacpp":
        return (settings.llamacpp_embedding_base_url or settings.llamacpp_base_url) if embedding else settings.llamacpp_base_url
    if provider == "vllm":
        return settings.vllm_base_url
    raise ValueError(f"Unknown provider: {provider}")


def _api_key(provider: str) -> str:
    if provider == "llamacpp":
        return settings.llamacpp_api_key or "no-key"
    if provider == "vllm":
        return settings.vllm_api_key or "local-vllm-key"
    return ""


class ModelSettings(CamelModel):
    """Model configuration. It comes from `.env` ONLY (LLM_PROVIDER, LLM_MODEL, LLM_BASE_URL, LLM_TEMPERATURE,
    LLM_CONTEXT_WINDOW, EMBEDDING_PROVIDER, EMBEDDING_MODEL, EMBEDDING_BASE_URL): there is no second copy in a
    JSON file that could silently disagree with it. Change `.env`, restart the backend."""

    llm_provider: str = "ollama"  # "ollama" | "llamacpp" | "vllm"
    llm_model: str = ""
    llm_base_url: str = ""        # empty = the provider's default URL from .env
    temperature: float = 0.1
    context_window: int = 8192
    embedding_provider: str = "llamacpp"
    embedding_model: str = ""
    embedding_base_url: str = ""
    # Admin toggle: reuse the previous AI verdict / reviewer rejection for an unchanged field instead of re-running.
    reuse_previous_results: bool = True


def llm_base_url(s: ModelSettings) -> str:
    return (s.llm_base_url or "").strip().rstrip("/") or default_base_url(s.llm_provider).rstrip("/")


def embedding_base_url(s: ModelSettings) -> str:
    return (s.embedding_base_url or "").strip().rstrip("/") or default_base_url(s.embedding_provider, embedding=True).rstrip("/")


class SettingsLocked(Exception):
    """Runtime changes are not possible (no settings file configured by the host)."""


# ---- Runtime override ---------------------------------------------------------------------------------------------
# `.env` gives the START-UP defaults. When the host calls `set_settings_store(path)`, an admin can change provider /
# model / URLs from the UI: the change is written to that JSON file and layered over `.env` on every read, so it takes
# effect for the next AI call without a restart. Delete the file to go back to `.env`.
import json as _json
import os as _os
import threading as _threading
from pathlib import Path as _Path

_store_path: _Path | None = None
_store_lock = _threading.Lock()
_EDITABLE = ("llm_provider", "llm_model", "llm_base_url", "temperature", "context_window",
             "embedding_provider", "embedding_model", "embedding_base_url", "reuse_previous_results")


def set_settings_store(path) -> None:
    global _store_path
    _store_path = _Path(path) if path else None


def _read_override() -> dict:
    if _store_path is None or not _store_path.exists():
        return {}
    try:
        data = _json.loads(_store_path.read_text(encoding="utf-8"))
        return {k: v for k, v in data.items() if k in _EDITABLE} if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}      # a damaged file falls back to .env instead of breaking every AI call


def get_model_settings() -> ModelSettings:
    s = _env_settings()
    over = _read_override()
    if over:
        s = ModelSettings(**{**s.model_dump(), **over})
    s.llm_provider, s.embedding_provider = s.llm_provider.strip().lower(), s.embedding_provider.strip().lower()
    for field in ("llm_provider", "embedding_provider"):
        if getattr(s, field) not in PROVIDERS:
            raise ValueError(f"{field.upper()} must be one of: {', '.join(PROVIDERS)} (got {getattr(s, field)!r})")
    return s


def _env_settings() -> ModelSettings:
    s = ModelSettings(
        llm_provider=settings.llm_provider.strip().lower(), llm_model=settings.llm_model.strip(),
        llm_base_url=settings.llm_base_url.strip(), temperature=settings.llm_temperature,
        context_window=settings.llm_context_window, embedding_provider=settings.embedding_provider.strip().lower(),
        embedding_model=settings.embedding_model.strip(), embedding_base_url=settings.embedding_base_url.strip(),
        reuse_previous_results=settings.ai_reuse_previous_results)
    for field in ("llm_provider", "embedding_provider"):
        if getattr(s, field) not in PROVIDERS:
            raise ValueError(f"{field.upper()} in .env must be one of: {', '.join(PROVIDERS)} (got {getattr(s, field)!r})")
    return s


def reuse_previous_results() -> bool:
    """The admin toggle: may the AI Check / query drafting reuse an earlier result for an unchanged field?"""
    try:
        return bool(get_model_settings().reuse_previous_results)
    except Exception:  # noqa: BLE001  - a settings problem must never break a check; fall back to the .env default
        return bool(settings.ai_reuse_previous_results)


def update_model_settings(patch: dict) -> ModelSettings:
    """Validate and persist the changed fields (atomic write); returns the settings now in force."""
    if _store_path is None:
        raise SettingsLocked("No settings file is configured; edit .env and restart the backend.")
    clean = {k: v for k, v in patch.items() if k in _EDITABLE and v is not None}
    for k in ("llm_provider", "embedding_provider"):
        if k in clean:
            clean[k] = str(clean[k]).strip().lower()
            if clean[k] not in PROVIDERS:
                raise ValueError(f"{k} must be one of: {', '.join(PROVIDERS)}")
    for k in ("llm_model", "embedding_model", "llm_base_url", "embedding_base_url"):
        if k in clean:
            clean[k] = str(clean[k]).strip()
    with _store_lock:
        current = _read_override()
        current.update(clean)
        _store_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = _store_path.with_suffix(".tmp")
        tmp.write_text(_json.dumps(current, indent=2), encoding="utf-8")
        _os.replace(tmp, _store_path)
    return get_model_settings()


def reset_model_settings() -> ModelSettings:
    """Drop the runtime override: back to the `.env` values."""
    with _store_lock:
        if _store_path is not None and _store_path.exists():
            _store_path.unlink()
    return get_model_settings()


def _build_chat_client(provider: str, model: str, temperature: float, context_window: int, base_url: str | None = None):
    """
    THE swap point for the LangChain-backed providers (llama.cpp and vLLM both speak the OpenAI chat API,
    so no extra package is needed). `model` is a label for llama.cpp (it serves whatever GGUF it was started
    with); for vLLM it must be the served model name. The context window is set on the SERVER (-c /
    --max-model-len), NOT here -- keep it equal to the "Context window" setting.
    """
    if provider in ("llamacpp", "vllm"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=_api_key(provider),
            base_url=base_url or default_base_url(provider),
            timeout=max(settings.llm_timeout_seconds, 300) if provider == "llamacpp" else settings.llm_timeout_seconds,
            max_retries=1,
            max_tokens=settings.llm_max_output_tokens,
        )
    raise ValueError(f"Unknown LLM provider: {provider} (use ollama, llamacpp or vllm)")


def _build_embedding_client(provider: str, model: str, base_url: str | None = None):
    if provider != "llamacpp" and not settings.allow_other_embedding_providers:
        # Protocol embeddings run ONLY through the llama.cpp server (Nomic text embedding). Mixed embedding backends would give vectors from
        # different models/poolings in one index, which silently ruins retrieval.
        raise ValueError(f"Embedding provider '{provider}' is not allowed: protocol embeddings must run through the llama.cpp server "
                         "(EMBEDDING_PROVIDER=llamacpp). Set ALLOW_OTHER_EMBEDDING_PROVIDERS=true only for experiments.")
    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(base_url=base_url or settings.ollama_base_url, model=model)

    if provider in ("llamacpp", "vllm"):
        from langchain_openai import OpenAIEmbeddings

        # check_embedding_ctx_length=False is required: otherwise langchain pre-tokenises with tiktoken and
        # sends token IDs, which llama-server / vLLM do not accept -- they need the plain strings.
        return OpenAIEmbeddings(
            model=model,
            api_key=_api_key(provider),
            base_url=base_url or default_base_url(provider, embedding=True),
            check_embedding_ctx_length=False,
        )

    raise ValueError(f"Unknown or unsupported embedding provider: {provider} (use ollama, llamacpp or vllm)")


def get_llm_provider() -> LLMProvider:
    s = get_model_settings()
    if s.llm_provider == "ollama":
        # Talk to Ollama directly (think:false, JSON-schema output, timeout, tracing).
        # See app/llm/ollama_native.py for why this replaced LangChain's ChatOllama.
        from ai_service.llm.ollama_native import OllamaChatProvider

        return OllamaChatProvider(
            model=s.llm_model,
            base_url=llm_base_url(s),
            temperature=s.temperature,
            context_window=s.context_window,
            think=settings.ollama_think,
            keep_alive=settings.ollama_keep_alive,
            max_tokens=settings.llm_max_output_tokens,
            timeout=settings.llm_timeout_seconds,
        )
    client = _build_chat_client(s.llm_provider, s.llm_model, s.temperature, s.context_window, llm_base_url(s))
    supports_native = NATIVE_STRUCTURED.get(s.llm_provider, lambda m: False)(s.llm_model)
    return LangChainChatProvider(
        provider_id=s.llm_provider,
        model_name=s.llm_model,
        client=client,
        context_window=s.context_window,
        supports_native_structured=supports_native,
        base_url=llm_base_url(s) if s.llm_provider in ("vllm", "llamacpp") else None,
        api_key=_api_key(s.llm_provider),
    )


def get_embedding_provider() -> EmbeddingProvider:
    s = get_model_settings()
    client = _build_embedding_client(s.embedding_provider, s.embedding_model, embedding_base_url(s))
    return LangChainEmbeddingProvider(provider_id=s.embedding_provider, model_name=s.embedding_model, client=client)


async def list_available_models(provider: str | None = None, base_url: str | None = None) -> list[dict]:
    """
    Models the server at `base_url` currently offers (Ollama: pulled models, llama.cpp / vLLM: GET /v1/models).
    With no arguments it uses the saved settings. Raises on connection errors so the settings screen can
    show WHY nothing was found; callers that only want a list can catch it.
    """
    import httpx

    s = get_model_settings()
    provider = provider or s.llm_provider
    url = (base_url or "").strip().rstrip("/") or (llm_base_url(s) if provider == s.llm_provider else default_base_url(provider).rstrip("/"))
    async with httpx.AsyncClient(timeout=5) as client:
        if provider == "ollama":
            res = await client.get(f"{url}/api/tags")
            res.raise_for_status()
            return [
                {"name": m["name"], "size": m.get("size", 0), "modified_at": m.get("modified_at", "")}
                for m in res.json().get("models", [])
            ]
        if provider in ("llamacpp", "vllm"):
            res = await client.get(f"{url}/models", headers={"Authorization": f"Bearer {_api_key(provider)}"})
            res.raise_for_status()
            return [
                {"name": m["id"], "size": (m.get("meta") or {}).get("size", 0) or 0, "modified_at": ""}
                for m in res.json().get("data", [])
            ]
    raise ValueError(f"Unknown provider: {provider} (use ollama, llamacpp or vllm)")
