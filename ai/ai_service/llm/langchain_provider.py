import json
import logging
import re
import time
from typing import TypeVar
from pydantic import BaseModel
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from ai_service.llm.provider import LLMProvider, EmbeddingProvider, ChatMessage, ModelCapabilities

SchemaT = TypeVar("SchemaT", bound=BaseModel)
log = logging.getLogger("proctth.llm")

# (base_url, model) -> (fetched_at, server max_model_len or None). A server restarted with another
# --max-model-len is noticed within a minute without a backend restart.
_SERVER_CTX: dict[tuple[str, str], tuple[float, int | None]] = {}
_SERVER_CTX_TTL = 60.0


async def server_context_window(base_url: str | None, api_key: str, model: str) -> int | None:
    """The context length the vLLM server was actually started with (`max_model_len` in GET /v1/models).
    None when the server does not report it (llama.cpp, Ollama) or cannot be reached."""
    if not base_url:
        return None
    key = (base_url, model)
    hit = _SERVER_CTX.get(key)
    if hit and time.monotonic() - hit[0] < _SERVER_CTX_TTL:
        return hit[1]
    value: int | None = None
    try:
        import httpx

        async with httpx.AsyncClient(timeout=3) as c:
            res = await c.get(f"{base_url.rstrip('/')}/models", headers={"Authorization": f"Bearer {api_key}"})
            res.raise_for_status()
            rows = res.json().get("data", [])
            row = next((r for r in rows if r.get("id") == model), rows[0] if rows else {})
            value = int(row["max_model_len"]) if row.get("max_model_len") else None
    except Exception as e:  # noqa: BLE001 - discovery is best-effort, the overflow retry is the backstop
        log.info("could not read the server context window from %s (%s)", base_url, type(e).__name__)
    _SERVER_CTX[key] = (time.monotonic(), value)
    return value


_CTX_ERR = re.compile(r"maximum context length is (\d+)", re.I)


def context_limit_from_error(exc: BaseException) -> int | None:
    """N from "This model's maximum context length is N tokens ..." (vLLM / OpenAI 400), else None."""
    m = _CTX_ERR.search(str(exc)) or re.search(r"available context size \((\d+)", str(exc))
    return int(m.group(1)) if m else None


def _strip_thinking(text: str) -> str:
    """Removes a <think>...</think> block if one is present — a safety net
    for hybrid-reasoning models (see _disable_thinking above) independent of
    whether the in-prompt /no_think directive was actually honored."""
    return re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()


def _to_lc_messages(messages: list[ChatMessage]):
    out = []
    for m in messages:
        if m.role == "system":
            out.append(SystemMessage(content=m.content))
        elif m.role == "assistant":
            out.append(AIMessage(content=m.content))
        else:
            out.append(HumanMessage(content=m.content))
    return out


from ai_service.config import settings
from ai_service.common import metrics
from ai_service.llm.resilience import TransientLLMError, call_resilient
from ai_service.llm.meta import LLMOutputTruncated


class LangChainChatProvider(LLMProvider):
    """
    Thin, provider-agnostic wrapper around any LangChain BaseChatModel.
    llama.cpp and vLLM (OpenAI-compatible servers) plug in here — this class contains all
    the shared chat / structured-output / fallback logic exactly once.
    """

    def __init__(
        self,
        provider_id: str,
        model_name: str,
        client: BaseChatModel,
        context_window: int,
        supports_native_structured: bool,
        base_url: str | None = None,
        api_key: str = "",
    ):
        self._base_url = base_url
        self._api_key = api_key
        self.id = provider_id
        self.model = model_name
        self._client = client
        self._context_window = context_window
        self._supports_native_structured = supports_native_structured
        # Qwen3 (and some other hybrid-reasoning Ollama models) generate an
        # internal <think>...</think> block before the actual answer unless
        # told not to. For a narrow structured-extraction task that is pure
        # wasted computation (often more tokens than the actual answer), and
        # occasionally leaks into the parsed output. langchain-ollama 0.2.2
        # (pinned in requirements.txt) predates the native `think=False` API
        # parameter, so rather than risk a constructor kwarg that version may
        # reject outright, this uses Qwen3's own documented in-prompt
        # `/no_think` directive, which works at the chat-template level
        # regardless of library version. _strip_thinking() below is a second,
        # independent safety net in case it still emits one anyway.
        self._disable_thinking = provider_id in ("ollama", "llamacpp", "vllm") and model_name.lower().startswith("qwen3")

    def _prepare(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        # Gemma has no system role (its template, and Google's Gemma endpoints, reject or drop
        # it): put the instructions at the top of the first user turn instead.
        # Gemma-family templates (MedGemma too) also require strict user/assistant alternation.
        if "gemma" in self.model.lower():
            system = [m.content for m in messages if m.role == "system"]
            turns: list[ChatMessage] = []
            for m in messages:
                if m.role == "system" or (not turns and m.role != "user"):
                    continue
                if turns and turns[-1].role == m.role:
                    turns[-1] = ChatMessage(role=m.role, content=f"{turns[-1].content}\n\n{m.content}")
                else:
                    turns.append(m)
            if system and turns:
                turns[0] = ChatMessage(role="user", content="\n\n".join([*system, turns[0].content]))
            return turns or messages
        if not self._disable_thinking:
            return messages
        out = list(messages)
        if out and out[0].role == "system":
            out[0] = ChatMessage(role="system", content=out[0].content + "\n\n/no_think")
        else:
            out.insert(0, ChatMessage(role="system", content="/no_think"))
        return out

    def _traced(self, client, run_name: str):
        """Name + tag the call so it is easy to find in LangSmith: run name `<provider>.<purpose>`, tags
        [provider, model, ai-checker], metadata with the endpoint actually called."""
        if not hasattr(client, "with_config"):
            return client
        return client.with_config(run_name=f"{self.id}.{run_name}", tags=[self.id, self.model, "ai-checker"],
                                  metadata={"provider": self.id, "model": self.model, "base_url": self._base_url or "",
                                            "context_window": self._context_window})

    async def _invoke_text(self, messages: list[ChatMessage], client=None, run_name: str = "chat") -> str:
        traced = self._traced(client or self._client, run_name)
        result = await call_resilient(lambda: traced.ainvoke(_to_lc_messages(messages)), what=f"{self.id}.{run_name}")
        content = result.content
        meta = getattr(result, "response_metadata", None) or {}
        if self.id == "llamacpp" and run_name != "chat" and meta.get("finish_reason") == "length":
            raise LLMOutputTruncated("The model hit its output-token limit; the cut-off answer was not used.")
        text = content if isinstance(content, str) else json.dumps(content)
        return _strip_thinking(text) if self._disable_thinking else text

    async def chat(self, messages: list[ChatMessage]) -> str:
        return await self._invoke_text(self._prepare(messages))

    async def chat_structured(
        self, messages: list[ChatMessage], schema: type[SchemaT], schema_name: str, max_tokens: int | None = None
    ) -> SchemaT:
        messages = self._prepare(messages)
        if self._supports_native_structured:
            try:
                structured_client = self._client.with_structured_output(schema)
                result = await call_resilient(lambda: structured_client.ainvoke(_to_lc_messages(messages)), what=f"{self.id}.{schema_name}")
                if isinstance(result, schema):
                    return result
                return schema.model_validate(result)
            except TransientLLMError:
                raise   # the server is unreachable: the JSON fallback would hit the same wall
            except Exception:
                pass  # fall through to JSON fallback below

        # ---- Structured-output fallback for models/providers without native support ----
        json_schema = schema.model_json_schema()
        instruction = (
            "You must respond with ONLY valid JSON matching this JSON Schema, "
            f"no prose, no markdown fences, no explanation, no <think> block:\n{json.dumps(json_schema)}"
        )
        # Merge into ONE system message: several chat templates (llama.cpp
        # --jinja, Gemini, Mistral) reject or mishandle a second system turn.
        # `messages` was already prepared above, so do not prepare it again.
        if "gemma" in self.model.lower() and messages:
            merged = [ChatMessage(role="user", content=instruction + "\n\n" + messages[0].content), *messages[1:]]
        elif messages and messages[0].role == "system":
            merged = [ChatMessage(role="system", content=messages[0].content + "\n\n" + instruction), *messages[1:]]
        else:
            merged = [ChatMessage(role="system", content=instruction), *messages]

        client = self._client
        if max_tokens and self.id in ("llamacpp", "vllm"):
            client = client.bind(max_tokens=max_tokens)  # OpenAI-style APIs honour a per-call cap
        if self.id in ("llamacpp", "vllm"):
            # Grammar-constrained decoding: llama-server turns the schema into a
            # GBNF grammar (vLLM into a guided-decoding schema) so the output is valid JSON of this shape.
            client = client.bind(
                response_format={"type": "json_schema", "json_schema": {"name": schema_name, "schema": json_schema}}
            )
        last_err: Exception | None = None
        convo = merged
        for attempt in range(1 + max(0, settings.llm_json_repair_attempts)):
            raw = await self._invoke_text(convo, client, run_name=schema_name)
            cleaned = re.sub(r"```json|```", "", _strip_thinking(raw)).strip()
            try:
                try:
                    candidate = json.loads(cleaned)
                except json.JSONDecodeError:
                    match = re.search(r"\{[\s\S]*\}", cleaned)
                    if not match:
                        raise ValueError(f'Model did not return parseable JSON for schema "{schema_name}"')
                    candidate = json.loads(match.group(0))
                return schema.model_validate(candidate)
            except Exception as e:  # noqa: BLE001 - malformed / invalid output: ask once more, naming the problem
                last_err = e
                metrics.incr("llm.invalid_output")
                convo = [*merged, ChatMessage(role="assistant", content=raw or "{}"), ChatMessage(role="user", content=(
                    f"Your previous reply was rejected: {str(e)[:300]}. Reply again with ONLY valid JSON that matches the schema "
                    "exactly: no extra fields, only allowed values."))]
        raise last_err  # type: ignore[misc]

    async def get_capabilities(self) -> ModelCapabilities:
        # The usable window is the SMALLER of what .env says and what the server was really started with.
        server = await server_context_window(self._base_url, self._api_key, self.model) if self.id == "vllm" else None
        window = min(self._context_window, server) if server else self._context_window
        if server and server < self._context_window:
            log.warning("LLM_CONTEXT_WINDOW=%d but the vLLM server runs with max_model_len=%d; using %d. "
                        "Restart vLLM with a larger --max-model-len or lower LLM_CONTEXT_WINDOW in .env.",
                        self._context_window, server, server)
        return ModelCapabilities(
            structured_output=True,  # always true because of the JSON fallback
            tool_calling=self._supports_native_structured,
            streaming=True,
            context_window=window,
        )


class LangChainEmbeddingProvider(EmbeddingProvider):
    def __init__(self, provider_id: str, model_name: str, client):
        self.id = provider_id
        self.model = model_name
        self._client = client

    # Nomic text-embedding models are trained with a task prefix: documents are embedded as "search_document: ..." and the
    # search text as "search_query: ...". Without them the same model retrieves noticeably worse.
    def _nomic(self) -> bool:
        return "nomic" in (self.model or "").lower()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if self._nomic():
            texts = [f"search_document: {t}" for t in texts]
        return await self._client.aembed_documents(texts)

    async def embed_query(self, text: str) -> list[float]:
        return await self._client.aembed_query(f"search_query: {text}" if self._nomic() else text)
