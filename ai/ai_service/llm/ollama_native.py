"""
Direct Ollama chat provider (replaces LangChain's ChatOllama for chat).

Why: the pinned langchain-ollama (0.2.2) cannot send Ollama's `think: false`, so
Qwen3 ran its hidden "thinking" phase on every call (~120 s on a 1.7B model, for
output that is then thrown away). Talking to /api/chat directly gives us:

  * think:false           -> no reasoning phase (the main speed-up)
  * format = JSON schema  -> the model is *forced* to emit valid JSON of the right
                             shape (grammar-constrained), which small models need
  * num_predict / timeout -> a runaway or stuck call can never hang a request
  * keep_alive            -> the model stays in RAM between calls
  * LangSmith tracing     -> every call is logged with its exact messages/outputs

The LLMProvider interface is unchanged, so nothing else in the app notices.
"""
import base64
import json
import logging
import re
import time
from typing import Any, TypeVar

import httpx
from ai_service.config import settings
from ai_service.llm.meta import LLMContextOverflow, LLMOutputTruncated, call_meta
from ai_service.llm.resilience import TransientLLMError, call_resilient
from pydantic import BaseModel, ValidationError

from ai_service.llm.provider import ChatMessage, LLMProvider, ModelCapabilities
from ai_service.observability import traceable

log = logging.getLogger("app")
SchemaT = TypeVar("SchemaT", bound=BaseModel)

_DIGEST_CACHE: dict = {}
_THINK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)

# Learned once per process: a model without a thinking switch (gemma, llama, ...) answers
# HTTP 400 to `think:false`; an old server rejects schema formats. Without this memory EVERY
# call paid for a failed request first and was then sent a second time.
_NO_THINK_FIELD: set[tuple[str, str]] = set()   # (server url, model)
_NO_SCHEMA_FORMAT: set[tuple[str, str]] = set()


def _is_gemma(model: str) -> bool:
    return (model or "").lower().startswith("gemma")


def fold_system_into_user(messages: list[dict]) -> list[dict]:
    """Gemma chat templates have no system role. Put the instructions at the top of the first
    user turn ourselves, so it works the same on every server and nothing is silently dropped."""
    if not messages or messages[0].get("role") != "system":
        return messages
    system, rest = messages[0]["content"], messages[1:]
    for i, m in enumerate(rest):
        if m.get("role") == "user":
            rest[i] = {**m, "content": f"{system}\n\n{m['content']}"}
            return rest
    return [{"role": "user", "content": system}] + rest


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks (also an unterminated leading one)."""
    text = _THINK_RE.sub("", text or "")
    if "<think>" in text.lower():  # cut off mid-thought by the token cap
        text = re.split(r"<think>", text, flags=re.IGNORECASE)[0]
    return text.strip()


def inline_json_schema(schema: dict) -> dict:
    """Pydantic emits $defs/$ref for nested models; inline them so every Ollama
    version's grammar converter understands the schema."""
    defs = schema.get("$defs", {})

    def walk(node: Any, depth: int = 0) -> Any:
        if depth > 12:
            return node
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].rsplit("/", 1)[-1]
                return walk(defs.get(name, {}), depth + 1)
            return {k: walk(v, depth + 1) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [walk(v, depth + 1) for v in node]
        return node

    return walk(schema)


def parse_json_object(text: str) -> Any:
    cleaned = re.sub(r"```json|```", "", strip_thinking(text)).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if not match:
            raise ValueError("Model did not return parseable JSON")
        return json.loads(match.group(0))


def _redact_inputs(inputs: dict) -> dict:
    """LangSmith (a third-party cloud) must never receive trial data: log sizes, not content."""
    from ai_service.config import settings as _s
    if not _s.langsmith_hide_io:
        return inputs
    msgs = inputs.get("messages") or []
    return {"model": inputs.get("model"), "options": inputs.get("options"), "n_messages": len(msgs),
            "chars": sum(len(str(m.get("content", ""))) for m in msgs)}


def _redact_outputs(outputs: Any) -> Any:
    from ai_service.config import settings as _s
    if not _s.langsmith_hide_io or not isinstance(outputs, dict):
        return outputs
    return {k: v for k, v in outputs.items() if k not in ("choices",)}


@traceable(run_type="llm", name="ollama.chat", process_inputs=_redact_inputs, process_outputs=_redact_outputs)
async def _post_chat(*, base_url: str, timeout: float, **payload: Any) -> dict:
    """One /api/chat round trip. `payload` is the request body, so LangSmith shows
    the exact `messages`, `model`, `options` and `format` that were sent."""
    started = time.perf_counter()
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=10.0)) as client:
        res = await client.post(f"{base_url.rstrip('/')}/api/chat", json=payload)
    if res.status_code >= 400:
        raise OllamaHTTPError(res.status_code, res.text)
    data = res.json()
    msg = data.get("message") or {}
    content = msg.get("content") or ""
    in_tok, out_tok = int(data.get("prompt_eval_count") or 0), int(data.get("eval_count") or 0)
    ns = lambda k: round(int(data.get(k) or 0) / 1e9, 2)  # Ollama reports nanoseconds
    # This breakdown is what to read in LangSmith when a call is slow:
    #   load_seconds         high -> the model was (re)loaded into RAM (keep_alive / num_ctx changed)
    #   prompt_eval_seconds  high -> the PROMPT is too long for this CPU (shorten the input)
    #   generate_seconds     high -> the ANSWER is too long (output tokens x tokens/second)
    return {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "model": payload.get("model"),
        "usage_metadata": {"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": in_tok + out_tok},
        "seconds": round(time.perf_counter() - started, 2),
        "load_seconds": ns("load_duration"),
        "prompt_eval_seconds": ns("prompt_eval_duration"),
        "generate_seconds": ns("eval_duration"),
        "had_thinking": bool(msg.get("thinking")),
        "done_reason": data.get("done_reason"),
        "prompt_eval_count": in_tok,
    }


class OllamaHTTPError(RuntimeError):
    def __init__(self, status: int, body: str):
        super().__init__(f"Ollama returned HTTP {status}: {body[:300]}")
        self.status = status
        self.body = body


class OllamaChatProvider(LLMProvider):
    id = "ollama"

    def __init__(
        self,
        model: str,
        base_url: str,
        temperature: float,
        context_window: int,
        think: bool = False,
        keep_alive: str = "30m",
        max_tokens: int = 2048,
        timeout: float = 120.0,
    ):
        self.model = model
        self._base_url = base_url
        self._temperature = temperature
        self._ctx = context_window
        self._think = think
        self._keep_alive = keep_alive
        self._max_tokens = max_tokens
        self._timeout = timeout
        # Qwen3's own chat-template switch. Belt and braces for Ollama versions that
        # predate the `think` request field (it is ignored by models without it).
        self._no_think_directive = (not think) and model.lower().startswith("qwen3")

    # ------------------------------------------------------------------ internals
    def _messages(self, messages: list[ChatMessage]) -> list[dict]:
        out = [{"role": m.role, "content": m.content} for m in messages]
        if _is_gemma(self.model):
            return fold_system_into_user(out)
        if self._no_think_directive:
            if out and out[0]["role"] == "system":
                out[0]["content"] += "\n\n/no_think"
            else:
                out.insert(0, {"role": "system", "content": "/no_think"})
        return out

    def _payload(self, messages: list[dict], fmt: Any = None, model: str | None = None, max_tokens: int | None = None) -> dict:
        name = model or self.model
        cap = min(self._max_tokens, max_tokens) if max_tokens else self._max_tokens
        p: dict[str, Any] = {
            "model": name,
            "messages": messages,
            "stream": False,
            "keep_alive": self._keep_alive,
            "options": {"temperature": self._temperature, "num_ctx": self._ctx, "num_predict": cap,
                        "seed": settings.llm_seed},
        }
        if not self._think and (self._base_url, name) not in _NO_THINK_FIELD:
            p["think"] = False
        if fmt is not None:
            p["format"] = "json" if (self._base_url, name) in _NO_SCHEMA_FORMAT else fmt
        return p

    async def _send(self, payload: dict) -> str:
        """Send with graceful degradation for older Ollama versions."""
        for _ in range(3):
            try:
                async def _once():
                    try:
                        return await _post_chat(base_url=self._base_url, timeout=self._timeout, **payload)
                    except httpx.ConnectError as ce:   # retried by call_resilient; the final error names Ollama
                        raise TransientLLMError(f"Cannot reach Ollama at {self._base_url}. Is `ollama serve` running?") from ce
                out = await call_resilient(_once, what="ollama.chat")
                raw_text = out["choices"][0]["message"]["content"]
                meta = call_meta.get()
                if meta is not None:
                    import hashlib as _h
                    meta.update({"model": payload.get("model"), "numCtx": self._ctx, "seed": settings.llm_seed,
                                 "promptEvalCount": out.get("prompt_eval_count"), "doneReason": out.get("done_reason"),
                                 "rawOutputSha256": _h.sha256(raw_text.encode("utf-8", "ignore")).hexdigest()})
                if out.get("done_reason") == "length":
                    raise LLMOutputTruncated(f"The model hit its output limit ({self._max_tokens} tokens); its answer is cut off and was discarded.")
                pe = int(out.get("prompt_eval_count") or 0)
                if self._ctx and pe >= self._ctx - 16:
                    raise LLMContextOverflow(f"The prompt filled the model's context window ({pe} of {self._ctx} tokens); "
                                             "the start of it (the rules) may have been dropped, so the answer was discarded.")
                return strip_thinking(raw_text)
            except OllamaHTTPError as e:
                body = e.body.lower()
                if e.status == 400 and "think" in body and "think" in payload:
                    _NO_THINK_FIELD.add((self._base_url, payload.get("model")))  # model/server has no thinking switch: never send it again
                    payload = {k: v for k, v in payload.items() if k != "think"}
                    continue
                if e.status == 400 and "format" in body and payload.get("format") not in (None, "json"):
                    _NO_SCHEMA_FORMAT.add((self._base_url, payload.get("model")))  # server too old for schema formats
                    payload = {**payload, "format": "json"}
                    continue
                if e.status == 404:
                    raise RuntimeError(
                        f'Ollama does not have the model "{payload.get("model")}". Run: ollama pull {payload.get("model")}'
                    ) from e
                raise
            except httpx.ConnectError as e:
                raise TransientLLMError(f"Cannot reach Ollama at {self._base_url}. Is `ollama serve` running?") from e
            except httpx.TimeoutException as e:
                raise RuntimeError(
                    f"Ollama did not answer within {self._timeout:.0f}s (model {payload.get('model')}). "
                    "Use a smaller prompt/model or raise LLM_TIMEOUT_SECONDS."
                ) from e
        raise RuntimeError("Ollama request failed after retries")

    async def model_digest(self) -> str | None:
        """Digest of the configured model as reported by the server (cached 10 min); None if it cannot be read."""
        import time as _t
        cached = _DIGEST_CACHE.get((self._base_url, self.model))
        if cached and cached[1] > _t.monotonic():
            return cached[0]
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as client:
                res = await client.get(f"{self._base_url.rstrip('/')}/api/tags")
            for m in (res.json().get("models") or []):
                if m.get("name") == self.model or m.get("model") == self.model or str(m.get("name", "")).split(":")[0] == self.model:
                    d = m.get("digest")
                    if d:
                        _DIGEST_CACHE[(self._base_url, self.model)] = (d, _t.monotonic() + 600)
                        return d
        except Exception:  # noqa: BLE001 - audit info only; the pin check below decides what a failure means
            return None
        return None

    async def ensure_pinned(self) -> str | None:
        """Fail closed if LLM_MODEL_DIGEST is set and the server runs another build of the model."""
        want = (settings.llm_model_digest or "").strip()
        got = await self.model_digest()
        if want and got and not got.startswith(want) and not want.startswith(got):
            raise RuntimeError(f"The model on the server ({got[:12]}) is not the validated one ({want[:12]}). Checks are blocked until "
                               "the model is re-validated (or LLM_MODEL_DIGEST is updated).")
        if want and got is None:
            raise RuntimeError("The model digest could not be read from the server, so the pinned model cannot be confirmed.")
        return got

    # ------------------------------------------------------------------ interface
    async def chat(self, messages: list[ChatMessage]) -> str:
        return await self._send(self._payload(self._messages(messages)))

    async def chat_structured(
        self, messages: list[ChatMessage], schema: type[SchemaT], schema_name: str, max_tokens: int | None = None
    ) -> SchemaT:
        fmt = inline_json_schema(schema.model_json_schema())
        msgs = self._messages(messages)
        last_error: Exception | None = None
        for attempt in range(2):
            raw = await self._send(self._payload(msgs, fmt, max_tokens=max_tokens))
            try:
                return schema.model_validate(parse_json_object(raw))
            except (ValueError, ValidationError) as e:
                last_error = e
                log.warning("Ollama %s returned unusable JSON for %s (attempt %d): %s", self.model, schema_name, attempt + 1, e)
                msgs = msgs + [
                    {"role": "assistant", "content": raw[:2000]},
                    {"role": "user", "content": "That was not valid JSON for the schema. Reply again with ONLY the JSON object."},
                ]
        raise ValueError(f'Model did not return usable JSON for schema "{schema_name}": {last_error}')

    async def describe_images(self, system: str, prompt: str, images: list[bytes], model: str | None = None) -> str:
        """Vision call (used by the OCR second-opinion). `model` must be a vision model."""
        msgs = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt, "images": [base64.b64encode(i).decode("ascii") for i in images]},
        ]
        payload = self._payload(msgs, model=model)
        payload["options"] = {**payload["options"], "num_predict": max(self._max_tokens, 3072)}
        return await self._send(payload)

    async def get_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(structured_output=True, tool_calling=False, streaming=False, context_window=self._ctx)
