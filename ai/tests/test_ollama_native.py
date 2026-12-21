"""Direct Ollama provider (think:false, JSON-schema output, timeout) and LangSmith env wiring.
Uses httpx.MockTransport: no Ollama server needed."""
import asyncio
import json
import os
import unittest
from unittest.mock import patch

import httpx
from pydantic import BaseModel

from ai_service.config import settings
from ai_service.llm import ollama_native as on
from ai_service.llm.provider import ChatMessage


class Item(BaseModel):
    q: int
    s: int = 0


class Out(BaseModel):
    matches: list[Item]


def _client_factory(handler):
    real = httpx.AsyncClient

    def make(*a, **kw):
        kw.pop("timeout", None)
        return real(transport=httpx.MockTransport(handler), **kw)

    return make


def _ok(content, thinking=None):
    msg = {"role": "assistant", "content": content}
    if thinking:
        msg["thinking"] = thinking
    return httpx.Response(200, json={"message": msg, "prompt_eval_count": 10, "eval_count": 5})


def _provider(**kw):
    args = dict(model="qwen3:1.7b", base_url="http://x:11434", temperature=0.0, context_window=4096, think=False, max_tokens=300, timeout=5)
    args.update(kw)
    return on.OllamaChatProvider(**args)


def _run(provider, handler, coro_fn):
    with patch.object(on.httpx, "AsyncClient", _client_factory(handler)):
        return asyncio.run(coro_fn(provider))


class OllamaPayload(unittest.TestCase):
    def setUp(self):
        on._NO_THINK_FIELD.clear()
        on._NO_SCHEMA_FORMAT.clear()

    def test_thinking_is_off_schema_is_enforced_and_output_is_capped(self):
        seen = {}

        def handler(request):
            seen.update(json.loads(request.content))
            return _ok('```json\n{"matches":[{"q":1,"s":2}]}\n```')

        out = _run(_provider(), handler, lambda p: p.chat_structured([ChatMessage(role="system", content="sys"), ChatMessage(role="user", content="u")], Out, "FieldMatches"))
        self.assertEqual(out.matches[0].s, 2)
        self.assertIs(seen["think"], False)                          # the 120 s "thinking" phase is skipped
        self.assertEqual(seen["options"]["num_predict"], 300)        # hard cap on generated tokens
        self.assertEqual(seen["options"]["num_ctx"], 4096)
        self.assertEqual(seen["keep_alive"], "30m")
        self.assertFalse(seen["stream"])
        self.assertEqual(seen["format"]["type"], "object")           # JSON schema => grammar-constrained output
        self.assertNotIn("$ref", json.dumps(seen["format"]))         # nested models are inlined
        self.assertTrue(seen["messages"][0]["content"].endswith("/no_think"))  # qwen3 chat-template switch too

    def test_think_true_is_not_forced_off(self):
        seen = {}

        def handler(request):
            seen.update(json.loads(request.content))
            return _ok("hi")

        _run(_provider(think=True, model="llama3.2"), handler, lambda p: p.chat([ChatMessage(role="user", content="u")]))
        self.assertNotIn("think", seen)
        self.assertNotIn("/no_think", json.dumps(seen["messages"]))

    def test_think_blocks_in_content_are_removed(self):
        def handler(request):
            return _ok('<think>hmm</think>{"matches":[]}')

        out = _run(_provider(), handler, lambda p: p.chat_structured([ChatMessage(role="user", content="u")], Out, "x"))
        self.assertEqual(out.matches, [])

    def test_old_server_without_think_field_is_retried_without_it(self):
        calls = []

        def handler(request):
            body = json.loads(request.content)
            calls.append("think" in body)
            if "think" in body:
                return httpx.Response(400, text='{"error":"json: unknown field \\"think\\""}')
            return _ok("fine")

        self.assertEqual(_run(_provider(), handler, lambda p: p.chat([ChatMessage(role="user", content="u")])), "fine")
        self.assertEqual(calls, [True, False])

    def test_unusable_json_is_retried_once_then_reported(self):
        n = {"c": 0}

        def handler(request):
            n["c"] += 1
            return _ok("not json at all")

        with self.assertRaises(ValueError):
            _run(_provider(), handler, lambda p: p.chat_structured([ChatMessage(role="user", content="u")], Out, "x"))
        self.assertEqual(n["c"], 2)

    def test_missing_model_and_unreachable_server_give_actionable_errors(self):
        def missing(request):
            return httpx.Response(404, text='{"error":"model not found"}')

        with self.assertRaises(RuntimeError) as cm:
            _run(_provider(), missing, lambda p: p.chat([ChatMessage(role="user", content="u")]))
        self.assertIn("ollama pull qwen3:1.7b", str(cm.exception))

        def down(request):
            raise httpx.ConnectError("refused")

        with self.assertRaises(RuntimeError) as cm:
            _run(_provider(), down, lambda p: p.chat([ChatMessage(role="user", content="u")]))
        self.assertIn("ollama serve", str(cm.exception))

        def slow(request):
            raise httpx.ReadTimeout("slow")

        with self.assertRaises(RuntimeError) as cm:
            _run(_provider(), slow, lambda p: p.chat([ChatMessage(role="user", content="u")]))
        self.assertIn("LLM_TIMEOUT_SECONDS", str(cm.exception))

    def test_images_are_sent_for_vision(self):
        seen = {}

        def handler(request):
            seen.update(json.loads(request.content))
            return _ok("Label: value")

        _run(_provider(), handler, lambda p: p.describe_images("sys", "read", [b"\xff\xd8abc"], model="qwen2.5vl:3b"))
        self.assertEqual(seen["model"], "qwen2.5vl:3b")
        self.assertEqual(len(seen["messages"][-1]["images"]), 1)

    def test_registry_uses_native_provider_for_ollama(self):
        from ai_service.llm import registry

        with patch.object(registry, "get_model_settings", lambda: registry.ModelSettings(llm_provider="ollama", llm_model="qwen3:1.7b")):
            p = registry.get_llm_provider()
        self.assertIsInstance(p, on.OllamaChatProvider)


class FailureMemoryAndGemma(unittest.TestCase):
    """A model without a thinking switch must cost ONE failed request, not one per call."""

    def setUp(self):
        on._NO_THINK_FIELD.clear()
        on._NO_SCHEMA_FORMAT.clear()

    def test_unsupported_think_field_is_remembered(self):
        bodies = []

        def handler(request):
            body = json.loads(request.content)
            bodies.append(body)
            if "think" in body:
                return httpx.Response(400, text='{"error":"\\"gemma3:4b\\" does not support thinking"}')
            return _ok('{"matches":[{"q":1,"s":2}]}')

        provider = _provider()
        for _ in range(3):
            _run(provider, handler, lambda p: p.chat_structured([ChatMessage(role="user", content="u")], Out, "FieldMatches"))
        with_think = [b for b in bodies if "think" in b]
        self.assertEqual(len(with_think), 1)          # only the very first call was rejected
        self.assertEqual(len(bodies), 4)              # 1 rejected + 3 answered, not 3 x 2

    def test_per_call_token_cap_is_honoured_and_never_exceeds_the_global_cap(self):
        seen = {}

        def handler(request):
            seen.update(json.loads(request.content))
            return _ok('{"matches":[]}')

        provider = _provider()
        _run(provider, handler, lambda p: p.chat_structured([ChatMessage(role="user", content="u")], Out, "x", max_tokens=120))
        self.assertEqual(seen["options"]["num_predict"], 120)
        _run(provider, handler, lambda p: p.chat_structured([ChatMessage(role="user", content="u")], Out, "x", max_tokens=99999))
        self.assertEqual(seen["options"]["num_predict"], 300)   # the provider's own cap wins

    def test_gemma_gets_the_system_prompt_inside_the_first_user_turn(self):
        seen = {}

        def handler(request):
            seen.update(json.loads(request.content))
            return _ok('{"matches":[]}')

        provider = on.OllamaChatProvider("gemma3:4b", "http://x", 0.0, 4096)
        msgs = [ChatMessage(role="system", content="RULES"), ChatMessage(role="user", content="DATA")]
        _run(provider, handler, lambda p: p.chat_structured(msgs, Out, "x"))
        self.assertEqual([m["role"] for m in seen["messages"]], ["user"])
        self.assertTrue(seen["messages"][0]["content"].startswith("RULES"))
        self.assertTrue(seen["messages"][0]["content"].endswith("DATA"))


class LangSmithWiring(unittest.TestCase):
    KEYS = ["LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT", "LANGCHAIN_TRACING_V2", "LANGCHAIN_API_KEY",
            "LANGCHAIN_PROJECT", "LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT", "LANGSMITH_HIDE_INPUTS", "LANGSMITH_HIDE_OUTPUTS",
            "LANGSMITH_TRACING_BACKGROUND"]

    def setUp(self):
        self._saved = {k: os.environ.pop(k, None) for k in self.KEYS}

    def tearDown(self):
        for k in self.KEYS:
            os.environ.pop(k, None)
            if self._saved[k] is not None:
                os.environ[k] = self._saved[k]

    def test_key_in_dotenv_switches_tracing_on(self):
        from ai_service import observability as ob

        with patch.object(settings, "langsmith_api_key", "lsv2_test_key"), patch.object(settings, "langsmith_project", "ai-checker"):
            self.assertTrue(ob.configure_tracing())
        self.assertEqual(os.environ["LANGSMITH_TRACING"], "true")
        self.assertEqual(os.environ["LANGSMITH_API_KEY"], "lsv2_test_key")
        self.assertEqual(os.environ["LANGCHAIN_PROJECT"], "ai-checker")
        self.assertTrue(ob.tracing_enabled())

    def test_no_key_means_off(self):
        from ai_service import observability as ob

        with patch.object(settings, "langsmith_api_key", ""):
            self.assertFalse(ob.configure_tracing())
        self.assertEqual(os.environ["LANGSMITH_TRACING"], "false")

    def test_can_hide_inputs_and_outputs(self):
        from ai_service import observability as ob

        with patch.object(settings, "langsmith_api_key", "k"), patch.object(settings, "langsmith_hide_io", True):
            ob.configure_tracing()
        self.assertEqual(os.environ["LANGSMITH_HIDE_INPUTS"], "true")

    def test_traceable_wrapper_keeps_functions_working(self):
        from ai_service.observability import traceable, trace_context

        @traceable(name="t")
        async def f(x):
            return x + 1

        with trace_context(a=1):
            self.assertEqual(asyncio.run(f(1)), 2)


if __name__ == "__main__":
    unittest.main()
