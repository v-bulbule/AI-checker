"""llama.cpp provider wiring: client construction, structured-output request shape."""
import asyncio
import unittest
from unittest.mock import patch

from pydantic import BaseModel

from ai_service.llm import registry
from ai_service.llm.langchain_provider import LangChainChatProvider
from ai_service.llm.provider import ChatMessage


class Out(BaseModel):
    a: int


class _Msg:
    content = '<think>x</think>```json\n{"a": 3}\n```'


class _FakeClient:
    def __init__(self):
        self.bound = None
        self.sent = None

    def bind(self, **kw):
        self.bound = kw
        return self

    async def ainvoke(self, messages):
        self.sent = messages
        return _Msg()


class LlamaCppProvider(unittest.TestCase):
    def test_chat_client_uses_openai_compatible_endpoint(self):
        c = registry._build_chat_client("llamacpp", "my-model", 0.1, 8192)
        self.assertTrue(str(c.openai_api_base).rstrip("/").endswith("/v1"))

    def test_embedding_client_sends_plain_strings(self):
        e = registry._build_embedding_client("llamacpp", "nomic")
        self.assertFalse(e.check_embedding_ctx_length)

    def test_unknown_provider_still_rejected(self):
        with self.assertRaises(ValueError):
            registry._build_chat_client("nope", "m", 0.1, 8192)

    def test_structured_fallback_is_schema_constrained_single_system_message(self):
        fake = _FakeClient()
        p = LangChainChatProvider("llamacpp", "qwen3-4b", fake, 8192, False)
        out = asyncio.run(p.chat_structured(
            [ChatMessage(role="system", content="S"), ChatMessage(role="user", content="U")], Out, "Out"))
        self.assertEqual(out.a, 3)
        self.assertEqual(fake.bound["response_format"]["type"], "json_schema")
        self.assertEqual(sum(m.type == "system" for m in fake.sent), 1)
        # /no_think is added once, not once per layer
        self.assertEqual(fake.sent[0].content.count("/no_think"), 1)


if __name__ == "__main__":
    unittest.main()
