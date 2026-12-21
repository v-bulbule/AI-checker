"""Proof that the checker really talks to the vLLM endpoint (and what happens when vLLM objects).

A tiny OpenAI-compatible server runs in a thread and records every request, so these tests show:
  * which URL / model / API key the checker uses (all from .env settings),
  * that the prompt is fitted to the context the SERVER really has (discovered from GET /v1/models),
  * that a context-length 400 is retried once with a shorter prompt instead of failing the check,
  * that calls are named + tagged for LangSmith,
  * that an unreachable server gives a readable UNABLE_TO_VERIFY, never a crash."""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from ai_service.llm import langchain_provider as lcp
from ai_service.llm import registry
from ai_service.checker import ai_checker as ac
from tests.support import FakeHost
from tests.test_p0_critical import FORM, SUB, Q


class FakeVllm:
    def __init__(self, max_model_len=8192, report_len=True, real_limit=None):
        self.report_len, self.requests = report_len, []
        self.real_limit = real_limit or max_model_len
        self.max_model_len = max_model_len
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass

            def _send(self, code, obj):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                outer.requests.append(("GET", self.path, dict(self.headers), None))
                row = {"id": "Qwen3-4B-AWQ", "object": "model"}
                if outer.report_len:
                    row["max_model_len"] = outer.max_model_len
                self._send(200, {"object": "list", "data": [row]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(("POST", self.path, dict(self.headers), body))
                tokens = sum(len(m["content"]) for m in body["messages"]) // 3
                if tokens > outer.real_limit:
                    return self._send(400, {"error": {"message": f"This model's maximum context length is {outer.real_limit} tokens. "
                                                      f"However, your prompt contains at least {tokens} input tokens", "type": "BadRequestError", "code": 400}})
                content = json.dumps({"status": "NO_ISSUE", "confidence": 0.9, "reason": "Plain note, nothing to flag.", "evidence": [], "checked_against": [1]})
                self._send(200, {"id": "x", "object": "chat.completion", "model": body["model"], "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": tokens, "completion_tokens": 20, "total_tokens": tokens + 20}})

        self.srv = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_port}/v1"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def posts(self):
        return [r for r in self.requests if r[0] == "POST"]

    def close(self):
        self.srv.shutdown()


@pytest.fixture
def stack(monkeypatch):
    lcp._SERVER_CTX.clear()
    created = []

    def start(**kw):
        srv = FakeVllm(**kw)
        created.append(srv)
        for k, v in dict(llm_provider="vllm", llm_model="Qwen3-4B-AWQ", llm_base_url=srv.url, llm_context_window=8192,
                         vllm_api_key="test-key", embedding_provider="ollama").items():
            monkeypatch.setattr(registry.settings, k, v)
        return srv

    def run(form, sub, qid, context=""):
        if context == "MANY":    # many realistic retrieval passages (each <= 2000 chars)
            context = "\n\n---\n\n".join(f"[Source {i}] Document: P\n" + "protocol text " * 100 for i in range(1, 31))
        async def ctx(*a, **k): return (context, [])
        return asyncio.run(ac.run_ai_check(form, sub, qid, host=FakeHost(retrieve=ctx)))
    yield SimpleNamespace(start=start, run=run)
    for s in created:
        s.close()


def test_the_check_calls_the_vllm_endpoint_with_the_env_model_and_key(stack):
    srv = stack.start()
    r = stack.run(FORM(Q("n", "Notes", ai=True)), SUB(n="x"), "n")
    assert r.verdict == "PASS" and r.model == "Qwen3-4B-AWQ"
    (method, path, headers, body), = srv.posts()
    assert path == "/v1/chat/completions" and body["model"] == "Qwen3-4B-AWQ"
    assert headers["Authorization"] == "Bearer test-key"
    assert body["response_format"]["type"] == "json_schema"          # constrained JSON, as configured for vLLM


def test_no_vllm_call_for_code_decided_fields(stack):
    srv = stack.start()
    r = stack.run(FORM(Q("sev", "Severity", "dropdown", options=["Mild", "Severe"], ai=True)), SUB(sev="Bogus"), "sev")
    assert r.verdict == "FAIL" and srv.posts() == []                  # decided in Python, the model was never asked


def test_prompt_is_fitted_to_the_context_the_server_reports(stack):
    srv = stack.start(max_model_len=6144)                             # .env says 8192, the server really has 6144
    r = stack.run(FORM(Q("n", "Notes", ai=True, kb=["D"])), SUB(n="x"), "n", context="MANY")
    # lower-ranked passages were dropped to fit, so the evidence is INCOMPLETE and "no issue" is not accepted as checked
    assert r.verdict == "UNABLE_TO_VERIFY" and r.evidence_status == "INCOMPLETE"
    (_, _, _, body), = srv.posts()                                    # one request: no 400, no retry needed
    assert sum(len(m["content"]) for m in body["messages"]) // 3 <= 6144
    assert any(m == "GET" and p == "/v1/models" for m, p, *_ in srv.requests)


def test_a_context_length_400_is_retried_once_with_a_shorter_prompt(stack):
    srv = stack.start(max_model_len=8192, report_len=False, real_limit=6000)   # server does not announce its limit
    r = stack.run(FORM(Q("n", "Notes", ai=True, kb=["D"])), SUB(n="x"), "n", context="MANY")
    assert r.verdict == "UNABLE_TO_VERIFY" and r.evidence_status == "INCOMPLETE", r.reason
    assert len(srv.posts()) == 2                                       # 400 first, then the shortened prompt succeeds


def test_unreachable_server_is_a_readable_unable_to_verify(stack, monkeypatch):
    stack.start()
    monkeypatch.setattr(registry.settings, "llm_base_url", "http://127.0.0.1:9/v1")
    r = stack.run(FORM(Q("n", "Notes", ai=True)), SUB(n="x"), "n")
    assert r.verdict == "UNABLE_TO_VERIFY" and r.suggested_query is None
    assert "could not run" in r.reason and "could not be reached" in r.reason   # a connection problem, said plainly


def test_calls_are_named_and_tagged_for_langsmith(stack):
    stack.start()
    p = registry.get_llm_provider()
    cfg = p._traced(p._client, "AICheckResult").config
    assert cfg["run_name"] == "vllm.AICheckResult"
    assert {"vllm", "Qwen3-4B-AWQ", "ai-checker"} <= set(cfg["tags"])
    assert cfg["metadata"]["base_url"].endswith("/v1") and cfg["metadata"]["provider"] == "vllm"


def test_server_window_discovery_and_error_parsing(stack):
    srv = stack.start(max_model_len=6144)
    assert asyncio.run(lcp.server_context_window(srv.url, "k", "Qwen3-4B-AWQ")) == 6144
    assert asyncio.run(lcp.server_context_window("http://127.0.0.1:9/v1", "k", "m")) is None
    assert lcp.context_limit_from_error(Exception("This model's maximum context length is 4096 tokens. However")) == 4096
    assert lcp.context_limit_from_error(Exception("boom")) is None
