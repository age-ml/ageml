"""S7 acceptance: providers through LangChain and the shared broker, against a loopback stub."""

import contextlib
import json
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, cast

import pytest
from pydantic import ValidationError

from ageml.llm import LLM, Broker, Completion, Journal, LLMFailure, LLMRequest

type Reply = tuple[int, Any]

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
OLLAMA_OK = {
    "model": "stub",
    "message": {"role": "assistant", "content": '{"answer": "yes"}', "thinking": "hidden"},
    "done": True,
    "done_reason": "stop",
    "prompt_eval_count": 7,
    "eval_count": 3,
}
YES = '{"answer": "yes"}'
OPENAI_OK = {
    "id": "1",
    "object": "chat.completion",
    "created": 1,
    "model": "stub",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": YES},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
}
GOOGLE_OK = {
    "candidates": [
        {
            "content": {"role": "model", "parts": [{"text": "hm", "thought": True}, {"text": YES}]},
            "finishReason": "STOP",
        }
    ],
    "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3, "totalTokenCount": 10},
    "modelVersion": "stub",
}
ANTHROPIC_OK = {
    "id": "1",
    "type": "message",
    "role": "assistant",
    "model": "stub",
    "content": [{"type": "tool_use", "id": "t", "name": "answer", "input": {"answer": "yes"}}],
    "stop_reason": "tool_use",
    "stop_sequence": None,
    "usage": {"input_tokens": 7, "output_tokens": 3},
}
# Path, header that carries the key, where the token limit is, and a complete and a cut-off answer.
PROVIDERS: dict[str, tuple[str, str, tuple[str, ...], Any, Any]] = {
    "ollama": (
        "/api/chat",
        "authorization",
        ("options", "num_predict"),
        OLLAMA_OK,
        {**OLLAMA_OK, "done_reason": "length"},
    ),
    "openai": (
        "/chat/completions",
        "authorization",
        ("max_completion_tokens",),
        OPENAI_OK,
        {**OPENAI_OK, "choices": [{**OPENAI_OK["choices"][0], "finish_reason": "length"}]},  # type: ignore[index]
    ),
    "google_genai": (
        "/v1beta/models/stub:generateContent",
        "x-goog-api-key",
        ("generationConfig", "maxOutputTokens"),
        GOOGLE_OK,
        {"candidates": [{**GOOGLE_OK["candidates"][0], "finishReason": "MAX_TOKENS"}]},  # type: ignore[index]
    ),
    "anthropic": (
        "/v1/messages",
        "authorization",
        ("max_tokens",),
        ANTHROPIC_OK,
        {**ANTHROPIC_OK, "stop_reason": "max_tokens"},
    ),
}


class Stub:
    """A provider endpoint answering from `script`, which maps a call number to a reply."""

    def __init__(self) -> None:
        self.script: Callable[[int], Reply] = lambda _: (200, OLLAMA_OK)
        self.requests: list[tuple[str, dict[str, str], Any]] = []
        self.active = self.peak = 0
        lock, stub = threading.Lock(), self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with lock:
                    stub.requests.append((self.path, dict(self.headers), body))
                    number = len(stub.requests)
                    stub.active += 1
                    stub.peak = max(stub.peak, stub.active)
                try:
                    status, content = stub.script(number)
                finally:
                    with lock:
                        stub.active -= 1
                payload = content if isinstance(content, bytes) else json.dumps(content).encode()
                self.send_response(status)
                if status == 307:
                    self.send_header("Location", "/elsewhere")
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                with contextlib.suppress(OSError):  # the client may have given up
                    self.wfile.write(payload)

            def log_message(self, *_: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()


@pytest.fixture
def stub() -> Iterator[Stub]:
    server = Stub()
    yield server
    server.server.shutdown()
    server.server.server_close()


def make_llm(stub: Stub, **changes: Any) -> LLM:
    settings = {"provider": "ollama", "model": "stub", "base_url": stub.url, "retry_delay": 0.01}
    return LLM(**{**settings, **changes})


def make_request(llm: LLM, text: str = "question") -> LLMRequest:
    return LLMRequest(
        purpose="judgment",
        subject="rule",
        llm=llm,
        prompt="test@1",
        prompt_digest="0",
        text=text,
        response_schema=json.dumps(SCHEMA),
    )


def ask(broker: Broker, journal: Journal | None = None, **options: Any) -> Completion | LLMFailure:
    return broker.ask(make_request(broker.llm), journal or Journal(10), **options)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_every_provider_follows_the_same_contract(provider: str, stub: Stub) -> None:
    path, header, limit, answer, _ = PROVIDERS[provider]
    stub.script = lambda _: (200, answer)
    journal = Journal(10)
    settings = {"provider": provider, "temperature": 0.5, "max_output_tokens": 99}
    broker = Broker(make_llm(stub, **settings), "secret")
    reply = ask(broker, journal)
    assert reply == Completion(text=YES, model="stub", input_tokens=7, output_tokens=3)
    ((called, headers, body),) = stub.requests
    assert called == path  # the key never enters a URL
    assert "secret" in {k.lower(): v for k, v in headers.items()}[header]
    assert "question" in json.dumps(body) and '"answer"' in json.dumps(body)
    found = body
    for key in limit:
        found = found[key]
    assert found == 99
    (exchange,) = journal.exchanges
    assert exchange.request == make_request(broker.llm)
    assert exchange.completion == reply and exchange.failure is None


@pytest.mark.parametrize("provider", PROVIDERS)
def test_an_answer_that_was_cut_off_is_never_accepted(provider: str, stub: Stub) -> None:
    stub.script = lambda _: (200, PROVIDERS[provider][4])
    failure = ask(Broker(make_llm(stub, provider=provider), "secret"))
    assert isinstance(failure, LLMFailure) and failure.kind == "invalid-response"


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize(
    ("status", "kind", "calls"),
    [(400, "rejected", 1), (401, "rejected", 1), (429, "unavailable", 2), (503, "unavailable", 2)],
)
def test_no_provider_retries_behind_the_brokers_back(
    provider: str, status: int, kind: str, calls: int, stub: Stub
) -> None:
    error = {"message": "bad key sk-secret", "code": status, "status": "X"}
    stub.script = lambda _: (status, {"error": error if provider != "ollama" else "sk-secret"})
    journal = Journal(10)
    failure = ask(Broker(make_llm(stub, provider=provider), "sk-secret"), journal)
    assert isinstance(failure, LLMFailure) and failure.kind == kind
    assert len(stub.requests) == len(journal.exchanges) == calls
    assert "sk-secret" not in failure.message


def test_ollama_receives_every_setting(stub: Stub) -> None:
    ask(Broker(make_llm(stub, temperature=0.5, seed=3, max_output_tokens=99)))
    body = stub.requests[0][2]
    assert body["options"] == {"temperature": 0.5, "seed": 3, "num_predict": 99}
    assert body["format"]["properties"] == SCHEMA["properties"]
    assert body["think"] is False  # minutes become seconds
    ask(Broker(make_llm(stub, thinking=None)))
    assert "think" not in stub.requests[1][2]  # left to the model


def test_a_temperature_can_be_left_to_the_model(stub: Stub) -> None:
    ask(Broker(make_llm(stub, temperature=None)))
    assert "temperature" not in stub.requests[0][2]["options"]


def forget_environment() -> None:
    from langsmith import utils

    cast(Any, utils.get_env_var).cache_clear()


def test_prompts_are_never_traced(stub: Stub, monkeypatch: pytest.MonkeyPatch) -> None:

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "k")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", f"{stub.url}/traces")
    forget_environment()
    try:
        assert isinstance(ask(Broker(make_llm(stub))), Completion)
        time.sleep(1)
    finally:
        monkeypatch.undo()
        forget_environment()
    assert [path for path, _, _ in stub.requests] == ["/api/chat"]


def test_an_unusable_provider_is_reported_before_any_request() -> None:
    with pytest.raises(ValueError, match="nonsense"):
        Broker.open(LLM(provider="nonsense", model="m"))
    with pytest.raises(ValueError, match="langchain-groq"):
        Broker.open(LLM(provider="groq", model="m"))


def test_a_key_in_the_providers_own_variable_is_not_repeated(
    stub: Stub, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-environment")
    stub.script = lambda _: (400, {"error": {"message": "bad key sk-from-environment"}})
    failure = ask(Broker.open(make_llm(stub, provider="openai")))
    assert isinstance(failure, LLMFailure)
    assert "bad key" in failure.message and "sk-from" not in failure.message


@pytest.mark.parametrize("thinking", [True, False])
def test_ollama_can_be_told_whether_to_think(stub: Stub, thinking: bool) -> None:
    ask(Broker(make_llm(stub, thinking=thinking)))
    assert stub.requests[0][2]["think"] is thinking


def test_thinking_is_refused_where_it_would_be_ignored(stub: Stub) -> None:
    with pytest.raises(ValueError, match="only for ollama"):
        make_llm(stub, provider="openai", thinking=False)


@pytest.mark.parametrize(
    ("reply", "kind", "calls"),
    [
        ((200, b"<html>"), "invalid-response", 2),
        ((200, {"message": {}}), "invalid-response", 2),
        ((200, [1]), "invalid-response", 2),
        ((200, {**OLLAMA_OK, "message": {"content": "prose"}}), "invalid-response", 2),
        ((200, {**OLLAMA_OK, "message": {"content": "[]"}}), "invalid-response", 2),
        ((200, {**OLLAMA_OK, "done_reason": "length"}), "invalid-response", 2),
        ((400, {"error": 'option "temperature" must be of type float32'}), "rejected", 1),
        ((307, {}), "rejected", 1),
        ((429, {"error": "busy"}), "unavailable", 2),
        ((503, {"error": "busy"}), "unavailable", 2),
    ],
)
def test_failures_are_classified_and_retried_only_when_useful(
    reply: Reply, kind: str, calls: int, stub: Stub
) -> None:
    stub.script = lambda _: reply
    journal = Journal(10)
    failure = ask(Broker(make_llm(stub)), journal)
    assert isinstance(failure, LLMFailure) and failure.kind == kind
    assert len(stub.requests) == calls
    assert [e.failure.kind for e in journal.exchanges if e.failure] == [kind] * calls


def test_a_retry_recovers_and_keeps_the_failed_attempt(stub: Stub) -> None:
    stub.script = lambda n: (503, {}) if n == 1 else (200, OLLAMA_OK)
    journal = Journal(10)
    assert isinstance(ask(Broker(make_llm(stub)), journal), Completion)
    assert [exchange.failure is None for exchange in journal.exchanges] == [False, True]


def test_an_unreachable_endpoint_is_unavailable(stub: Stub) -> None:
    llm = make_llm(stub, base_url="http://127.0.0.1:1", max_attempts=1)
    failure = ask(Broker(llm))
    assert isinstance(failure, LLMFailure) and failure.kind == "unavailable"


def test_a_slow_response_times_out(stub: Stub) -> None:
    release = threading.Event()
    stub.script = lambda _: (200, OLLAMA_OK) if release.wait(10) else (500, {})
    started = time.monotonic()
    failure = ask(Broker(make_llm(stub, timeout=0.3, max_attempts=1)))
    release.set()
    assert isinstance(failure, LLMFailure) and failure.kind == "timeout"
    assert time.monotonic() - started < 5


def test_cancellation_returns_promptly_but_keeps_the_slot(stub: Stub) -> None:
    release = threading.Event()
    stub.script = lambda _: (200, OLLAMA_OK) if release.wait(10) else (500, {})
    broker, journal = Broker(make_llm(stub)), Journal(10)
    failure = ask(broker, journal, stopped=lambda: bool(stub.requests))
    assert isinstance(failure, LLMFailure) and failure.kind == "cancelled"
    assert [e.failure.kind for e in journal.exchanges if e.failure] == ["cancelled"]
    # The endpoint is still busy, so another caller must not reach it yet.
    waiting = threading.Thread(target=ask, args=(broker,))
    waiting.start()
    time.sleep(0.2)
    assert len(stub.requests) == 1
    release.set()
    waiting.join(10)
    assert len(stub.requests) == 2 and stub.peak == 1


@pytest.mark.parametrize("limit", [1, 3])
def test_concurrent_callers_share_the_admission_limit(limit: int, stub: Stub) -> None:
    together = threading.Barrier(limit)

    def answer(_: int) -> Reply:
        together.wait(10)  # as many as admitted do overlap, however slow the machine
        time.sleep(0.05)  # and any beyond the limit would show
        return 200, OLLAMA_OK

    stub.script = answer
    broker = Broker(make_llm(stub, max_inflight=limit))
    callers = [threading.Thread(target=ask, args=(broker,)) for _ in range(9)]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join(30)
    assert len(stub.requests) == 9
    assert stub.peak == limit


def test_retries_consume_the_request_budget(stub: Stub) -> None:
    stub.script = lambda _: (503, {})
    journal = Journal(3)
    broker = Broker(make_llm(stub, max_attempts=2))
    kinds = [reply.kind for _ in range(3) if isinstance(reply := ask(broker, journal), LLMFailure)]
    assert kinds == ["unavailable", "budget-exhausted", "budget-exhausted"]
    assert len(stub.requests) == 3


@pytest.mark.parametrize(
    "changes",
    [
        {"provider": "../other"},
        {"base_url": "ftp://host"},
        {"base_url": "http://user:secret@host"},
        {"base_url": "http://host/?key=secret"},
        {"temperature": 3.0},
        {"max_inflight": 0},
        {"model": "../other"},
    ],
)
def test_invalid_settings_are_rejected_before_any_request(
    changes: dict[str, Any], stub: Stub
) -> None:
    with pytest.raises(ValidationError):
        make_llm(stub, **changes)
    assert not stub.requests


def test_a_missing_key_is_reported_by_variable_name(
    stub: Stub, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("STUB_KEY", raising=False)
    llm = make_llm(stub, api_key_env="STUB_KEY")
    with pytest.raises(ValueError, match="STUB_KEY"):
        Broker.open(llm)
    monkeypatch.setenv("STUB_KEY", "from-environment")
    assert isinstance(ask(Broker.open(llm)), Completion)
    assert stub.requests[0][1]["authorization"] == "Bearer from-environment"
