"""S7 acceptance: provider adapters and the shared broker, against a loopback HTTP stub."""

import contextlib
import json
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from pydantic import ValidationError

from ageml.llm import LLM, Broker, Completion, Journal, LLMFailure, LLMRequest

type Reply = tuple[int, Any]

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
OLLAMA_OK = {
    "model": "stub",
    "message": {"content": '{"answer": "yes"}', "thinking": "hidden"},
    "done_reason": "stop",
    "prompt_eval_count": 7,
    "eval_count": 3,
}
GEMINI_OK = {
    "candidates": [
        {
            "content": {"parts": [{"text": "hm", "thought": True}, {"text": '{"answer": "yes"}'}]},
            "finishReason": "STOP",
        }
    ],
    "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3},
    "modelVersion": "stub-001",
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


def test_ollama_exchange(stub: Stub) -> None:
    journal = Journal(10)
    broker = Broker(make_llm(stub, temperature=0.5, seed=3, max_output_tokens=99), "key")
    reply = ask(broker, journal)
    assert reply == Completion(
        text='{"answer": "yes"}', model="stub", input_tokens=7, output_tokens=3
    )
    ((path, headers, body),) = stub.requests
    assert path == "/api/chat"
    assert headers["Authorization"] == "Bearer key"
    assert body == {
        "model": "stub",
        "messages": [{"role": "user", "content": "question"}],
        "stream": False,
        "format": SCHEMA,
        "options": {"temperature": 0.5, "seed": 3, "num_predict": 99},
    }
    (exchange,) = journal.exchanges
    assert exchange.request == make_request(broker.llm)
    assert exchange.completion == reply and exchange.failure is None


@pytest.mark.parametrize("thinking", [True, False])
def test_ollama_can_be_told_whether_to_think(stub: Stub, thinking: bool) -> None:
    ask(Broker(make_llm(stub, thinking=thinking)))
    assert stub.requests[0][2]["think"] is thinking


def test_thinking_is_refused_where_it_would_be_ignored(stub: Stub) -> None:
    with pytest.raises(ValueError, match="only for ollama"):
        make_llm(stub, provider="gemini", thinking=False)


def test_gemini_exchange(stub: Stub) -> None:
    stub.script = lambda _: (200, GEMINI_OK)
    broker = Broker(make_llm(stub, provider="gemini", seed=3), "key")
    reply = ask(broker)
    assert isinstance(reply, Completion)
    assert (reply.text, reply.model) == ('{"answer": "yes"}', "stub-001")
    ((path, headers, body),) = stub.requests
    assert path == "/v1beta/models/stub:generateContent"  # the key never enters a URL
    assert {k.lower(): v for k, v in headers.items()}["x-goog-api-key"] == "key"
    assert body["contents"] == [{"role": "user", "parts": [{"text": "question"}]}]
    assert body["generationConfig"] == {
        "temperature": 0.0,
        "seed": 3,
        "maxOutputTokens": 8192,
        "responseFormat": {"text": {"mimeType": "APPLICATION_JSON", "schema": SCHEMA}},
    }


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


def test_provider_diagnostics_never_carry_the_key(stub: Stub) -> None:
    stub.script = lambda _: (400, {"error": "bad key sk-secret"})
    failure = ask(Broker(make_llm(stub), "sk-secret"))
    assert isinstance(failure, LLMFailure)
    assert "bad key" in failure.message and "sk-secret" not in failure.message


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
    release, stop = threading.Event(), threading.Event()
    stub.script = lambda _: (200, OLLAMA_OK) if release.wait(10) else (500, {})
    broker, journal = Broker(make_llm(stub)), Journal(10)
    threading.Timer(0.2, stop.set).start()
    failure = ask(broker, journal, stopped=stop.is_set)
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
        {"provider": "other"},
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
    assert stub.requests[0][1]["Authorization"] == "Bearer from-environment"
