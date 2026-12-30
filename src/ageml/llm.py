"""Provider settings, HTTP adapters and the broker that admits every LLM request.

Only the coordinator process uses this module: workers receive neither clients nor keys.
"""

import http.client
import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as NotReady
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import Field, model_validator

from ageml import defaults
from ageml.domain import Duration, Record

MAX_RESPONSE_BYTES = 8 << 20
POLL_SECONDS = 0.05
GEMINI_URL = "https://generativelanguage.googleapis.com"


def _address(settings: dict[str, Any]) -> str:
    return GEMINI_URL if settings.get("provider") == "gemini" else defaults.LLM_BASE_URL


class LLM(Record):
    """Non-secret provider settings; an API key is only ever named, never stored."""

    provider: Literal["ollama", "gemini"] = defaults.LLM_PROVIDER
    model: str = Field(pattern=r"^[A-Za-z0-9][\w.:-]*(/[A-Za-z0-9][\w.:-]*)*$")
    base_url: str = Field(default_factory=_address)
    api_key_env: str | None = None
    temperature: float = Field(default=defaults.LLM_TEMPERATURE, ge=0, le=2)
    seed: int | None = Field(default=None, ge=0, lt=2**31)
    thinking: bool | None = None  # reason before answering; None leaves it to the model
    max_output_tokens: int = Field(default=defaults.LLM_MAX_OUTPUT_TOKENS, ge=1)
    timeout: Duration = Field(default=defaults.LLM_TIMEOUT, gt=0)
    max_attempts: int = Field(default=defaults.LLM_ATTEMPTS, ge=1)
    retry_delay: Duration = Field(default=defaults.LLM_RETRY_DELAY, ge=0)
    max_inflight: int = Field(default=defaults.LLM_MAX_INFLIGHT, ge=1)

    @model_validator(mode="after")
    def _addressable(self) -> "LLM":
        url = urlsplit(self.base_url)
        if url.scheme not in ("http", "https") or not url.hostname:
            raise ValueError("base_url must be an HTTP(S) URL")
        if url.username or url.password or url.query or url.fragment:
            raise ValueError("base_url cannot carry credentials, a query or a fragment")
        if self.thinking is not None and self.provider != "ollama":
            raise ValueError("thinking can be set only for ollama")
        return self


class LLMRequest(Record):
    """Everything that determines one request, including the prompt template's identity."""

    purpose: Literal["generation", "repair", "judgment", "preference"]
    subject: str  # the plan, rule or specification it is about
    llm: LLM
    prompt: str
    prompt_digest: str
    text: str
    response_schema: str


class Completion(Record):
    text: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None


type LLMFailureKind = Literal[
    "unavailable",  # unreachable, overloaded or failing; retryable
    "timeout",  # retryable
    "invalid-response",  # malformed, truncated or not the requested object; retryable
    "rejected",  # the provider refuses this request or setting
    "cancelled",
    "budget-exhausted",
]
RETRYABLE = ("unavailable", "timeout", "invalid-response")


class LLMFailure(Record):
    kind: LLMFailureKind
    message: str


type Ask = Callable[[LLMRequest], Completion | LLMFailure]


class Exchange(Record):
    """One attempt at one request."""

    request: LLMRequest
    started_at: float
    seconds: float
    completion: Completion | None = None
    failure: LLMFailure | None = None


class Journal:
    """The request budget and attempt history of one run."""

    def __init__(
        self,
        limit: int,
        exchanges: Iterable[Exchange] = (),
        record: Callable[[Exchange], None] = lambda _: None,
    ) -> None:
        self.exchanges = list(exchanges)
        self._limit, self._record = limit, record
        # shortcut: a request in flight when the coordinator dies is not counted on resume;
        # record a start row if request budgets ever have to be exact across crashes.
        self._used = len(self.exchanges)
        self._lock = threading.Lock()

    def reserve(self) -> bool:
        with self._lock:
            if self._used >= self._limit:
                return False
            self._used += 1
            return True

    def add(self, exchange: Exchange) -> None:
        with self._lock:
            self._record(exchange)
            self.exchanges.append(exchange)


class ProviderError(Exception):
    def __init__(self, kind: LLMFailureKind, message: str) -> None:
        super().__init__(message)
        self.kind: LLMFailureKind = kind


class Broker:
    """Admission control for one endpoint; share an instance to share its limit between runs.

    The limit holds within this process only.
    """

    def __init__(self, llm: LLM, api_key: str | None = None) -> None:
        self.llm = llm
        self._key = api_key
        self._slots = threading.BoundedSemaphore(llm.max_inflight)

    @classmethod
    def open(cls, llm: LLM) -> "Broker":
        """Read the key from the environment variable that the settings name, if any."""
        if llm.api_key_env is None:
            return cls(llm)
        key = os.environ.get(llm.api_key_env, "").strip()
        if not key:
            raise ValueError(f"the API key variable {llm.api_key_env} is missing or empty")
        return cls(llm, key)

    def ask(
        self, request: LLMRequest, journal: Journal, stopped: Callable[[], bool] = lambda: False
    ) -> Completion | LLMFailure:
        """Return a JSON object as text, retrying within the attempt and request budgets."""
        if request.llm != self.llm:
            raise ValueError("the request was made for other LLM settings")
        failure = LLMFailure(kind="cancelled", message="cancelled before any request")
        for attempt in range(self.llm.max_attempts):
            if attempt and not _pause(self.llm.retry_delay * 2 ** (attempt - 1), stopped):
                return LLMFailure(kind="cancelled", message="cancelled between attempts")
            while not self._slots.acquire(timeout=POLL_SECONDS):
                if stopped():
                    return LLMFailure(kind="cancelled", message="cancelled while queued")
            if stopped() or not journal.reserve():
                self._slots.release()
                if stopped():
                    return LLMFailure(kind="cancelled", message="cancelled while queued")
                return LLMFailure(kind="budget-exhausted", message="the LLM request budget ended")
            started_at, started = time.time(), time.monotonic()
            reply = self._exchange(request, stopped)
            journal.add(
                Exchange(
                    request=request,
                    started_at=started_at,
                    seconds=time.monotonic() - started,
                    completion=reply if isinstance(reply, Completion) else None,
                    failure=reply if isinstance(reply, LLMFailure) else None,
                )
            )
            if isinstance(reply, Completion):
                return reply
            failure = reply
            if failure.kind not in RETRYABLE:
                break
        return failure

    def _exchange(
        self, request: LLMRequest, stopped: Callable[[], bool]
    ) -> Completion | LLMFailure:
        """Wait for a request without being bound to it.

        An abandoned request keeps its slot until its connection really ends.
        """
        future: Future[Completion] = Future()

        def send() -> None:
            try:
                future.set_result(self._send(request))
            except BaseException as error:
                future.set_exception(error)
            finally:
                self._slots.release()

        threading.Thread(target=send, daemon=True).start()
        deadline = time.monotonic() + self.llm.timeout
        while True:
            try:
                return future.result(POLL_SECONDS)
            except NotReady:
                if stopped():
                    return LLMFailure(kind="cancelled", message="cancelled while waiting")
                if not future.done() and time.monotonic() > deadline:
                    message = f"no response in {self.llm.timeout:g} seconds"
                    return LLMFailure(kind="timeout", message=message)
            except ProviderError as error:
                message = str(error)[:2000]
                if self._key:
                    message = message.replace(self._key, "[key]")
                return LLMFailure(kind=error.kind, message=message)

    def _send(self, request: LLMRequest) -> Completion:
        return _complete(request, self._key)


def _pause(seconds: float, stopped: Callable[[], bool]) -> bool:
    deadline = time.monotonic() + seconds
    while (remaining := deadline - time.monotonic()) > 0:
        if stopped():
            return False
        time.sleep(min(remaining, POLL_SECONDS))
    return True


def _complete(request: LLMRequest, key: str | None) -> Completion:
    adapter = _ollama if request.llm.provider == "ollama" else _gemini
    try:
        completion, finished = adapter(request, key)
        parsed = json.loads(completion.text)
    except (KeyError, IndexError, TypeError, AttributeError, ValueError) as error:
        message = f"malformed response: {type(error).__name__}: {error}"
        raise ProviderError("invalid-response", message) from None
    if not finished:
        raise ProviderError("invalid-response", "the model stopped before completing its answer")
    if not isinstance(parsed, dict):
        raise ProviderError("invalid-response", "the answer is not a JSON object")
    return completion


def _ollama(request: LLMRequest, key: str | None) -> tuple[Completion, bool]:
    llm = request.llm
    options: dict[str, Any] = {
        "temperature": llm.temperature,
        "num_predict": llm.max_output_tokens,
    }
    if llm.seed is not None:
        options["seed"] = llm.seed
    reply = _post(
        f"{llm.base_url.rstrip('/')}/api/chat",
        {
            "model": llm.model,
            "messages": [{"role": "user", "content": request.text}],
            "stream": False,
            "format": json.loads(request.response_schema),
            "options": options,
            **({} if llm.thinking is None else {"think": llm.thinking}),
        },
        {"Authorization": f"Bearer {key}"} if key else {},
        llm.timeout,
    )
    completion = Completion(
        text=reply["message"]["content"],
        model=reply["model"],
        input_tokens=reply.get("prompt_eval_count"),
        output_tokens=reply.get("eval_count"),
    )
    return completion, reply.get("done_reason") == "stop"


def _gemini(request: LLMRequest, key: str | None) -> tuple[Completion, bool]:
    llm = request.llm
    schema = json.loads(request.response_schema)
    generation: dict[str, Any] = {
        "temperature": llm.temperature,
        "maxOutputTokens": llm.max_output_tokens,
        "responseFormat": {"text": {"mimeType": "APPLICATION_JSON", "schema": schema}},
    }
    if llm.seed is not None:
        generation["seed"] = llm.seed
    reply = _post(
        f"{llm.base_url.rstrip('/')}/v1beta/models/{llm.model}:generateContent",
        {
            "contents": [{"role": "user", "parts": [{"text": request.text}]}],
            "generationConfig": generation,
        },
        {"x-goog-api-key": key} if key else {},
        llm.timeout,
    )
    candidate = reply["candidates"][0]
    parts = candidate["content"]["parts"]
    usage = reply.get("usageMetadata", {})
    completion = Completion(
        text="".join(part["text"] for part in parts if not part.get("thought")),
        model=reply.get("modelVersion", llm.model),
        input_tokens=usage.get("promptTokenCount"),
        output_tokens=usage.get("candidatesTokenCount"),
    )
    return completion, candidate.get("finishReason") == "STOP"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would forward the key to whatever host the response names."""

    def redirect_request(self, *_: Any) -> None:
        return None


def _post(url: str, content: Any, headers: dict[str, str], seconds: float) -> Any:
    request = urllib.request.Request(
        url,
        data=json.dumps(content).encode(),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.build_opener(_NoRedirect).open(request, timeout=seconds) as response:
            body = response.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as error:
        with error:
            detail = error.read(2000).decode(errors="replace")
        overloaded = error.code in (408, 425, 429) or error.code >= 500
        kind: LLMFailureKind = "unavailable" if overloaded else "rejected"
        raise ProviderError(kind, f"HTTP {error.code}: {detail}") from None
    except TimeoutError as error:
        raise ProviderError("timeout", str(error)) from None
    except urllib.error.URLError as error:
        late = isinstance(error.reason, TimeoutError)
        raise ProviderError("timeout" if late else "unavailable", str(error.reason)) from None
    except (OSError, http.client.HTTPException) as error:
        raise ProviderError("unavailable", repr(error)) from None
    if len(body) > MAX_RESPONSE_BYTES:
        raise ProviderError("invalid-response", "the response is too large")
    return json.loads(body)
