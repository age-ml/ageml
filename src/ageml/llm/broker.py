"""The broker that admits, records and retries every LLM request.

Only the coordinator process uses this module: workers receive neither clients nor keys.
"""

import os
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as NotReady
from functools import cached_property
from typing import TYPE_CHECKING

from ageml.llm.providers import ProviderError, complete, connect, unreachable
from ageml.llm.records import LLM, RETRYABLE, Completion, Exchange, LLMFailure, LLMRequest

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

POLL_SECONDS = 0.05
SECRETS = ("_KEY", "_TOKEN", "_SECRET")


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


class Broker:
    """Admission control for one endpoint; share an instance to share its limit between runs.

    The limit holds within this process only.
    """

    def __init__(self, llm: LLM, api_key: str | None = None) -> None:
        self.llm = llm
        self._key = api_key
        self._slots = threading.BoundedSemaphore(llm.max_inflight)

    @cached_property
    def _model(self) -> "BaseChatModel":
        return connect(self.llm, self._key)

    @classmethod
    def open(cls, llm: LLM) -> "Broker":
        """Read the key from the variable that the settings name; without one, the provider's
        own library looks for it where it usually does."""
        key = None
        if llm.api_key_env is not None and not (key := os.environ.get(llm.api_key_env, "").strip()):
            raise ValueError(f"the API key variable {llm.api_key_env} is missing or empty")
        broker = cls(llm, key)
        _ = broker._model  # an unknown or missing provider is an error now, not during a run
        return broker

    def unavailable(self) -> str | None:
        """Why the endpoint cannot serve this model now, or None if nothing says so."""
        return unreachable(self.llm, self._key)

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
                return LLMFailure(kind=error.kind, message=self._redacted(str(error))[:2000])

    def _send(self, request: LLMRequest) -> Completion:
        return complete(self._model, request)

    def _redacted(self, message: str) -> str:
        secrets = {v for name, v in os.environ.items() if name.endswith(SECRETS) and len(v) >= 8}
        for secret in sorted(secrets | {self._key or ""} - {""}, key=len, reverse=True):
            message = message.replace(secret, "[key]")
        return message


def _pause(seconds: float, stopped: Callable[[], bool]) -> bool:
    deadline = time.monotonic() + seconds
    while (remaining := deadline - time.monotonic()) > 0:
        if stopped():
            return False
        time.sleep(min(remaining, POLL_SECONDS))
    return True
