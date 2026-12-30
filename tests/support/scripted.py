"""A broker that answers from a script instead of an endpoint."""

import json
import threading
from collections.abc import Callable
from typing import Any

from ageml.llm import LLM, Broker, Completion, LLMFailure, LLMRequest, ProviderError

LLM_SETTINGS = {
    "provider": "ollama",
    "model": "scripted",
    "base_url": "http://127.0.0.1:1",
    "retry_delay": 0.0,
}


class ScriptedBroker(Broker):
    """`script` maps a request to the object the model answers, or to a failure."""

    def __init__(self, script: Callable[[LLMRequest], Any], **settings: Any) -> None:
        super().__init__(LLM(**{**LLM_SETTINGS, **settings}))
        self.script, self.requests = script, list[LLMRequest]()
        self.lock = threading.Lock()

    def unavailable(self) -> str | None:
        return None

    def _send(self, request: LLMRequest) -> Completion:
        with self.lock:
            self.requests.append(request)
        answer = self.script(request)
        if isinstance(answer, LLMFailure):
            raise ProviderError(answer.kind, answer.message)
        return Completion(text=json.dumps(answer), model="scripted")
