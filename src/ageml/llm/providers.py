"""Access to any provider LangChain supports, without what it would do unasked.

LangChain is imported only here and only when a model is used, as importing it takes a second.
"""

import json
from typing import TYPE_CHECKING, Any

from ageml.llm.records import LLM, Completion, LLMFailureKind, LLMRequest

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

COMPLETE = ("stop", "tool_call")
PROBE_SECONDS = 5.0


class ProviderError(Exception):
    def __init__(self, kind: LLMFailureKind, message: str) -> None:
        super().__init__(message)
        self.kind: LLMFailureKind = kind


def connect(llm: LLM, key: str | None) -> "BaseChatModel":
    """Prepare a client that never retries, since only the broker counts attempts."""
    from langchain.chat_models import init_chat_model

    settings: dict[str, Any] = {"temperature": llm.temperature, "seed": llm.seed}
    if llm.provider == "ollama":  # which ignores the usual names without a word
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        client = {"timeout": llm.timeout, "follow_redirects": False, "headers": headers}
        settings |= {
            "num_predict": llm.max_output_tokens,
            "reasoning": llm.thinking,
            "client_kwargs": client,
        }
    else:
        settings |= {
            "max_tokens": llm.max_output_tokens,
            "timeout": llm.timeout,
            "max_retries": 0,
            "api_key": key,
        }
    settings["base_url"] = llm.base_url
    given = {name: value for name, value in settings.items() if value is not None}
    try:
        model: BaseChatModel = init_chat_model(llm.model, model_provider=llm.provider, **given)
    except ImportError as error:
        raise ValueError(str(error)) from error
    return model


def unreachable(llm: LLM, key: str | None) -> str | None:
    """Why an endpoint cannot be used, found without asking the model anything."""
    import httpx

    if llm.base_url is None:
        return None  # only a request can tell for the provider's own address
    ollama = llm.provider == "ollama"
    address = llm.base_url.rstrip("/") + ("/api/tags" if ollama else "")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        answer = httpx.get(address, headers=headers, timeout=PROBE_SECONDS)
        if not ollama:
            return None
        answer.raise_for_status()
        served = {str(item["name"]) for item in answer.json()["models"]}
    except httpx.HTTPError as error:
        return f"{llm.base_url} cannot be reached ({type(error).__name__})"
    except (ValueError, KeyError, TypeError):
        return f"{llm.base_url} does not answer like Ollama"
    if {llm.model, f"{llm.model}:latest"} & served:
        return None
    return f"{llm.base_url} has no model {llm.model}; try `ollama pull {llm.model}`"


def complete(model: "BaseChatModel", request: LLMRequest) -> Completion:
    """Ask for a JSON object, read here since LangChain's parser accepts one that was cut off."""
    from langsmith import tracing_context

    # Tool-based providers need a title for the schema, which becomes the name of the tool.
    named = {"title": "answer", "description": "The answer."}
    schema = named | json.loads(request.response_schema)
    try:
        # Tracing would send prompts elsewhere if the environment asked for it on another account.
        with tracing_context(enabled=False):
            answer = model.with_structured_output(schema, include_raw=True).invoke(request.text)
        message = answer["raw"]  # type: ignore[index]
        about = message.response_metadata
        calls = message.tool_calls
        text = json.dumps(calls[0]["args"]) if calls else message.text
        parsed = json.loads(text)
        usage = message.usage_metadata or {}
        completion = Completion(
            text=text,
            model=about.get("model_name") or request.llm.model,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
        )
    except Exception as error:  # every provider raises its own types
        raise ProviderError(_kind(error), f"{type(error).__name__}: {error}") from None
    reason = about.get("normalized_finish_reason") or about.get("done_reason")
    if reason is not None and reason not in COMPLETE:
        raise ProviderError("invalid-response", f"the model stopped before its end: {reason}")
    if not isinstance(parsed, dict):
        raise ProviderError("invalid-response", "the answer is not a JSON object")
    return completion


def _kind(error: Exception) -> LLMFailureKind:
    """Tell apart what a retry may solve, what it cannot, and answers that make no sense."""
    import httpx
    from langchain_core.exceptions import ModelConnectionError, ModelError, ModelTimeoutError

    if isinstance(error, ModelTimeoutError | httpx.TimeoutException | TimeoutError):
        return "timeout"
    if isinstance(error, ModelConnectionError | httpx.TransportError | ConnectionError):
        return "unavailable"
    status = getattr(error, "status_code", None)
    if isinstance(status, int) and status >= 300:
        return "unavailable" if status in (408, 425, 429) or status >= 500 else "rejected"
    if isinstance(error, ModelError):
        return "unavailable" if error.is_retryable else "rejected"
    return "invalid-response"
