"""Settings, requests and answers of language models; an API key is in none of them."""

from collections.abc import Callable
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import Field, model_validator

from ageml import defaults
from ageml.domain import Duration, Record


def _address(settings: dict[str, Any]) -> str | None:
    return defaults.LLM_BASE_URL if settings.get("provider") == "ollama" else None


def _thinking(settings: dict[str, Any]) -> bool | None:
    return defaults.LLM_THINKING if settings.get("provider") == "ollama" else None


class LLM(Record):
    """Non-secret provider settings; an API key is only ever named, never stored."""

    provider: str = Field(default=defaults.LLM_PROVIDER, pattern=r"^[a-z][a-z0-9_]*$")
    model: str = Field(
        default=defaults.LLM_MODEL, pattern=r"^[A-Za-z0-9][\w.:-]*(/[A-Za-z0-9][\w.:-]*)*$"
    )
    base_url: str | None = Field(default_factory=_address)  # None for the provider's own
    api_key_env: str | None = None
    # None leaves it to the model, as some accept no other.
    temperature: Annotated[float, Field(ge=0, le=2)] | None = defaults.LLM_TEMPERATURE
    seed: int | None = Field(default=None, ge=0, lt=2**31)
    # Reason before answering, which only ollama lets one choose; None leaves it to the model.
    thinking: bool | None = Field(default_factory=_thinking)
    max_output_tokens: int = Field(default=defaults.LLM_MAX_OUTPUT_TOKENS, ge=1)
    timeout: Duration = Field(default=defaults.LLM_TIMEOUT, gt=0)
    max_attempts: int = Field(default=defaults.LLM_ATTEMPTS, ge=1)
    retry_delay: Duration = Field(default=defaults.LLM_RETRY_DELAY, ge=0)
    max_inflight: int = Field(default=defaults.LLM_MAX_INFLIGHT, ge=1)

    @model_validator(mode="after")
    def _addressable(self) -> "LLM":
        if self.base_url is not None:
            url = urlsplit(self.base_url)
            if url.scheme not in ("http", "https") or not url.hostname:
                raise ValueError("base_url must be an HTTP(S) URL")
            if url.username or url.password or url.query or url.fragment:
                raise ValueError("base_url cannot carry credentials, a query or a fragment")
        if self.thinking is not None and self.provider != "ollama":
            raise ValueError("thinking can be set only for ollama")
        return self


type Purpose = Literal[
    "generation",
    "repair",
    "judgment",
    "preference",
    "columns",
    "orders",
    "ranges",
    "component",
    "review",
]


class LLMRequest(Record):
    """Everything that determines one request, including the prompt template's identity."""

    purpose: Purpose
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
