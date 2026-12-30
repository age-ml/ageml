"""Requests from packaged prompt templates."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from jinja2 import Environment, StrictUndefined

from ageml.domain import digest
from ageml.llm.records import LLM, LLMRequest, Purpose


def prompted(
    template: Path,
    *,
    prompt: str,
    purpose: Purpose,
    subject: str,
    llm: LLM,
    schema: Mapping[str, Any],
    **values: object,
) -> LLMRequest:
    """Fill a template, and record which text and answer schema it had."""
    text = template.read_text(encoding="utf-8")
    environment = Environment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)
    return LLMRequest(
        purpose=purpose,
        subject=subject,
        llm=llm,
        prompt=prompt,
        prompt_digest=digest(text.encode()),
        text=environment.from_string(text).render(values),
        response_schema=json.dumps(schema),
    )
