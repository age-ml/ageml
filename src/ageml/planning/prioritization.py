"""An LLM's preferences among a specification's own options, kept as evidence.

The solver treats them as temporary rules for the plans to try first. They rank below every rule
of the specification, so they can neither admit a plan nor exclude one.
"""

import json
from typing import Any

from jinja2 import Environment, StrictUndefined
from pydantic import Field

from ageml.components import COLUMN_TRANSFORMER
from ageml.domain import DataProfile, Record, digest
from ageml.llm import LLM, Ask, LLMFailure, LLMRequest
from ageml.planning.judgments import describe
from ageml.planning.rules import slots
from ageml.resources import FILE_PREFERENCE_PROMPT
from ageml.specification import Specification

PROMPT_ID = "prefer@1"
OMITTED = "none"  # how an optional step is left out


class Preference(Record):
    step: str
    options: tuple[str, ...] = Field(min_length=1)
    reason: str
    confidence: float = Field(ge=0, le=1)  # settles conflicts between preferences


class Preferences(Record):
    preferences: tuple[Preference, ...] = Field(min_length=1)


class Advice(Record):
    """What a model answered; without an answer, plans keep their seeded order."""

    request: str
    answer: Preferences | None = None
    failure: LLMFailure | None = None


def advise(spec: Specification, facts: DataProfile, llm: LLM, ask: Ask) -> Advice | None:
    """Ask once which options to try first, unless there is nothing to choose."""
    choices = {
        slot.step_id: [option or OMITTED for option in slot.options]
        for slot in slots(spec)
        if len(slot.options) > 1 and COLUMN_TRANSFORMER not in slot.options
    }
    if not choices:
        return None
    template = FILE_PREFERENCE_PROMPT.read_text(encoding="utf-8")
    request = LLMRequest(
        purpose="preference",
        subject=spec.fingerprint,
        llm=llm,
        prompt=PROMPT_ID,
        prompt_digest=digest(template.encode()),
        text=Environment(undefined=StrictUndefined)
        .from_string(template)
        .render(
            metric=spec.evaluation.metric,
            facts=json.dumps(describe(spec, facts), indent=1),
            steps="\n".join(f"{step}: {json.dumps(uses)}" for step, uses in choices.items()),
        ),
        response_schema=json.dumps(_schema(choices)),
    )
    if isinstance(reply := ask(request), LLMFailure):
        return Advice(request=request.fingerprint, failure=reply)
    try:
        answer = Preferences.model_validate_json(reply.text)
        _check(answer, choices)
    except ValueError as error:  # pydantic's ValidationError included
        failure = LLMFailure(kind="invalid-response", message=str(error))
        return Advice(request=request.fingerprint, failure=failure)
    return Advice(request=request.fingerprint, answer=answer)


def _check(answer: Preferences, choices: dict[str, list[str]]) -> None:
    """One mistake discredits the whole answer: providers may ignore the schema."""
    steps = [preference.step for preference in answer.preferences]
    if len(set(steps)) < len(steps):
        raise ValueError("a step is named twice")
    for preference in answer.preferences:
        if unknown := sorted(set(preference.options) - set(choices.get(preference.step, ()))):
            raise ValueError(f"{preference.step} has no option {', '.join(unknown)}")


def _schema(choices: dict[str, list[str]]) -> dict[str, Any]:
    """Tie the options to their step, which the records alone cannot express."""

    def preference(step: str, options: list[str]) -> dict[str, Any]:
        listed = {"type": "array", "items": {"enum": options}, "minItems": 1}
        properties = {
            "step": {"enum": [step]},
            "options": listed,
            "reason": {"type": "string"},
            "confidence": {"type": "number"},
        }
        return {"type": "object", "properties": properties, "required": list(properties)}

    items = {"anyOf": [preference(step, options) for step, options in choices.items()]}
    listed = {"type": "array", "items": items, "minItems": 1, "maxItems": len(choices)}
    return {
        "type": "object",
        "properties": {"preferences": listed},
        "required": ["preferences"],
    }
