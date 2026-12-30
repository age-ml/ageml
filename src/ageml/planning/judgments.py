"""LLM judgments of the natural-language conditions of rules, kept as evidence."""

import json
from collections.abc import Iterator
from typing import Any, Literal

from jinja2 import Environment, StrictUndefined
from pydantic import Field, ValidationError

from ageml.domain import DataProfile, Record, digest
from ageml.llm import LLM, Ask, LLMFailure, LLMRequest
from ageml.planning.rules import data_holds
from ageml.resources import FILE_JUDGMENT_PROMPT
from ageml.specification import Rule, Specification

PROMPT_ID = "judge@1"
POLICY = "confident@1"
MIN_CONFIDENCE = 0.7

type Verdict = Literal["applies", "does-not-apply", "unknown"]


class Answer(Record):
    verdict: Verdict
    confidence: float = Field(ge=0, le=1)
    evidence: str


class Judgment(Record):
    """What a model said about one rule's condition, and what the policy made of it."""

    rule_id: str
    request: str
    policy: str = POLICY
    resolution: Verdict
    answer: Answer | None = None
    failure: LLMFailure | None = None


def assess(spec: Specification, facts: DataProfile, llm: LLM, ask: Ask) -> tuple[Judgment, ...]:
    """Judge each semantic condition whose rule the data has not already settled."""
    pending = [r for r in spec.constraints if r.when.semantic and data_holds(r, facts)]
    return tuple(_judge(spec, rule, facts, llm, ask) for rule in pending)


def describe(spec: Specification, facts: DataProfile) -> dict[str, Any]:
    """All that a model may learn about the data: declared names and development aggregates."""
    return {
        "task": spec.task,
        "target column": spec.columns.target,
        "numeric feature columns": spec.columns.numeric,
        "categorical feature columns": spec.columns.categorical,
        "development rows": facts.model_dump(mode="json"),
    }


def _judge(spec: Specification, rule: Rule, facts: DataProfile, llm: LLM, ask: Ask) -> Judgment:
    template = FILE_JUDGMENT_PROMPT.read_text(encoding="utf-8")
    request = LLMRequest(
        purpose="judgment",
        subject=rule.id,
        llm=llm,
        prompt=PROMPT_ID,
        prompt_digest=digest(template.encode()),
        text=Environment(undefined=StrictUndefined)
        .from_string(template)
        .render(statement=rule.when.semantic, facts=json.dumps(describe(spec, facts), indent=1)),
        response_schema=json.dumps(Answer.model_json_schema()),
    )
    answer, failure = None, None
    if isinstance(reply := ask(request), LLMFailure):
        failure = reply
    else:
        try:
            answer = Answer.model_validate_json(reply.text)
        except ValidationError as error:
            failure = LLMFailure(kind="invalid-response", message=str(error))
    confident = answer is not None and answer.confidence >= MIN_CONFIDENCE
    return Judgment(
        rule_id=rule.id,
        request=request.fingerprint,
        resolution=answer.verdict if answer is not None and confident else "unknown",
        answer=answer,
        failure=failure,
    )


def resolve(spec: Specification, judgments: tuple[Judgment, ...]) -> Specification:
    """The rules to plan with: settled conditions become certain, all others stay unknown."""
    resolutions = {judgment.rule_id: judgment.resolution for judgment in judgments}

    def settled() -> Iterator[Rule]:
        for rule in spec.constraints:
            resolution = resolutions.get(rule.id, "unknown")
            if resolution == "applies":
                yield rule.model_copy(
                    update={"when": rule.when.model_copy(update={"semantic": None})}
                )
            elif resolution == "unknown":
                yield rule

    return spec.model_copy(update={"constraints": tuple(settled())})
