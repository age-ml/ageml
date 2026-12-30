"""LLM judgments of the natural-language conditions of rules, kept as evidence."""

import json
from collections.abc import Iterator
from typing import Literal, get_args

from pydantic import Field, ValidationError

from ageml.domain import ColumnKind, DataProfile, Record
from ageml.llm import LLM, Ask, LLMFailure, prompted
from ageml.planning.rules import data_holds
from ageml.resources import FILE_JUDGMENT_PROMPT
from ageml.specification import BoundSpecification, Rule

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


def assess(
    spec: BoundSpecification, facts: DataProfile, llm: LLM, ask: Ask
) -> tuple[Judgment, ...]:
    """Judge each semantic condition whose rule the data has not already settled."""
    return tuple(
        _judge(spec, name, rule, facts, llm, ask)
        for name, rule in spec.constraints.items()
        if rule.when.semantic and data_holds(rule, facts)
    )


def describe(spec: BoundSpecification, facts: DataProfile) -> str:
    """All that a model may learn about the data: declared names and development aggregates."""
    shown = {
        "task": spec.task,
        "target column": spec.columns.target,
        **{
            f"{kind} feature columns": names
            for kind in get_args(ColumnKind.__value__)
            if (names := spec.columns.of_kind(kind)) or kind in ("numeric", "categorical")
        },
        "development rows": facts.model_dump(mode="json"),
    }
    return json.dumps(shown, indent=1)


def _judge(
    spec: BoundSpecification, name: str, rule: Rule, facts: DataProfile, llm: LLM, ask: Ask
) -> Judgment:
    request = prompted(
        FILE_JUDGMENT_PROMPT,
        prompt=PROMPT_ID,
        purpose="judgment",
        subject=name,
        llm=llm,
        schema=Answer.model_json_schema(),
        statement=rule.when.semantic,
        facts=describe(spec, facts),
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
        rule_id=name,
        request=request.fingerprint,
        resolution=answer.verdict if answer is not None and confident else "unknown",
        answer=answer,
        failure=failure,
    )


def resolve(spec: BoundSpecification, judgments: tuple[Judgment, ...]) -> BoundSpecification:
    """The rules to plan with: settled conditions become certain, all others stay unknown."""
    resolutions = {judgment.rule_id: judgment.resolution for judgment in judgments}

    def settled() -> Iterator[tuple[str, Rule]]:
        for name, rule in spec.constraints.items():
            resolution = resolutions.get(name, "unknown")
            if resolution == "applies":
                certain = rule.when.model_copy(update={"semantic": None})
                yield name, rule.model_copy(update={"when": certain})
            elif resolution == "unknown":
                yield name, rule

    return spec.model_copy(update={"constraints": dict(settled())})
