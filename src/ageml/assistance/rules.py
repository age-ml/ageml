"""What a model says of rules in natural language, kept as evidence.

A rule can have a condition in words, which is judged, or be a sentence, which is translated into
the names of the specification. Neither changes a rule unless the model is confident.
"""

import json
from collections.abc import Iterator, Mapping
from typing import Any, get_args

from pydantic import ValidationError

from ageml.assistance.facts import describe
from ageml.domain import DataProfile
from ageml.llm import LLM, Ask, LLMFailure, prompted
from ageml.resources import FILE_RULES_PROMPT
from ageml.specification import (
    ANY,
    Answer,
    BoundSpecification,
    Judgment,
    Rule,
    Verdict,
    rule_defects,
    structure,
)

PROMPT_ID = "rules@1"
POLICY = "confident@1"
MIN_CONFIDENCE = 0.7
CONSEQUENCES = ("if", "require", "forbid")


def assess(
    spec: BoundSpecification, facts: DataProfile, llm: LLM, ask: Ask
) -> tuple[Judgment, ...]:
    """Ask once about every rule in words that the data has not already settled."""
    open_ = {
        name: rule
        for name, rule in spec.constraints.items()
        if rule.pending or (rule.when.semantic and rule.when.data.holds(facts))
    }
    if not open_:
        return ()
    choices = {str(s.name): [*s.candidates, ANY] for s in structure(spec).steps}
    request = prompted(
        FILE_RULES_PROMPT,
        prompt=PROMPT_ID,
        purpose="judgment",
        subject=", ".join(open_),
        llm=llm,
        schema=_schema(open_, choices),
        conditions={n: r.when.semantic for n, r in open_.items() if not r.pending},
        sentences={n: r.describe for n, r in open_.items() if r.pending},
        steps="\n".join(f"{step}: {json.dumps(uses)}" for step, uses in choices.items()),
        facts=describe(spec, facts),
    )
    answers: dict[str, Any] = {}
    failure = None
    if isinstance(reply := ask(request), LLMFailure):
        failure = reply
    else:
        answers = json.loads(reply.text)
    return tuple(
        _judged(spec, name, rule, answers.get(name), request.fingerprint, failure)
        for name, rule in open_.items()
    )


def _judged(
    spec: BoundSpecification,
    name: str,
    rule: Rule,
    raw: Any,
    request: str,
    failure: LLMFailure | None,
) -> Judgment:
    """Read one answer. A mistake in it says nothing about the other rules."""
    answer = meaning = None
    if failure is None:
        try:
            if not isinstance(raw, Mapping):
                raise ValueError("the answer leaves out this rule")
            answer = Answer.model_validate({k: raw.get(k) for k in Answer.model_fields})
            if rule.pending and answer.verdict == "applies":
                meaning = _meaning(spec, name, rule, raw)
        except ValueError as error:  # pydantic's ValidationError included
            message = _brief(error) if isinstance(error, ValidationError) else str(error)
            failure, answer = LLMFailure(kind="invalid-response", message=message), None
    confident = answer is not None and answer.confidence >= MIN_CONFIDENCE
    return Judgment(
        rule_id=name,
        request=request,
        policy=POLICY,
        resolution=answer.verdict if answer is not None and confident else "unknown",
        answer=answer,
        rule=meaning,
        failure=failure,
    )


def _brief(error: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors())


def _meaning(spec: BoundSpecification, name: str, rule: Rule, raw: Mapping[str, Any]) -> Rule:
    parts: dict[str, Any] = {}
    for part in CONSEQUENCES:
        selected = raw.get(part) or {}
        if not isinstance(selected, Mapping):
            raise ValueError(f"{part}: expected steps with their candidates")
        parts[part] = {s: ANY if ANY in uses else uses for s, uses in selected.items() if uses}
    meaning = Rule.model_validate({**parts, "describe": rule.describe, "soft": rule.soft})
    if meaning.pending:
        raise ValueError("the answer neither requires nor forbids anything")
    alone = spec.model_copy(update={"constraints": {name: meaning}})
    if issues := list(rule_defects(alone)):
        raise ValueError("; ".join(f"{issue.path}: {issue.message}" for issue in issues))
    return meaning


def _schema(rules: Mapping[str, Rule], choices: Mapping[str, list[str]]) -> dict[str, Any]:
    answer: dict[str, Any] = {
        "evidence": {"type": "string"},
        "verdict": {"enum": [*get_args(Verdict.__value__)]},
        "confidence": {"type": "number"},
    }
    uses = {
        step: {"type": "array", "items": {"enum": options}} for step, options in choices.items()
    }
    selected = {"type": "object", "properties": uses}
    translated = {**answer, **dict.fromkeys(CONSEQUENCES, selected)}

    def shaped(properties: dict[str, Any]) -> dict[str, Any]:
        return {"type": "object", "properties": properties, "required": [*properties]}

    return shaped({n: shaped(translated if r.pending else answer) for n, r in rules.items()})


def resolve(spec: BoundSpecification, judgments: tuple[Judgment, ...]) -> BoundSpecification:
    """The rules to plan with: settled ones become certain, all others stay unknown."""
    found = {judgment.rule_id: judgment for judgment in judgments}

    def settled() -> Iterator[tuple[str, Rule]]:
        for name, rule in spec.constraints.items():
            judgment = found.get(name)
            resolution = judgment.resolution if judgment else "unknown"
            if resolution == "does-not-apply":
                continue
            if resolution == "applies" and judgment is not None:
                certain = rule.when.model_copy(update={"semantic": None})
                rule = judgment.rule or rule.model_copy(update={"when": certain})
            yield name, rule

    return spec.model_copy(update={"constraints": dict(settled())})
