"""Components written by a model: drafted, vetted, tried in a container and reviewed.

A draft goes back to its author with what was found, a bounded number of times. The last word is a
person's, unless the specification leaves it to these checks.
"""

import json
from collections.abc import Callable, Mapping
from typing import Literal, NamedTuple

from pydantic import Field

from ageml.assistance.rules import MIN_CONFIDENCE
from ageml.assistance.vetting import vet
from ageml.components import Written
from ageml.domain import Failure, Record, Success
from ageml.llm import LLM, Ask, Completion, LLMFailure, prompted
from ageml.resources import FILE_COMPONENT_PROMPT, FILE_REVIEW_PROMPT

WRITE_ID = "component@1"
REVIEW_ID = "review@1"
DOES = {
    None: "a transformer: fit(X, y=None) and transform(X), which returns a 2-D array of numbers "
    "unless its purpose is to keep text as it is",
    "classification": "a classifier: fit(X, y) and predict(X), which returns labels as they were "
    "given to fit, classes_ and, if it can, predict_proba(X)",
    "regression": "a regressor: fit(X, y) and predict(X)",
    "clustering": "a clusterer: fit(X, y=None) and predict(X), which labels new rows with whole "
    "numbers",
}


class Problem(Record):
    case: str
    problem: str
    confidence: float = Field(ge=0, le=1)


class Review(Record):
    analysis: str
    problems: tuple[Problem, ...]
    verdict: Literal["correct", "wrong"]


type Try = Callable[[Written], Success | Failure]


class Bench(NamedTuple):
    """Where a component is looked up and tried."""

    look: Try
    check: Try


class Reviewer(NamedTuple):
    llm: LLM
    ask: Ask


def write(
    draft: Written, llm: LLM, ask: Ask, reviewer: Reviewer, bench: Bench, repairs: int
) -> Written:
    """The component with its source, or the reason why it has none."""

    def refused(why: str) -> Written:
        return draft.updated(refused=why)

    library: Mapping[str, str] = {}
    if draft.runtime is not None:
        found = bench.look(draft)
        if isinstance(found, Failure):
            return refused(found.message)
        library = found.facts
    source: str | None = None
    findings: tuple[str, ...] = ()
    for _ in range(repairs + 1):
        reply = ask(
            prompted(
                FILE_COMPONENT_PROMPT,
                prompt=WRITE_ID,
                purpose="component",
                subject=draft.fingerprint,
                llm=llm,
                schema=_shaped({"plan": {"type": "string"}, "source": {"type": "string"}}),
                item=draft,
                does=DOES[draft.task],
                library=library,
                source=source,
                findings=findings,
            )
        )
        if isinstance(reply, LLMFailure):
            return refused(f"the model did not write it: {reply.message}")
        source = _unfenced(str(json.loads(reply.text).get("source") or ""))
        modules = library.get("imports", "").split(", ") if library else ()
        if findings := vet(draft, source, modules):
            continue
        tried = bench.check(written := draft.updated(source=source))
        if isinstance(tried, Failure):
            if tried.kind in ("infrastructure-failure", "cancelled"):
                return refused(f"it could not be tried: {tried.message}")
            findings = tuple(tried.message.splitlines())
            continue
        facts = {name: value or None for name, value in tried.facts.items()}
        written = written.updated(**facts)
        judged = _review(written, library, facts, reviewer)
        if isinstance(judged, LLMFailure):
            return refused(f"no model reviewed it: {judged.message}")
        if not (findings := judged):
            return written
    return refused(f"it still had problems after {repairs + 1} attempts: {findings[0]}")


def _review(
    item: Written, library: Mapping[str, str], facts: Mapping[str, str | None], by: Reviewer
) -> tuple[str, ...] | LLMFailure:
    """What a model finds wrong. It can only reject: the tests have already passed."""
    text = {"type": "string"}
    problem = _shaped({"case": text, "problem": text, "confidence": {"type": "number"}})
    problems = {"type": "array", "items": problem}
    reply = by.ask(
        prompted(
            FILE_REVIEW_PROMPT,
            prompt=REVIEW_ID,
            purpose="review",
            subject=item.fingerprint,
            llm=by.llm,
            schema=_shaped(
                {"analysis": text, "problems": problems, "verdict": {"enum": ["correct", "wrong"]}}
            ),
            item=item,
            does=DOES[item.task],
            library=library,
            facts=json.dumps(facts),
        )
    )
    if not isinstance(reply, Completion):
        return reply
    try:
        review = Review.model_validate_json(reply.text)
    except ValueError as error:
        return LLMFailure(kind="invalid-response", message=str(error)[:2000])
    if review.verdict == "correct":  # models often list what turned out to be right
        return ()
    sure = [item for item in review.problems if item.confidence >= MIN_CONFIDENCE]
    return tuple(f"a reviewer says: {item.problem} For example: {item.case}" for item in sure)


def _shaped(properties: dict[str, object]) -> dict[str, object]:
    return {"type": "object", "properties": properties, "required": [*properties]}


def _unfenced(source: str) -> str:
    lines = source.strip().splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:-1] if lines[-1].startswith("```") else lines[1:]
    return "\n".join(lines) + "\n"
