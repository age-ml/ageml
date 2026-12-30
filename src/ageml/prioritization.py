"""An LLM's suggestion of which admissible plans to try first, kept as evidence.

It chooses among plans that the solver has already admitted, so it can change only the order
in which the search visits them. Any unusable answer leaves the seeded order as it is.
"""

import json
from typing import TYPE_CHECKING

from jinja2 import Environment, StrictUndefined
from pydantic import Field

from ageml.domain import Record, digest
from ageml.judgments import describe
from ageml.llm import LLM, Ask, LLMFailure, LLMRequest
from ageml.resources import FILE_RANKING_PROMPT
from ageml.specification import Specification

if TYPE_CHECKING:
    from ageml.planning import PlanningReport

PROMPT_ID = "rank@1"


class Suggestion(Record):
    plan: str  # its position in the planning report: p1, p2, ...
    reason: str
    confidence: float = Field(ge=0, le=1)  # evidence only: models are poorly calibrated


class Suggestions(Record):
    ranking: tuple[Suggestion, ...] = Field(min_length=1)


class Ranking(Record):
    """What a model suggested, and the plans that the search prefers because of it."""

    request: str
    shortlist: tuple[str, ...] = ()  # fingerprints, best first; empty after a failure
    answer: Suggestions | None = None
    failure: LLMFailure | None = None


def prioritize(spec: Specification, planning: "PlanningReport", llm: LLM, ask: Ask) -> Ranking:
    """Ask once for a shortlist; one unknown or repeated plan discredits the whole answer."""
    plans = {f"p{i}": planned for i, planned in enumerate(planning.plans, start=1)}
    size = min(spec.search.shortlist, len(plans))
    template = FILE_RANKING_PROMPT.read_text(encoding="utf-8")
    described = {
        name: {c.step_id: c.candidate_id for c in planned.selection if c.candidate_id}
        for name, planned in plans.items()
    }
    schema = Suggestions.model_json_schema()
    schema["properties"]["ranking"]["maxItems"] = size
    schema["$defs"]["Suggestion"]["properties"]["plan"]["enum"] = list(plans)
    request = LLMRequest(
        purpose="ranking",
        subject=spec.fingerprint,
        llm=llm,
        prompt=PROMPT_ID,
        prompt_digest=digest(template.encode()),
        text=Environment(undefined=StrictUndefined)
        .from_string(template)
        .render(
            size=size,
            metric=spec.evaluation.metric,
            facts=json.dumps(describe(spec, planning.profile), indent=1),
            plans="\n".join(f"{name}: {json.dumps(steps)}" for name, steps in described.items()),
        ),
        response_schema=json.dumps(schema),
    )
    if isinstance(reply := ask(request), LLMFailure):
        return Ranking(request=request.fingerprint, failure=reply)
    try:
        answer = Suggestions.model_validate_json(reply.text)
        named = [suggestion.plan for suggestion in answer.ranking]
        if unknown := sorted(set(named) - set(plans)):
            raise ValueError(f"unknown plans: {', '.join(unknown)}")
        if len(set(named)) < len(named):
            raise ValueError("a plan is ranked twice")
    except ValueError as error:  # pydantic's ValidationError included
        failure = LLMFailure(kind="invalid-response", message=str(error))
        return Ranking(request=request.fingerprint, failure=failure)
    return Ranking(
        request=request.fingerprint,
        shortlist=tuple(plans[name].plan.fingerprint for name in named[:size]),
        answer=answer,
    )
