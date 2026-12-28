"""LLM-written factories: bounded generation and repair behind the static verifier."""

import json
from collections.abc import Callable
from typing import Any

from jinja2 import Environment, StrictUndefined

from ageml.domain import CodeRevision, PipelinePlan, PlanNode, Record, digest
from ageml.llm import LLM, Completion, LLMFailure, LLMRequest
from ageml.registry import component
from ageml.resources import FILE_GENERATION_PROMPT
from ageml.verification import PIPELINE, VerificationReport, verify

PROMPT_ID = "generate@1"
SCHEMA = json.dumps(
    {"type": "object", "properties": {"source": {"type": "string"}}, "required": ["source"]}
)

type Ask = Callable[[LLMRequest], Completion | LLMFailure]


class GeneratedRevision(Record):
    revision: CodeRevision
    source: str
    verification: VerificationReport


class Generation(Record):
    """Every revision written for one plan. Only an admitted last revision may run."""

    plan: str
    revisions: tuple[GeneratedRevision, ...]
    failure: LLMFailure | None = None

    @property
    def accepted(self) -> GeneratedRevision | None:
        last = self.revisions[-1] if self.revisions else None
        return last if last is not None and last.verification.admitted else None


def generate(plan: PipelinePlan, llm: LLM, repairs: int, ask: Ask) -> Generation:
    """Ask for a factory, returning rejected source with its diagnostics up to `repairs` times."""
    template = FILE_GENERATION_PROMPT.read_text(encoding="utf-8")
    revisions: list[GeneratedRevision] = []
    failure = None
    while len(revisions) <= repairs:
        previous = revisions[-1] if revisions else None
        request = LLMRequest(
            purpose="repair" if previous else "generation",
            subject=plan.fingerprint,
            llm=llm,
            prompt=PROMPT_ID,
            prompt_digest=digest(template.encode()),
            text=_prompt(template, plan, previous),
            response_schema=SCHEMA,
        )
        reply = ask(request)
        if isinstance(reply, LLMFailure):
            failure = reply
            break
        source = json.loads(reply.text).get("source")
        if not isinstance(source, str):
            failure = LLMFailure(kind="invalid-response", message="the answer holds no source")
            break
        revision = CodeRevision(
            source_digest=digest(source.encode()),
            origin="llm",
            generator=PROMPT_ID,
            parent=previous.revision.fingerprint if previous else None,
            request=request.fingerprint,
        )
        report = verify(source, plan)
        revisions.append(GeneratedRevision(revision=revision, source=source, verification=report))
        if report.admitted:
            break
    return Generation(plan=plan.fingerprint, revisions=tuple(revisions), failure=failure)


def _prompt(template: str, plan: PipelinePlan, previous: GeneratedRevision | None) -> str:
    findings = [
        f"{item.name}: {item.detail}"
        for item in (previous.verification.properties if previous else ())
        if item.outcome != "pass"
    ]
    return (
        Environment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)
        .from_string(template)
        .render(
            plan=describe(plan),
            imports=sorted({PIPELINE, *(component(n.candidate_id).path for n in plan.walk())}),
            source=previous.source if previous else None,
            findings=findings,
        )
    )


def describe(plan: PipelinePlan) -> str:
    """The structure of a plan. Parameter values and column names are left out on purpose."""

    def outline(node: PlanNode) -> dict[str, Any]:
        declared = component(node.candidate_id)
        described: dict[str, Any] = {"id": node.node_id, "class": declared.path}
        if node.routes:
            described["routes"] = [
                {
                    "id": route.route_id,
                    "columns": route.columns,
                    "steps": [outline(step) for step in route.nodes],
                }
                for route in node.routes
            ]
        else:
            described["fixed arguments"] = ", ".join(
                f"{name}={value!r}" for name, value in declared.fixed.items()
            )
        return described

    return json.dumps([outline(node) for node in plan.nodes], indent=1)
