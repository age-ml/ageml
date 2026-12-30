"""LLM-written steps in a fixed factory: bounded generation and repair behind the verifier.

The model answers with one expression per step. The template owns everything around them, and
each expression is reprinted from its syntax tree, so equivalent answers give the same source.
"""

import ast
import json

from jinja2 import Environment, StrictUndefined

from ageml.components import component
from ageml.domain import CodeRevision, PipelinePlan, PlanNode, Record, digest
from ageml.llm import LLM, Ask, LLMFailure, LLMRequest
from ageml.pipelines.compilation import fill
from ageml.pipelines.verification import VerificationReport, verify
from ageml.resources import FILE_GENERATION_PROMPT

PROMPT_ID = "generate@2"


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
            response_schema=_schema(plan),
        )
        reply = ask(request)
        if isinstance(reply, LLMFailure):
            failure = reply
            break
        answers = json.loads(reply.text)
        if missing := [
            n.node_id for n in _steps(plan) if not isinstance(answers.get(n.node_id), str)
        ]:
            message = f"the answer lacks steps: {', '.join(missing)}"
            failure = LLMFailure(kind="invalid-response", message=message)
            break
        source = fill(plan, {n.node_id: _reprinted(answers[n.node_id]) for n in _steps(plan)})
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


def _steps(plan: PipelinePlan) -> list[PlanNode]:
    """The steps a model writes; composites belong to the template."""
    return [node for node in plan.walk() if not node.routes]


def _schema(plan: PipelinePlan) -> str:
    names = [node.node_id for node in _steps(plan)]
    properties = {name: {"type": "string"} for name in names}
    return json.dumps({"type": "object", "properties": properties, "required": names})


def _reprinted(expression: str) -> str:
    try:
        return ast.unparse(ast.parse(expression.strip(), mode="eval"))
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return expression  # the verifier says what is wrong with it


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
            stub=fill(plan, {node.node_id: f"<<{node.node_id}>>" for node in _steps(plan)}),
            steps=describe(plan),
            source=previous.source if previous else None,
            findings=findings,
        )
    )


def describe(plan: PipelinePlan) -> str:
    """What each step constructs. Parameter values and column names are left out on purpose."""
    steps = {}
    for node in _steps(plan):
        declared = component(node.candidate_id)
        fixed = ", ".join(f"{name}={value!r}" for name, value in declared.fixed.items())
        steps[node.node_id] = {"class": declared.name, "fixed arguments": fixed}
    return json.dumps(steps, indent=1)
