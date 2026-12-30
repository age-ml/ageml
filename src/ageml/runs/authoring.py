"""Having the components that a specification only describes written, before anything uses them."""

import json
import tempfile
from collections.abc import Callable, Iterable, Mapping
from functools import partial
from pathlib import Path

from ageml.assistance import Bench, Reviewer, write
from ageml.components import Written
from ageml.domain import Choices, Domain, Failure, Success, Value
from ageml.execution import Backend, Job, Mode
from ageml.llm import Broker, Journal
from ageml.runs.session import Controls
from ageml.specification import BoundSpecification, Decision, received

MAX_VALUES = 4  # of a parameter to try

type Approve = Callable[[Written], bool]


def author(
    spec: BoundSpecification, controls: Controls, journal: Journal, approve: Approve | None = None
) -> BoundSpecification:
    """Give each described candidate its source, or a reason to go on without it."""
    drafts = [item for item in spec.written if item.source is None and item.refused is None]
    finished, notes = {}, []
    for draft in drafts:
        item = _finish(spec, draft, controls, journal, approve)
        finished[draft.candidate_id] = item
        notes.append(_note(item, spec.generation.judge or (spec.llm.model if spec.llm else "")))
    refused = [f"{item.name}: {item.refused}" for item in finished.values() if item.refused]
    if refused and spec.assistance.mode == "required":
        raise ValueError("\n".join(refused))
    return _replaced(spec, finished, notes) if drafts else spec


def _finish(
    spec: BoundSpecification,
    draft: Written,
    controls: Controls,
    journal: Journal,
    approve: Approve | None,
) -> Written:
    def refused(why: str) -> Written:
        return draft.updated(refused=why)

    broker, backend, policy = controls.broker, controls.backend, spec.generation
    if broker is None or spec.llm is None:
        return refused("no language model is there to write it")
    if backend is None or backend.image is None:
        return refused("what a model writes runs only in a container, see `--image`")
    if approve is None and policy.approval == "person":
        return refused("nobody is there to approve it, see `--generation-approval checks`")
    named = {name: s for name, s in spec.steps.items() if draft.candidate_id in s.candidates}
    kinds = tuple(dict.fromkeys(kind for name in named for kind in received(spec, name)))
    if not kinds:
        return refused("it would receive no columns")
    domains = [step.candidates[draft.candidate_id] for step in named.values()]
    judge = broker
    if policy.judge is not None:
        judge = Broker.open(broker.llm.model_copy(update={"model": policy.judge}))
    ask = partial(broker.ask, journal=journal, stopped=controls.cancel.is_set)
    review = partial(judge.ask, journal=journal, stopped=controls.cancel.is_set)

    def tried(mode: Mode, item: Written) -> Success | Failure:
        values = {name: _some(d) for each in domains for name, d in each.items()}
        job = Job(mode=mode, written=(item,), values=values)
        return _executed(job, backend, spec.execution.max_fit_time, controls)

    item = write(
        draft.updated(accepts=kinds),
        broker.llm,
        ask,
        Reviewer(judge.llm, review),
        Bench(partial(tried, "look"), partial(tried, "check")),
        policy.repairs,
    )
    if item.source is None or policy.approval == "checks" or approve is None:
        return item
    return item.updated(reviewed=True) if approve(item) else refused("you refused it")


def _executed(job: Job, backend: Backend, seconds: float, controls: Controls) -> Success | Failure:
    with tempfile.TemporaryDirectory(prefix="ageml-") as folder:
        job.write(Path(folder))
        return backend.execute(Path(folder), seconds, controls.cancel)


def _some(domain: Domain) -> tuple[Value, ...]:
    return domain.values[:MAX_VALUES] if isinstance(domain, Choices) else (domain.low, domain.high)


def _note(item: Written, judge: str) -> Decision:
    path = f"written.{item.name}"
    if item.refused is not None:
        return Decision(path=path, answer="left out", reason=item.refused)
    by = "approved by you" if item.reviewed else "no person reviewed it"
    lines = len((item.source or "").splitlines())
    reason = f"{lines} lines that passed the tests and a review by {judge}; {by}"
    return Decision(path=path, answer="written", reason=reason, source="model")


def _replaced(
    spec: BoundSpecification, finished: Mapping[str, Written], notes: Iterable[Decision]
) -> BoundSpecification:
    """The specification with other names, since the name of a component holds its content."""
    text = spec.model_copy(update={"written": ()}).model_dump_json()
    for before, item in finished.items():
        text = text.replace(json.dumps(before), json.dumps(item.candidate_id))
    renamed = BoundSpecification.model_validate_json(text)
    written = tuple(finished.get(item.candidate_id, item) for item in spec.written)
    return renamed.model_copy(update={"written": written, "inferred": (*spec.inferred, *notes)})
