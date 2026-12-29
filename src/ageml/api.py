"""Stable user operations. Each can start from saved intermediate records."""

import io
import platform
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from threading import Event as Flag
from typing import cast

import pandas as pd

from ageml.backends import Backend, LocalBackend
from ageml.compilation import validate_bindings, validate_plan
from ageml.domain import (
    Binding,
    ColumnRoles,
    DataArtifact,
    DatasetSnapshot,
    Environment,
    EvaluationPlan,
    Partition,
    PipelinePlan,
    SelectionRecord,
)
from ageml.evaluation import partition, snapshot
from ageml.finalization import Finalizer
from ageml.judgments import assess, resolve
from ageml.llm import LLM, Broker, Journal
from ageml.planning import PlanningReport, enumerate_plans, profile
from ageml.registry import METRICS
from ageml.reports import Request, RunReport, read_run
from ageml.runtime import (
    Coordinator,
    Event,
    EventKind,
    Identities,
    Observer,
    abandon_running,
    notify,
)
from ageml.search import Proposal, Search
from ageml.specification import Specification, SpecificationError, data_defects, preflight
from ageml.store import RunStore

__all__ = [
    "RunReport",
    "export_run",
    "finalize",
    "load_run",
    "plan",
    "read_csv",
    "resume",
    "run",
    "run_plan",
]

SEARCHED = ("complete", "budget-exhausted")

PACKAGES = ("age-ml", "numpy", "pandas", "scikit-learn", "scipy")


def read_csv(path: Path, specification: Specification) -> pd.DataFrame:
    """Read a CSV file without letting it reinterpret declared categorical values."""
    return pd.read_csv(path, dtype=dict.fromkeys(specification.columns.categorical, "str"))


def plan(
    data: pd.DataFrame, specification: Specification, *, broker: Broker | None = None
) -> PlanningReport:
    """Enumerate admissible plans from facts about the development rows only.

    With `llm` settings, natural-language conditions are judged first.
    """
    preflight(specification, data)
    journal = Journal(specification.budget.llm_requests)
    return _plan(data, specification, _paired(specification.llm, broker), journal, Flag())


def _plan(
    data: pd.DataFrame,
    specification: Specification,
    broker: Broker | None,
    journal: Journal,
    cancel: Flag,
) -> PlanningReport:
    split = partition(data, specification.columns, specification.task, specification.evaluation)
    development = data.iloc[list(split.development)]
    facts = profile(specification, development)
    if broker is None:
        return enumerate_plans(specification, facts)
    judgments = assess(
        specification,
        facts,
        broker.llm,
        lambda request: broker.ask(request, journal, cancel.is_set),
    )
    report = enumerate_plans(resolve(specification, judgments), facts)
    return report.model_copy(update={"judgments": judgments})


def run(
    data: pd.DataFrame,
    specification: Specification,
    *,
    runs_dir: Path,
    backend: Backend | None = None,
    broker: Broker | None = None,
    observer: Observer | None = None,
    cancel: Flag | None = None,
    finalize: bool = True,
) -> RunReport:
    """Plan, search within budget and, unless told otherwise, finalize the winner."""
    preflight(specification, data)
    request = Request(
        task=specification.task,
        columns=specification.columns,
        evaluation=specification.evaluation,
        budget=specification.budget,
        seeds=specification.seeds,
        search=specification.search,
        execution=specification.execution,
        generation=specification.generation,
        llm=specification.llm,
    )
    broker = _admitted(request, backend, broker)
    journal = Journal(specification.budget.llm_requests)
    planning = _plan(data, specification, broker, journal, cancel or Flag())
    if not planning.plans:
        rules = ", ".join(planning.conflicting_rules) or "none"
        raise ValueError(f"no admissible plan ({planning.status}); conflicting rules: {rules}")
    _search(request, planning)  # reject unusable settings before any output
    store = _create(data, request, runs_dir, specification, planning, backend)
    for exchange in journal.exchanges:
        store.add_exchange(exchange)
    return _execute(store, backend, observer, cancel, finalize, broker)


def run_plan(
    data: pd.DataFrame,
    *,
    columns: ColumnRoles,
    plan: PipelinePlan,
    evaluation: EvaluationPlan,
    runs_dir: Path,
    bindings: tuple[Binding, ...] = (),
    estimator_seed: int = 0,
    backend: Backend | None = None,
) -> RunReport:
    """Evaluate one explicit configuration on validation data, without a specification."""
    validate_plan(plan)
    validate_bindings(plan, bindings)
    metric = METRICS.get(evaluation.metric)
    if metric is None or metric.task != plan.task:
        raise ValueError(f"{evaluation.metric!r} is not a {plan.task} metric")
    if issues := list(data_defects(plan.task, columns, data)):
        raise SpecificationError(issues)
    request = Request.model_validate(
        {
            "task": plan.task,
            "columns": columns,
            "evaluation": evaluation,
            "seeds": {"estimator": (estimator_seed,)},
            "explicit": (Proposal(plan=plan, bindings=bindings),),
        }
    )
    return _execute(
        _create(data, request, runs_dir, None, None, backend), backend, None, None, False
    )


def resume(
    directory: Path,
    *,
    backend: Backend | None = None,
    broker: Broker | None = None,
    observer: Observer | None = None,
    cancel: Flag | None = None,
    finalize: bool = True,
) -> RunReport:
    """Continue a run from its directory, reusing every committed result."""
    store = RunStore.open(Path(directory))
    with store.exclusive():
        report = read_run(store.directory)
    if report.settled if finalize else report.state == "complete":
        return report
    recorded = store.load("environment", Environment)
    current = _environment(recorded.threads, backend)
    if current != recorded:
        message = f"the environment changed since the run started: {recorded} is now {current}"
        raise ValueError(message)
    return _execute(store, backend, observer, cancel, finalize, broker)


def finalize(
    directory: Path,
    *,
    backend: Backend | None = None,
    broker: Broker | None = None,
    observer: Observer | None = None,
) -> RunReport:
    """Freeze, refit and test the winner of a finished search. The test opens only once."""
    state = RunStore.open(Path(directory)).state()[0]
    if state not in SEARCHED:
        raise ValueError(f"the search is {state}; resume it before finalizing")
    return resume(directory, backend=backend, broker=broker, observer=observer)


def load_run(directory: Path) -> RunReport:
    """Recover the committed evidence of a run using only its directory."""
    return read_run(Path(directory))


def export_run(directory: Path, file: Path) -> None:
    """Write a JSON report; failed and incomplete work keeps its status."""
    file.write_text(read_run(Path(directory)).model_dump_json(indent=2), encoding="utf-8")


def _environment(threads: int, backend: Backend | None) -> Environment:
    return Environment(
        python=platform.python_version(),
        platform=platform.platform(),
        threads=threads,
        packages=tuple((name, version(name)) for name in PACKAGES),
        image=backend.image if backend else None,
    )


def _admitted(request: Request, backend: Backend | None, broker: Broker | None) -> Broker | None:
    """Refuse unisolated LLM source, and pair a run only with the endpoint it declares."""
    if request.generation.source == "llm" and (backend is None or backend.image is None):
        raise ValueError("source written by an LLM runs only in a container; pass a backend")
    return _paired(request.llm, broker)


def _paired(llm: LLM | None, broker: Broker | None) -> Broker | None:
    if llm is None:
        return None
    if broker is not None and broker.llm != llm:
        raise ValueError("the broker was made for other LLM settings")
    return broker or Broker.open(llm)


def _create(
    data: pd.DataFrame,
    request: Request,
    runs_dir: Path,
    specification: Specification | None,
    planning: PlanningReport | None,
    backend: Backend | None,
) -> RunStore:
    """Commit everything a resumed coordinator needs, before any trial exists."""
    split = partition(data, request.columns, request.task, request.evaluation)
    dataset = snapshot(data, request.columns)
    buffer = io.BytesIO()
    data.reset_index(drop=True).to_pickle(buffer)
    store = RunStore.create(Path(runs_dir))
    content = store.put_artifact(buffer.getvalue())
    records = {
        "request": request,
        "dataset": dataset,
        "partition": split,
        "environment": _environment(request.execution.threads, backend),
        "data": DataArtifact(digest=content),
        "specification": specification,
        "planning": planning,
    }
    store.commit({role: record for role, record in records.items() if record is not None})
    return store


def _search(
    request: Request, planning: PlanningReport | None, recorded: Sequence[Proposal] = ()
) -> Search:
    """Continue from recorded proposals; an explicit request has nothing else to propose."""
    return Search(
        [planned.plan for planned in planning.plans] if planning else (),
        request.search,
        request.seeds.search,
        greater_is_better=METRICS[request.evaluation.metric].greater_is_better,
        recorded=request.explicit or recorded,
    )


def _execute(
    store: RunStore,
    backend: Backend | None,
    observer: Observer | None,
    cancel: Flag | None,
    finalize: bool,
    broker: Broker | None = None,
) -> RunReport:
    request = store.load("request", Request)
    broker = _admitted(request, backend, broker)
    planning = store.find("planning", PlanningReport)
    split = store.load("partition", Partition)
    # The digest check makes this pickle one that this run wrote.
    content = store.get_artifact(store.load("data", DataArtifact).digest)
    identities = Identities(
        dataset=store.load("dataset", DatasetSnapshot).fingerprint,
        evaluation=request.evaluation.fingerprint,
        partition=split.fingerprint,
        environment=store.load("environment", Environment).fingerprint,
    )
    search = _search(request, planning, store.proposals())
    data = pd.read_pickle(io.BytesIO(content))
    backend = backend or LocalBackend(request.execution.threads)
    cancel = cancel or Flag()

    def emit(kind: str) -> None:
        notify(observer, Event(kind=cast(EventKind, kind), run_id=store.run_id))

    with store.exclusive():
        abandon_running(store)
        # A frozen winner closes the search for good.
        if store.state()[0] not in SEARCHED and store.find("selection", SelectionRecord) is None:
            Coordinator(
                store, request, data, split, identities, backend, observer, cancel, search, broker
            ).run()
        report = read_run(store.directory)
        if finalize and report.state in SEARCHED:
            Finalizer(store, request, data, split, backend, cancel, emit).run(report.configurations)
            report = read_run(store.directory)
        return report
