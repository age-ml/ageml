"""Stable user operations. Each can start from saved intermediate records."""

import io
import platform
from collections.abc import Iterator, Mapping, Sequence
from contextlib import suppress
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from threading import Event as Flag
from typing import cast
from uuid import uuid4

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
    Record,
    SelectionRecord,
)
from ageml.evaluation import partition, reference, snapshot
from ageml.finalization import Finalizer
from ageml.judgments import assess, resolve
from ageml.llm import LLM, Broker, Completion, Journal, LLMFailure, LLMRequest
from ageml.planning import PlanningReport, enumerate_plans, profile
from ageml.prioritization import advise
from ageml.registry import METRICS, require_metric
from ageml.reports import FILE_REPEATS, RepeatReport, Request, RunReport, read_run
from ageml.revisions import (
    FILE_BASE,
    FILE_PLAN,
    FILE_SOURCE,
    Draft,
    Edit,
    EditBase,
    RevisionPreview,
    current_revision,
    draft,
    known_plans,
)
from ageml.runtime import (
    UNTRUSTED,
    Coordinator,
    Event,
    EventKind,
    Identities,
    Observer,
    abandon_running,
    notify,
)
from ageml.search import Proposal, Search
from ageml.specification import (
    Issue,
    Specification,
    SpecificationError,
    data_defects,
    preflight,
)
from ageml.store import RunStore
from ageml.worker import write_frame

__all__ = [
    "RepeatReport",
    "RevisionPreview",
    "RunReport",
    "export_pipeline",
    "export_run",
    "finalize",
    "load_repeats",
    "load_run",
    "plan",
    "preview_revision",
    "read_csv",
    "repeat",
    "resume",
    "resume_repeats",
    "revise",
    "run",
    "run_plan",
]

SEARCHED = ("complete", "budget-exhausted")

PACKAGES = ("age-ml", "numpy", "pandas", "scikit-learn", "scipy", "imbalanced-learn")


def read_csv(path: Path, specification: Specification) -> pd.DataFrame:
    """Read a CSV file without letting it reinterpret declared categorical values."""
    return pd.read_csv(path, dtype=dict.fromkeys(specification.columns.categorical, "str"))


def plan(
    data: pd.DataFrame, specification: Specification, *, broker: Broker | None = None
) -> PlanningReport:
    """Enumerate admissible plans from facts about the development rows only.

    With `llm` settings, natural-language conditions are judged first, and with
    `search.prioritizer` the plans that follow a model's preferences are proposed first.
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

    def ask(request: LLMRequest) -> Completion | LLMFailure:
        return broker.ask(request, journal, cancel.is_set)

    judgments = assess(specification, facts, broker.llm, ask)
    advice = None
    if specification.search.prioritizer == "llm":
        advice = advise(specification, facts, broker.llm, ask)
    preferences = advice.answer.preferences if advice and advice.answer else ()
    report = enumerate_plans(resolve(specification, judgments), facts, preferences)
    return report.model_copy(update={"judgments": judgments, "advice": advice})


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
    if specification.seeds.repeats > 1:
        message = "a run is a single repeat; use ageml.api.repeat"
        raise SpecificationError([Issue(path="seeds.repeats", message=message)])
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


def repeat(
    data: pd.DataFrame,
    specification: Specification,
    *,
    runs_dir: Path,
    backend: Backend | None = None,
    broker: Broker | None = None,
    observer: Observer | None = None,
    cancel: Flag | None = None,
    finalize: bool = True,
) -> RepeatReport:
    """Run the experiment `seeds.repeats` times, one after another, each with its own seeds.

    Budgets apply to each repeat. The first keeps the specified seeds.
    """
    preflight(specification, data)
    directory = Path(runs_dir).resolve() / f"repeats-{uuid4().hex}"
    directory.mkdir(parents=True)
    (directory / FILE_REPEATS).write_text(specification.model_dump_json(indent=2), encoding="utf-8")
    return _repeat(directory, data, backend, broker, observer, cancel, finalize)


def resume_repeats(
    directory: Path,
    *,
    backend: Backend | None = None,
    broker: Broker | None = None,
    observer: Observer | None = None,
    cancel: Flag | None = None,
    finalize: bool = True,
) -> RepeatReport:
    """Continue the repeats that are unfinished and start those that are missing."""
    runs = load_repeats(directory).runs
    if not runs:
        raise ValueError(f"no repeat in {directory} has started; run the specification again")
    data = _retained_data(RunStore.open(runs[0].directory))
    return _repeat(Path(directory).resolve(), data, backend, broker, observer, cancel, finalize)


def load_repeats(directory: Path) -> RepeatReport:
    """Recover repeated runs from their common directory."""
    folder = Path(directory).resolve()
    expected = _repeated(folder).seeds.repeats
    # A run killed while it was being created holds no request, and is simply started again.
    stores = [RunStore.open(file.parent) for file in folder.glob("*/state.sqlite")]
    runs = [read_run(s.directory) for s in stores if s.find("request", Request) is not None]
    runs.sort(key=lambda report: report.request.evaluation.split_seed)
    return RepeatReport(directory=folder, expected=expected, runs=tuple(runs))


def _repeated(directory: Path) -> Specification:
    file = directory / FILE_REPEATS
    if not file.is_file():
        raise ValueError(f"{directory} does not hold repeated runs")
    return Specification.model_validate_json(file.read_text(encoding="utf-8"))


def _repeat(
    directory: Path,
    data: pd.DataFrame,
    backend: Backend | None,
    broker: Broker | None,
    observer: Observer | None,
    cancel: Flag | None,
    finalize: bool,
) -> RepeatReport:
    specification, cancel = _repeated(directory), cancel or Flag()
    started = {r.request.evaluation.split_seed: r.directory for r in load_repeats(directory).runs}
    for index in range(specification.seeds.repeats):
        if cancel.is_set():
            break
        single = _reseeded(specification, index)
        existing = started.get(single.evaluation.split_seed)
        if existing is not None:
            resume(
                existing,
                backend=backend,
                broker=broker,
                observer=observer,
                cancel=cancel,
                finalize=finalize,
            )
        else:
            run(
                data,
                single,
                runs_dir=directory,
                backend=backend,
                broker=broker,
                observer=observer,
                cancel=cancel,
                finalize=finalize,
            )
    return load_repeats(directory)


def _reseeded(specification: Specification, index: int) -> Specification:
    """Shift every seed, far enough that repeats share no estimator seed."""
    seeds, evaluation = specification.seeds, specification.evaluation
    shift = index * (max(seeds.estimator) + 1)
    changed = {
        "planning": seeds.planning + index,
        "search": seeds.search + index,
        "estimator": tuple(seed + shift for seed in seeds.estimator),
        "final": None if seeds.final is None else seeds.final + shift,
        "repeats": 1,
    }
    split = evaluation.model_copy(update={"split_seed": evaluation.split_seed + index})
    return specification.model_copy(
        update={"seeds": seeds.model_copy(update=changed), "evaluation": split}
    )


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
    require_metric(evaluation.metric, plan.task, [plan.nodes[-1].candidate_id])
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


def export_pipeline(directory: Path, destination: Path, plan: str | None = None) -> None:
    """Write one pipeline's source and plan to a new folder, for a person to edit.

    Without a plan's fingerprint, it is the pipeline of the best configuration.
    """
    report = read_run(Path(directory))
    if plan is None:
        if report.best is None:
            raise ValueError("the run has no best configuration; name a plan to export")
        plan = report.best.configuration.plan
    if (found := known_plans(report).get(plan)) is None:
        raise ValueError(f"run {report.run_id} has no plan {plan}")
    destination.mkdir(parents=True)
    contents = {
        FILE_SOURCE: current_revision(report, found).source,
        FILE_PLAN: found.model_dump_json(indent=2),
        FILE_BASE: EditBase(run_id=report.run_id, plan=plan).model_dump_json(indent=2),
    }
    for name, content in contents.items():
        (destination / name).write_text(content, encoding="utf-8")


def preview_revision(
    directory: Path,
    *,
    edit: Path | None = None,
    metric: str | None = None,
    backend: Backend | None = None,
) -> RevisionPreview:
    """Say what `revise` would keep and run again, without creating or running anything."""
    return _draft(directory, edit, metric, backend)[1].preview


def revise(
    directory: Path,
    *,
    edit: Path | None = None,
    metric: str | None = None,
    runs_dir: Path | None = None,
    backend: Backend | None = None,
    broker: Broker | None = None,
    observer: Observer | None = None,
    cancel: Flag | None = None,
    finalize: bool = True,
) -> RunReport:
    """Derive a run from an edited pipeline, another metric or both, reusing unaffected work.

    `edit` is a folder written by `export_pipeline`. The original run is never changed.
    """
    source, drafted, environment = _draft(directory, edit, metric, backend)
    broker = _admitted(drafted.request, backend, broker)
    records = {
        "request": drafted.request,
        "dataset": source.load("dataset", DatasetSnapshot),
        "partition": source.load("partition", Partition),
        "environment": environment,
        "lineage": drafted.lineage,
        "specification": drafted.specification,
        "planning": drafted.planning,
        **{f"generation/{g.plan}": g for g in drafted.generations},
    }
    content = source.get_artifact(source.load("data", DataArtifact).digest)
    store = _store(runs_dir or source.directory.parent, content, records)
    for exchange in source.exchanges():
        store.add_exchange(exchange)
    for proposal in drafted.proposals:
        store.add_proposal(proposal)
    for item in drafted.admissions:
        store.put_artifact(item.current.source.encode())
        uses = (item.plan, item.current.revision, item.current.verification)
        store.admit(item.configuration, item.trials, uses, item.attempts)
    return _execute(store, backend, observer, cancel, finalize, broker)


def _draft(
    directory: Path, edit: Path | None, metric: str | None, backend: Backend | None
) -> tuple[RunStore, Draft, Environment]:
    store = RunStore.open(Path(directory))
    with store.exclusive():
        report = read_run(store.directory)
        request = report.request
        target = reference(_retained_data(store), request.columns, request.task, report.partition)
    environment = _environment(report.environment.threads, backend)
    changes = Edit.read(edit) if edit is not None else None
    drafted = draft(report, target, environment, edit=changes, metric=metric)
    if not drafted.trusted and environment.image is None:
        raise ValueError(UNTRUSTED)
    return store, drafted, environment


def _retained_data(store: RunStore) -> pd.DataFrame:
    # The digest check makes this pickle one that AGE-ML wrote.
    content = store.get_artifact(store.load("data", DataArtifact).digest)
    data: pd.DataFrame = pd.read_pickle(io.BytesIO(content))
    return data


def _versions() -> Iterator[tuple[str, str]]:
    for name in PACKAGES:
        with suppress(PackageNotFoundError):  # extras may be absent
            yield name, version(name)


def _environment(threads: int, backend: Backend | None) -> Environment:
    return Environment(
        python=platform.python_version(),
        platform=platform.platform(),
        threads=threads,
        packages=tuple(_versions()),
        image=backend.image if backend else None,
    )


def _admitted(request: Request, backend: Backend | None, broker: Broker | None) -> Broker | None:
    """Refuse unisolated LLM source, and pair a run only with the endpoint it declares."""
    if request.generation.source == "llm" and (backend is None or backend.image is None):
        raise ValueError(UNTRUSTED)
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
    write_frame(data.reset_index(drop=True), buffer)
    records = {
        "request": request,
        "dataset": dataset,
        "partition": split,
        "environment": _environment(request.execution.threads, backend),
        "specification": specification,
        "planning": planning,
    }
    return _store(Path(runs_dir), buffer.getvalue(), records)


def _store(runs_dir: Path, data: bytes, records: Mapping[str, Record | None]) -> RunStore:
    store = RunStore.create(runs_dir)
    retained = {"data": DataArtifact(digest=store.put_artifact(data)), **records}
    store.commit({role: record for role, record in retained.items() if record is not None})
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
        shortlist=planning.shortlist if planning else (),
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
    identities = Identities.of(
        request,
        store.load("dataset", DatasetSnapshot),
        split,
        store.load("environment", Environment),
    )
    search = _search(request, planning, store.proposals())
    data = _retained_data(store)
    backend = backend or LocalBackend(request.execution.threads)
    cancel = cancel or Flag()

    def emit(kind: str) -> None:
        notify(observer, Event(kind=cast(EventKind, kind), directory=store.directory))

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
