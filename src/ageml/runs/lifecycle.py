"""Creating, continuing and executing one run."""

import io
import platform
from collections.abc import Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import replace
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

from ageml.components import METRICS
from ageml.domain import (
    DataArtifact,
    DatasetSnapshot,
    Environment,
    Partition,
    Record,
    SelectionRecord,
)
from ageml.evaluation import partition, snapshot
from ageml.execution import Backend, LocalBackend, write_frame
from ageml.llm import LLM, Broker, Journal
from ageml.planning import PlanningReport, propose
from ageml.runs.coordinator import Coordinator, abandon_running
from ageml.runs.finalization import Finalizer
from ageml.runs.reports import Request, RunReport, read_run
from ageml.runs.session import UNTRUSTED, Controls, Session
from ageml.runs.store import SEARCHED, RunStore
from ageml.runs.trials import Identities
from ageml.search import Proposal, Search
from ageml.specification import BoundSpecification, Issue, SpecificationError, preflight

PACKAGES = ("age-ml", "numpy", "pandas", "scikit-learn", "scipy", "imbalanced-learn")


def plan(
    data: pd.DataFrame, spec: BoundSpecification, controls: Controls, journal: Journal
) -> PlanningReport:
    """Propose plans from the development rows, asking the run's model if it has one."""
    broker = paired(spec.llm, controls.broker)
    split = partition(data, spec.columns, spec.task, spec.evaluation)
    ask = None
    if broker is not None:
        ask = partial(broker.ask, journal=journal, stopped=controls.cancel.is_set)
    return propose(spec, data.iloc[list(split.development)], ask)


def start(
    data: pd.DataFrame, spec: BoundSpecification, runs_dir: Path, controls: Controls
) -> RunReport:
    """Plan, commit a new run and execute it."""
    if spec.seeds.repeats > 1:
        message = "a run is a single repeat; use ageml.api.repeat"
        raise SpecificationError([Issue(path="seeds.repeats", message=message)])
    preflight(spec, data)
    request = Request.of(spec)
    controls = admitted(request, controls)
    journal = Journal(spec.budget.llm_requests)
    planning = plan(data, spec, controls, journal)
    if not planning.plans:
        rules = ", ".join(planning.conflicting_rules) or "none"
        raise ValueError(f"no admissible plan ({planning.status}); conflicting rules: {rules}")
    _search(request, planning)  # reject unusable settings before any output
    records = {"specification": spec, "planning": planning}
    store = create(data, request, runs_dir, controls.backend, records)
    for exchange in journal.exchanges:
        store.add_exchange(exchange)
    return execute(store, controls)


def create(
    data: pd.DataFrame,
    request: Request,
    runs_dir: Path,
    backend: Backend | None,
    records: Mapping[str, Record] | None = None,
) -> RunStore:
    """Commit everything a resumed coordinator needs, before any trial exists."""
    split = partition(data, request.columns, request.task, request.evaluation)
    buffer = io.BytesIO()
    write_frame(data.reset_index(drop=True), buffer)
    inputs = {
        "request": request,
        "dataset": snapshot(data, request.columns),
        "partition": split,
        "environment": environment(request.execution.threads, backend),
    }
    return commit(runs_dir, buffer.getvalue(), {**inputs, **(records or {})})


def commit(runs_dir: Path, data: bytes, records: Mapping[str, Record]) -> RunStore:
    """Make a new store from its retained data and its first records."""
    store = RunStore.create(Path(runs_dir))
    store.commit({"data": DataArtifact(digest=store.put_artifact(data)), **records})
    return store


def proceed(directory: Path, controls: Controls) -> RunReport:
    """Continue a run in the environment it started in, unless nothing is left to do."""
    store = RunStore.open(Path(directory))
    with store.exclusive():
        report = read_run(store.directory)
    if report.settled if controls.finalize else report.state == "complete":
        return report
    recorded = store.load("environment", Environment)
    current = environment(recorded.threads, controls.backend)
    if current != recorded:
        message = f"the environment changed since the run started: {recorded} is now {current}"
        raise ValueError(message)
    return execute(store, controls)


def execute(store: RunStore, controls: Controls) -> RunReport:
    """Do what the store lacks: the rest of the search, then of the finalization."""
    request = store.load("request", Request)
    controls = admitted(request, controls)
    split = store.load("partition", Partition)
    identities = Identities.of(
        request,
        store.load("dataset", DatasetSnapshot),
        split,
        store.load("environment", Environment),
    )
    search = _search(request, store.find("planning", PlanningReport), store.proposals())
    backend = controls.backend or LocalBackend(request.execution.threads)
    session = Session.of(store, request, split, retained_data(store), backend, controls)
    with store.exclusive():
        abandon_running(store)
        # A frozen winner closes the search for good.
        if store.state()[0] not in SEARCHED and store.find("selection", SelectionRecord) is None:
            Coordinator(session, identities, search, controls.broker).run()
        report = read_run(store.directory)
        if controls.finalize and report.state in SEARCHED:
            Finalizer(session).run(report.configurations)
            report = read_run(store.directory)
        return report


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


def admitted(request: Request, controls: Controls) -> Controls:
    """Refuse unisolated LLM source, and settle on one broker for the endpoint of the run."""
    isolated = controls.backend is not None and controls.backend.image is not None
    if request.generation.source == "llm" and not isolated:
        raise ValueError(UNTRUSTED)
    return replace(controls, broker=paired(request.llm, controls.broker))


def paired(llm: LLM | None, broker: Broker | None) -> Broker | None:
    """The broker of the endpoint a run declares, which must not be another one."""
    if llm is None:
        return None
    if broker is not None and broker.llm != llm:
        raise ValueError("the broker was made for other LLM settings")
    return broker or Broker.open(llm)


def environment(threads: int, backend: Backend | None) -> Environment:
    return Environment(
        python=platform.python_version(),
        platform=platform.platform(),
        threads=threads,
        packages=tuple(_versions()),
        image=backend.image if backend else None,
    )


def _versions() -> Iterator[tuple[str, str]]:
    for name in PACKAGES:
        with suppress(PackageNotFoundError):  # extras may be absent
            yield name, version(name)


def retained_data(store: RunStore) -> pd.DataFrame:
    # The digest check makes this pickle one that AGE-ML wrote.
    content = store.get_artifact(store.load("data", DataArtifact).digest)
    data: pd.DataFrame = pd.read_pickle(io.BytesIO(content))
    return data
