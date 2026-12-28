"""Stable user operations. Each can start from saved intermediate records."""

import io
import platform
from importlib.metadata import version
from pathlib import Path
from threading import Event as Flag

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
)
from ageml.evaluation import partition, snapshot
from ageml.planning import PlanningReport, enumerate_plans, profile
from ageml.registry import METRICS
from ageml.reports import Request, RunReport, read_run
from ageml.runtime import Coordinator, Identities, Observer
from ageml.search import Proposal, grid
from ageml.specification import Specification, SpecificationError, data_defects, preflight
from ageml.store import RunStore

__all__ = ["RunReport", "export_run", "load_run", "plan", "read_csv", "resume", "run", "run_plan"]

PACKAGES = ("age-ml", "numpy", "pandas", "scikit-learn", "scipy")


def read_csv(path: Path, specification: Specification) -> pd.DataFrame:
    """Read a CSV file without letting it reinterpret declared categorical values."""
    return pd.read_csv(path, dtype=dict.fromkeys(specification.columns.categorical, "str"))


def plan(data: pd.DataFrame, specification: Specification) -> PlanningReport:
    """Enumerate admissible plans from facts about the development rows only."""
    preflight(specification, data)
    split = partition(
        data[specification.columns.target], specification.task, specification.evaluation
    )
    development = data.iloc[list(split.development)]
    return enumerate_plans(specification, profile(specification, development))


def run(
    data: pd.DataFrame,
    specification: Specification,
    *,
    runs_dir: Path,
    backend: Backend | None = None,
    observer: Observer | None = None,
    cancel: Flag | None = None,
) -> RunReport:
    """Plan a specification and evaluate the configurations its budget allows."""
    planning = plan(data, specification)
    if not planning.plans:
        rules = ", ".join(planning.conflicting_rules) or "none"
        raise ValueError(f"no admissible plan ({planning.status}); conflicting rules: {rules}")
    request = Request(
        task=specification.task,
        columns=specification.columns,
        evaluation=specification.evaluation,
        budget=specification.budget,
        seeds=specification.seeds,
        execution=specification.execution,
    )
    next(grid([planned.plan for planned in planning.plans]))  # reject ranges before any output
    store = _create(data, request, runs_dir, specification, planning)
    return _execute(store, backend, observer, cancel)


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
    """Evaluate one explicit configuration, without a specification or planning."""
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
    return _execute(_create(data, request, runs_dir, None, None), backend, None, None)


def resume(
    directory: Path,
    *,
    backend: Backend | None = None,
    observer: Observer | None = None,
    cancel: Flag | None = None,
) -> RunReport:
    """Continue a run from its directory, reusing every committed result."""
    store = RunStore.open(Path(directory))
    if store.state()[0] == "complete":
        with store.exclusive():
            return read_run(store.directory)
    recorded = store.load("environment", Environment)
    current = _environment(recorded.threads)
    if current != recorded:
        message = f"the environment changed since the run started: {recorded} is now {current}"
        raise ValueError(message)
    return _execute(store, backend, observer, cancel)


def load_run(directory: Path) -> RunReport:
    """Recover the committed evidence of a run using only its directory."""
    return read_run(Path(directory))


def export_run(directory: Path, file: Path) -> None:
    """Write a JSON report; failed and incomplete work keeps its status."""
    file.write_text(read_run(Path(directory)).model_dump_json(indent=2), encoding="utf-8")


def _environment(threads: int) -> Environment:
    return Environment(
        python=platform.python_version(),
        platform=platform.platform(),
        threads=threads,
        packages=tuple((name, version(name)) for name in PACKAGES),
    )


def _create(
    data: pd.DataFrame,
    request: Request,
    runs_dir: Path,
    specification: Specification | None,
    planning: PlanningReport | None,
) -> RunStore:
    """Commit everything a resumed coordinator needs, before any trial exists."""
    split = partition(data[request.columns.target], request.task, request.evaluation)
    dataset = snapshot(data, request.columns)
    buffer = io.BytesIO()
    data.reset_index(drop=True).to_pickle(buffer)
    store = RunStore.create(Path(runs_dir))
    content = store.put_artifact(buffer.getvalue())
    records = {
        "request": request,
        "dataset": dataset,
        "partition": split,
        "environment": _environment(request.execution.threads),
        "data": DataArtifact(digest=content),
        "specification": specification,
        "planning": planning,
    }
    store.commit({role: record for role, record in records.items() if record is not None})
    return store


def _execute(
    store: RunStore, backend: Backend | None, observer: Observer | None, cancel: Flag | None
) -> RunReport:
    request = store.load("request", Request)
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
    proposals = (
        grid([planned.plan for planned in planning.plans]) if planning else iter(request.explicit)
    )
    with store.exclusive():
        Coordinator(
            store,
            request,
            pd.read_pickle(io.BytesIO(content)),
            split,
            identities,
            backend or LocalBackend(request.execution.threads),
            observer,
            cancel or Flag(),
        ).run(proposals)
        return read_run(store.directory)
