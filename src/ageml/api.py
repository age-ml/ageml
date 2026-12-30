"""Stable user operations. Each can start from saved intermediate records."""

from pathlib import Path
from threading import Event as Flag

import pandas as pd

from ageml import defaults
from ageml.components import require_metric
from ageml.domain import Binding, ColumnRoles, EvaluationPlan, PipelinePlan
from ageml.execution import Backend
from ageml.llm import Broker, Journal
from ageml.pipelines import validate_bindings, validate_plan
from ageml.planning import PlanningReport
from ageml.runs import (
    SEARCHED,
    Controls,
    Observer,
    RepeatReport,
    Request,
    RevisionPreview,
    RunReport,
    RunStore,
    lifecycle,
    read_run,
    repeats,
    revisions,
    runs_folder,
    unedited,
)
from ageml.search import Proposal
from ageml.specification import Specification, SpecificationError, data_defects, preflight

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

RUNS_DIR = runs_folder(Path(defaults.HOME))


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
    return lifecycle.plan(data, specification, Controls(broker=broker), journal)


def run(
    data: pd.DataFrame,
    specification: Specification,
    *,
    runs_dir: Path = RUNS_DIR,
    backend: Backend | None = None,
    broker: Broker | None = None,
    observer: Observer | None = None,
    cancel: Flag | None = None,
    finalize: bool = True,
) -> RunReport:
    """Plan, search within budget and, unless told otherwise, finalize the winner."""
    controls = Controls(backend, broker, observer, cancel or Flag(), finalize)
    return lifecycle.start(data, specification, runs_dir, controls)


def repeat(
    data: pd.DataFrame,
    specification: Specification,
    *,
    runs_dir: Path = RUNS_DIR,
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
    controls = Controls(backend, broker, observer, cancel or Flag(), finalize)
    return repeats.start_repeats(data, specification, runs_dir, controls)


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
    controls = Controls(backend, broker, observer, cancel or Flag(), finalize)
    return repeats.proceed_repeats(directory, controls)


def load_repeats(directory: Path) -> RepeatReport:
    """Recover repeated runs from their common directory."""
    return repeats.read_repeats(directory)


def run_plan(
    data: pd.DataFrame,
    *,
    columns: ColumnRoles,
    plan: PipelinePlan,
    evaluation: EvaluationPlan,
    runs_dir: Path = RUNS_DIR,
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
    store = lifecycle.create(data, request, runs_dir, backend)
    return lifecycle.execute(store, Controls(backend, finalize=False))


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
    controls = Controls(backend, broker, observer, cancel or Flag(), finalize)
    return lifecycle.proceed(directory, controls)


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
    unedited(read_run(Path(directory)), plan).write(destination)


def preview_revision(
    directory: Path,
    *,
    edit: Path | None = None,
    metric: str | None = None,
    backend: Backend | None = None,
) -> RevisionPreview:
    """Say what `revise` would keep and run again, without creating or running anything."""
    return revisions.open_draft(directory, edit, metric, backend)[1].preview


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
    source, drafted, environment = revisions.open_draft(directory, edit, metric, backend)
    controls = Controls(backend, broker, observer, cancel or Flag(), finalize)
    controls = lifecycle.admitted(drafted.request, controls)
    return lifecycle.execute(revisions.derive(source, drafted, environment, runs_dir), controls)
