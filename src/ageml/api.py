"""Stable user operations. Each can start from saved intermediate records."""

from functools import partial
from pathlib import Path
from threading import Event as Flag

import pandas as pd

from ageml import defaults
from ageml.assistance import consult
from ageml.components import require_metric
from ageml.domain import Binding, ColumnRoles, EvaluationPlan, PipelinePlan
from ageml.execution import Backend
from ageml.llm import Broker, Journal
from ageml.pipelines import validate_bindings, validate_plan
from ageml.planning import PlanningReport
from ageml.runs import (
    SEARCHED,
    Approve,
    Controls,
    Observer,
    RepeatReport,
    Request,
    RevisionPreview,
    RunReport,
    RunStore,
    author,
    lifecycle,
    prediction,
    read_run,
    repeats,
    revisions,
    runs_folder,
    unedited,
)
from ageml.sampling import UNKNOWN, Sample, read, require_memory, sample_csv
from ageml.search import Proposal
from ageml.specification import (
    BoundSpecification,
    Decider,
    Decision,
    Inputs,
    Specification,
    SpecificationError,
    data_defects,
    infer,
    preflight,
)

__all__ = [
    "RepeatReport",
    "RevisionPreview",
    "RunReport",
    "assist",
    "export_pipeline",
    "export_run",
    "finalize",
    "inspect",
    "load_repeats",
    "load_run",
    "plan",
    "predict",
    "predict_csv",
    "preview_revision",
    "read_csv",
    "repeat",
    "resume",
    "resume_repeats",
    "revise",
    "run",
    "run_plan",
    "sample_csv",
]

PREDICTED_ROWS = 100_000  # at a time, so that a file need not fit in memory
RUNS_DIR = runs_folder(Path(defaults.HOME))


def read_csv(source: Path | Sample, columns: ColumnRoles | None = None) -> pd.DataFrame:
    """Read a CSV file, keeping declared categories, and codes such as 007, as the text they are.

    A lone question mark is a missing value, as an empty cell is. A file that would not fit in
    memory is refused: give a sample of it, made by `sample_csv`.
    """
    columns = columns or ColumnRoles()
    if not isinstance(source, Sample):
        require_memory(Path(source))
    # shortcut: the file is read twice, sample the first time if large files make it slow
    text = read(source, dtype="str")
    coded = [
        name
        for name in text.columns
        if name not in columns.numeric and text[name].str.fullmatch(r"0\d+", na=False).any()
    ]
    textual = {*columns.features, *coded} - {*columns.numeric}
    kept = dict.fromkeys(sorted(textual & {*text.columns}), "str")
    return read(source, dtype=kept, low_memory=False)


def inspect(
    data: pd.DataFrame,
    specification: Specification,
    inputs: Inputs | None = None,
    *,
    decide: Decider | None = None,
    strict: bool = False,
    broker: Broker | None = None,
    backend: Backend | None = None,
    approve: Approve | None = None,
) -> BoundSpecification:
    """Complete a specification for a dataset, inferring what `inputs` leaves out.

    If the language model of the specification can be reached, it first looks at the names and
    counts of the columns, never at values. If it cannot, the result says so and has no model.

    `decide` receives every question in doubt at once and returns the answers it has, by path.
    Without an answer the best guess is taken, or refused if `strict`. `plan`, `run` and `repeat`
    guess; pass them the result of this function to do otherwise.

    Candidates that are only described are written by the model and tried in `backend`, which must
    be a container. `approve` receives each one that passed, and says whether to use it.
    """
    if isinstance(specification, BoundSpecification):
        if inputs is not None:
            raise ValueError("this specification already has the inputs of a dataset")
        return specification
    reached, reason = lifecycle.reach(specification, broker)
    controls, journal = Controls(backend, reached), Journal(specification.budget.llm_requests)
    if reached is None:
        off = specification.model_copy(update={"llm": None})
        bound = author(infer(off, data, inputs, decide, strict=strict), controls, journal)
        if reason is None:
            return bound
        note = Decision(path="assistance", answer="off", reason=reason)
        return bound.model_copy(update={"inferred": (*bound.inferred, note)})
    ask = partial(reached.ask, journal=journal)
    policy = specification.assistance
    look = partial(consult, llm=reached.llm, ask=ask)
    wanted = policy.columns or policy.values == "public"
    bound = infer(
        specification, data, inputs, decide, strict=strict, consult=look if wanted else None
    )
    bound = author(bound, controls, journal, approve)
    return bound.model_copy(update={"exchanges": tuple(journal.exchanges)})


def assist(
    data: pd.DataFrame,
    specification: Specification,
    inputs: Inputs | None = None,
    *,
    broker: Broker | None = None,
    backend: Backend | None = None,
) -> BoundSpecification:
    """Complete a specification with all that its model says from facts about development rows.

    These are the orders of categories, the values to try and the meaning of rules in words.
    Values are described only for columns that raise no privacy concern. `plan` and `run` do this
    by themselves; use it to see or save the result, which then needs no model.
    """
    spec = inspect(data, specification, inputs, broker=broker, backend=backend)
    preflight(spec, data)
    journal = Journal(spec.budget.llm_requests, spec.exchanges)
    spec = lifecycle.assist(data, spec, Controls(broker=broker), journal)
    return spec.model_copy(update={"exchanges": tuple(journal.exchanges)})


def plan(
    data: pd.DataFrame,
    specification: Specification,
    inputs: Inputs | None = None,
    *,
    broker: Broker | None = None,
    backend: Backend | None = None,
) -> PlanningReport:
    """Enumerate admissible plans from facts about the development rows only.

    If a language model can be reached, it is first asked as `assist` does and, unless
    `search.prioritizer` says otherwise, the plans it prefers are proposed first.
    """
    spec = assist(data, specification, inputs, broker=broker, backend=backend)
    journal = Journal(spec.budget.llm_requests, spec.exchanges)
    return lifecycle.plan(data, spec, Controls(broker=broker), journal)


def run(
    data: pd.DataFrame,
    specification: Specification,
    inputs: Inputs | None = None,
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
    spec = inspect(data, specification, inputs, broker=broker, backend=backend)
    return lifecycle.start(data, spec, runs_dir, controls)


def repeat(
    data: pd.DataFrame,
    specification: Specification,
    inputs: Inputs | None = None,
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
    spec = inspect(data, specification, inputs, broker=broker, backend=backend)
    preflight(spec, data)
    controls = Controls(backend, broker, observer, cancel or Flag(), finalize)
    return repeats.start_repeats(data, spec, runs_dir, controls)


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


def predict(directory: Path, data: pd.DataFrame, *, backend: Backend | None = None) -> pd.DataFrame:
    """Predict new rows with the final model of a run, which is the one that was tested.

    The answer has the index of `data`, a `prediction` and, if the model provides them, one
    `probability of CLASS` for each class. A run that used an image needs the same one here.
    """
    return prediction.predict(Path(directory), data, backend)


def predict_csv(
    directory: Path,
    file: Path,
    destination: Path,
    *,
    keep: tuple[str, ...] = (),
    backend: Backend | None = None,
    rows: int = PREDICTED_ROWS,
) -> int:
    """Predict a CSV file of any size into a new one, and return its number of rows.

    Rows keep their order. `keep` copies columns, such as an identifier, before the predictions.
    """
    file, destination = Path(file), Path(destination)
    if destination.exists():
        raise ValueError(f"{destination} already exists; name a new file")
    columns = RunStore.open(Path(directory)).load("request", Request).columns
    present = pd.read_csv(file, nrows=0).columns
    if missing := [name for name in keep if name not in present]:
        raise ValueError(f"{file} has no column {', '.join(missing)}")
    wanted = {*columns.features, *keep}
    texts = dict.fromkeys(wanted - set(columns.numeric), "str")
    partial = destination.with_name(f".{destination.name}.partial")
    done = 0
    try:
        with (
            pd.read_csv(
                file,
                usecols=lambda name: name in wanted,
                dtype=texts,
                na_values=UNKNOWN,
                chunksize=rows,
            ) as chunks,
            partial.open("w", encoding="utf-8", newline="") as stream,
        ):
            for chunk in chunks:
                answer = predict(directory, chunk, backend=backend)
                if clash := set(keep) & set(answer.columns):
                    raise ValueError(f"cannot keep {', '.join(clash)}: a prediction has that name")
                joined = pd.concat([chunk[list(keep)], answer], axis=1)
                joined.to_csv(stream, index=False, header=done == 0)
                done += len(chunk)
        partial.rename(destination)
    finally:
        partial.unlink(missing_ok=True)
    return done


def export_run(directory: Path, file: Path) -> None:
    """Write a JSON report; failed and incomplete work keeps its status."""
    file.write_text(read_run(Path(directory)).model_dump_json(indent=2), encoding="utf-8")


def export_pipeline(directory: Path, destination: Path, plan: str | None = None) -> None:
    """Write one pipeline's source and plan to a new folder, for a person to edit.

    Without a plan's fingerprint, it is the pipeline of the best configuration.
    """
    report = read_run(Path(directory))
    edit = unedited(report, plan)
    edit.write(destination)
    for item in report.request.written:
        if item.source is not None and item.module in edit.source:
            file = destination.joinpath(*item.module.split(".")).with_suffix(".py")
            file.parent.mkdir(exist_ok=True)
            file.write_text(item.source, encoding="utf-8", newline="\n")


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
