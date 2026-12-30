"""New rows, predicted by the final model of a run."""

import tempfile
from pathlib import Path
from threading import Event as Flag

import pandas as pd

from ageml.components import component
from ageml.domain import (
    Environment,
    Failure,
    FinalModel,
    PipelinePlan,
    SelectionRecord,
)
from ageml.execution import Backend, Job, LocalBackend
from ageml.runs.lifecycle import environment, recorded_libraries, retained_data
from ageml.runs.reports import FILE_REPEATS, Request
from ageml.runs.store import RunStore
from ageml.specification import (
    Issue,
    SpecificationError,
    as_features,
    day_first_by_name,
    is_numeric,
)

PREDICTION = "prediction"


def predict(directory: Path, data: pd.DataFrame, backend: Backend | None) -> pd.DataFrame:
    """One row per row of `data`: the prediction and, if the model has them, probabilities."""
    if (directory / FILE_REPEATS).is_file():
        raise ValueError(f"{directory} holds repeated runs, each with its own model; name one")
    store = RunStore.open(directory)
    request = store.load("request", Request)
    model = store.find("final-model", FinalModel)
    if model is None or model.artifact is None:
        why = f"it failed: {model.failure.message}" if model and model.failure else "not trained"
        raise ValueError(f"{directory} has no final model ({why}); see `ageml finalize`")
    _require_environment(store.load("environment", Environment), backend)
    columns = request.columns
    issues = [
        Issue(path=f"columns.{name}", message=message)
        for name in columns.features
        for message in _defects(data, name, numeric=name in columns.numeric)
    ]
    if issues:
        raise SpecificationError(issues)
    probabilities = request.task == "classification" and _probabilistic(store)
    job = Job(
        mode="predict",
        columns=columns,
        probabilities=probabilities,
        written=request.written,
    )
    # As in training, since a few new rows may not tell the day from the month.
    order = day_first_by_name(retained_data(store), columns) if columns.datetime else {}
    try:
        rows = as_features(data.reset_index(drop=True), columns, order)
    except ValueError as error:
        raise ValueError(f"a date column cannot be read: {error}") from error
    rows = rows.astype(dict.fromkeys(columns.numeric, float))  # even a column without values
    with tempfile.TemporaryDirectory(prefix="ageml-") as folder:
        workspace = Path(folder)
        job.write(workspace, features=rows, model=store.get_artifact(model.artifact))
        backend = backend or LocalBackend(request.execution.threads)
        outcome = backend.execute(workspace, request.execution.max_fit_time, Flag())
    if isinstance(outcome, Failure):
        raise ValueError(f"the model cannot predict these rows ({outcome.kind}): {outcome.message}")
    if outcome.row_ids != tuple(rows.index) or len(outcome.labels) != len(rows):
        raise ValueError("the model did not predict every row once")
    answer = pd.DataFrame({PREDICTION: list(outcome.labels)}, index=data.index)
    if outcome.probabilities is not None:
        names = [f"probability of {label}" for label in outcome.classes]
        answer[names] = pd.DataFrame(outcome.probabilities, data.index, names)
    return answer


def _defects(data: pd.DataFrame, name: str, *, numeric: bool) -> list[str]:
    if (count := list(data.columns).count(name)) != 1:
        return [f"the model needs this column once, and the data has it {count} times"]
    if numeric and not is_numeric(data[name]) and data[name].notna().any():
        return ["it had numbers in training, and now it has something else"]
    return []


def _probabilistic(store: RunStore) -> bool:
    winner = store.load("selection", SelectionRecord).winner
    chosen = next(c for c in store.configurations() if c.fingerprint == winner)
    plan = store.get_object(chosen.plan, PipelinePlan)
    return component(plan.nodes[-1].candidate_id).probabilities


def _require_environment(recorded: Environment, backend: Backend | None) -> None:
    """Models are pickles: they need the libraries, and the isolation, they were trained with."""
    current = environment(recorded.threads, backend, recorded_libraries(recorded))
    if recorded.image != current.image:
        there = f"image {recorded.image}" if recorded.image else "no image"
        raise ValueError(f"the model was trained in {there}; predict with the same, see `--image`")
    if recorded.image is None:
        before = {"python": recorded.python, **dict(recorded.packages)}
        now = {"python": current.python, **dict(current.packages)}
        changed = [f"{n} {v} is now {now.get(n)}" for n, v in before.items() if v != now.get(n)]
        if changed:
            raise ValueError(f"the model was trained with other versions: {', '.join(changed)}")
