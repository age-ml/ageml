"""One job in a fresh process: `python -I -m ageml.worker WORKSPACE`.

A workspace holds only what its mode needs: training rows and labels to fit, unlabeled rows
to predict, and a fitted model for the final test. Models are only ever loaded here.
"""

import pickle
import sys
from importlib import import_module
from pathlib import Path
from typing import IO, Any, Literal

import numpy as np
import pandas as pd
from pydantic import TypeAdapter

from ageml.domain import Binding, ColumnRoles, Failure, Outcome, Record, Success
from ageml.factory import BuildContext, Estimator
from ageml.registry import component

type Mode = Literal["evaluate", "refit", "predict"]

OUTCOME: TypeAdapter[Outcome] = TypeAdapter(Outcome)
FILE_OUTCOME = "outcome.json"
FILE_MODEL = "model.pkl"


class Job(Record):
    """`evaluate` fits and predicts, `refit` fits and saves, `predict` loads and predicts."""

    mode: Mode = "evaluate"
    source: str
    bindings: tuple[Binding, ...]
    columns: ColumnRoles
    probabilities: bool = False

    def write(
        self,
        workspace: Path,
        *,
        train: pd.DataFrame | None = None,
        labels: pd.Series | None = None,
        features: pd.DataFrame | None = None,
        model: bytes | None = None,
    ) -> None:
        """Stage the job; the index of `features` carries the row ids to report."""
        (workspace / "job.json").write_text(self.canonical_payload(), encoding="utf-8")
        for name, content in (("train", train), ("labels", labels), ("features", features)):
            if content is not None:
                with (workspace / f"{name}.pkl").open("wb") as stream:
                    write_frame(content, stream)
        if model is not None:
            (workspace / FILE_MODEL).write_bytes(model)


def write_frame(content: "pd.DataFrame | pd.Series[Any]", stream: IO[bytes]) -> None:
    """Pickle rows so that they load without pyarrow, which pandas uses for text if it can.

    MLflow installs pyarrow next to the coordinator, while a worker's image has none.
    """

    def plain(dtype: Any) -> Any:
        arrow = isinstance(dtype, pd.StringDtype) and dtype.storage == "pyarrow"
        return pd.StringDtype("python", na_value=dtype.na_value) if arrow else dtype

    if isinstance(content, pd.DataFrame):
        content = content.astype({name: plain(dtype) for name, dtype in content.dtypes.items()})
        content.columns = content.columns.astype(plain(content.columns.dtype))
    else:
        content = content.astype(plain(content.dtype))
    pickle.dump(content, stream)


def build(source: str, context: BuildContext) -> Estimator:
    """Execute factory source in this process and construct its unfitted estimator."""
    namespace: dict[str, Any] = {"__name__": "ageml_generated_pipeline"}
    exec(compile(source, "<ageml pipeline>", "exec"), namespace)
    estimator: Estimator = namespace["build_pipeline"](context)
    return estimator


def observe(estimator: Any, bindings: tuple[Binding, ...]) -> tuple[Binding, ...]:
    """Read bound values back from the unfitted estimator, rejecting any that differ."""
    if not bindings:
        return ()
    nodes: dict[str, Any] = {}

    def visit(composite: Any) -> None:
        for name, part, *_ in getattr(composite, "steps", None) or composite.transformers:
            nodes[name] = part
            if hasattr(part, "steps") or hasattr(part, "transformers"):
                visit(part)

    visit(estimator)
    for binding in bindings:
        key = binding.key
        declared = component(key.candidate_id)
        node: Any = nodes.get(key.node_id)
        if type(node) is not getattr(import_module(declared.module), declared.name):
            raise ValueError(f"{key.node_id} is {type(node).__name__}, not {declared.name}")
        value = node.get_params(deep=False)[key.name]
        if repr(value) != repr(binding.value):
            raise ValueError(f"{key} is {value!r}, not {binding.value!r}")
    return bindings


def execute(workspace: Path) -> Outcome:
    from sklearn.utils._param_validation import InvalidParameterError

    job = Job.model_validate_json((workspace / "job.json").read_text(encoding="utf-8"))
    observed: tuple[Binding, ...] = ()
    if job.mode != "predict":
        try:
            estimator = build(job.source, BuildContext(job.bindings, job.columns))
            observed = observe(estimator, job.bindings)
        except Exception as error:
            return _failure("code-defect", error)
    try:
        if job.mode == "predict":
            estimator = pickle.loads((workspace / FILE_MODEL).read_bytes())
        else:
            labels = workspace / "labels.pkl"  # absent for clustering
            estimator.fit(
                pd.read_pickle(workspace / "train.pkl"),
                pd.read_pickle(labels) if labels.exists() else None,
            )
        if job.mode == "refit":
            (workspace / FILE_MODEL).write_bytes(pickle.dumps(estimator))
            return Success(row_ids=(), labels=(), observed=observed)
        features = pd.read_pickle(workspace / "features.pkl")
        return _predict(estimator, features, job.probabilities, observed)
    except InvalidParameterError as error:
        return _failure("invalid-configuration", error)
    except Exception as error:
        return _failure("fitting-failure", error)


def _predict(
    estimator: Any, features: pd.DataFrame, probabilities: bool, observed: tuple[Binding, ...]
) -> Outcome:
    labels = np.asarray(estimator.predict(features)).tolist()
    content: dict[str, Any] = {
        "row_ids": tuple(features.index.tolist()),
        "labels": tuple(labels),
        "observed": observed,
    }
    if probabilities:
        content["classes"] = tuple(np.asarray(estimator.classes_).tolist())
        matrix = np.asarray(estimator.predict_proba(features), dtype=float)
        content["probabilities"] = tuple(tuple(row) for row in matrix.tolist())
    try:
        return Success.model_validate(content)
    except ValueError as error:
        return _failure("invalid-output", error)


def _failure(kind: Any, error: Exception) -> Failure:
    return Failure(kind=kind, message=f"{type(error).__name__}: {error}")


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    # Written in place: a container may only write this one file, not its directory.
    (directory / FILE_OUTCOME).write_bytes(OUTCOME.dump_json(execute(directory)))
