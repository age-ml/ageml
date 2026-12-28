"""One job in a fresh process: `python -I -m ageml.worker WORKSPACE`.

A workspace holds only what its mode needs: training rows and labels to fit, unlabeled rows
to predict, and a fitted model for the final test. Models are only ever loaded here.
"""

import pickle
import sys
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import TypeAdapter

from ageml.domain import Binding, ColumnRoles, Failure, Outcome, Record, Success
from ageml.factory import BuildContext, Estimator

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
                content.to_pickle(workspace / f"{name}.pkl")
        if model is not None:
            (workspace / FILE_MODEL).write_bytes(model)


def build(source: str, context: BuildContext) -> Estimator:
    """Execute factory source in this process and construct its unfitted estimator."""
    namespace: dict[str, Any] = {"__name__": "ageml_generated_pipeline"}
    exec(compile(source, "<ageml pipeline>", "exec"), namespace)
    estimator: Estimator = namespace["build_pipeline"](context)
    return estimator


def execute(workspace: Path) -> Outcome:
    from sklearn.utils._param_validation import InvalidParameterError

    job = Job.model_validate_json((workspace / "job.json").read_text(encoding="utf-8"))
    if job.mode != "predict":
        try:
            estimator = build(job.source, BuildContext(job.bindings, job.columns))
        except Exception as error:
            return _failure("code-defect", error)
    try:
        if job.mode == "predict":
            estimator = pickle.loads((workspace / FILE_MODEL).read_bytes())
        else:
            estimator.fit(
                pd.read_pickle(workspace / "train.pkl"), pd.read_pickle(workspace / "labels.pkl")
            )
        if job.mode == "refit":
            (workspace / FILE_MODEL).write_bytes(pickle.dumps(estimator))
            return Success(row_ids=(), labels=())
        return _predict(estimator, pd.read_pickle(workspace / "features.pkl"), job.probabilities)
    except InvalidParameterError as error:
        return _failure("invalid-configuration", error)
    except Exception as error:
        return _failure("fitting-failure", error)


def _predict(estimator: Any, features: pd.DataFrame, probabilities: bool) -> Outcome:
    labels = np.asarray(estimator.predict(features)).tolist()
    content: dict[str, Any] = {"row_ids": tuple(features.index.tolist()), "labels": tuple(labels)}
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
    staged = directory / f"{FILE_OUTCOME}.partial"
    staged.write_bytes(OUTCOME.dump_json(execute(directory)))
    staged.replace(directory / FILE_OUTCOME)
