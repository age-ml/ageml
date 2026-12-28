"""One fold in a fresh process: `python -I -m ageml.worker WORKSPACE`.

The workspace holds only the training rows, their labels and unlabeled rows to predict.
"""

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import TypeAdapter

from ageml.domain import Binding, ColumnRoles, Failure, Outcome, Record, Success
from ageml.factory import BuildContext, Estimator

OUTCOME: TypeAdapter[Outcome] = TypeAdapter(Outcome)
FILE_OUTCOME = "outcome.json"


class Job(Record):
    source: str
    bindings: tuple[Binding, ...]
    columns: ColumnRoles

    def write(
        self, workspace: Path, train: pd.DataFrame, labels: pd.Series, features: pd.DataFrame
    ) -> None:
        """Stage the job; the index of `features` carries the row ids to report."""
        (workspace / "job.json").write_text(self.canonical_payload(), encoding="utf-8")
        train.to_pickle(workspace / "train.pkl")
        labels.to_pickle(workspace / "labels.pkl")
        features.to_pickle(workspace / "features.pkl")


def build(source: str, context: BuildContext) -> Estimator:
    """Execute factory source in this process and construct its unfitted estimator."""
    namespace: dict[str, Any] = {"__name__": "ageml_generated_pipeline"}
    exec(compile(source, "<ageml pipeline>", "exec"), namespace)
    estimator: Estimator = namespace["build_pipeline"](context)
    return estimator


def execute(workspace: Path) -> Outcome:
    from sklearn.utils._param_validation import InvalidParameterError

    job = Job.model_validate_json((workspace / "job.json").read_text(encoding="utf-8"))
    features: pd.DataFrame = pd.read_pickle(workspace / "features.pkl")
    try:
        estimator = build(job.source, BuildContext(job.bindings, job.columns))
    except Exception as error:
        return _failure("code-defect", error)
    try:
        estimator.fit(
            pd.read_pickle(workspace / "train.pkl"), pd.read_pickle(workspace / "labels.pkl")
        )
        labels = np.asarray(estimator.predict(features)).tolist()
    except InvalidParameterError as error:
        return _failure("invalid-configuration", error)
    except Exception as error:
        return _failure("fitting-failure", error)
    try:
        return Success(row_ids=tuple(features.index.tolist()), labels=tuple(labels))
    except ValueError as error:
        return _failure("invalid-output", error)


def _failure(kind: Any, error: Exception) -> Failure:
    return Failure(kind=kind, message=f"{type(error).__name__}: {error}")


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    staged = directory / f"{FILE_OUTCOME}.partial"
    staged.write_bytes(OUTCOME.dump_json(execute(directory)))
    staged.replace(directory / FILE_OUTCOME)
