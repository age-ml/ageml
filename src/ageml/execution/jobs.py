"""The contract between the coordinator and a worker: what a workspace holds."""

import pickle
from pathlib import Path
from typing import IO, Any, Literal

import pandas as pd
from pydantic import TypeAdapter

from ageml.domain import Binding, ColumnRoles, Outcome, Record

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
