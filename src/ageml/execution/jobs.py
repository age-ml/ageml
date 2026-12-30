"""The contract between the coordinator and a worker: what a workspace holds."""

import pickle
from pathlib import Path
from typing import IO, Any, Literal

import pandas as pd
from pydantic import Field, TypeAdapter

from ageml.components import Written
from ageml.domain import Binding, ColumnRoles, Named, Outcome, Record, Value

type Mode = Literal["evaluate", "refit", "predict", "look", "check"]

OUTCOME: TypeAdapter[Outcome] = TypeAdapter(Outcome)
FILE_OUTCOME = "outcome.json"
FILE_MODEL = "model.pkl"


class Job(Record):
    """`evaluate` fits and predicts, `refit` fits and saves, `predict` loads and predicts.

    `look` finds what the library of the one written component says, and `check` tries it.
    """

    mode: Mode = "evaluate"
    source: str = ""
    bindings: tuple[Binding, ...] = ()
    columns: ColumnRoles = Field(default_factory=ColumnRoles)
    probabilities: bool = False
    written: tuple[Written, ...] = ()  # which its source or model imports
    values: Named[tuple[Value, ...]] = Field(default_factory=dict, validate_default=True)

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
