"""What one execution of a run works with, whether it searches or finalizes."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from threading import Event as Flag

import pandas as pd

from ageml.components import METRICS
from ageml.domain import (
    Binding,
    ColumnRoles,
    Failure,
    FoldResult,
    Outcome,
    Partition,
    ScoreRole,
    Success,
)
from ageml.evaluation import Reference, judge_output, reference
from ageml.execution import Backend, Job, Mode
from ageml.llm import Broker
from ageml.runs.events import Event, EventKind, Observer, notify
from ageml.runs.reports import Request
from ageml.runs.store import RunStore

UNTRUSTED = "source that no one reviewed runs only in a container; pass a backend or image"


@dataclass(frozen=True)
class Controls:
    """How one call executes a run. Of all this, a run records only the backend's image."""

    backend: Backend | None = None
    broker: Broker | None = None
    observer: Observer | None = None
    cancel: Flag = field(default_factory=Flag)
    finalize: bool = True


@dataclass(frozen=True)
class Session:
    """The committed inputs of a run, and the means of this execution."""

    store: RunStore
    request: Request
    partition: Partition
    features: pd.DataFrame
    target: Reference
    backend: Backend
    cancel: Flag
    observer: Observer | None

    @classmethod
    def of(
        cls,
        store: RunStore,
        request: Request,
        partition: Partition,
        data: pd.DataFrame,
        backend: Backend,
        controls: Controls,
    ) -> "Session":
        # Positions identify rows, whatever index labels the caller used.
        positional = data.reset_index(drop=True)
        return cls(
            store=store,
            request=request,
            partition=partition,
            features=features_of(positional, request.columns),
            target=reference(positional, request.columns, request.task, partition),
            backend=backend,
            cancel=controls.cancel,
            observer=controls.observer,
        )

    def emit(self, kind: EventKind, subject: str = "") -> None:
        notify(self.observer, Event(kind=kind, directory=self.store.directory, subject=subject))

    def job(self, source: str, bindings: tuple[Binding, ...], mode: Mode = "evaluate") -> Job:
        return Job(
            mode=mode,
            source=source,
            bindings=bindings,
            columns=self.request.columns,
            probabilities=METRICS[self.request.evaluation.metric].needs_probabilities,
        )

    def labels(self, rows: Sequence[int]) -> "pd.Series | None":
        """What a worker may learn about these rows, which for clustering is nothing."""
        return self.target.iloc[list(rows)] if isinstance(self.target, pd.Series) else None

    def judge(
        self, outcome: Outcome, rows: tuple[int, ...], role: ScoreRole = "validation"
    ) -> FoldResult | Failure:
        if isinstance(outcome, Failure):
            return outcome
        metric, classes = self.request.evaluation.metric, self.partition.classes
        return judge_output(metric, self.target, rows, classes, outcome, role)


def features_of(data: pd.DataFrame, columns: ColumnRoles) -> pd.DataFrame:
    """The feature columns, with categories as text: imputers refuse booleans and mixed fills.

    A whole number has one text, since a missing value nearby turns 1 into 1.0.
    """

    def text(value: object) -> str:
        whole = isinstance(value, float) and value.is_integer()
        return str(int(value)) if whole else str(value)  # type: ignore[call-overload]

    features = data[list(columns.features)]
    other = [n for n in columns.categorical if not isinstance(data[n].dtype, pd.StringDtype)]
    texts = {n: data[n].astype(object).map(text, na_action="ignore").astype("str") for n in other}
    return features.assign(**texts)


def confirmed(outcome: Outcome, expected: tuple[Binding, ...]) -> Outcome:
    """Accept output only from an estimator observed with exactly the requested values."""
    if isinstance(outcome, Success) and outcome.observed != expected:
        return Failure(kind="code-defect", message="the worker did not confirm the bindings")
    return outcome
