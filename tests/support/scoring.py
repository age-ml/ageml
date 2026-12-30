"""A backend whose scores depend on `alpha` alone, without fitting anything."""

import math
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from ageml.domain import Outcome, Success
from ageml.execution import FILE_MODEL, Job


class ScoringBackend:
    """Predicts more labels correctly the closer `alpha` is to 100.

    `script` maps a call number to another outcome.
    """

    def __init__(
        self, script: Callable[[int], Outcome | None] = lambda _: None, image: str | None = None
    ) -> None:
        self.script, self.calls, self.lock = script, 0, threading.Lock()
        self.image = image

    def execute(self, workspace: Path, seconds: float, cancel: threading.Event) -> Outcome:
        with self.lock:
            self.calls += 1
            number = self.calls
        time.sleep(0.02 if number % 2 else 0.001)  # finish out of order
        if (outcome := self.script(number)) is not None:
            return outcome
        job = Job.model_validate_json((workspace / "job.json").read_text(encoding="utf-8"))
        if job.mode == "refit":
            (workspace / FILE_MODEL).write_bytes(b"model")
            return Success(row_ids=(), labels=(), observed=job.bindings)
        features = pd.read_pickle(workspace / "features.pkl")
        alpha = next((b.value for b in job.bindings if b.key.name == "alpha"), 1.0)
        assert isinstance(alpha, float)
        threshold = abs(math.log10(alpha) - 2)
        chances = [1 / (1 + math.exp(threshold - signal)) for signal in features["signal"]]
        return Success(
            row_ids=tuple(features.index.tolist()),
            labels=tuple("yes" if chance > 0.5 else "no" for chance in chances),
            observed=() if job.mode == "predict" else job.bindings,
            classes=("no", "yes") if job.probabilities else (),
            probabilities=tuple((1 - c, c) for c in chances) if job.probabilities else None,
        )
