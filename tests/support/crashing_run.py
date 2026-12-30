"""Run a specification and kill the coordinator, without cleanup, at a chosen point."""

import os
import sys
from pathlib import Path
from threading import Event as Flag

import pandas as pd

from ageml.api import run
from ageml.domain import Outcome
from ageml.execution import LocalBackend
from ageml.runs import Event
from ageml.specification import BoundSpecification


class CrashBeforeCommit(LocalBackend):
    calls = 0

    def execute(self, workspace: Path, seconds: float, cancel: Flag) -> Outcome:
        outcome = super().execute(workspace, seconds, cancel)
        type(self).calls += 1
        if type(self).calls == 2:
            os._exit(9)
        return outcome


def crash_after_commit(event: Event) -> None:
    if event.kind == "attempt-succeeded":
        os._exit(9)


if __name__ == "__main__":
    moment, spec, data, runs = sys.argv[1:]
    before = moment == "before"
    run(
        pd.read_csv(data),
        BoundSpecification.model_validate_json(Path(spec).read_text(encoding="utf-8")),
        runs_dir=Path(runs),
        backend=CrashBeforeCommit() if before else None,
        finalize=False,
        observer=None if before else crash_after_commit,
    )
