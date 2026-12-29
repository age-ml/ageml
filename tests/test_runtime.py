"""S4 acceptance: independent trials, truthful states, budgets, seeds and recovery."""

import json
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import count
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from builders import make_frame, make_specification
from scoring import ScoringBackend

from ageml import api
from ageml.api import RunReport, export_run, load_run
from ageml.backends import Failure, LocalBackend, Outcome, Success
from ageml.domain import ColumnRoles
from ageml.runtime import Event
from ageml.store import ConflictError, RunStore, StoreLockedError
from ageml.worker import Job

ALPHAS = [0.1, 1.0, 10.0]
# These tests observe the search alone; finalization has its own suite.
run = partial(api.run, finalize=False)
resume = partial(api.resume, finalize=False)


class FakeBackend:
    """Predicts one constant label; `script` maps a call number to a failure."""

    image: str | None = None

    def __init__(self, script: Callable[[int], Outcome | None] = lambda _: None) -> None:
        self.script, self.calls, self.lock = script, 0, threading.Lock()
        self.active = self.peak = 0

    def execute(self, workspace: Path, seconds: float, cancel: threading.Event) -> Outcome:
        with self.lock:
            self.calls += 1
            number = self.calls
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            time.sleep(0.01)
            if (outcome := self.script(number)) is not None:
                return outcome
            rows = tuple(pd.read_pickle(workspace / "features.pkl").index.tolist())
            job = Job.model_validate_json((workspace / "job.json").read_text(encoding="utf-8"))
            return Success(row_ids=rows, labels=("yes",) * len(rows), observed=job.bindings)
        finally:
            with self.lock:
                self.active -= 1


def statuses(report: RunReport) -> list[str]:
    return [configuration.status for configuration in report.configurations]


def test_retained_data_does_not_need_pyarrow(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    frame = make_frame()
    arrow = pd.StringDtype("pyarrow", na_value=np.nan)
    frame["target"] = frame["target"].astype(arrow)
    frame.columns = frame.columns.astype(arrow)
    report = api.run(frame, make_specification(), runs_dir=tmp_path, backend=ScoringBackend())
    columns = report.request.columns
    Job(source="", bindings=(), columns=columns).write(
        tmp_path, train=frame[["signal"]], labels=frame["target"], features=frame
    )
    files = [*(report.directory / "artifacts").iterdir(), *tmp_path.glob("*.pkl")]
    content = [file.read_bytes() for file in files]
    assert len(content) > 3 and not any(
        b"pyarrow" in item or b"ArrowString" in item for item in content
    )


def test_bad_configuration_does_not_abort_later_trials(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    inverted_then_valid = {"feature_range": [[1, 0], [0, 1]]}
    spec = make_specification(
        pipeline=[
            {"id": "imputer", "candidates": [{"use": "simple_imputer@1"}]},
            {
                "id": "scaler",
                "candidates": [{"use": "min_max_scaler@1", "parameters": inverted_then_valid}],
            },
            {"id": "model", "candidates": [{"use": "logistic_regression@1"}]},
        ]
    )
    report = run(numeric_frame, spec, runs_dir=tmp_path)
    assert statuses(report) == ["failed", "complete"]
    (attempt,) = report.configurations[0].trials[0].attempts
    assert attempt.state == "failed" and attempt.failure is not None
    assert attempt.failure.kind == "fitting-failure"
    assert report.best is report.configurations[1]
    assert report.state == "complete"


def test_seed_sweep_reuses_one_revision(numeric_frame: pd.DataFrame, tmp_path: Path) -> None:
    spec = make_specification(
        {"n_estimators": [3]}, seeds=[0, 1, 2], use="random_forest_classifier@1"
    )
    (configuration,) = run(numeric_frame, spec, runs_dir=tmp_path).configurations
    assert [trial.spec.estimator_seed for trial in configuration.trials] == [0, 1, 2]
    assert len({trial.spec.revision for trial in configuration.trials}) == 1
    assert len({trial.spec.seeds for trial in configuration.trials}) == 3
    scores = [trial.score for trial in configuration.trials if trial.score is not None]
    assert len(scores) == 3
    assert configuration.score == pytest.approx(sum(scores) / 3)


def test_incomplete_seed_sets_have_no_aggregate(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    broken = Failure(kind="fitting-failure", message="boom")
    backend = FakeBackend(lambda call: broken if call == 2 else None)
    spec = make_specification(seeds=[0, 1, 2])
    report = run(numeric_frame, spec, runs_dir=tmp_path, backend=backend)
    (configuration,) = report.configurations
    assert configuration.status == "failed"
    assert configuration.score is None and report.best is None
    assert backend.calls == 2  # the doomed group does not spend its remaining fit


def test_only_infrastructure_failures_are_retried_and_stay_failed(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    lost = Failure(kind="infrastructure-failure", message="worker lost")
    spec = make_specification(execution={"max_attempts": 3})
    recovered = run(
        numeric_frame,
        spec,
        runs_dir=tmp_path,
        backend=FakeBackend(lambda call: lost if call == 1 else None),
    )
    attempts = recovered.configurations[0].trials[0].attempts
    assert [attempt.state for attempt in attempts] == ["failed", "succeeded"]

    exhausted = run(numeric_frame, spec, runs_dir=tmp_path, backend=FakeBackend(lambda _: lost))
    assert len(exhausted.configurations[0].trials[0].attempts) == 3
    export_run(exhausted.directory, tmp_path / "report.json")
    exported = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert exported["configurations"][0]["status"] == "failed"
    assert statuses(load_run(exhausted.directory)) == ["failed"]


def test_parallel_dispatch_respects_workers_and_complete_group_budgets(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    together = threading.Barrier(2, timeout=30)

    def meet(call: int) -> None:
        if call <= 2:
            together.wait()  # passes only if two fits really overlap

    backend = FakeBackend(meet)
    spec = make_specification(
        {"alpha": ALPHAS},
        seeds=[0, 1],
        budget={"trials": 5},
        execution={"workers": 3},
    )
    report = run(numeric_frame, spec, runs_dir=tmp_path, backend=backend)
    # A fifth trial would leave an incomplete seed group, so it is never admitted.
    assert statuses(report) == ["complete", "complete"]
    assert backend.calls == 4
    assert 2 <= backend.peak <= 3


def test_retries_consume_the_fit_budget(numeric_frame: pd.DataFrame, tmp_path: Path) -> None:
    lost = Failure(kind="infrastructure-failure", message="worker lost")
    backend = FakeBackend(lambda call: lost if call == 1 else None)
    spec = make_specification({"alpha": ALPHAS}, budget={"fits": 4})
    report = run(numeric_frame, spec, runs_dir=tmp_path, backend=backend)
    assert backend.calls == 3
    assert statuses(report) == ["complete", "complete"]


def test_cancellation_prevents_late_starts_and_resume_finishes(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    cancel = threading.Event()

    def stop(event: Event) -> None:
        if event.kind == "attempt-succeeded":
            cancel.set()

    backend = FakeBackend()
    spec = make_specification({"alpha": ALPHAS})
    report = run(
        numeric_frame, spec, runs_dir=tmp_path, backend=backend, observer=stop, cancel=cancel
    )
    assert (report.state, backend.calls) == ("interrupted", 1)
    finished = resume(report.directory, backend=backend)
    assert (finished.state, backend.calls) == ("complete", 3)
    assert statuses(finished) == ["complete"] * 3
    assert resume(report.directory, backend=backend) == finished
    assert backend.calls == 3


def test_elapsed_deadline_interrupts_without_failing_trials(
    numeric_frame: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every look at this clock takes a second; the real one of Windows advances in coarse steps.
    monkeypatch.setattr("ageml.runtime.time.monotonic", count().__next__)
    spec = make_specification({"alpha": ALPHAS}, budget={"max_time": 0.5})
    backend = FakeBackend()
    report = run(numeric_frame, spec, runs_dir=tmp_path, backend=backend)
    assert (report.state, backend.calls) == ("budget-exhausted", 0)


def test_observer_failure_does_not_change_results(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    def broken(event: Event) -> None:
        raise RuntimeError("tracking server is down")

    spec = make_specification()
    report = run(numeric_frame, spec, runs_dir=tmp_path, backend=FakeBackend(), observer=broken)
    assert report.state == "complete"
    assert load_run(report.directory).best == report.best


@pytest.mark.parametrize(("moment", "refits"), [("before", 2), ("after", 2)])
def test_coordinator_crash_recovers_committed_work(
    moment: str, refits: int, numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    data, spec = tmp_path / "data.csv", tmp_path / "spec.yaml"
    numeric_frame.to_csv(data, index=False)
    spec.write_text(make_specification({"alpha": ALPHAS}).canonical_payload(), encoding="utf-8")
    script = Path(__file__).parent / "support" / "crashing_run.py"
    runs = tmp_path / "runs"
    crashed = subprocess.run(
        [sys.executable, str(script), moment, str(spec), str(data), str(runs)], check=False
    )
    assert crashed.returncode == 9
    (directory,) = runs.iterdir()
    before = load_run(directory)
    assert before.state == "running"
    assert statuses(before).count("complete") == 1

    backend = FakeBackend()
    report = resume(directory, backend=backend)
    assert report.state == "complete"
    assert backend.calls == refits  # the committed trial is never fitted again
    assert statuses(report) == ["complete"] * 3
    states = [a.state for c in report.configurations for t in c.trials for a in t.attempts]
    assert states.count("abandoned") == (1 if moment == "before" else 0)
    assert list((directory / "work").iterdir()) == []


def test_concurrent_runs_do_not_share_state(numeric_frame: pd.DataFrame, tmp_path: Path) -> None:
    spec = make_specification({"alpha": ALPHAS})

    def execute(_: int) -> RunReport:
        return run(numeric_frame, spec, runs_dir=tmp_path, backend=FakeBackend())

    with ThreadPoolExecutor(4) as pool:
        reports = list(pool.map(execute, range(4)))
    assert len({report.run_id for report in reports}) == 4
    for report in reports:
        assert load_run(report.directory) == report
        assert statuses(report) == ["complete"] * 3


def test_completion_is_idempotent_and_cannot_be_replaced(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    report = run(numeric_frame, make_specification(), runs_dir=tmp_path, backend=FakeBackend())
    (trial,) = report.configurations[0].trials
    (attempt,) = trial.attempts
    assert attempt.result is not None
    store = RunStore.open(report.directory)
    store.succeed(attempt.attempt_id, attempt.result)
    with pytest.raises(ConflictError):
        store.succeed(attempt.attempt_id, attempt.result.model_copy(update={"score": 0.0}))
    with pytest.raises(ConflictError):
        store.fail(attempt.attempt_id, "failed", Failure(kind="timeout", message="late"))
    with pytest.raises(ConflictError):
        store.start(trial.spec.fingerprint, fold=0)
    assert load_run(report.directory) == report


def test_one_coordinator_owns_a_run(numeric_frame: pd.DataFrame, tmp_path: Path) -> None:
    report = run(numeric_frame, make_specification(), runs_dir=tmp_path, backend=FakeBackend())
    with (
        RunStore.open(report.directory).exclusive(),
        pytest.raises(StoreLockedError),
    ):
        resume(report.directory)


FACTORY = "def build_pipeline(context):\n    "


@pytest.mark.parametrize(
    ("source", "kind"),
    [
        ("def build_pipeline(context:\n", "code-defect"),
        ("x = 1\n", "code-defect"),
        (FACTORY + "raise KeyError('x')\n", "code-defect"),
        (
            "from sklearn.linear_model import LogisticRegression\n"
            + FACTORY
            + "return LogisticRegression(max_iter=-1)\n",
            "invalid-configuration",
        ),
        ("import os\n" + FACTORY + "os._exit(3)\n", "infrastructure-failure"),
        ("import time\n" + FACTORY + "time.sleep(60)\n", "timeout"),
    ],
)
def test_worker_failures_are_classified(source: str, kind: str, tmp_path: Path) -> None:
    write_job(tmp_path, source)
    outcome = LocalBackend().execute(tmp_path, 6 if kind == "timeout" else 60, threading.Event())
    assert isinstance(outcome, Failure)
    assert outcome.kind == kind


def test_cancelled_worker_is_stopped_promptly(tmp_path: Path) -> None:
    write_job(tmp_path, "import time\n" + FACTORY + "time.sleep(60)\n")
    cancel = threading.Event()
    threading.Timer(0.5, cancel.set).start()
    started = time.monotonic()
    outcome = LocalBackend().execute(tmp_path, 60, cancel)
    assert isinstance(outcome, Failure) and outcome.kind == "cancelled"
    assert time.monotonic() - started < 20


def test_worker_receives_no_coordinator_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROVIDER_API_KEY", "secret")
    write_job(
        tmp_path,
        "import os\n" + FACTORY + "raise KeyError(os.environ.get('PROVIDER_API_KEY', 'absent'))\n",
    )
    outcome = LocalBackend().execute(tmp_path, 60, threading.Event())
    assert isinstance(outcome, Failure)
    assert "absent" in outcome.message and "secret" not in outcome.message


def write_job(workspace: Path, source: str) -> None:
    job = Job(source=source, bindings=(), columns=ColumnRoles(target="y", numeric=("x",)))
    data = pd.DataFrame({"x": [0.0, 1.0] * 5, "y": ["a", "b"] * 5})
    job.write(workspace, train=data[["x"]], labels=data["y"], features=data[["x"]])


def test_relative_runs_directory_reaches_workers(
    numeric_frame: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    report = run(numeric_frame, make_specification(), runs_dir=Path("runs"))
    assert statuses(report) == ["complete"]
    assert report.directory.is_absolute()
