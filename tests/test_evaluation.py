"""S5 acceptance: isolated cross-validation, frozen selection and one independent test."""

import threading
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from builders import make_specification

from ageml import api
from ageml.api import RunReport
from ageml.domain import ColumnRoles, EvaluationPlan, Failure, Outcome, Success
from ageml.evaluation import judge_output, partition
from ageml.execution import Job, LocalBackend
from ageml.runs import Event, RunStore
from ageml.specification import SpecificationError

search = partial(api.run, finalize=False)
CV = {"metric": "accuracy", "folds": 4}


class Recorder(LocalBackend):
    """Keeps every staged job and what its workspace exposed; may replace an outcome."""

    def __init__(self, replace: Callable[[Job], Outcome | None] = lambda _: None) -> None:
        super().__init__()
        self.replace = replace
        self.jobs: list[tuple[Job, dict[str, Any]]] = []

    def execute(self, workspace: Path, seconds: float, cancel: threading.Event) -> Outcome:
        job = Job.model_validate_json((workspace / "job.json").read_text(encoding="utf-8"))
        frames = {
            path.stem: tuple(pd.read_pickle(path).index)
            for path in workspace.glob("*.pkl")
            if path.stem != "model"
        }
        self.jobs.append((job, frames))
        return self.replace(job) or super().execute(workspace, seconds, cancel)

    def modes(self) -> list[str]:
        return [job.mode for job, _ in self.jobs]


def test_folds_isolate_validation_and_are_shared_by_configurations(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    backend = Recorder()
    spec = make_specification({"alpha": [0.1, 1.0]}, evaluation=CV, execution={"workers": 4})
    report = search(numeric_frame, spec, runs_dir=tmp_path, backend=backend)
    folds, test = report.partition.folds, set(report.partition.test)
    assert len(folds) == 4
    held_out = [row for fold in folds for row in fold.validation]
    assert sorted(held_out) == list(report.partition.development)
    assert not test & set(held_out)
    seen = sorted((frames["train"], frames["features"]) for _, frames in backend.jobs)
    assert seen == sorted([(fold.train, fold.validation) for fold in folds] * 2)
    assert all(set(frames) == {"train", "labels", "features"} for _, frames in backend.jobs)
    for configuration in report.configurations:
        scores = [a.result.score for a in configuration.trials[0].attempts if a.result]
        assert configuration.score == pytest.approx(np.mean(scores))


def test_incomplete_folds_cannot_win(numeric_frame: pd.DataFrame, tmp_path: Path) -> None:
    calls = iter(range(100))

    def lose_one_fold(job: Job) -> Outcome | None:
        return Failure(kind="fitting-failure", message="boom") if next(calls) == 1 else None

    spec = make_specification({"alpha": [0.1, 1.0]}, evaluation=CV)
    report = search(numeric_frame, spec, runs_dir=tmp_path, backend=Recorder(lose_one_fold))
    assert [c.score is None for c in report.configurations] == [True, False]
    assert report.best == report.configurations[1]


@pytest.mark.parametrize("metric", ["log_loss", "roc_auc"])
def test_probability_metrics(metric: str, numeric_frame: pd.DataFrame, tmp_path: Path) -> None:
    spec = make_specification(evaluation={"metric": metric})
    report = search(numeric_frame, spec, runs_dir=tmp_path)
    (attempt,) = report.configurations[0].trials[0].attempts
    assert attempt.result is not None
    assert attempt.result.classes == ("no", "yes")
    assert all(sum(p.probabilities or ()) == pytest.approx(1) for p in attempt.result.predictions)


GOOD = Success(
    row_ids=(3, 5), labels=("a", "b"), classes=("a", "b"), probabilities=((0.9, 0.1), (0.2, 0.8))
)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"row_ids": (3, 3)}, "rows"),
        ({"row_ids": (3,), "labels": ("a",), "probabilities": ((0.9, 0.1),)}, "rows"),
        ({"row_ids": (5, 3)}, "rows"),
        ({"labels": ("a",)}, "shorter"),
        ({"labels": ("a", "c")}, "class"),
        ({"classes": ("b", "a")}, "class"),
        ({"classes": ("a", "b", "c")}, "class"),
        ({"probabilities": ((0.9, 0.1), (0.2, 0.9))}, "sum"),
        ({"probabilities": ((0.9, 0.1), (-0.2, 1.2))}, "probabilities"),
        ({"probabilities": ((0.9, 0.1), (1.0,))}, "probabilities"),
        ({"probabilities": None}, "probabilities"),
    ],
)
def test_defective_predictions_reject(change: dict[str, Any], message: str) -> None:
    truth = pd.Series(["x", "x", "x", "a", "x", "b"])
    judge = partial(judge_output, "log_loss", truth, (3, 5), ("a", "b"))
    assert not isinstance(judge(GOOD), Failure)
    outcome = judge(GOOD.model_copy(update=change))
    assert isinstance(outcome, Failure)
    assert outcome.kind == "invalid-output"
    assert message in outcome.message


def frame(size: int = 60) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x": np.arange(size, dtype=float),
            "y": ["a", "b"] * (size // 2),
            "g": np.repeat(np.arange(size // 4), 4),
            "t": np.repeat(np.arange(size // 2), 2)[::-1],
        }
    )


def test_groups_never_straddle_partitions() -> None:
    data = frame()
    columns = ColumnRoles(target="y", numeric=("x",), group="g")
    split = partition(data, columns, "classification", EvaluationPlan(metric="accuracy", folds=3))
    groups = data["g"].to_numpy()
    assert not set(groups[list(split.test)]) & set(groups[list(split.development)])
    for fold in split.folds:
        assert not set(groups[list(fold.train)]) & set(groups[list(fold.validation)])


def test_time_always_moves_forward() -> None:
    data = frame()
    columns = ColumnRoles(target="y", numeric=("x",), time="t")
    split = partition(data, columns, "classification", EvaluationPlan(metric="accuracy", folds=3))
    time = data["t"].to_numpy()
    assert time[list(split.development)].max() < time[list(split.test)].min()
    for fold in split.folds:
        assert time[list(fold.train)].max() < time[list(fold.validation)].min()


@pytest.mark.parametrize(
    ("change", "roles", "message"),
    [
        ({"y": ["rare"] + ["a", "b"] * 29 + ["a"]}, {}, "rare"),
        ({"g": 0}, {"group": "g"}, "group"),
        ({"g": None}, {"group": "g"}, "missing"),
        ({"t": 0}, {"time": "t"}, "time"),
        ({"y": ["a"] * 30 + ["b"] * 30, "t": range(60)}, {"time": "t"}, "class"),
        ({}, {"time": "t", "group": "g"}, "together"),
    ],
)
def test_impossible_partitions_fail_clearly(
    change: dict[str, Any], roles: dict[str, str], message: str
) -> None:
    columns = ColumnRoles(target="y", numeric=("x",), **roles)  # type: ignore[arg-type]
    evaluation = EvaluationPlan(metric="accuracy", folds=3)
    with pytest.raises(SpecificationError, match=message):
        partition(frame().assign(**change), columns, "classification", evaluation)


def finalized(report: RunReport) -> tuple[Any, Any, Any]:
    assert report.selection and report.final_model and report.final_evaluation
    return report.selection, report.final_model, report.final_evaluation


def test_final_model_is_refit_on_development_data_and_tested_once(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    backend = Recorder()
    spec = make_specification(
        {"alpha": [0.1, 1.0]}, seeds=[4, 5], evaluation={"metric": "accuracy", "folds": 2}
    )
    report = api.run(numeric_frame, spec, runs_dir=tmp_path, backend=backend)
    selection, model, final = finalized(report)
    assert report.best is not None
    assert selection.winner == report.best.configuration.fingerprint
    assert selection.refit_seed == 4
    assert model.selection == selection.fingerprint
    assert final.model == model.fingerprint
    assert final.status == "complete" and final.result.score_role == "test"
    assert final.result.score > 0.7

    assert backend.modes() == ["evaluate"] * 8 + ["refit", "predict"]
    refit, predict = backend.jobs[-2:]
    assert refit[1] == {
        "train": report.partition.development,
        "labels": report.partition.development,
    }
    assert predict[1] == {"features": report.partition.test}

    assert api.resume(report.directory, backend=backend) == report
    assert api.finalize(report.directory, backend=backend) == report
    assert len(backend.jobs) == 10


def test_selection_ties_keep_the_earliest_configuration(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    # The iteration cap changes nothing once the solver converges, so both score the same.
    spec = make_specification({"max_iter": [500, 501]})
    report = search(numeric_frame, spec, runs_dir=tmp_path)
    assert report.configurations[0].score == report.configurations[1].score
    selection, _, _ = finalized(api.finalize(report.directory))
    assert selection.winner == report.configurations[0].configuration.fingerprint
    assert [c.configuration for c in selection.eligible] == [
        c.configuration.fingerprint for c in report.configurations
    ]


def test_refit_failure_prevents_testing(numeric_frame: pd.DataFrame, tmp_path: Path) -> None:
    broken = Failure(kind="fitting-failure", message="boom")
    backend = Recorder(lambda job: broken if job.mode == "refit" else None)
    report = api.run(numeric_frame, make_specification(), runs_dir=tmp_path, backend=backend)
    assert report.final_model is not None and report.final_model.failure == broken
    assert report.final_evaluation is None
    assert "predict" not in backend.modes()
    assert api.finalize(report.directory, backend=backend) == report
    assert backend.modes().count("refit") == 1


def test_failed_test_never_selects_a_replacement(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    broken = Failure(kind="infrastructure-failure", message="lost")
    backend = Recorder(lambda job: broken if job.mode == "predict" else None)
    spec = make_specification({"alpha": [0.1, 1.0]}, execution={"max_attempts": 3})
    report = api.run(numeric_frame, spec, runs_dir=tmp_path, backend=backend)
    _, _, final = finalized(report)
    assert (final.status, final.failure) == ("failed", broken)
    assert api.resume(report.directory, backend=backend) == report
    assert backend.modes()[2:] == ["refit", "predict"]


class Died(BaseException):
    """Stands for a coordinator that stops at once."""


@pytest.mark.parametrize("durable", [True, False])
def test_restart_after_test_access(
    durable: bool, numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    class Dying(LocalBackend):
        def execute(self, workspace: Path, seconds: float, cancel: threading.Event) -> Outcome:
            job = Job.model_validate_json((workspace / "job.json").read_text(encoding="utf-8"))
            if job.mode != "predict":
                return super().execute(workspace, seconds, cancel)
            if durable:
                super().execute(workspace, seconds, cancel)
            raise Died

    with pytest.raises(Died):
        api.run(numeric_frame, make_specification(), runs_dir=tmp_path, backend=Dying())
    (directory,) = tmp_path.iterdir()
    before = api.load_run(directory)
    assert before.test_started and before.final_evaluation is None

    backend = Recorder()
    report = api.resume(directory, backend=backend)
    _, model, final = finalized(report)
    assert backend.jobs == []  # neither the model nor the test is attempted again
    assert model == before.final_model
    assert final.status == ("complete" if durable else "interrupted")
    assert (final.result is not None) == durable


def test_search_is_closed_once_a_winner_is_frozen(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    cancel = threading.Event()

    def stop(event: Event) -> None:
        if event.kind == "attempt-succeeded":
            cancel.set()

    spec = make_specification({"alpha": [0.1, 1.0, 10.0]})
    report = api.run(numeric_frame, spec, runs_dir=tmp_path, observer=stop, cancel=cancel)
    assert report.state == "interrupted" and report.selection is None
    with pytest.raises(ValueError, match="interrupted"):
        api.finalize(report.directory)
    done = api.resume(report.directory)
    assert len(done.configurations) == 3
    assert finalized(done)[2].status == "complete"


def test_fit_budget_preserves_the_final_refit(numeric_frame: pd.DataFrame, tmp_path: Path) -> None:
    backend = Recorder()
    spec = make_specification({"alpha": [0.1, 1.0, 10.0]}, budget={"fits": 3})
    report = api.run(numeric_frame, spec, runs_dir=tmp_path, backend=backend)
    assert backend.modes() == ["evaluate", "evaluate", "refit", "predict"]
    assert finalized(report)[2].status == "complete"


def test_coordinator_never_loads_a_model(
    numeric_frame: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model artifact that explodes on load can only hurt its own worker."""

    class Poisoned(LocalBackend):
        def execute(self, workspace: Path, seconds: float, cancel: threading.Event) -> Outcome:
            outcome = super().execute(workspace, seconds, cancel)
            if (workspace / "model.pkl").exists() and not (workspace / "features.pkl").exists():
                (workspace / "model.pkl").write_bytes(b"cos\n_exit\n(I42\ntR.")
            return outcome

    spec = make_specification()
    report = api.run(numeric_frame, spec, runs_dir=tmp_path, backend=Poisoned())
    _, model, final = finalized(report)
    assert final.status == "failed"
    assert RunStore.open(report.directory).get_artifact(model.artifact).startswith(b"cos")


@pytest.mark.parametrize("form", ["%d/%m/%Y", "%m/%d/%Y", "%d.%m.%Y %H:%M", "%Y-%m-%d"])
def test_written_dates_are_ordered_as_time(form: str) -> None:
    days = pd.date_range("2023-11-20", periods=60)
    data = pd.DataFrame({"x": range(60), "t": days.strftime(form), "y": np.arange(60.0)})
    shuffled = data.sample(frac=1, random_state=0).reset_index(drop=True)
    columns = ColumnRoles(target="y", numeric=("x",), time="t")
    split = partition(shuffled, columns, "regression", EvaluationPlan(metric="rmse", folds=2))
    assert set(shuffled["x"][list(split.test)]) == set(range(48, 60))
    for fold in split.folds:
        assert shuffled["x"][list(fold.train)].max() < shuffled["x"][list(fold.validation)].min()


def test_dates_that_could_be_read_in_two_ways_are_refused() -> None:
    data = pd.DataFrame({"x": range(24), "y": np.arange(24.0)})
    data["t"] = [f"{i % 12 + 1:02}/{i // 12 + 1:02}/2024" for i in range(24)]
    columns = ColumnRoles(target="y", numeric=("x",), time="t")
    with pytest.raises(SpecificationError, match="day or the month first"):
        partition(data, columns, "regression", EvaluationPlan(metric="rmse"))
