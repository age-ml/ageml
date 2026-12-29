"""S10 acceptance: MLflow shows committed results and can never affect them."""

import sys
import threading
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from builders import make_specification
from mlflow import MlflowClient
from scoring import ScoringBackend

from ageml import api
from ageml.__main__ import main
from ageml.api import RunReport
from ageml.backends import Failure
from ageml.runtime import Event
from ageml.tracking import MlflowObserver, log_run

GRID = {"alpha": [0.1, 1.0, 100.0]}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MlflowClient:
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    client = MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    client.create_experiment("trials", artifact_location=(tmp_path / "remote").as_uri())
    return client


def tracked(client: MlflowClient) -> tuple[Any, list[Any]]:
    """The projected run and its configurations, oldest first."""
    experiment = client.get_experiment_by_name("trials")
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id], order_by=["attributes.start_time ASC"])
    parents = [r for r in runs if "mlflow.parentRunId" not in r.data.tags]
    (parent,) = parents
    children = [r for r in runs if r.data.tags.get("mlflow.parentRunId") == parent.info.run_id]
    assert len(children) == len(runs) - 1
    return parent, children


def execute(frame: pd.DataFrame, runs: Path, **options: Any) -> RunReport:
    options.setdefault("backend", ScoringBackend())
    return api.run(frame, make_specification(GRID), runs_dir=runs, **options)


def test_an_observed_run_is_projected_once(
    numeric_frame: pd.DataFrame, tmp_path: Path, client: MlflowClient
) -> None:
    runs = tmp_path / "runs"
    observer = MlflowObserver(runs, uri=client.tracking_uri, experiment="trials")
    report = execute(numeric_frame, runs, observer=observer)
    assert report.best is not None and report.final_evaluation is not None
    assert report.final_evaluation.result is not None

    parent, children = tracked(client)
    assert parent.info.status == "FINISHED"
    assert parent.data.tags["ageml.run_id"] == report.run_id
    assert parent.data.metrics == {
        "validation_accuracy": report.best.score,
        "test_accuracy": report.final_evaluation.result.score,
    }
    assert parent.data.params["search"] == "grid"
    shown = {c.data.params["model.alpha"]: c.data.metrics["validation_accuracy"] for c in children}
    assert shown == {
        str(binding.value): c.score
        for c in report.configurations
        for binding in c.configuration.bindings
    }
    sources = [client.download_artifacts(c.info.run_id, "pipeline.py") for c in children]
    assert {Path(s).read_text(encoding="utf-8") for s in sources} == {
        c.source for c in report.configurations
    }

    log_run(report, uri=client.tracking_uri, experiment="trials")
    again, repeated = tracked(client)
    assert again.info.run_id == parent.info.run_id
    assert [c.info.run_id for c in repeated] == [c.info.run_id for c in children]


def test_failed_and_unfinished_work_is_not_shown_as_success(
    numeric_frame: pd.DataFrame, tmp_path: Path, client: MlflowClient
) -> None:
    failure = Failure(kind="fitting-failure", message="no")
    cancel = threading.Event()
    seen = 0

    def stop(event: Event) -> None:
        nonlocal seen
        seen += event.kind == "attempt-succeeded"
        if seen:
            cancel.set()

    report = execute(
        numeric_frame,
        tmp_path / "runs",
        backend=ScoringBackend(lambda number: failure if number == 1 else None),
        observer=stop,
        cancel=cancel,
    )
    assert report.state == "interrupted"
    log_run(report, uri=client.tracking_uri, experiment="trials")
    parent, children = tracked(client)
    assert parent.info.status == "KILLED"
    states = {"complete": "FINISHED", "failed": "FAILED", "incomplete": "KILLED"}
    assert sorted(c.info.status for c in children) == sorted(
        states[c.status] for c in report.configurations
    )
    assert "FAILED" in {c.info.status for c in children}
    assert all(not c.data.metrics for c in children if c.info.status != "FINISHED")

    resumed = api.resume(report.directory, backend=ScoringBackend())
    log_run(resumed, uri=client.tracking_uri, experiment="trials")
    assert tracked(client)[0].info.status == "FINISHED"


def test_an_unusable_tracker_changes_nothing(
    numeric_frame: pd.DataFrame, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "blocked").write_text("not a folder", encoding="utf-8")
    runs = tmp_path / "runs"
    broken = MlflowObserver(runs, uri=f"sqlite:///{tmp_path / 'blocked' / 'mlflow.db'}")
    with_tracker = execute(numeric_frame, runs, observer=broken)
    without = execute(numeric_frame, runs)
    # Three events would project it, but a dead tracker is waited for only once.
    assert caplog.text.count("observer failed") == 1
    assert with_tracker.state == "complete" and with_tracker.final_evaluation is not None
    assert with_tracker.final_evaluation.result == without.final_evaluation.result  # type: ignore[union-attr]
    assert [c.score for c in with_tracker.configurations] == [
        c.score for c in without.configurations
    ]


def test_no_labels_predictions_or_local_paths_are_sent(
    numeric_frame: pd.DataFrame, tmp_path: Path, client: MlflowClient
) -> None:
    report = execute(numeric_frame, tmp_path / "runs")
    log_run(report, uri=client.tracking_uri, experiment="trials")
    parent, children = tracked(client)
    assert client.list_artifacts(parent.info.run_id) == []
    for child in children:
        assert [a.path for a in client.list_artifacts(child.info.run_id)] == ["pipeline.py"]
    for item in (parent, *children):
        sent = {**item.data.params, **item.data.tags}
        assert not any(str(tmp_path) in value for value in sent.values())


def test_a_missing_mlflow_is_reported_before_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "mlflow", None)
    with pytest.raises(ValueError, match=r"age-ml\[mlflow\]"):
        MlflowObserver(tmp_path, uri="http://localhost:1")


def test_a_run_is_tracked_from_the_command_line(
    numeric_frame: pd.DataFrame,
    tmp_path: Path,
    client: MlflowClient,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = execute(numeric_frame, tmp_path / "runs")
    command = ["track", str(report.directory), "--uri", client.tracking_uri]
    assert main([*command, "--experiment", "trials"]) == 0
    assert tracked(client)[0].info.run_id in capsys.readouterr().out
    blocked = f"sqlite:///{report.directory / 'state.sqlite' / 'x.db'}"
    assert main(["track", str(report.directory), "--uri", blocked]) == 2
    assert capsys.readouterr().err
