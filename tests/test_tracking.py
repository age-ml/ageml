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
from ageml.resources import DIR_EXAMPLES
from ageml.rules import slots
from ageml.runtime import Event
from ageml.specification import load_specification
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
    observer = MlflowObserver(uri=client.tracking_uri, experiment="trials")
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
    broken = MlflowObserver(uri=f"sqlite:///{tmp_path / 'blocked' / 'mlflow.db'}")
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
    names = [a.path for a in client.list_artifacts(parent.info.run_id)]
    assert names == ["specification.json"]
    for child in children:
        assert [a.path for a in client.list_artifacts(child.info.run_id)] == ["pipeline.py"]
    for item in (parent, *children):
        sent = {**item.data.params, **item.data.tags}
        assert not any(str(tmp_path) in value for value in sent.values())
    values = {str(value)[:8] for value in numeric_frame["signal"]}
    files = [client.download_artifacts(parent.info.run_id, "specification.json")]
    files += [client.download_artifacts(c.info.run_id, "pipeline.py") for c in children]
    for file in files:
        text = Path(file).read_text(encoding="utf-8")
        assert not any(value in text for value in values) and str(tmp_path) not in text


def test_a_missing_mlflow_is_reported_before_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "mlflow", None)
    with pytest.raises(ValueError, match=r"age-ml\[mlflow\]"):
        MlflowObserver(uri="http://localhost:1")


def test_a_run_is_tracked_from_the_command_line(
    numeric_frame: pd.DataFrame,
    tmp_path: Path,
    client: MlflowClient,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = execute(numeric_frame, tmp_path / "runs")
    command = ["track", str(report.directory), "--mlflow-uri", client.tracking_uri]
    assert main([*command, "--mlflow-experiment", "trials"]) == 0
    assert tracked(client)[0].info.run_id in capsys.readouterr().out
    blocked = f"sqlite:///{report.directory / 'state.sqlite' / 'x.db'}"
    assert main(["track", str(report.directory), "--mlflow-uri", blocked]) == 2
    assert capsys.readouterr().err


def test_pipelines_can_be_read_and_compared(
    tmp_path: Path, client: MlflowClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = (DIR_EXAMPLES / "mixed-classification.yaml").read_text(encoding="utf-8")
    text = text.replace("- id: scaler\n", "- id: scaler\n            optional: true\n")
    text = text.replace("alpha: [1.0]", "alpha: [0.1, 1.0, 10.0]")
    spec = load_specification(text, {"budget.trials": 6, "search.strategy": "random"})
    count = 60
    data = pd.DataFrame(
        {
            "x": [float(i) for i in range(count)],
            "colour": ["red", "green"] * (count // 2),
            "y": ["a"] * (count // 2) + ["b"] * (count // 2),
            "row": range(count),
        }
    )
    report = api.run(data, spec, runs_dir=tmp_path / "runs")
    log_run(report, uri=client.tracking_uri, experiment="trials")
    parent, children = tracked(client)
    steps = {slot.step_id for slot in slots(spec) if slot.options != ("column_transformer@1",)}
    by_name = {c.data.tags["ageml.configuration"]: c for c in children}
    for position, item in enumerate(report.configurations, start=1):
        child = by_name[item.configuration.fingerprint]
        chosen = {n.node_id: n.candidate_id for n in item.plan.walk() if not n.routes}
        assert {s: child.data.params[s] for s in steps} == {s: chosen.get(s, "none") for s in steps}
        model = item.plan.nodes[-1].candidate_id.partition("@")[0]
        assert child.info.run_name.startswith(f"{position:02} {model}")
        assert model in child.data.tags["mlflow.note.content"]
    assert {c.data.params["scaler"] for c in children} == {"none", "min_max_scaler@1"}
    assert report.best is not None
    winners = [c for c in children if c.data.tags["ageml.winner"] == "yes"]
    assert [c.data.tags["ageml.configuration"] for c in winners] == [
        report.best.configuration.fingerprint
    ]
    assert winners[0].info.run_name in parent.data.tags["mlflow.note.content"]
    assert parent.info.run_name.startswith("random search")
    file = client.download_artifacts(parent.info.run_id, "specification.json")
    assert load_specification(Path(file)) == spec


@pytest.fixture
def project(numeric_frame: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    numeric_frame.to_csv("houses.csv", index=False)
    (tmp_path / "spec.yaml").write_text(
        """
version: 1
task: classification
columns: {target: target, numeric: [signal, noise]}
evaluation: {metric: accuracy}
pipeline:
  - {id: imputer, candidates: [{use: simple_imputer@1}]}
  - {id: model, candidates: [{use: logistic_regression@1}]}
""",
        encoding="utf-8",
    )
    return tmp_path


def test_runs_are_tracked_locally_by_default(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AGEML_TRACK", "yes")
    monkeypatch.setenv("AGEML_HOME", str(project / "home"))
    command = ["run", "spec.yaml", "--data", "houses.csv", "--seeds-repeats", "2"]
    assert main(command) == 0
    assert "home/mlflow.db" in capsys.readouterr().out
    client = MlflowClient(f"sqlite:///{project / 'home' / 'mlflow.db'}")
    experiment = client.get_experiment_by_name("houses")  # named after the data
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id])
    parents = [r for r in runs if "mlflow.parentRunId" not in r.data.tags]
    assert len(parents) == 2 and len({r.data.tags["ageml.repeats"] for r in parents}) == 1
    assert len(list((project / "home" / "mlruns").rglob("pipeline.py"))) == 2
    assert not (project / "mlruns").exists()

    # Sending it again finds the same runs, without naming the server or experiment.
    (directory,) = (project / "runs").iterdir()
    assert main(["track", str(directory)]) == 0
    assert len(client.search_runs([experiment.experiment_id])) == len(runs)


def test_tracking_can_be_turned_off_or_named(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AGEML_HOME", str(project / "home"))
    command = ["run", "spec.yaml", "--data", "houses.csv"]
    assert main([*command, "--track", "no"]) == 0
    assert not (project / "home").exists()

    server = f"sqlite:///{project / 'server.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", server)
    named = (project / "spec.yaml").read_text(encoding="utf-8") + "name: my study\n"
    (project / "spec.yaml").write_text(named, encoding="utf-8")
    assert main([*command, "--track", "yes"]) == 0
    assert MlflowClient(server).get_experiment_by_name("my study") is not None
    assert not (project / "home").exists()

    monkeypatch.setitem(sys.modules, "mlflow", None)
    assert main([*command, "--track", "yes"]) == 2
    assert "age-ml[mlflow]" in capsys.readouterr().err
    monkeypatch.delenv("AGEML_TRACK")
    assert main(command) == 0  # it is only skipped when nobody asked for it
