"""S6 acceptance: untrusted factories run in a real container that exposes only their inputs.

Needs Podman and the image of `poe worker-image`; run with `poe container-test`.
"""

import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from builders import make_specification
from scripted import LLM_SETTINGS, ScriptedBroker

from ageml import api
from ageml.__main__ import main
from ageml.domain import ColumnRoles, Environment, Failure, Success
from ageml.execution import FILE_MODEL, FILE_OUTCOME, ContainerBackend, Job, LocalBackend, Mode
from ageml.llm import LLMRequest
from ageml.runs import RunStore
from ageml.specification import Inputs, Specification

IMAGE = "localhost/ageml-worker"
FACTORY = "def build_pipeline(context):\n    "


def stage(workspace: Path, source: str, mode: Mode = "evaluate") -> None:
    data = pd.DataFrame({"x": [0.0, 1.0] * 5, "y": ["a", "b"] * 5})
    job = Job(mode=mode, source=source, bindings=(), columns=ColumnRoles(target="y"))
    job.write(workspace, train=data[["x"]], labels=data["y"], features=data[["x"]])


def execute(workspace: Path, source: str, seconds: float = 60, **limits: int) -> Failure:
    stage(workspace, source)
    outcome = ContainerBackend(IMAGE, **limits).execute(workspace, seconds, threading.Event())
    assert isinstance(outcome, Failure)
    return outcome


def leftovers() -> str:
    command = ["podman", "ps", "--all", "--quiet", "--filter", f"label=ageml={os.getpid()}"]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


@pytest.mark.container
def test_a_container_run_reproduces_the_local_one(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    spec = make_specification({"alpha": [0.1, 1.0]})
    local = api.run(numeric_frame, spec, runs_dir=tmp_path / "local")
    isolated = api.run(
        numeric_frame, spec, runs_dir=tmp_path / "isolated", backend=ContainerBackend(IMAGE)
    )
    assert isolated.state == "complete"
    assert [c.score for c in isolated.configurations] == [c.score for c in local.configurations]
    assert isolated.final_evaluation is not None and local.final_evaluation is not None
    assert isolated.final_evaluation.result == local.final_evaluation.result
    assert not leftovers()


@pytest.mark.container
def test_a_container_run_never_continues_outside_its_image(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    backend = ContainerBackend(IMAGE)
    spec = make_specification()
    report = api.run(numeric_frame, spec, runs_dir=tmp_path, backend=backend, finalize=False)
    recorded = RunStore.open(report.directory).load("environment", Environment)
    assert recorded.image == backend.image
    with pytest.raises(ValueError, match="environment changed"):
        api.finalize(report.directory)
    assert api.finalize(report.directory, backend=backend).final_evaluation is not None
    with pytest.raises(ValueError, match="--image"):  # nor is its model loaded outside
        api.predict(report.directory, numeric_frame)
    assert len(api.predict(report.directory, numeric_frame, backend=backend)) == len(numeric_frame)


PROBE = """
import json, os, pathlib, socket

def attempt(action):
    try:
        return repr(action())
    except OSError as error:
        return type(error).__name__

def connect():
    return socket.create_connection(("192.0.2.1", 80), timeout=2)

def build_pipeline(context):
    work = pathlib.Path("/work")
    raise KeyError("@" + json.dumps({
        "files": sorted(p.name for p in work.iterdir()),
        "secret": attempt(lambda: open(SECRET).read()),
        "environment": sorted(os.environ),
        "routes": open("/proc/net/route").read().splitlines()[1:],
        "connect": attempt(connect),
        "uid": os.getuid(),
        "capabilities": [l.split()[1] for l in open("/proc/self/status") if "CapEff" in l],
        "input": attempt(lambda: open("/work/labels.pkl", "ab")),
        "create": attempt(lambda: open("/work/new", "w")),
        "replace": attempt(lambda: os.remove("/work/outcome.json")),
        "root": attempt(lambda: open("/opt/new", "w")),
        "read-only root": bool(os.statvfs("/").f_flag & os.ST_RDONLY),
        "scratch": attempt(lambda: open("/tmp/new", "w").write("x")),
    }) + "@")
"""


@pytest.mark.container
def test_a_worker_sees_only_its_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("PROVIDER_API_KEY", "HTTPS_PROXY", "https_proxy"):
        monkeypatch.setenv(name, "http://user:secret@proxy.invalid")
    secret = tmp_path / "test-labels"
    secret.write_text("held out", encoding="utf-8")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    failure = execute(workspace, f"SECRET = {str(secret)!r}\n{PROBE}")
    assert failure.kind == "code-defect", failure.message
    seen = json.loads(failure.message.split("@")[1])
    assert seen["files"] == ["features.pkl", "job.json", "labels.pkl", "outcome.json", "train.pkl"]
    assert seen["secret"] == "FileNotFoundError"
    assert not {"PROVIDER_API_KEY", "HTTPS_PROXY", "https_proxy"} & set(seen["environment"])
    # A host policy may also refuse sockets, so the absent routes are the actual evidence.
    assert seen["routes"] == []
    assert seen["connect"] in ("OSError", "PermissionError")
    assert seen["uid"] != 0
    assert int(seen["capabilities"][0], 16) == 0
    for denied in ("input", "create", "replace", "root"):
        assert seen[denied] in ("OSError", "PermissionError"), denied
    assert seen["read-only root"]
    assert seen["scratch"] == "1"


@pytest.mark.container
def test_memory_is_limited(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    current, workspace = tmp_path / "current", tmp_path / "workspace"
    current.mkdir()
    workspace.mkdir()
    monkeypatch.chdir(current)
    source = FACTORY + "return len(b'1' * (900 << 20))\n"
    failure = execute(workspace, source, memory_mb=512)
    assert failure.kind == "infrastructure-failure"
    assert "137" in failure.message
    assert not list(current.iterdir())  # Podman's monitor notes the event where it was started


@pytest.mark.container
def test_processes_are_limited(tmp_path: Path) -> None:
    source = (
        "import subprocess\n" + FACTORY + "return [subprocess.Popen(['sleep', '60'])"
        " for _ in range(2000)]\n"
    )
    failure = execute(tmp_path, source)
    assert failure.kind == "code-defect" and "BlockingIOError" in failure.message


@pytest.mark.container
def test_output_files_are_limited(tmp_path: Path) -> None:
    source = (
        "import os\n" + FACTORY + "try:\n"
        "        open('/work/outcome.json', 'wb').write(bytes(3 << 20))\n"
        "    finally:\n        os._exit(3)\n"
    )
    execute(tmp_path, source, output_mb=1)
    assert 0 < (tmp_path / FILE_OUTCOME).stat().st_size <= 1 << 20


@pytest.mark.container
def test_console_output_is_reported_but_limited(tmp_path: Path) -> None:
    source = (
        "import os\n" + FACTORY + "print('x' * 9_000_000)\n"
        "    print('last words', flush=True)\n    os._exit(3)\n"
    )
    failure = execute(tmp_path, source)
    assert failure.kind == "infrastructure-failure"
    assert "status 3" in failure.message and "last words" in failure.message
    assert len(failure.message) < 5000


@pytest.mark.container
@pytest.mark.parametrize("reason", ["timeout", "cancelled"])
def test_stopped_containers_are_removed(reason: str, tmp_path: Path) -> None:
    stage(tmp_path, "import time\n" + FACTORY + "time.sleep(60)\n")
    cancel = threading.Event()
    if reason == "cancelled":
        threading.Timer(2, cancel.set).start()
    started = time.monotonic()
    seconds = 2 if reason == "timeout" else 60
    outcome = ContainerBackend(IMAGE).execute(tmp_path, seconds, cancel)
    assert isinstance(outcome, Failure) and outcome.kind == reason
    assert time.monotonic() - started < 20
    assert not leftovers()


@pytest.mark.container
def test_only_a_refit_returns_a_model(tmp_path: Path) -> None:
    source = (
        "from sklearn.linear_model import LogisticRegression\n"
        + FACTORY
        + "return LogisticRegression()\n"
    )
    for mode in ("evaluate", "refit"):
        workspace = tmp_path / mode
        workspace.mkdir()
        stage(workspace, source, mode)
        outcome = ContainerBackend(IMAGE).execute(workspace, 60, threading.Event())
        assert isinstance(outcome, Success), outcome
        assert (workspace / FILE_MODEL).exists() == (mode == "refit")


@pytest.mark.container
def test_an_unknown_image_is_never_pulled() -> None:
    with pytest.raises(ValueError, match="localhost/ageml-absent"):
        ContainerBackend("localhost/ageml-absent")


def test_a_missing_container_runtime_is_explained(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(ValueError, match="Podman"):
        ContainerBackend(IMAGE)


def test_local_runs_record_no_image() -> None:
    assert LocalBackend().image is None


@pytest.mark.container
def test_the_command_line_runs_and_finalizes_in_containers(
    numeric_frame: pd.DataFrame, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data, spec, runs = tmp_path / "data.csv", tmp_path / "spec.yaml", tmp_path / "runs"
    numeric_frame.to_csv(data, index=False)
    spec.write_text(
        "version: 1\n"
        "evaluation: {metric: accuracy}\n"
        "pipeline: [imputer, model]\n"
        "steps:\n"
        "  imputer: {candidates: {simple_imputer@1: }}\n"
        "  model: {candidates: {logistic_regression@1: }}\n",
        encoding="utf-8",
    )
    command = [
        "run",
        "--spec",
        str(spec),
        "--data",
        str(data),
        "--target",
        "target",
        "--runs-dir",
        str(runs),
        "--search-only",
    ]
    assert main([*command, "--image", IMAGE]) == 0
    (directory,) = runs.iterdir()
    assert main(["finalize", str(directory)]) == 2  # it cannot leave its image
    assert main(["finalize", str(directory), "--image", IMAGE]) == 0
    assert "test accuracy" in capsys.readouterr().out


@pytest.mark.container
def test_an_edited_pipeline_runs_in_the_container(
    numeric_frame: pd.DataFrame, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = make_specification({"alpha": [0.1, 1.0]})
    runs, folder = tmp_path / "runs", tmp_path / "edit"
    first = api.run(numeric_frame, spec, runs_dir=runs, backend=ContainerBackend(IMAGE))
    assert main(["export", str(first.directory), str(folder)]) == 0
    source = (folder / "pipeline.py").read_text(encoding="utf-8")
    (folder / "pipeline.py").write_text(f"{source}# edited\n", encoding="utf-8")
    command = ["revise", str(first.directory), "--edit", str(folder), "--image", IMAGE]
    assert main(command) == 0
    assert "0 fits reused, 2 to run again" in capsys.readouterr().out
    (second,) = [api.load_run(d) for d in runs.iterdir() if d != first.directory]
    assert [c.revision.origin for c in second.configurations] == ["human"] * 2
    assert [c.score for c in second.configurations] == [c.score for c in first.configurations]
    assert second.final_evaluation is not None and second.final_evaluation.status == "complete"


SCALER = """
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class HalfScaler(TransformerMixin, BaseEstimator):
    def __init__(self, factor=0.5):
        self.factor = factor

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float) * self.factor
"""


@pytest.mark.container
def test_written_components_are_tried_trained_and_loaded_inside(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    def script(request: LLMRequest) -> Any:
        if request.purpose == "component":
            return {"plan": "", "source": SCALER}
        return {"analysis": "", "problems": [], "verdict": "correct"}

    steps = {
        "imputer": {"candidates": {"simple_imputer": None}},
        "scaler": {"candidates": {"half_scaler": {"describe": "Halve.", "factor": [0.5]}}},
        "model": {"candidates": {"logistic_regression": None}},
    }
    generation = {"approval": "checks"}
    spec = make_specification(steps=steps, llm=LLM_SETTINGS, generation=generation)
    backend = ContainerBackend(IMAGE)
    unwritten = Specification.model_validate_json(
        spec.model_dump_json(include=set(Specification.model_fields))
    )
    inputs = Inputs.model_validate({**dict(spec.columns), "task": spec.task})
    broker = ScriptedBroker(script)
    options: dict[str, Any] = {"runs_dir": tmp_path, "backend": backend, "broker": broker}
    report = api.run(numeric_frame, unwritten, inputs, **options)
    assert report.best is not None and "HalfScaler" in report.best.source
    assert report.final_evaluation is not None and report.final_evaluation.result is not None
    found = api.predict(report.directory, numeric_frame, backend=backend)
    assert len(found) == len(numeric_frame) and not leftovers()
