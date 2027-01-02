"""Fits on a Nomad cluster give what local ones give, and its troubles do not pass for theirs."""

import base64
import io
import json
import socket
import subprocess
import sys
import tarfile
import threading
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from builders import make_specification
from pretend_nomad import PretendCluster

from ageml import api
from ageml.cli import main
from ageml.domain import ColumnRoles, Failure, Success
from ageml.execution import FILE_MODEL, Job, Mode, NomadBackend, nomad
from ageml.execution.nomad import NomadCluster, requirements

FACTORY = "def build_pipeline(context):\n    "
TREE = (
    f"{FACTORY}from sklearn.tree import DecisionTreeClassifier as T\n    return T(random_state=0)\n"
)


@pytest.fixture(autouse=True)
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nomad, "REFRESH_SECONDS", 0.01)
    monkeypatch.setattr(nomad, "RETRY_SECONDS", (0.01,))


@pytest.fixture
def cluster(tmp_path: Path) -> PretendCluster:
    return PretendCluster(tmp_path / "cluster")


def stage(workspace: Path, source: str = TREE, mode: Mode = "evaluate") -> Path:
    workspace.mkdir()
    data = pd.DataFrame({"x": [0.0, 1.0] * 5, "y": ["a", "b"] * 5})
    job = Job(mode=mode, source=source, columns=ColumnRoles(target="y"))
    job.write(workspace, train=data[["x"]], labels=data["y"], features=data[["x"]])
    return workspace


def test_a_run_on_the_cluster_reproduces_the_local_one(
    numeric_frame: pd.DataFrame, cluster: PretendCluster, tmp_path: Path
) -> None:
    spec = make_specification({"alpha": [0.1, 1.0]})
    local = api.run(numeric_frame, spec, runs_dir=tmp_path / "local")
    with NomadBackend(instances=2, slots=2, cluster=cluster) as backend:
        remote = api.run(numeric_frame, spec, runs_dir=tmp_path / "remote", backend=backend)
        predicted = api.predict(remote.directory, numeric_frame, backend=backend)
    assert remote.state == "complete"
    assert [c.score for c in remote.configurations] == [c.score for c in local.configurations]
    pd.testing.assert_frame_equal(predicted, api.predict(local.directory, numeric_frame))
    assert cluster.stopped == [*cluster.jobs]


def test_files_travel_once_and_models_come_back(cluster: PretendCluster, tmp_path: Path) -> None:
    with NomadBackend(cluster=cluster) as backend:
        for number in range(2):
            workspace = stage(tmp_path / str(number), mode="refit")
            assert isinstance(backend.execute(workspace, 60, threading.Event()), Success)
            assert (workspace / FILE_MODEL).read_bytes()
    (folder,) = (tmp_path / "cluster").iterdir()
    assert (
        len([f for f in folder.iterdir() if f.name != "alive"]) == 3
    )  # a job, and two tables that differ


def test_the_worker_stays_until_its_answer_was_received(
    cluster: PretendCluster, tmp_path: Path
) -> None:
    # Nomad drops the end of a large answer if the command that wrote it has already ended.
    connect, ended = cluster.connect, []

    def watched(allocation: str, command: list[str]) -> Any:
        process = connect(allocation, command)
        send = process.send

        def check(message: str) -> None:
            if "close" in json.loads(message)["stdin"]:
                time.sleep(1)
                ended.append(process.process.poll())
            send(message)

        process.send = check  # type: ignore[method-assign]
        return process

    cluster.connect = watched  # type: ignore[method-assign]
    with NomadBackend(cluster=cluster) as backend:
        backend.execute(stage(tmp_path / "a", mode="refit"), 60, threading.Event())
    assert ended == [None]
    assert cluster.commands[0][1].process.wait(timeout=20) == 0


def test_fits_are_shared_out_within_the_slots(cluster: PretendCluster, tmp_path: Path) -> None:
    source = f"{FACTORY}import time; time.sleep(1)\n"
    outcomes = []
    with NomadBackend(instances=2, slots=1, cluster=cluster) as backend:
        fits = [
            threading.Thread(
                target=lambda place: outcomes.append(backend.execute(place, 60, threading.Event())),
                args=(stage(tmp_path / str(number), source),),
            )
            for number in range(3)
        ]
        for fit in fits:
            fit.start()
        for fit in fits:
            fit.join()
    assert len(outcomes) == 3
    used = [allocation for allocation, _ in cluster.commands]
    assert len({*used}) == 2 and len(used) == 2  # the third fit took over a command that was free


def test_a_command_serves_one_fit_after_another_until_the_end(
    cluster: PretendCluster, tmp_path: Path
) -> None:
    # Nomad loses about one in a hundred commands as they start, so few are started.
    with NomadBackend(cluster=cluster) as backend:
        for number in range(3):
            outcome = backend.execute(stage(tmp_path / str(number)), 60, threading.Event())
            assert isinstance(outcome, Success)
        ((_, command),) = cluster.commands
        assert command.process.poll() is None
    assert command.process.wait(timeout=20) == 0


def test_commands_that_ended_between_fits_are_replaced(
    cluster: PretendCluster, tmp_path: Path
) -> None:
    with NomadBackend(slots=4, cluster=cluster) as backend:
        fits = [
            threading.Thread(
                target=backend.execute, args=(stage(tmp_path / str(n)), 60, threading.Event())
            )
            for n in range(4)
        ]
        for fit in fits:
            fit.start()
        for fit in fits:
            fit.join()
        started = len(cluster.commands)
        assert started > 3  # more than the times a fit is tried
        for _, command in cluster.commands:
            command.process.kill()
            command.process.wait()
        assert isinstance(backend.execute(stage(tmp_path / "b"), 60, threading.Event()), Success)
    assert len(cluster.commands) == started + 1


def test_time_and_cancellation_stop_the_remote_fit(cluster: PretendCluster, tmp_path: Path) -> None:
    endless = f"{FACTORY}import time; time.sleep(600)\n"
    with NomadBackend(cluster=cluster) as backend:
        late = backend.execute(stage(tmp_path / "late", endless), 1, threading.Event())
        assert isinstance(late, Failure) and late.kind == "timeout"
        cancel = threading.Event()
        threading.Timer(1.5, cancel.set).start()
        stopped = backend.execute(stage(tmp_path / "stopped", endless), 60, cancel)
        assert isinstance(stopped, Failure) and stopped.kind == "cancelled"
    worker = cluster.commands[-1][1]
    assert worker.process.wait(timeout=20) == 0, worker.errors  # it noticed, and left


def test_a_lost_connection_is_tried_again(
    cluster: PretendCluster, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with NomadBackend(cluster=cluster) as backend:
        cluster.lost = 1
        assert isinstance(backend.execute(stage(tmp_path / "a"), 60, threading.Event()), Success)
        assert "tried again" in caplog.text
    with NomadBackend(cluster=cluster) as backend:
        cluster.lost = 9
        cancel = threading.Event()
        outcome = backend.execute(stage(tmp_path / "b"), 60, cancel)
    assert isinstance(outcome, Failure) and outcome.kind == "infrastructure-failure"
    assert "went away" in outcome.message and not cancel.is_set()


def test_an_answer_that_is_not_http_counts_as_a_lost_connection() -> None:
    with socket.create_server(("127.0.0.1", 0)) as server:

        def hang_up() -> None:
            client, _ = server.accept()
            with client:
                client.recv(65536)
                client.sendall(b"not http\r\n\r\n")

        thread = threading.Thread(target=hang_up, daemon=True)
        thread.start()
        cluster = NomadCluster({"NOMAD_ADDR": f"http://127.0.0.1:{server.getsockname()[1]}"})
        with pytest.raises(ConnectionError, match="InvalidMessage"):
            cluster.connect("allocation", ["true"])
        thread.join(10)


def test_an_expired_token_leaves_a_run_that_can_be_resumed(
    numeric_frame: pd.DataFrame, cluster: PretendCluster, tmp_path: Path
) -> None:
    backend = NomadBackend(cluster=cluster)

    def expire(event: Any) -> None:
        if event.kind == "attempt-succeeded":
            cluster.error = PermissionError("Nomad: 403 token expired")

    spec = make_specification({"alpha": [0.1, 1.0, 10.0]})
    first = api.run(
        numeric_frame, spec, runs_dir=tmp_path / "runs", backend=backend, observer=expire
    )
    assert first.state == "interrupted" and "403" in str(backend.stopped)
    assert not [c for c in first.configurations if c.status == "failed"]
    cluster.error = None
    with NomadBackend(cluster=cluster) as renewed:
        last = api.resume(first.directory, backend=renewed)
    assert last.state == "complete" and len(last.configurations) == 3


def test_containers_that_cannot_start_are_explained(tmp_path: Path) -> None:
    backend = NomadBackend(cluster=PretendCluster(tmp_path, status="failed"))
    with pytest.raises(ValueError, match="Exit Code: 1; no matching distribution"):
        backend.start()


def test_an_idle_job_is_replaced(cluster: PretendCluster, tmp_path: Path) -> None:
    with NomadBackend(cluster=cluster) as backend:
        backend.start()
        cluster.status = "complete"
        fit = threading.Thread(
            target=backend.execute, args=(stage(tmp_path / "a"), 60, threading.Event())
        )
        time.sleep(0.05)
        fit.start()
        while len(cluster.jobs) < 2:
            time.sleep(0.01)
        cluster.status = "running"
        fit.join(timeout=60)
        assert not fit.is_alive()


def test_the_job_installs_these_versions_and_holds_no_secret(
    cluster: PretendCluster, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NOMAD_TOKEN", "a-secret")
    backend = NomadBackend(instances=3, slots=4, threads=2, memory_mb=1000, cluster=cluster)
    job = backend.specification("x")
    (group,) = job["TaskGroups"]
    (task,) = group["Tasks"]
    assert group["Count"] == 3
    assert task["Resources"] == {"Cores": 8, "MemoryMB": 4000}
    python = f"python:{sys.version_info.major}.{sys.version_info.minor}-slim"
    assert task["Config"]["image"].endswith(python)
    assert f"scikit-learn=={version('scikit-learn')}" in task["Config"]["args"]
    text = json.dumps(job)
    assert "a-secret" not in text and "${" not in text and "{{" not in text
    # The library travels with the job, and works from where it is unpacked.
    content = base64.b64decode(task["Templates"][0]["EmbeddedTmpl"])
    with tarfile.open(fileobj=io.BytesIO(content)) as archive:
        archive.extractall(tmp_path, filter="data")
    check = (
        f"import sys; sys.path.insert(0, {str(tmp_path)!r}); import ageml; print(ageml.__file__)"
    )
    found = subprocess.run([sys.executable, "-I", "-c", check], capture_output=True, text=True)
    assert str(tmp_path) in found.stdout


def test_allowed_libraries_are_installed_too() -> None:
    assert f"optuna=={version('optuna')}" in requirements(["optuna"])
    with pytest.raises(ValueError, match="my_own_library"):
        requirements(["my_own_library"])


def test_source_nobody_reviewed_is_refused(
    numeric_frame: pd.DataFrame, cluster: PretendCluster, tmp_path: Path
) -> None:
    spec = make_specification({"alpha": [0.1]}, generation={"source": "llm"}, llm={"model": "m"})
    with pytest.raises(ValueError, match="container"):
        api.run(numeric_frame, spec, runs_dir=tmp_path / "r", backend=NomadBackend(cluster=cluster))
    assert not cluster.jobs


def test_the_command_line_sizes_the_job_from_the_workers(
    numeric_frame: pd.DataFrame,
    cluster: PretendCluster,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(nomad, "NomadCluster", lambda: cluster)
    data = tmp_path / "data.csv"
    numeric_frame.to_csv(data, index=False)
    given = ["run", "--data", str(data), "--target", "target"]
    given += ["--assistance-mode", "off", "--home", str(tmp_path / "home"), "--track", "no"]
    given += ["--budget-trials", "2", "--execution-workers", "5", "--nomad", "2"]
    assert main([*given, "--image", "some"]) == 2
    assert "--nomad and --image" in capsys.readouterr().err
    assert main([*given, "--nomad-memory", "512"]) == 0
    assert "is ready" in capsys.readouterr().err
    (job,) = cluster.jobs.values()
    assert job["TaskGroups"][0]["Count"] == 2
    assert job["TaskGroups"][0]["Tasks"][0]["Resources"] == {"Cores": 3, "MemoryMB": 1536}


@pytest.mark.nomad
def test_a_real_cluster_reproduces_the_local_run(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    spec = make_specification({"alpha": [0.1, 1.0]})
    local = api.run(numeric_frame, spec, runs_dir=tmp_path / "local")
    with NomadBackend(memory_mb=1024, cluster=NomadCluster()) as backend:
        backend.start(print)
        remote = api.run(numeric_frame, spec, runs_dir=tmp_path / "remote", backend=backend)
    assert remote.state == "complete"
    scores = [c.score for c in local.configurations]
    assert [c.score for c in remote.configurations] == pytest.approx(scores)


@pytest.mark.nomad
def test_a_real_cluster_returns_large_models(tmp_path: Path) -> None:
    heavy = TREE.replace("    return T(random_state=0)", "    import os\n    t = T()\n    t.x = ")
    heavy = heavy.rstrip("\n") + "os.urandom(30 << 20)\n    return t\n"
    with NomadBackend(memory_mb=1024) as backend:
        for number in range(5):
            workspace = stage(tmp_path / str(number), heavy, mode="refit")
            outcome = backend.execute(workspace, 60, threading.Event())
            assert isinstance(outcome, Success), outcome
            assert (workspace / FILE_MODEL).stat().st_size > 30 << 20
