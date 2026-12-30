"""Execution transports. A backend runs one staged job and reports a typed outcome."""

import contextlib
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from threading import Event
from typing import Protocol

from pydantic import ValidationError

from ageml.domain import Failure, Outcome, Success
from ageml.execution.jobs import FILE_MODEL, FILE_OUTCOME, OUTCOME, Job

__all__ = ["Backend", "ContainerBackend", "Failure", "LocalBackend", "Outcome", "Success"]

INHERITED = ("PATH", "SYSTEMROOT", "LANG", "LC_ALL")
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
POLL_SECONDS = 0.02
PROCESSES = 256
NOBODY = 65534


class Backend(Protocol):
    @property
    def image(self) -> str | None:
        """Identity of the image jobs run in, or None when they use this environment."""

    def execute(self, workspace: Path, seconds: float, cancel: Event) -> Outcome:
        """Run the job staged in an owned workspace; must be callable from several threads."""


class LocalBackend:
    """A fresh local process per job, for reviewed templates. It is not a sandbox."""

    image: str | None = None

    def __init__(self, threads: int = 1) -> None:
        self.threads = threads

    def execute(self, workspace: Path, seconds: float, cancel: Event) -> Outcome:
        environment = {name: os.environ[name] for name in INHERITED if name in os.environ}
        environment |= dict.fromkeys(THREADS, str(self.threads))
        environment |= dict.fromkeys(("TMPDIR", "TEMP", "TMP"), str(workspace))
        log = workspace / "worker.log"
        with log.open("wb") as stream:
            process = subprocess.Popen(
                [sys.executable, "-I", "-m", "ageml.execution.worker", str(workspace)],
                cwd=workspace,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=stream,
                start_new_session=True,
            )
            try:
                stopped = _wait(process, seconds, cancel)
            finally:
                _stop(process)
        if stopped is not None:
            return stopped
        return _outcome(
            workspace, process.returncode, log.read_text(encoding="utf-8", errors="replace")
        )


class ContainerBackend:
    """A fresh Podman container per job, for source nobody has reviewed.

    The container has no network, credentials or capabilities. It reads the staged inputs and
    writes only a bounded scratch space and the output files its mode calls for.
    """

    def __init__(
        self, image: str, threads: int = 1, memory_mb: int = 4096, output_mb: int = 1024
    ) -> None:
        if shutil.which("podman") is None:
            raise ValueError("container isolation needs Podman, which is not on PATH")
        found = _podman("image", "inspect", "--format", "{{.Id}}", image)
        if found.returncode:
            raise ValueError(f"no usable local image {image!r}: {found.stderr.strip()}")
        self.image: str | None = found.stdout.strip()
        self.limits = (
            f"--cpus={threads}",
            f"--memory={memory_mb}m",
            f"--memory-swap={memory_mb}m",
            f"--pids-limit={PROCESSES}",
            f"--ulimit=fsize={output_mb << 20}",
            *(f"--env={name}={threads}" for name in THREADS),
        )

    def execute(self, workspace: Path, seconds: float, cancel: Event) -> Outcome:
        job = Job.model_validate_json((workspace / "job.json").read_bytes())
        # Mounting existing files, not their directory, leaves nowhere to add files or links.
        outputs = {FILE_OUTCOME} | ({FILE_MODEL} if job.mode == "refit" else set())
        for file in outputs:
            (workspace / file).touch()
        name = f"ageml-{uuid.uuid4().hex}"
        created = _podman(
            "run",
            "--detach",
            f"--name={name}",
            f"--label=ageml={os.getpid()}",
            "--pull=never",
            "--network=none",
            "--http-proxy=false",
            "--read-only",
            "--read-only-tmpfs=false",
            "--tmpfs=/tmp:rw,mode=1777,size=256m",
            "--cap-drop=all",
            "--security-opt=no-new-privileges",
            # Conmon enforces this even if the coordinator dies.
            f"--timeout={int(seconds) + 60}",
            "--log-driver=k8s-file",
            "--log-opt=max-size=1mb",
            "--workdir=/tmp",
            *_unprivileged(workspace),
            *self.limits,
            f"--mount=type=bind,src={workspace.resolve()},dst=/work,ro=true",
            *(
                f"--mount=type=bind,src={workspace.resolve() / file},dst=/work/{file}"
                for file in sorted(outputs)
            ),
            str(self.image),
            *("python3", "-I", "-m", "ageml.execution.worker", "/work"),
            cwd=workspace,  # conmon leaves an `oom` file in its current directory
        )
        try:
            if created.returncode:
                message = f"the container did not start: {created.stderr.strip()[-2000:]}"
                return Failure(kind="infrastructure-failure", message=message)
            with subprocess.Popen(
                ["podman", "wait", name], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
            ) as waiting:
                try:
                    if (stopped := _wait(waiting, seconds, cancel)) is not None:
                        return stopped
                    status = (waiting.stdout.read() if waiting.stdout else b"").decode().strip()
                finally:
                    waiting.kill()
            logs = _podman("logs", "--tail=20", name)
            return _outcome(workspace, status, logs.stdout + logs.stderr)
        finally:
            _podman("rm", "--force", "--time=0", name)


def _podman(*arguments: str, cwd: Path | None = None) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(
        ["podman", *arguments],
        check=False,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )


def _unprivileged(workspace: Path) -> tuple[str, ...]:
    """Never be root inside: a root coordinator hands the staged files to `nobody`."""
    if os.name == "posix" and os.getuid() == 0:
        for path in (workspace, *workspace.iterdir()):
            os.chown(path, NOBODY, NOBODY)
        return (f"--user={NOBODY}:{NOBODY}",)
    return ("--userns=keep-id",)


def _wait(process: "subprocess.Popen[bytes]", seconds: float, cancel: Event) -> Failure | None:
    """Wait for a normal exit; the caller stops whatever outlives this call."""
    deadline = time.monotonic() + seconds
    while process.poll() is None:
        if cancel.wait(POLL_SECONDS):
            return Failure(kind="cancelled", message="cancelled while running")
        if time.monotonic() > deadline:
            return Failure(kind="timeout", message=f"exceeded {seconds:g} seconds")
    return None


def _outcome(workspace: Path, status: int | str, log: str) -> Outcome:
    file = workspace / FILE_OUTCOME
    content = file.read_bytes() if file.exists() else b""
    if not content:
        message = f"worker exited with status {status} and no outcome\n{log[-2000:]}"
        return Failure(kind="infrastructure-failure", message=message.strip())
    try:
        return OUTCOME.validate_json(content)
    except ValidationError as error:
        return Failure(kind="invalid-output", message=str(error))


def _stop(process: "subprocess.Popen[bytes]") -> None:
    """Kill the worker and, where process groups exist, everything it started."""
    if os.name == "posix":
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    else:
        process.kill()
    process.wait()
