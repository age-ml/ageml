"""Execution transports. A backend runs one staged job and reports a typed outcome."""

import contextlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from threading import Event
from typing import Protocol

from pydantic import ValidationError

from ageml.domain import Failure, Outcome, Success
from ageml.worker import FILE_OUTCOME, OUTCOME

__all__ = ["Backend", "Failure", "LocalBackend", "Outcome", "Success"]

INHERITED = ("PATH", "SYSTEMROOT", "LANG", "LC_ALL")
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
POLL_SECONDS = 0.02


class Backend(Protocol):
    def execute(self, workspace: Path, seconds: float, cancel: Event) -> Outcome:
        """Run the job staged in an owned workspace; must be callable from several threads."""


class LocalBackend:
    """A fresh local process per job, for reviewed templates. It is not a sandbox."""

    def __init__(self, threads: int = 1) -> None:
        self.threads = threads

    def execute(self, workspace: Path, seconds: float, cancel: Event) -> Outcome:
        environment = {name: os.environ[name] for name in INHERITED if name in os.environ}
        environment |= dict.fromkeys(THREADS, str(self.threads))
        environment |= dict.fromkeys(("TMPDIR", "TEMP", "TMP"), str(workspace))
        deadline = time.monotonic() + seconds
        with (workspace / "worker.log").open("wb") as log:
            process = subprocess.Popen(
                [sys.executable, "-I", "-m", "ageml.worker", str(workspace)],
                cwd=workspace,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
            try:
                while process.poll() is None:
                    if cancel.wait(POLL_SECONDS):
                        return Failure(kind="cancelled", message="cancelled while running")
                    if time.monotonic() > deadline:
                        return Failure(kind="timeout", message=f"exceeded {seconds:g} seconds")
            finally:
                _stop(process)
        try:
            return OUTCOME.validate_json((workspace / FILE_OUTCOME).read_bytes())
        except FileNotFoundError:
            tail = (workspace / "worker.log").read_text(encoding="utf-8", errors="replace")[-2000:]
            message = f"worker exited with status {process.returncode} and no outcome\n{tail}"
            return Failure(kind="infrastructure-failure", message=message.strip())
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
