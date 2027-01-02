"""Serve jobs to a coordinator elsewhere: `python -I -m ageml.execution.remote FOLDER`.

Standard input and output are the connection, which takes one job after another until its input
ends. For each, the coordinator names the files of a workspace by
their digests; the answer lists those not seen before, which it then sends. The reply is the
outcome and, after a refit, the model. Files are kept in FOLDER, since most fits share their rows.
"""

import json
import os
import sys
import tempfile
import time
import zlib
from contextlib import suppress
from io import BufferedReader
from pathlib import Path
from threading import Event, Thread
from typing import Any, BinaryIO, cast

from ageml.domain import Failure, digest
from ageml.execution.backends import LocalBackend
from ageml.execution.jobs import FILE_MODEL, FILE_OUTCOME, OUTCOME

ALIVE = "alive"  # touched while in use, so that whoever started the container knows it is
BEAT_SECONDS = 10.0
KEPT_BYTES = 20 << 30
IN_USE_SECONDS = 3600


def serve(source: BufferedReader, sink: BinaryIO, folder: Path) -> None:
    while line := source.readline():
        _serve(json.loads(line), source, sink, folder)


def _serve(request: Any, source: BufferedReader, sink: BinaryIO, folder: Path) -> None:
    files: dict[str, str] = request["files"]
    if unsafe := [n for n in (*files, *files.values()) if Path(n).name != n]:
        raise ValueError(f"not a file name: {unsafe[0]}")
    done, gone = Event(), Event()
    Thread(target=_beat, args=(folder / ALIVE, done), daemon=True).start()
    missing = [d for d in dict.fromkeys(files.values()) if not _touch(folder / d)]
    sink.write(json.dumps(missing).encode() + b"\n")
    sink.flush()
    for name in missing:
        content = zlib.decompress(source.read(int(source.readline())))
        if digest(content) != name:
            raise ValueError("a file changed on its way")
        _keep(folder, name, content)
    # The coordinator sends nothing during a fit: the end of its input means it left or cancelled.
    watcher = Thread(target=_watch, args=(source, gone), daemon=True)
    watcher.start()
    # Windows keeps files of a stopped fit open for a moment; what is left goes with the container.
    with tempfile.TemporaryDirectory(
        dir=folder, prefix="job-", ignore_cleanup_errors=True
    ) as directory:
        workspace = Path(directory)
        for name, kept in files.items():
            os.link(folder / kept, workspace / name)
        backend = LocalBackend(request["threads"])
        outcome = backend.execute(workspace, request["seconds"], gone)
        model = workspace / FILE_MODEL
        fitted = FILE_MODEL not in files and not isinstance(outcome, Failure) and model.exists()
        content = zlib.compress(model.read_bytes(), 1) if fitted else b""
    done.set()
    reply = {FILE_OUTCOME: OUTCOME.dump_python(outcome, mode="json"), FILE_MODEL: len(content)}
    sink.write(json.dumps(reply).encode() + b"\n" + content)
    sink.flush()
    # Until another job or the end of the input. Nomad drops what was not yet received when a
    # command ends, and a buffer loses data if two threads read from it.
    watcher.join()


def _watch(source: BufferedReader, gone: Event) -> None:
    if not source.peek(1):  # waits, and leaves the next job to be read
        gone.set()


def _touch(file: Path) -> bool:
    """Mark a file as used, if it is there."""
    try:
        os.utime(file)
    except FileNotFoundError:
        return False
    return True


def _keep(folder: Path, name: str, content: bytes) -> None:
    """Store a file at once, since other jobs may receive the same one, and make room for it."""
    with tempfile.NamedTemporaryFile(dir=folder, prefix="part-", delete=False) as partial:
        partial.write(content)
    os.replace(partial.name, folder / name)
    found = []
    for file in folder.iterdir():
        with suppress(FileNotFoundError):  # another job may be making room too
            if file.is_file() and file.name != ALIVE:
                found.append((file.stat().st_mtime, file.stat().st_size, file))
    total = sum(size for _, size, _ in found)
    for used, size, file in sorted(found):
        if total <= KEPT_BYTES or time.time() - used < IN_USE_SECONDS:
            break
        file.unlink(missing_ok=True)
        total -= size


def _beat(file: Path, done: Event) -> None:
    file.touch()
    while not done.wait(BEAT_SECONDS):
        file.touch()


if __name__ == "__main__":
    serve(cast(BufferedReader, sys.stdin.buffer), sys.stdout.buffer, Path(sys.argv[1]))
