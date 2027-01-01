"""Serve one job to a coordinator elsewhere: `python -I -m ageml.execution.remote FOLDER`.

Standard input and output are the connection. The coordinator names the files of a workspace by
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
from pathlib import Path
from threading import Event, Thread
from typing import BinaryIO

from ageml.domain import Failure, digest
from ageml.execution.backends import LocalBackend
from ageml.execution.jobs import FILE_MODEL, FILE_OUTCOME, OUTCOME

ALIVE = "alive"  # touched while in use, so that whoever started the container knows it is
BEAT_SECONDS = 10.0
KEPT_BYTES = 20 << 30
IN_USE_SECONDS = 3600
FAREWELL_SECONDS = 600


def serve(source: BinaryIO, sink: BinaryIO, folder: Path) -> None:
    request = json.loads(source.readline())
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
    # The coordinator sends nothing else: the end of its input means that it left or cancelled.
    Thread(target=_watch, args=(source, gone), daemon=True).start()
    with tempfile.TemporaryDirectory(dir=folder, prefix="job-") as directory:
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
    gone.wait(FAREWELL_SECONDS)  # Nomad drops what was not yet received when a command ends


def _watch(source: BinaryIO, gone: Event) -> None:
    source.read(1)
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
    serve(sys.stdin.buffer, sys.stdout.buffer, Path(sys.argv[1]))
    os._exit(0)  # a thread still waits for input, which would block a normal exit
