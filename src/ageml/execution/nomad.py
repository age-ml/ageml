"""Fits on a Nomad cluster, in containers made from a stock Python image.

One batch job keeps a few containers alive. Each installs the coordinator's own package versions
once, then receives fits through Nomad's `alloc exec`. Nothing else is needed: no registry, shared
storage or open port on the workers. Containers that nobody uses end by themselves.
"""

import atexit
import base64
import binascii
import hashlib
import io
import json
import logging
import os
import ssl
import sys
import tarfile
import time
import uuid
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, suppress
from importlib.metadata import PackageNotFoundError, distribution, packages_distributions, version
from itertools import chain
from pathlib import Path
from threading import Condition, Event
from typing import Any, Protocol, Self
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from ageml.domain import Failure, Outcome
from ageml.execution.jobs import FILE_MODEL, FILE_OUTCOME, OUTCOME

__all__ = ["Cluster", "Connection", "NomadBackend", "NomadCluster", "default_image"]

logger = logging.getLogger(__name__)

# The WebSocket library logs a server that hangs up first as an internal error. Whatever is lost is
# raised to `execute`, which reports it.
QUIET = logging.getLogger(f"{__name__}.connection")
QUIET.setLevel(logging.CRITICAL)

# The same as Docker Hub's official image, without its limit on anonymous downloads.
IMAGES = "public.ecr.aws/docker/library/python"
PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "pydantic")
OPTIONAL = ("imbalanced-learn",)
TASK = "worker"
FOLDER = "/tmp/ageml"
READY = "ready"
IDLE_SECONDS = 900
PATIENCE_SECONDS = 900  # for a container, once the run has started
GRACE_SECONDS = 600  # to move files, besides the time of the fit
REFRESH_SECONDS = 2.0
RETRY_SECONDS = (1.0, 5.0, 15.0, 30.0)
CHUNK = 1 << 18

# Nomad itself expands dollar signs followed by braces, so the script has none.
SCRIPT = f"""set -eu
mkdir -p {FOLDER}
python -m pip install -q --no-cache-dir --only-binary=:all: --root-user-action=ignore \
  --disable-pip-version-check "$@"
site=$(python -c 'import site; print(site.getsitepackages()[0])')
base64 -d /local/ageml.b64 | tar xz -C "$site"
python -I -c 'import ageml.execution.remote, ageml.execution.worker, sklearn.pipeline'
touch {FOLDER}/alive /local/{READY}
while [ $(( $(date +%s) - $(stat -c %Y {FOLDER}/alive) )) -lt {IDLE_SECONDS} ]; do sleep 5; done
"""


class Connection(Protocol):
    """A command running in a container, as the messages of `alloc exec`."""

    def send(self, message: str) -> None: ...

    def recv(self, timeout: float | None = None) -> str | bytes:
        """The next message; TimeoutError if there is none yet."""

    def close(self) -> None: ...


class Cluster(Protocol):
    def call(self, method: str, path: str, body: object = None) -> Any:
        """One request to Nomad's API; PermissionError if the token is refused."""

    def connect(self, allocation: str, command: list[str]) -> Connection:
        """Start a command in the worker's container."""


class NomadCluster:
    """A cluster reached as Nomad's own command line does, with the same variables."""

    def __init__(self, environment: Mapping[str, str] = os.environ) -> None:
        self.address = environment.get("NOMAD_ADDR", "http://127.0.0.1:4646").rstrip("/")
        self.namespace = environment.get("NOMAD_NAMESPACE", "default")
        self._token = environment.get("NOMAD_TOKEN", "")
        self._tls = None
        if self.address.startswith("https:"):
            self._tls = ssl.create_default_context(cafile=environment.get("NOMAD_CACERT") or None)

    def _url(self, path: str, **query: str) -> str:
        return f"{self.address}{path}?{urlencode({'namespace': self.namespace, **query})}"

    def call(self, method: str, path: str, body: object = None) -> Any:
        path, _, query = path.partition("?")
        url = self._url(path) + (f"&{query}" if query else "")
        data = None if body is None else json.dumps(body).encode()
        request = Request(url, data, {"X-Nomad-Token": self._token}, method=method)
        try:
            with urlopen(request, context=self._tls, timeout=60) as reply:
                content = reply.read()
        except HTTPError as error:
            message = f"Nomad: {error.code} {error.read(300).decode(errors='replace').strip()}"
            raise (PermissionError if error.code in (401, 403) else OSError)(message) from None
        except URLError as error:
            raise ConnectionError(f"Nomad at {self.address}: {error.reason}") from None
        try:
            return json.loads(content) if content else None
        except json.JSONDecodeError:
            return content.decode(errors="replace")  # logs are plain text

    def connect(self, allocation: str, command: list[str]) -> Connection:
        from websockets.exceptions import InvalidStatus
        from websockets.sync.client import connect

        path = f"/v1/client/allocation/{allocation}/exec"
        url = self._url(path, task=TASK, tty="false", command=json.dumps(command))
        with _connected():
            try:
                opening: Any = connect(
                    "ws" + url.removeprefix("http"),
                    ssl=self._tls,
                    additional_headers={"X-Nomad-Token": self._token},
                    max_size=None,
                    open_timeout=60,
                    ping_interval=30,
                    ping_timeout=120,
                    logger=QUIET,
                )
                connection: Connection = opening.__enter__()  # closed by whoever uses it
            except InvalidStatus as error:
                refused = error.response.status_code in (401, 403)
                raise (PermissionError if refused else OSError)(f"Nomad: {error}") from None
        return connection


class NomadBackend:
    """Fits in containers of a Nomad job, for reviewed templates.

    They have a network, to install packages, so they do not isolate source nobody reviewed.
    The job starts at the first fit, or with `start`, which also waits for it; leave the `with`
    block or call `close` to stop it.
    """

    image: str | None = None

    def __init__(
        self,
        instances: int = 1,
        slots: int = 1,
        threads: int = 1,
        memory_mb: int = 4096,
        image: str | None = None,
        libraries: Iterable[str] = (),
        cluster: Cluster | None = None,
    ) -> None:
        """Keep `instances` containers for `slots` fits each; `memory_mb` is for one fit."""
        if cluster is None:
            try:
                version("websockets")
            except PackageNotFoundError:
                raise ValueError("Nomad needs another package: install age-ml[nomad]") from None
        self.cluster = cluster or NomadCluster()
        self.instances, self.slots, self.threads = instances, slots, threads
        self.memory_mb, self.base = memory_mb, image or default_image()
        self.requirements = requirements(libraries)
        self.stopped: str | None = None  # why the cluster cannot be used any more
        self._job: str | None = None
        self._load: dict[str, int] = {}  # fits in each container that is ready
        self._idle: dict[str, list[_Stream]] = {}  # commands that wait for another fit
        self._refreshed = 0.0
        self._free = Condition()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def start(self, tell: Callable[[str], object] = logger.info) -> None:
        """Submit the job and wait until a container is ready, however long the queue."""
        tell(f"nomad: waiting for {self.instances} x {self.slots} slots ({self.base})")
        with self._free:
            while not self._load:
                self._refresh()
                if not self._load:
                    self._free.wait(REFRESH_SECONDS)
        tell(f"nomad: job {self._job} is ready")

    def close(self) -> None:
        """Stop the job; the cluster's own clean-up removes what is left of it."""
        with self._free:
            job, self._job, self._load = self._job, None, {}
            idle, self._idle = self._idle, {}
        for stream in chain.from_iterable(idle.values()):
            stream.close()
        atexit.unregister(self.close)
        if job is not None:
            try:
                self._call("DELETE", f"/v1/job/{job}")
            except OSError as error:
                logger.warning("job %s was not stopped, and ends when idle: %s", job, error)

    def execute(self, workspace: Path, seconds: float, cancel: Event) -> Outcome:
        """Run one fit, again elsewhere if its container is lost.

        When Nomad itself cannot be used, fits say nothing about what they try. The run is then
        cancelled rather than failed, so that it can be resumed.
        """
        lost = ""
        for _ in range(3):
            try:
                with self._slot(cancel) as allocation:
                    if allocation is None:
                        return Failure(kind="cancelled", message="cancelled while waiting")
                    try:
                        return self._serve(allocation, workspace, seconds, cancel)
                    except PermissionError:
                        raise
                    except (OSError, EOFError, ValueError, zlib.error) as error:
                        lost = f"{type(error).__name__}: {error}"
                        logger.warning("a fit was lost, and is tried again: %s", lost)
                        with self._free:  # whatever broke this connection may have broken them
                            idle = self._idle.pop(allocation, [])
                        for stream in idle:
                            stream.close()
            except (OSError, ValueError) as error:
                self.stopped = str(error)
                logger.warning("the run stops, and can be resumed: %s", error)
                cancel.set()
                return Failure(kind="cancelled", message=self.stopped)
            if cancel.wait(REFRESH_SECONDS):
                return Failure(kind="cancelled", message="cancelled while running")
        return Failure(kind="infrastructure-failure", message=f"the fit was lost ({lost})")

    @contextmanager
    def _slot(self, cancel: Event) -> Iterator[str | None]:
        """Reserve the least busy container, or none if cancelled first."""
        deadline = time.monotonic() + PATIENCE_SECONDS
        with self._free:
            while True:
                if cancel.is_set():
                    chosen = None
                    break
                self._refresh()
                chosen = min(self._load, key=lambda item: self._load[item], default=None)
                if chosen is not None and self._load[chosen] < self.slots:
                    self._load[chosen] += 1
                    break
                if chosen is not None:  # busy, not missing
                    deadline = time.monotonic() + PATIENCE_SECONDS
                elif time.monotonic() > deadline:
                    raise TimeoutError("no container became ready in time")
                self._free.wait(1)
        try:
            yield chosen
        finally:
            with self._free:
                if chosen in self._load:
                    self._load[chosen] -= 1
                self._free.notify()

    def _refresh(self) -> None:
        """Find which containers are ready, submitting the job if there is none."""
        if time.monotonic() - self._refreshed < REFRESH_SECONDS:
            return
        if self._job is None:
            self._submit()
        found = self._call("GET", f"/v1/job/{self._job}/allocations") or []
        running = {a["ID"] for a in found if a["ClientStatus"] == "running"}
        self._load = {
            name: self._load.get(name, 0)
            for name in running
            if name in self._load or self._is_ready(name)
        }
        ended = found and not running
        if ended and self._call("GET", f"/v1/job/{self._job}")["Status"] == "dead":
            failed = next((a["ID"] for a in found if a["ClientStatus"] == "failed"), None)
            if failed is not None:
                raise ValueError(f"the containers did not start: {self._explain(failed)}")
            self._job = None  # unused for a while, so it ended; the next call starts another
            return
        self._refreshed = time.monotonic()

    def _submit(self) -> None:
        name = f"ageml-{uuid.uuid4().hex[:12]}"
        self._call("POST", "/v1/jobs", {"Job": self.specification(name)})
        self._job = name
        atexit.register(self.close)

    def _is_ready(self, allocation: str) -> bool:
        with suppress(OSError):  # its folder may not exist yet
            path = f"/v1/client/fs/ls/{allocation}?path={TASK}/local"
            return any(item["Name"] == READY for item in self.cluster.call("GET", path) or [])
        return False

    def _explain(self, allocation: str) -> str:
        found = self._call("GET", f"/v1/allocation/{allocation}")
        states = (found.get("TaskStates") or {}).values()
        events = [e["DisplayMessage"] for s in states for e in s["Events"] or []]
        log = ""
        with suppress(OSError):
            query = f"task={TASK}&type=stderr&plain=true&origin=end&offset=2000"
            log = str(self.cluster.call("GET", f"/v1/client/fs/logs/{allocation}?{query}") or "")
        return "; ".join(filter(None, (*events[-4:], log.strip())))

    def _call(self, method: str, path: str, body: object = None) -> Any:
        """Call Nomad, patiently unless it refuses the token."""
        for delay in RETRY_SECONDS:
            try:
                return self.cluster.call(method, path, body)
            except PermissionError:
                raise
            except OSError as error:
                logger.info("trying again in %g seconds: %s", delay, error)
                time.sleep(delay)
        return self.cluster.call(method, path, body)

    def _serve(self, allocation: str, workspace: Path, seconds: float, cancel: Event) -> Outcome:
        # Hashed in pieces: many fits wait at once, and usually the worker has their rows.
        names = {file.name: _digest(file) for file in workspace.iterdir() if file.is_file()}
        places = {name: workspace / file for file, name in names.items()}
        # Nomad loses about 1% of commands as they start, so each serves many fits.
        with self._free:
            idle = self._idle.get(allocation)
            stream = idle.pop() if idle else None
        if stream is None:
            command = ["python", "-I", "-m", "ageml.execution.remote", FOLDER]
            stream = _Stream(self.cluster.connect(allocation, command))
        stream.cancel, stream.deadline = cancel, time.monotonic() + seconds + GRACE_SECONDS
        reusable = False
        try:
            request = {"files": names, "seconds": seconds, "threads": self.threads}
            stream.write(json.dumps(request).encode() + b"\n")
            for name in json.loads(stream.line()):
                packed = zlib.compress(places[name].read_bytes(), 1)
                stream.write(b"%d\n" % len(packed) + packed)
            reply = json.loads(stream.line())
            model = stream.read(reply[FILE_MODEL])
            with self._free:
                if reusable := allocation in self._load:
                    self._idle.setdefault(allocation, []).append(stream)
        except InterruptedError:
            return Failure(kind="cancelled", message="cancelled while running")
        finally:
            if not reusable:
                stream.close()
        outcome = OUTCOME.validate_python(reply[FILE_OUTCOME], strict=False)
        if model:
            (workspace / FILE_MODEL).write_bytes(zlib.decompress(model))
        return outcome

    def specification(self, name: str) -> dict[str, Any]:
        """The batch job, as Nomad's API takes it. It holds no credentials and no data."""
        retry = {"Attempts": 2, "Interval": 86_400 * 10**9, "Delay": 15 * 10**9, "Mode": "fail"}
        task = {
            "Name": TASK,
            "Driver": "docker",
            "Config": {
                "image": self.base,
                "command": "sh",
                "args": ["-c", SCRIPT, "sh", *self.requirements],
            },
            "Templates": [{"DestPath": "local/ageml.b64", "EmbeddedTmpl": package()}],
            "Resources": {
                "Cores": self.slots * self.threads,
                "MemoryMB": self.slots * self.memory_mb,
            },
        }
        group = {
            "Name": "workers",
            "Count": self.instances,
            "RestartPolicy": retry,
            "ReschedulePolicy": {"Attempts": 1, "Interval": 86_400 * 10**9, "Unlimited": False},
            "Tasks": [task],
        }
        return {
            "ID": name,
            "Name": name,
            "Type": "batch",
            "Datacenters": ["*"],
            "TaskGroups": [group],
        }


class _Stream:
    """Bytes to and from a remote command; each fit sets its own deadline and way to cancel."""

    def __init__(self, connection: Connection) -> None:
        self.connection, self.cancel, self.deadline = connection, Event(), 0.0
        self.ready, self.errors = bytearray(), bytearray()

    def write(self, content: bytes) -> None:
        for start in range(0, len(content), CHUNK):
            if self.cancel.is_set():
                raise InterruptedError
            part = base64.b64encode(content[start : start + CHUNK]).decode()
            self._send({"stdin": {"data": part}})

    def line(self) -> bytes:
        while (end := self.ready.find(b"\n")) < 0:
            self._receive()
        return self._take(end + 1)

    def read(self, size: int) -> bytes:
        while len(self.ready) < size:
            self._receive()
        return self._take(size)

    def close(self) -> None:
        """End the command's input, which also stops a fit that still runs."""
        with suppress(OSError, EOFError):
            self._send({"stdin": {"close": True}})
        self.connection.close()

    def _take(self, size: int) -> bytes:
        taken = bytes(self.ready[:size])
        del self.ready[:size]
        return taken

    def _send(self, message: object) -> None:
        with _connected():
            self.connection.send(json.dumps(message))

    def _receive(self) -> None:
        if self.cancel.is_set():
            raise InterruptedError
        if time.monotonic() > self.deadline:
            raise TimeoutError("no answer in time")
        try:
            with _connected():
                message = json.loads(self.connection.recv(timeout=0.5))
        except TimeoutError:
            return
        for name, buffer in (("stdout", self.ready), ("stderr", self.errors)):
            if data := (message.get(name) or {}).get("data"):
                try:
                    buffer += base64.b64decode(data)
                except binascii.Error as error:
                    raise OSError(f"malformed output: {error}") from None
        if message.get("exited") and b"\n" not in self.ready:
            tail = self.errors[-1000:].decode(errors="replace").strip()
            raise EOFError(f"the command ended early: {tail}")


@contextmanager
def _connected() -> Iterator[None]:
    """Report a closed WebSocket as any other lost connection."""
    try:
        yield
    except (OSError, EOFError):
        raise
    except Exception as error:
        raise ConnectionError(f"{type(error).__name__}: {error}") from None


def _digest(file: Path) -> str:
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def default_image() -> str:
    """The stock image with this interpreter's version, so that pickles agree."""
    return f"{IMAGES}:{sys.version_info.major}.{sys.version_info.minor}-slim"


def requirements(libraries: Iterable[str] = ()) -> list[str]:
    """What workers install: the versions in use here, also of the `libraries` allowed."""
    names = [*PACKAGES]
    for name in OPTIONAL:
        with suppress(PackageNotFoundError):
            distribution(name)
            names.append(name)
    published = packages_distributions()
    for library in libraries:
        if library not in published:
            raise ValueError(f"{library} is not an installed package, so workers cannot install it")
        names += published[library]
    return [f"{name}=={version(name)}" for name in dict.fromkeys(names)]


def package() -> str:
    """This very library as text, since the version in use may not be published."""
    import ageml

    root = Path(str(ageml.__file__)).parent
    files = [f for f in sorted(root.rglob("*")) if f.is_file() and "__pycache__" not in f.parts]
    content = io.BytesIO()
    with tarfile.open(fileobj=content, mode="w:gz") as archive:
        for file in files:
            archive.add(file, f"ageml/{file.relative_to(root).as_posix()}")
        metadata = (distribution("age-ml").read_text("METADATA") or "").encode()
        entry = tarfile.TarInfo(f"age_ml-{version('age-ml')}.dist-info/METADATA")
        entry.size = len(metadata)
        archive.addfile(entry, io.BytesIO(metadata))
    return base64.b64encode(content.getvalue()).decode()
