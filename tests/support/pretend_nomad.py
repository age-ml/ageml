"""A Nomad cluster whose containers are folders, and whose commands are local processes."""

import base64
import json
import queue
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any


class Process:
    """A command as `alloc exec` shows it, with everything in base64."""

    def __init__(self, command: list[str]) -> None:
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        self.errors = b""
        self.messages: queue.Queue[dict[str, Any]] = queue.Queue()
        threads = [
            threading.Thread(target=self._read, args=(name,), daemon=True)
            for name in ("stdout", "stderr")
        ]
        for thread in threads:
            thread.start()
        threading.Thread(target=self._end, args=(threads,), daemon=True).start()

    def _read(self, name: str) -> None:
        stream = getattr(self.process, name)
        while data := stream.read1(1 << 16):
            if name == "stderr":
                self.errors += data
            self.messages.put({name: {"data": base64.b64encode(data).decode()}})

    def _end(self, threads: list[threading.Thread]) -> None:
        for thread in threads:
            thread.join()
        self.messages.put({"exited": True, "result": {"exit_code": self.process.wait()}})

    def send(self, message: str) -> None:
        sent = json.loads(message)["stdin"]
        assert self.process.stdin is not None
        if sent.get("close"):
            self.process.stdin.close()
        else:
            self.process.stdin.write(base64.b64decode(sent["data"]))
            self.process.stdin.flush()

    def recv(self, timeout: float | None = None) -> str:
        try:
            return json.dumps(self.messages.get(timeout=timeout))
        except queue.Empty:
            raise TimeoutError from None

    def close(self) -> None:
        pass


class PretendCluster:
    """Serves one batch job at a time; `calls` and `sent` record what it was asked."""

    def __init__(self, folder: Path, status: str = "running") -> None:
        self.folder, self.status = folder, status
        self.jobs: dict[str, dict[str, Any]] = {}
        self.stopped: list[str] = []
        self.error: OSError | None = None
        self.lost = 0  # commands still to lose
        self.commands: list[tuple[str, Process]] = []

    def call(self, method: str, path: str, body: Any = None) -> Any:
        if self.error is not None:
            raise self.error
        if method == "POST":
            self.jobs[body["Job"]["ID"]] = body["Job"]
            return {}
        name = path.removeprefix("/v1/job/").partition("/")[0]
        if method == "DELETE":
            self.stopped.append(name)
            return {}
        if path.endswith("/allocations"):
            count = self.jobs[name]["TaskGroups"][0]["Count"]
            return [{"ID": f"{name}.{i}", "ClientStatus": self.status} for i in range(count)]
        if path.startswith("/v1/client/fs/ls/"):
            return [{"Name": "ready"}]
        if path.startswith("/v1/client/fs/logs/"):
            return "no matching distribution"
        if path.startswith("/v1/allocation/"):
            return {"TaskStates": {"worker": {"Events": [{"DisplayMessage": "Exit Code: 1"}]}}}
        return {"Status": "running" if self.status == "running" else "dead"}

    def connect(self, allocation: str, command: list[str]) -> Process:
        if isinstance(self.error, PermissionError):
            raise self.error
        if self.lost:
            self.lost -= 1
            raise ConnectionError("the worker went away")
        folder = self.folder / allocation
        folder.mkdir(parents=True, exist_ok=True)
        process = Process([sys.executable, *command[1:-1], str(folder)])
        self.commands.append((allocation, process))
        return process
