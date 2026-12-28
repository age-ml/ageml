"""Coordinator-owned run state: SQLite records referencing immutable artifacts."""

import os
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from ageml.domain import Record, digest

DATABASE_VERSION = 1


class RunStore:
    """The only writer of one owned run directory."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._artifacts = directory / "artifacts"
        self._database = directory / "state.sqlite"

    @classmethod
    def create(cls, runs_dir: Path) -> "RunStore":
        store = cls(runs_dir / uuid4().hex)
        store._artifacts.mkdir(parents=True)
        with closing(sqlite3.connect(store._database)) as connection, connection:
            connection.execute(
                "CREATE TABLE records (role TEXT PRIMARY KEY, fingerprint TEXT NOT NULL,"
                " payload TEXT NOT NULL)"
            )
            connection.execute(f"PRAGMA user_version = {DATABASE_VERSION}")
        return store

    @classmethod
    def open(cls, directory: Path) -> "RunStore":
        store = cls(directory)
        if not store._database.is_file():
            raise ValueError(f"{directory} is not an AGE-ML run directory")
        with closing(sqlite3.connect(store._database)) as connection:
            (version,) = connection.execute("PRAGMA user_version").fetchone()
        if version != DATABASE_VERSION:
            raise ValueError(f"{directory} has unsupported state version {version}")
        return store

    @property
    def run_id(self) -> str:
        return self.directory.name

    def put_artifact(self, content: bytes) -> str:
        """Durably stage content before any record refers to it."""
        name = digest(content)
        path = self._artifacts / name
        if not path.exists():
            staged = self._artifacts / f".{uuid4().hex}"
            with staged.open("xb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            staged.replace(path)
        return name

    def get_artifact(self, name: str) -> bytes:
        content = (self._artifacts / name).read_bytes()
        if digest(content) != name:
            raise ValueError(f"artifact {name} is corrupted")
        return content

    def commit(self, records: dict[str, Record]) -> None:
        """Commit a group of records atomically; an existing role is never overwritten."""
        rows = [(role, r.fingerprint, r.canonical_payload()) for role, r in records.items()]
        with closing(sqlite3.connect(self._database)) as connection, connection:
            connection.executemany("INSERT INTO records VALUES (?, ?, ?)", rows)

    def load[R: Record](self, role: str, kind: type[R]) -> R:
        record = self.find(role, kind)
        if record is None:
            raise ValueError(f"run {self.run_id} has no committed {role}")
        return record

    def find[R: Record](self, role: str, kind: type[R]) -> R | None:
        with closing(sqlite3.connect(self._database)) as connection:
            row = connection.execute(
                "SELECT fingerprint, payload FROM records WHERE role = ?", (role,)
            ).fetchone()
        if row is None:
            return None
        record = kind.model_validate_json(row[1])
        if record.fingerprint != row[0]:
            raise ValueError(f"record {role} of run {self.run_id} is corrupted")
        return record
