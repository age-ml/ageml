"""Coordinator-owned run state: SQLite records referencing immutable artifacts."""

import os
import shutil
import sqlite3
import time
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from pathlib import Path
from types import MappingProxyType
from typing import Literal
from uuid import uuid4

from ageml.domain import Configuration, Failure, FoldResult, Record, TrialSpec, digest
from ageml.llm import Exchange
from ageml.resources import FILE_STATE_SCHEMA
from ageml.search import Proposal

DATABASE_VERSION = 5

type RunState = Literal["running", "complete", "interrupted", "budget-exhausted"]
type AttemptState = Literal["running", "succeeded", "failed", "cancelled", "abandoned"]


class ConflictError(RuntimeError):
    """A write would replace or duplicate already accepted evidence."""


class StoreLockedError(RuntimeError):
    """Another coordinator is executing this run."""


class AttemptReport(Record):
    attempt_id: str
    trial: str
    fold: int
    state: AttemptState
    started_at: float
    finished_at: float | None = None
    failure: Failure | None = None
    result: FoldResult | None = None
    run: str | None = None  # the run that executed it, when it is reused from another


class RunStore:
    """The only writer of one owned run directory."""

    def __init__(self, directory: Path) -> None:
        directory = self.directory = directory.resolve()
        self._artifacts = directory / "artifacts"
        self._work = directory / "work"
        self._database = directory / "state.sqlite"

    @classmethod
    def create(cls, runs_dir: Path) -> "RunStore":
        store = cls(runs_dir / uuid4().hex)
        store._artifacts.mkdir(parents=True)
        store._work.mkdir()
        with closing(sqlite3.connect(store._database)) as connection:
            connection.executescript(FILE_STATE_SCHEMA.read_text(encoding="utf-8"))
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

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        """Own the run until exit; the operating system releases the lock after a crash."""
        with closing(
            sqlite3.connect(self.directory / "lock.sqlite", timeout=0, isolation_level=None)
        ) as lock:
            try:
                lock.execute("BEGIN EXCLUSIVE")
            except sqlite3.OperationalError as error:
                raise StoreLockedError(f"run {self.run_id} is already being executed") from error
            yield

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with (
            closing(sqlite3.connect(self._database, isolation_level=None)) as connection,
            connection,
        ):
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("BEGIN IMMEDIATE")
            yield connection

    def _query(self, sql: str, *parameters: object) -> list[tuple[str, ...]]:
        with closing(sqlite3.connect(self._database)) as connection:
            return connection.execute(sql, parameters).fetchall()

    # Artifacts and workspaces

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
        try:
            content = (self._artifacts / name).read_bytes()
        except FileNotFoundError:
            raise ValueError(f"artifact {name} of run {self.run_id} is missing") from None
        if digest(content) != name:
            raise ValueError(f"artifact {name} is corrupted")
        return content

    def workspace_path(self, attempt_id: str) -> Path:
        return self._work / attempt_id

    def workspace(self, attempt_id: str) -> Path:
        path = self.workspace_path(attempt_id)
        path.mkdir()
        return path

    def discard_workspace(self, attempt_id: str) -> None:
        shutil.rmtree(self._work / attempt_id, ignore_errors=True)

    # Records: one per role in a run, or many identified by content

    def commit(self, records: Mapping[str, Record]) -> None:
        """Commit singleton records atomically; an existing role is never overwritten."""
        with self._transaction() as connection:
            self._insert(connection, records)

    @staticmethod
    def _insert(connection: sqlite3.Connection, records: Mapping[str, Record]) -> None:
        rows = [(role, r.fingerprint, r.canonical_payload()) for role, r in records.items()]
        connection.executemany("INSERT INTO records VALUES (?, ?, ?)", rows)

    def load[R: Record](self, role: str, kind: type[R]) -> R:
        record = self.find(role, kind)
        if record is None:
            raise ValueError(f"run {self.run_id} has no committed {role}")
        return record

    def find[R: Record](self, role: str, kind: type[R]) -> R | None:
        rows = self._query("SELECT fingerprint, payload FROM records WHERE role = ?", role)
        return self._decode(kind, *rows[0]) if rows else None

    def find_all[R: Record](self, prefix: str, kind: type[R]) -> list[R]:
        """Records whose role is `prefix/...`, in commit order."""
        rows = self._query(
            "SELECT fingerprint, payload FROM records WHERE substr(role, 1, ?) = ? ORDER BY rowid",
            len(prefix) + 1,
            f"{prefix}/",
        )
        return [self._decode(kind, *row) for row in rows]

    def add_exchange(self, exchange: Exchange) -> None:
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO exchanges (fingerprint, payload) VALUES (?, ?)",
                (exchange.fingerprint, exchange.canonical_payload()),
            )

    def exchanges(self) -> list[Exchange]:
        rows = self._query("SELECT fingerprint, payload FROM exchanges ORDER BY ordinal")
        return [self._decode(Exchange, *row) for row in rows]

    def add_proposal(self, proposal: Proposal) -> None:
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO proposals (fingerprint, payload) VALUES (?, ?)",
                (proposal.fingerprint, proposal.canonical_payload()),
            )

    def proposals(self) -> list[Proposal]:
        rows = self._query("SELECT fingerprint, payload FROM proposals ORDER BY ordinal")
        return [self._decode(Proposal, *row) for row in rows]

    def get_object[R: Record](self, fingerprint: str, kind: type[R]) -> R:
        rows = self._query("SELECT payload FROM objects WHERE fingerprint = ?", fingerprint)
        if not rows:
            raise ValueError(f"run {self.run_id} has no {kind.__name__} {fingerprint}")
        return self._decode(kind, fingerprint, *rows[0])

    def _decode[R: Record](self, kind: type[R], fingerprint: str, payload: str) -> R:
        record = kind.model_validate_json(payload)
        if record.fingerprint != fingerprint:
            raise ValueError(f"{kind.__name__} {fingerprint} of run {self.run_id} is corrupted")
        return record

    # Lifecycle

    def set_state(self, state: RunState, reason: str, elapsed: float) -> None:
        with self._transaction() as connection:
            connection.execute(
                "UPDATE run SET state=?, reason=?, elapsed=?", (state, reason, elapsed)
            )

    def state(self) -> tuple[RunState, str, float]:
        with closing(sqlite3.connect(self._database)) as connection:
            state, reason, elapsed = connection.execute(
                "SELECT state, reason, elapsed FROM run"
            ).fetchone()
        return state, reason, elapsed

    def admit(
        self,
        configuration: Configuration,
        trials: tuple[TrialSpec, ...],
        uses: tuple[Record, ...],
        reused: tuple[AttemptReport, ...] = (),
    ) -> None:
        """Commit a configuration, its complete seed group and the records they refer to.

        A derived run also commits the finished attempts it keeps from an earlier one.
        """
        owner = configuration.fingerprint
        with self._transaction() as connection:
            connection.executemany(
                "INSERT OR IGNORE INTO objects VALUES (?, ?)",
                [(record.fingerprint, record.canonical_payload()) for record in uses],
            )
            connection.execute(
                "INSERT INTO configurations (fingerprint, payload) VALUES (?, ?)",
                (owner, configuration.canonical_payload()),
            )
            connection.executemany(
                "INSERT INTO trials (fingerprint, configuration, payload) VALUES (?, ?, ?)",
                [(trial.fingerprint, owner, trial.canonical_payload()) for trial in trials],
            )
            connection.executemany(
                "INSERT INTO attempts (attempt_id, trial, fold, state, started_at, finished_at,"
                " failure, result, run) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        *(a.attempt_id, a.trial, a.fold, a.state, a.started_at, a.finished_at),
                        a.failure and a.failure.canonical_payload(),
                        a.result and a.result.canonical_payload(),
                        a.run,
                    )
                    for a in reused
                ],
            )

    def configurations(self) -> list[Configuration]:
        rows = self._query("SELECT fingerprint, payload FROM configurations ORDER BY ordinal")
        return [self._decode(Configuration, *row) for row in rows]

    def trials(self, configuration: str) -> list[TrialSpec]:
        rows = self._query(
            "SELECT fingerprint, payload FROM trials WHERE configuration = ? ORDER BY ordinal",
            configuration,
        )
        return [self._decode(TrialSpec, *row) for row in rows]

    def start(self, trial: str, fold: int) -> str:
        """Record an attempt before any of its work begins."""
        attempt_id = uuid4().hex
        with self._transaction() as connection:
            try:
                connection.execute(
                    "INSERT INTO attempts (attempt_id, trial, fold, state, started_at)"
                    " VALUES (?, ?, ?, 'running', ?)",
                    (attempt_id, trial, fold, time.time()),
                )
            except sqlite3.IntegrityError as error:
                message = f"fold {fold} of trial {trial} is running or already accepted"
                raise ConflictError(message) from error
        return attempt_id

    def succeed(
        self,
        attempt_id: str,
        result: FoldResult | None,
        records: Mapping[str, Record] = MappingProxyType({}),
    ) -> None:
        """Accept a result together with any singleton records it establishes."""
        self._finish(attempt_id, "succeeded", None, result, records)

    def fail(self, attempt_id: str, state: AttemptState, failure: Failure) -> None:
        self._finish(attempt_id, state, failure, None)

    def _finish(
        self,
        attempt_id: str,
        state: AttemptState,
        failure: Failure | None,
        result: FoldResult | None,
        records: Mapping[str, Record] = MappingProxyType({}),
    ) -> None:
        payloads = [r.canonical_payload() if r is not None else None for r in (failure, result)]
        with self._transaction() as connection:
            current = connection.execute(
                "SELECT state, failure, result FROM attempts WHERE attempt_id = ?", (attempt_id,)
            ).fetchone()
            if current == (state, *payloads):
                return
            if current is None or current[0] != "running":
                raise ConflictError(f"attempt {attempt_id} cannot become {state}: {current}")
            connection.execute(
                "UPDATE attempts SET state=?, failure=?, result=?, finished_at=?"
                " WHERE attempt_id=?",
                (state, *payloads, time.time(), attempt_id),
            )
            self._insert(connection, records)

    def attempts(self) -> list[AttemptReport]:
        with closing(sqlite3.connect(self._database)) as connection:
            rows = connection.execute(
                "SELECT attempt_id, trial, fold, state, started_at, finished_at, failure, result,"
                " run FROM attempts ORDER BY ordinal"
            ).fetchall()
        return [
            AttemptReport(
                attempt_id=attempt_id,
                trial=trial,
                fold=fold,
                state=state,
                started_at=started_at,
                finished_at=finished_at,
                failure=Failure.model_validate_json(failure) if failure else None,
                result=FoldResult.model_validate_json(result) if result else None,
                run=run,
            )
            for (
                attempt_id,
                trial,
                fold,
                state,
                started_at,
                finished_at,
                failure,
                result,
                run,
            ) in rows
        ]
