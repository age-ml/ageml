"""The coordinator: admission, dispatch, commits and recovery of one run."""

import logging
import time
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from threading import Event as Flag
from typing import Literal

import pandas as pd

from ageml.backends import Backend
from ageml.compilation import assign_seeds, render, validate_bindings, validate_plan
from ageml.domain import (
    Binding,
    CodeRevision,
    Configuration,
    Failure,
    Outcome,
    Partition,
    Success,
    TrialSpec,
)
from ageml.evaluation import judge_output
from ageml.registry import METRICS
from ageml.reports import Request, fold_status
from ageml.search import Proposal
from ageml.store import AttemptState, RunState, RunStore
from ageml.verification import VerificationReport, verify
from ageml.worker import Job

REFIT_FITS = 1  # always reserved, so a search cannot consume the final refit
logger = logging.getLogger(__name__)

type EventKind = Literal[
    "configuration-admitted",
    "attempt-started",
    "attempt-succeeded",
    "attempt-failed",
    "run-ended",
    "winner-selected",
    "model-frozen",
    "test-ended",
]


@dataclass(frozen=True)
class Event:
    """Something already committed; observers can neither prevent nor alter it."""

    kind: EventKind
    run_id: str
    subject: str = ""


type Observer = Callable[[Event], None]


@dataclass(frozen=True)
class Task:
    """One fold of one trial."""

    configuration: str
    trial: TrialSpec
    fold: int
    source: str


@dataclass(frozen=True)
class Identities:
    """Fingerprints shared by every trial of a run."""

    dataset: str
    evaluation: str
    partition: str
    environment: str


class Coordinator:
    """Owns every state transition. Backend threads only execute already recorded attempts."""

    def __init__(
        self,
        store: RunStore,
        request: Request,
        data: pd.DataFrame,
        partition: Partition,
        identities: Identities,
        backend: Backend,
        observer: Observer | None,
        cancel: Flag,
    ) -> None:
        self.store, self.request, self.partition = store, request, partition
        self.identities, self.backend, self.observer = identities, backend, observer
        self.cancel = cancel
        columns = request.columns
        # Positions identify rows, whatever index labels the caller used.
        positional = data.reset_index(drop=True)
        self.features = positional[list(columns.features)]
        self.target = positional[columns.target]
        self.queue: deque[Task] = deque()
        self.active: dict[Future[Outcome], tuple[str, Task]] = {}
        self.dropped: set[str] = set()
        self.admitted: set[str] = set()
        self.verified: dict[str, tuple[str, CodeRevision, VerificationReport]] = {}
        self.trials = self.fits = 0
        self.reason = "every proposal was evaluated"
        self.earlier = store.state()[2]
        self.started = time.monotonic()

    @property
    def elapsed(self) -> float:
        return self.earlier + time.monotonic() - self.started

    def run(self, proposals: Iterator[Proposal]) -> None:
        """Recover, then execute until the proposals or a budget end, or cancellation."""
        self._recover()
        self.store.set_state("running", "", self.elapsed)
        with ThreadPoolExecutor(self.request.execution.workers) as pool:
            try:
                state = self._loop(pool, proposals)
            except BaseException:
                self.cancel.set()
                while self.active:
                    self._collect()
                self.store.set_state("interrupted", "the coordinator raised", self.elapsed)
                raise
        self.store.set_state(state, self.reason, self.elapsed)
        self._emit("run-ended")

    def _loop(self, pool: ThreadPoolExecutor, proposals: Iterator[Proposal]) -> RunState:
        workers = self.request.execution.workers
        open_ended = True
        while True:
            state = self._stopped()
            while state is None and open_ended and len(self.queue) + len(self.active) < workers:
                open_ended = self._admit(proposals)
            while state is None and self.queue and len(self.active) < workers:
                self._dispatch(pool, self.queue.popleft())
                state = self._stopped()
            if not self.active:
                return state or "complete"
            self._collect()

    def _stopped(self) -> RunState | None:
        if self.cancel.is_set():
            self.reason = "cancelled"
            return "interrupted"
        limit = self.request.budget.run_seconds
        if limit is not None and self.elapsed >= limit:
            self.reason = "the elapsed-time budget ended"
            return "budget-exhausted"
        return None

    def _affordable(self, fits: int) -> bool:
        """Queued work and the refit hold reservations; attempts have consumed theirs."""
        limit = self.request.budget.fits
        return limit is None or self.fits + len(self.queue) + fits + REFIT_FITS <= limit

    def _admit(self, proposals: Iterator[Proposal]) -> bool:
        """Reserve a complete seed and fold group, or stop admitting."""
        seeds, folds = self.request.seeds.estimator, range(len(self.partition.folds))
        if self.trials + len(seeds) > self.request.budget.trials:
            self.reason = "the trial budget ended"
            return False
        if not self._affordable(len(seeds) * len(folds)):
            self.reason = "the fit budget ended"
            return False
        proposal = next(proposals, None)
        if proposal is None:
            return False
        plan = proposal.plan
        validate_plan(plan)
        validate_bindings(plan, proposal.bindings)
        if plan.fingerprint not in self.verified:
            source, revision = render(plan)
            report = verify(source, plan)
            if not report.admitted:
                raise ValueError(f"the source of plan {plan.fingerprint} failed: {report}")
            self.verified[plan.fingerprint] = (source, revision, report)
        source, revision, report = self.verified[plan.fingerprint]
        configuration = Configuration(
            plan=plan.fingerprint,
            revision=revision.fingerprint,
            verification=report.fingerprint,
            bindings=proposal.bindings,
        )
        if configuration.fingerprint in self.admitted:
            return True
        trials = tuple(
            TrialSpec(
                dataset=self.identities.dataset,
                evaluation=self.identities.evaluation,
                partition=self.identities.partition,
                environment=self.identities.environment,
                plan=configuration.plan,
                revision=configuration.revision,
                bindings=configuration.bindings,
                estimator_seed=seed,
                seeds=assign_seeds(plan, seed),
            )
            for seed in seeds
        )
        self.store.put_artifact(source.encode())
        self.store.admit(configuration, trials, (plan, revision, report))
        self.admitted.add(configuration.fingerprint)
        self.trials += len(trials)
        self.queue.extend(
            Task(configuration.fingerprint, trial, fold, source)
            for trial in trials
            for fold in folds
        )
        self._emit("configuration-admitted", configuration.fingerprint)
        return True

    def _dispatch(self, pool: ThreadPoolExecutor, task: Task) -> None:
        attempt_id = self.store.start(task.trial.fingerprint, task.fold)
        self.fits += 1
        self._emit("attempt-started", attempt_id)
        workspace = self.store.workspace(attempt_id)
        fold, columns = self.partition.folds[task.fold], self.request.columns
        train = list(fold.train)
        Job(
            source=task.source,
            bindings=task.trial.bindings + task.trial.seeds,
            columns=columns,
            probabilities=METRICS[self.request.evaluation.metric].needs_probabilities,
        ).write(
            workspace,
            train=self.features.iloc[train],
            labels=self.target.iloc[train],
            features=self.features.iloc[list(fold.validation)],
        )
        seconds = self.request.execution.fit_seconds
        if (limit := self.request.budget.run_seconds) is not None:
            seconds = min(seconds, max(limit - self.elapsed, 0))
        future = pool.submit(self.backend.execute, workspace, seconds, self.cancel)
        self.active[future] = (attempt_id, task)

    def _collect(self) -> None:
        """Commit every outcome that is ready, before observers or retries see it."""
        for future in wait(self.active, return_when=FIRST_COMPLETED).done:
            attempt_id, task = self.active.pop(future)
            try:
                outcome = future.result()
            except Exception as error:
                outcome = Failure(kind="infrastructure-failure", message=repr(error))
            if not isinstance(outcome, Failure):
                outcome = confirm_bindings(outcome, task.trial.bindings + task.trial.seeds)
            if not isinstance(outcome, Failure):
                rows = self.partition.folds[task.fold].validation
                metric = self.request.evaluation.metric
                judged = judge_output(metric, self.target, rows, self.partition.classes, outcome)
            else:
                judged = outcome
            if isinstance(judged, Failure):
                self.store.fail(attempt_id, self._failed_state(judged), judged)
                self._after_failure(task)
            else:
                self.store.succeed(attempt_id, judged)
            self.store.discard_workspace(attempt_id)
            self._emit(
                "attempt-failed" if isinstance(judged, Failure) else "attempt-succeeded", attempt_id
            )

    def _failed_state(self, failure: Failure) -> AttemptState:
        # Running out of the run's own time says nothing about the configuration.
        limit = self.request.budget.run_seconds
        expired = failure.kind == "timeout" and limit is not None and self.elapsed >= limit
        return "cancelled" if failure.kind == "cancelled" or expired else "failed"

    def _after_failure(self, task: Task) -> None:
        attempts = [
            a
            for a in self.store.attempts()
            if (a.trial, a.fold) == (task.trial.fingerprint, task.fold)
        ]
        status = fold_status(attempts, self.request.execution.max_attempts)
        if status == "failed":
            # The group can no longer produce an aggregate, so its reservation is released.
            self.dropped.add(task.configuration)
            self.queue = deque(t for t in self.queue if t.configuration != task.configuration)
        elif task.configuration not in self.dropped and self._affordable(1):
            self.queue.appendleft(task)

    def _recover(self) -> None:
        """Requeue only unfinished work of configurations that can still complete."""
        attempts = self.store.attempts()
        self.fits = len(attempts)
        for configuration in self.store.configurations():
            self.admitted.add(configuration.fingerprint)
            trials = self.store.trials(configuration.fingerprint)
            self.trials += len(trials)
            revision = self.store.get_object(configuration.revision, CodeRevision)
            source = self.store.get_artifact(revision.source_digest).decode()
            tasks, failed = [], False
            for trial in trials:
                for fold in range(len(self.partition.folds)):
                    mine = [a for a in attempts if (a.trial, a.fold) == (trial.fingerprint, fold)]
                    status = fold_status(mine, self.request.execution.max_attempts)
                    failed |= status == "failed"
                    if status == "incomplete":
                        tasks.append(Task(configuration.fingerprint, trial, fold, source))
            if not failed and self._affordable(len(tasks)):
                self.queue.extend(tasks)

    def _emit(self, kind: EventKind, subject: str = "") -> None:
        notify(self.observer, Event(kind=kind, run_id=self.store.run_id, subject=subject))


def notify(observer: Observer | None, event: Event) -> None:
    """Deliver an event; an observer's failure is logged and changes nothing else."""
    if observer is None:
        return
    try:
        observer(event)
    except Exception:
        logger.warning("observer failed on %s", event.kind, exc_info=True)


def confirm_bindings(outcome: Success, expected: tuple[Binding, ...]) -> Outcome:
    """Accept output only from an estimator observed with exactly the requested values."""
    if outcome.observed == expected:
        return outcome
    return Failure(kind="code-defect", message="the worker did not confirm the trial's bindings")


def abandon_running(store: RunStore) -> None:
    """Close the attempts a dead coordinator left open; their work was never accepted."""
    for attempt in store.attempts():
        if attempt.state == "running":
            message = "the coordinator stopped before committing an outcome"
            failure = Failure(kind="infrastructure-failure", message=message)
            store.fail(attempt.attempt_id, "abandoned", failure)
            store.discard_workspace(attempt.attempt_id)
