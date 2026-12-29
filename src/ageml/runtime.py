"""The coordinator: admission, dispatch, commits and recovery of one run."""

import logging
import time
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from threading import Event as Flag
from typing import Any, Literal

import pandas as pd

from ageml.backends import Backend
from ageml.compilation import assign_seeds, render, validate_bindings, validate_plan
from ageml.domain import (
    Binding,
    CodeRevision,
    Configuration,
    DatasetSnapshot,
    Environment,
    Failure,
    Outcome,
    Partition,
    PipelinePlan,
    Success,
    TrialSpec,
)
from ageml.evaluation import aggregate, judge_output, reference
from ageml.generation import Generation, generate
from ageml.llm import Broker, Journal
from ageml.registry import METRICS
from ageml.reports import Request, fold_status
from ageml.search import Key, Proposal, Search, identify
from ageml.settings import Seeds
from ageml.store import AttemptState, RunState, RunStore
from ageml.verification import VerificationReport, verify
from ageml.worker import Job

REFIT_FITS = 1  # always reserved, so a search cannot consume the final refit
UNTRUSTED = "source that no one reviewed runs only in a container; pass a backend or image"
logger = logging.getLogger(__name__)

type EventKind = Literal[
    "generation-ended",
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
    directory: Path
    subject: str = ""

    @property
    def run_id(self) -> str:
        return self.directory.name


type Observer = Callable[[Event], None]


@dataclass(frozen=True)
class Task:
    """One fold of one trial."""

    configuration: str
    trial: TrialSpec
    fold: int
    source: str


@dataclass
class Group:
    """The fold scores one configuration still needs before it has an aggregate."""

    proposal: Proposal
    trials: dict[str, list[float | None]]

    @property
    def score(self) -> float | None:
        return aggregate([aggregate(folds) for folds in self.trials.values()])


@dataclass(frozen=True)
class Identities:
    """Fingerprints shared by every trial of a run."""

    dataset: str
    evaluation: str
    partition: str
    environment: str

    @classmethod
    def of(
        cls,
        request: Request,
        dataset: DatasetSnapshot,
        split: Partition,
        environment: Environment,
    ) -> "Identities":
        return cls(
            dataset=dataset.fingerprint,
            evaluation=request.evaluation.fingerprint,
            partition=split.fingerprint,
            environment=environment.fingerprint,
        )


def trial_specs(
    configuration: Configuration, plan: PipelinePlan, identities: Identities, seeds: Seeds
) -> tuple[TrialSpec, ...]:
    """The complete seed group of a configuration."""
    return tuple(
        TrialSpec(
            dataset=identities.dataset,
            evaluation=identities.evaluation,
            partition=identities.partition,
            environment=identities.environment,
            plan=configuration.plan,
            revision=configuration.revision,
            bindings=configuration.bindings,
            estimator_seed=seed,
            seeds=assign_seeds(plan, seed),
        )
        for seed in seeds.estimator
    )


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
        search: Search,
        broker: Broker | None = None,
    ) -> None:
        self.store, self.request, self.partition = store, request, partition
        self.identities, self.backend, self.observer = identities, backend, observer
        self.search, self.broker = search, broker
        self.recorded = {key for key, _ in search.history}
        self.journal = Journal(request.budget.llm_requests, store.exchanges(), store.add_exchange)
        self.cancel = cancel
        columns = request.columns
        # Positions identify rows, whatever index labels the caller used.
        positional = data.reset_index(drop=True)
        self.features = positional[list(columns.features)]
        self.target = reference(positional, columns, request.task, partition)
        self.queue: deque[Task] = deque()
        self.active: dict[Future[Outcome], tuple[str, Task]] = {}
        self.generating: dict[Future[Generation], str] = {}
        self.waiting: list[Proposal] = []  # admissible, but their source is still being written
        self.dropped: set[str] = set()
        self.groups: dict[str, Group] = {}
        self.admitted: set[Key] = set()
        self.verified: dict[str, tuple[str, CodeRevision, VerificationReport]] = {}
        self.trials = self.fits = 0
        self.reason = "every proposal was evaluated"
        self.earlier = store.state()[2]
        self.started = time.monotonic()

    @property
    def elapsed(self) -> float:
        return self.earlier + time.monotonic() - self.started

    def run(self) -> None:
        """Recover, then execute until the proposals or a budget end, or cancellation."""
        self._recover()
        self.store.set_state("running", "", self.elapsed)
        requests = self.broker.llm.max_inflight if self.broker else 1
        with (
            ThreadPoolExecutor(requests) as self.writers,
            ThreadPoolExecutor(self.request.execution.workers) as pool,
        ):
            try:
                state = self._loop(pool)
            except BaseException:
                self.cancel.set()
                while self.active or self.generating:
                    self._collect()
                self.store.set_state("interrupted", "the coordinator raised", self.elapsed)
                raise
        self.store.set_state(state, self.reason, self.elapsed)
        self._emit("run-ended")

    def _loop(self, pool: ThreadPoolExecutor) -> RunState:
        workers = self.request.execution.workers
        while True:
            state = self._stopped()
            while (
                state is None
                and len(self.queue) + len(self.active) < workers
                and len(self.waiting) < workers
                and self._admit()
            ):
                pass
            while state is None and self.queue and len(self.active) < workers:
                self._dispatch(pool, self.queue.popleft())
                state = self._stopped()
            if not self.active and not self.generating:
                return state or "complete"
            self._collect()

    def _stopped(self) -> RunState | None:
        if self.cancel.is_set():
            self.reason = "cancelled"
            return "interrupted"
        if self._stopping:
            self.reason = "the elapsed-time budget ended"
            return "budget-exhausted"
        return None

    def _affordable(self, fits: int) -> bool:
        """Queued and waiting work and the refit hold reservations; attempts consumed theirs."""
        limit = self.request.budget.fits
        waiting = len(self.waiting) * self._group
        return limit is None or self.fits + len(self.queue) + waiting + fits + REFIT_FITS <= limit

    @property
    def _group(self) -> int:
        """Fits of one configuration: every estimator seed on every fold."""
        return len(self.request.seeds.estimator) * len(self.partition.folds)

    def _admit(self) -> bool:
        """Reserve a complete seed and fold group, or report that nothing can enter now."""
        seeds = len(self.request.seeds.estimator)
        if self.trials + (len(self.waiting) + 1) * seeds > self.request.budget.trials:
            self.reason = "the trial budget ended"
            return False
        if not self._affordable(self._group):
            self.reason = "the fit budget ended"
            return False
        proposal = self.search.ask()
        if proposal is None:  # or a batch is unfinished, and this is asked again after it
            self.reason = "every proposal was evaluated"
            return False
        plan = proposal.plan
        key = identify(plan.fingerprint, proposal.bindings)
        if key in self.admitted:
            return True
        validate_plan(plan)
        validate_bindings(plan, proposal.bindings)
        if key not in self.recorded:
            self.store.add_proposal(proposal)
        if plan.fingerprint in self.verified or self._sourced(plan):
            self._enter(proposal)
        else:
            self.waiting.append(proposal)
        return True

    def _sourced(self, plan: PipelinePlan) -> bool:
        """Whether verified source is available now; otherwise see that it is being written."""
        name = plan.fingerprint
        if self.request.generation.source == "template":
            source, revision = render(plan)
            report = verify(source, plan)
            if not report.admitted:
                raise ValueError(f"the source of plan {name} failed: {report}")
            self.verified[name] = (source, revision, report)
        elif name not in self.generating.values():
            if (broker := self.broker) is None:
                raise ValueError("generation by an LLM needs a broker")
            future = self.writers.submit(
                generate,
                plan,
                broker.llm,
                self.request.generation.repairs,
                lambda request: broker.ask(request, self.journal, lambda: self._stopping),
            )
            self.generating[future] = name
        return name in self.verified

    @property
    def _stopping(self) -> bool:
        limit = self.request.budget.max_time
        return self.cancel.is_set() or (limit is not None and self.elapsed >= limit)

    def _accept(self, generation: Generation) -> None:
        if (accepted := generation.accepted) is None:
            self.search.drop(generation.plan)
        else:
            self.verified[generation.plan] = (
                accepted.source,
                accepted.revision,
                accepted.verification,
            )

    def _generated(self, generation: Generation) -> None:
        """Commit how generation ended, then admit or release the proposals it held up."""
        if generation.failure is None or generation.failure.kind != "cancelled":
            self.store.commit({f"generation/{generation.plan}": generation})
            self._emit("generation-ended", generation.plan)
        self._accept(generation)
        held = [p for p in self.waiting if p.plan.fingerprint == generation.plan]
        self.waiting = [p for p in self.waiting if p.plan.fingerprint != generation.plan]
        for proposal in held if generation.accepted else ():
            self._enter(proposal)

    def _enter(self, proposal: Proposal) -> None:
        """Commit a configuration with its whole seed group and queue its fits."""
        plan = proposal.plan
        source, revision, report = self.verified[plan.fingerprint]
        if revision.origin != "template" and self.backend.image is None:
            raise ValueError(UNTRUSTED)
        configuration = Configuration(
            plan=plan.fingerprint,
            revision=revision.fingerprint,
            verification=report.fingerprint,
            bindings=proposal.bindings,
        )
        trials = trial_specs(configuration, plan, self.identities, self.request.seeds)
        self.store.put_artifact(source.encode())
        self.store.admit(configuration, trials, (plan, revision, report))
        self._join(configuration, trials, plan)
        self.queue.extend(
            Task(configuration.fingerprint, trial, fold, source)
            for trial in trials
            for fold in range(len(self.partition.folds))
        )
        self._emit("configuration-admitted", configuration.fingerprint)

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
            labels=self.target.iloc[train] if isinstance(self.target, pd.Series) else None,
            features=self.features.iloc[list(fold.validation)],
        )
        seconds = self.request.execution.max_fit_time
        if (limit := self.request.budget.max_time) is not None:
            seconds = min(seconds, max(limit - self.elapsed, 0))
        future = pool.submit(self.backend.execute, workspace, seconds, self.cancel)
        self.active[future] = (attempt_id, task)

    def _collect(self) -> None:
        """Commit every outcome that is ready, before observers or retries see it."""
        pending: set[Future[Any]] = {*self.active, *self.generating}
        for future in wait(pending, return_when=FIRST_COMPLETED).done:
            if future in self.generating:
                del self.generating[future]
                self._generated(future.result())
                continue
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
                self._scored(task.configuration, task.trial.fingerprint, task.fold, judged.score)
            self.store.discard_workspace(attempt_id)
            self._emit(
                "attempt-failed" if isinstance(judged, Failure) else "attempt-succeeded", attempt_id
            )

    def _join(
        self, configuration: Configuration, trials: Sequence[TrialSpec], plan: PipelinePlan
    ) -> None:
        """Expect every fold of every seed from an admitted configuration."""
        folds = len(self.partition.folds)
        self.groups[configuration.fingerprint] = Group(
            Proposal(plan=plan, bindings=configuration.bindings),
            {trial.fingerprint: [None] * folds for trial in trials},
        )
        self.admitted.add(identify(configuration.plan, configuration.bindings))
        self.trials += len(trials)

    def _scored(self, configuration: str, trial: str, fold: int, score: float) -> None:
        """Observe a configuration once, when its last fold arrives."""
        group = self.groups[configuration]
        group.trials[trial][fold] = score
        if (total := group.score) is not None:
            self.search.tell(group.proposal, total)

    def _drop(self, configuration: str) -> None:
        """Release what a group still reserves, since it can no longer have an aggregate."""
        if configuration not in self.dropped:
            self.dropped.add(configuration)
            self.queue = deque(t for t in self.queue if t.configuration != configuration)
            self.search.tell(self.groups[configuration].proposal, None)

    def _failed_state(self, failure: Failure) -> AttemptState:
        # Running out of the run's own time says nothing about the configuration.
        limit = self.request.budget.max_time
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
            self._drop(task.configuration)
        elif task.configuration not in self.dropped:
            if self._affordable(1):
                self.queue.appendleft(task)
            else:
                self._drop(task.configuration)

    def _recover(self) -> None:
        """Requeue only unfinished work of configurations that can still complete."""
        for generation in self.store.find_all("generation", Generation):
            self._accept(generation)
        attempts = self.store.attempts()
        self.fits = len(attempts)
        for configuration in self.store.configurations():
            trials = self.store.trials(configuration.fingerprint)
            plan = self.store.get_object(configuration.plan, PipelinePlan)
            self._join(configuration, trials, plan)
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
                    for result in (a.result for a in mine if a.result is not None):
                        self._scored(
                            configuration.fingerprint, trial.fingerprint, fold, result.score
                        )
            if failed or not self._affordable(len(tasks)):
                self._drop(configuration.fingerprint)
            else:
                self.queue.extend(tasks)

    def _emit(self, kind: EventKind, subject: str = "") -> None:
        notify(self.observer, Event(kind=kind, directory=self.store.directory, subject=subject))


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
