"""Read models derived only from committed evidence."""

from functools import cached_property
from pathlib import Path
from typing import Literal

from ageml.domain import (
    CodeRevision,
    ColumnRoles,
    Configuration,
    DatasetSnapshot,
    Environment,
    EvaluationPlan,
    Partition,
    PipelinePlan,
    Record,
    Task,
    TrialSpec,
)
from ageml.evaluation import aggregate
from ageml.planning import PlanningReport
from ageml.registry import METRICS
from ageml.search import Proposal
from ageml.specification import Budget, Execution, Seeds, Specification
from ageml.store import AttemptReport, RunState, RunStore

type Status = Literal["complete", "failed", "incomplete"]


class Request(Record):
    """The execution protocol of a run, whether or not a specification produced it."""

    task: Task
    columns: ColumnRoles
    evaluation: EvaluationPlan
    budget: Budget = Budget()
    seeds: Seeds = Seeds()
    execution: Execution = Execution()
    explicit: tuple[Proposal, ...] = ()


class TrialReport(Record):
    spec: TrialSpec
    status: Status
    score: float | None
    attempts: tuple[AttemptReport, ...]


class ConfigurationReport(Record):
    """A configuration has a score only after every declared seed and fold succeeded."""

    configuration: Configuration
    plan: PipelinePlan
    revision: CodeRevision
    source: str
    status: Status
    score: float | None
    trials: tuple[TrialReport, ...]


class RunReport(Record):
    run_id: str
    directory: Path
    state: RunState
    reason: str
    request: Request
    dataset: DatasetSnapshot
    partition: Partition
    environment: Environment
    specification: Specification | None
    planning: PlanningReport | None
    configurations: tuple[ConfigurationReport, ...]

    @cached_property
    def best(self) -> ConfigurationReport | None:
        """The complete configuration with the best validation score; ties keep the earliest."""
        sign = 1 if METRICS[self.request.evaluation.metric].greater_is_better else -1
        scored = [(sign * c.score, c) for c in self.configurations if c.score is not None]
        return max(scored, key=lambda pair: pair[0])[1] if scored else None


def fold_status(attempts: list[AttemptReport], max_attempts: int) -> Status:
    """Only lost workers earn another attempt; every other failure is a final observation."""
    failures = [a.failure.kind for a in attempts if a.state == "failed" and a.failure]
    if any(attempt.state == "succeeded" for attempt in attempts):
        return "complete"
    if len(failures) >= max_attempts or set(failures) - {"infrastructure-failure"}:
        return "failed"
    return "incomplete"


def combine(statuses: list[Status]) -> Status:
    if "failed" in statuses:
        return "failed"
    return "incomplete" if "incomplete" in statuses else "complete"


def read_run(directory: Path) -> RunReport:
    """Rebuild a report from a run directory, including runs that never finished."""
    store = RunStore.open(directory)
    request = store.load("request", Request)
    split = store.load("partition", Partition)
    by_trial: dict[str, list[AttemptReport]] = {}
    for attempt in store.attempts():
        by_trial.setdefault(attempt.trial, []).append(attempt)

    def trial_report(spec: TrialSpec) -> TrialReport:
        attempts = by_trial.get(spec.fingerprint, [])
        folds = [[a for a in attempts if a.fold == fold] for fold in range(len(split.folds))]
        accepted = [
            next((a.result.score for a in fold if a.result is not None), None) for fold in folds
        ]
        status = combine([fold_status(f, request.execution.max_attempts) for f in folds])
        return TrialReport(
            spec=spec, status=status, score=aggregate(accepted), attempts=tuple(attempts)
        )

    def configuration_report(configuration: Configuration) -> ConfigurationReport:
        trials = tuple(trial_report(spec) for spec in store.trials(configuration.fingerprint))
        revision = store.get_object(configuration.revision, CodeRevision)
        return ConfigurationReport(
            configuration=configuration,
            plan=store.get_object(configuration.plan, PipelinePlan),
            revision=revision,
            source=store.get_artifact(revision.source_digest).decode(),
            status=combine([trial.status for trial in trials]),
            score=aggregate([trial.score for trial in trials]),
            trials=trials,
        )

    state, reason, _ = store.state()
    return RunReport(
        run_id=store.run_id,
        directory=store.directory,
        state=state,
        reason=reason,
        request=request,
        dataset=store.load("dataset", DatasetSnapshot),
        partition=split,
        environment=store.load("environment", Environment),
        specification=store.find("specification", Specification),
        planning=store.find("planning", PlanningReport),
        configurations=tuple(configuration_report(c) for c in store.configurations()),
    )
