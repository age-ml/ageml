"""Read models derived only from committed evidence."""

import statistics
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from typing import Literal

from ageml.components import METRICS, Written
from ageml.domain import (
    CodeRevision,
    ColumnRoles,
    Configuration,
    DatasetSnapshot,
    Environment,
    EvaluationPlan,
    FinalEvaluation,
    FinalModel,
    Lineage,
    Partition,
    PipelinePlan,
    Record,
    ScoreRole,
    SelectionRecord,
    Task,
    TestAccess,
    TrialSpec,
)
from ageml.evaluation import aggregate
from ageml.llm import LLM, Exchange
from ageml.pipelines import Generation, VerificationReport
from ageml.planning import PlanningReport
from ageml.runs.store import SEARCHED, AttemptReport, RunState, RunStore
from ageml.search import Proposal
from ageml.specification import (
    BoundSpecification,
    Budget,
    Execution,
    GenerationPolicy,
    SearchPolicy,
    Seeds,
)

FILE_REPEATS = "repeats.json"  # marks a folder holding one run per repeat

type Status = Literal["complete", "failed", "incomplete", "stopped"]


class Stop(Record):
    """Why a configuration was given up: it was clearly worse on the folds that both had."""

    configuration: str
    rival: str  # the best configuration of the batches before
    scores: tuple[float, ...]  # one for each of those folds, as in `rival_scores`
    rival_scores: tuple[float, ...]


class Request(Record):
    """The execution protocol of a run, whether or not a specification produced it."""

    task: Task
    columns: ColumnRoles
    evaluation: EvaluationPlan
    budget: Budget = Budget()
    seeds: Seeds = Seeds()
    search: SearchPolicy = SearchPolicy()
    execution: Execution = Execution()
    generation: GenerationPolicy = GenerationPolicy()
    llm: LLM | None = None
    explicit: tuple[Proposal, ...] = ()
    written: tuple[Written, ...] = ()  # what its pipelines may import besides libraries

    @classmethod
    def of(cls, spec: BoundSpecification) -> "Request":
        """What a specification says about execution, which is all but its pipelines."""
        shared = cls.model_fields.keys() & BoundSpecification.model_fields.keys()
        return cls.model_validate({name: getattr(spec, name) for name in shared})


class TrialReport(Record):
    spec: TrialSpec
    status: Status
    score: float | None
    attempts: tuple[AttemptReport, ...]


class ConfigurationReport(Record):
    """A configuration has a score only after every declared seed and fold succeeded.

    One that was stopped has none, even if a fold of every kind was kept from an earlier run.
    """

    configuration: Configuration
    plan: PipelinePlan
    revision: CodeRevision
    source: str
    verification: VerificationReport
    status: Status
    score: float | None
    stop: Stop | None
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
    lineage: Lineage | None  # set when a revision derived this run from another
    specification: BoundSpecification | None
    planning: PlanningReport | None
    generations: tuple[Generation, ...]
    exchanges: tuple[Exchange, ...]
    proposals: tuple[Proposal, ...]  # in the order they were made
    configurations: tuple[ConfigurationReport, ...]

    selection: SelectionRecord | None
    refits: tuple[AttemptReport, ...]
    final_model: FinalModel | None
    test_started: bool
    final_evaluation: FinalEvaluation | None

    @cached_property
    def best(self) -> ConfigurationReport | None:
        """The current validation winner, frozen or not."""
        return best_configuration(self.request.evaluation.metric, self.configurations)

    @property
    def settled(self) -> bool:
        """Nothing is left to do: tested, failed to refit, or finished without a winner."""
        if self.final_model is not None and self.final_model.failure is not None:
            return True
        searched = self.state in SEARCHED
        return self.final_evaluation is not None or (searched and self.best is None)


class ScoreSummary(Record):
    """One kind of score over the repeats that reached it."""

    role: ScoreRole
    metric: str
    scores: tuple[float, ...]
    mean: float
    deviation: float | None  # of a sample; None for a single score


class RepeatReport(Record):
    """Whole experiments that differ only in their seeds, in seed order."""

    directory: Path
    expected: int
    runs: tuple[RunReport, ...]

    @property
    def summaries(self) -> tuple[ScoreSummary, ...]:
        """Scores never stand for repeats that lack one; compare their number with `expected`."""
        found: dict[ScoreRole, list[float]] = {}
        for run in self.runs:
            if run.best is not None and run.best.score is not None:
                found.setdefault("validation", []).append(run.best.score)
            if (final := run.final_evaluation) is not None and final.result is not None:
                found.setdefault(final.result.score_role, []).append(final.result.score)
        return tuple(
            ScoreSummary(
                role=role,
                metric=self.runs[0].request.evaluation.metric,
                scores=tuple(scores),
                mean=statistics.fmean(scores),
                deviation=statistics.stdev(scores) if len(scores) > 1 else None,
            )
            for role, scores in found.items()
        )


def best_configuration(
    metric: str, configurations: Sequence[ConfigurationReport]
) -> ConfigurationReport | None:
    """The best complete validation aggregate; `max` keeps the earliest of equal scores."""
    sign = 1 if METRICS[metric].greater_is_better else -1
    scored = [(sign * c.score, c) for c in configurations if c.score is not None]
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
        stop = store.find(f"stop/{configuration.fingerprint}", Stop)
        return ConfigurationReport(
            configuration=configuration,
            plan=store.get_object(configuration.plan, PipelinePlan),
            revision=revision,
            source=store.get_artifact(revision.source_digest).decode(),
            verification=store.get_object(configuration.verification, VerificationReport),
            status="stopped" if stop else combine([trial.status for trial in trials]),
            score=None if stop else aggregate([trial.score for trial in trials]),
            stop=stop,
            trials=trials,
        )

    state, reason, _ = store.state()
    selection = store.find("selection", SelectionRecord)
    return RunReport(
        run_id=store.run_id,
        directory=store.directory,
        state=state,
        reason=reason,
        request=request,
        dataset=store.load("dataset", DatasetSnapshot),
        partition=split,
        environment=store.load("environment", Environment),
        lineage=store.find("lineage", Lineage),
        specification=store.find("specification", BoundSpecification),
        planning=store.find("planning", PlanningReport),
        generations=tuple(store.find_all("generation", Generation)),
        exchanges=tuple(store.exchanges()),
        proposals=tuple(store.proposals()),
        configurations=tuple(configuration_report(c) for c in store.configurations()),
        selection=selection,
        refits=tuple(by_trial.get(selection.fingerprint, ())) if selection else (),
        final_model=store.find("final-model", FinalModel),
        test_started=store.find("test-started", TestAccess) is not None,
        final_evaluation=store.find("final-evaluation", FinalEvaluation),
    )
