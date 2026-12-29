"""Freeze a winner, refit it on development data and open the test partition at most once.

Every step commits a write-once record before the next one starts:
selection -> final-model -> test-started -> final-evaluation.
"""

from collections.abc import Callable, Sequence
from pathlib import Path
from threading import Event as Flag

import pandas as pd
from pydantic import ValidationError

from ageml.backends import Backend
from ageml.compilation import assign_seeds
from ageml.domain import (
    CodeRevision,
    Configuration,
    EligibleConfiguration,
    Failure,
    FinalEvaluation,
    FinalModel,
    Lineage,
    Outcome,
    Partition,
    PipelinePlan,
    SelectionRecord,
    TestAccess,
)
from ageml.evaluation import judge_output, reference
from ageml.registry import METRICS
from ageml.reports import ConfigurationReport, Request, best_configuration, fold_status
from ageml.store import RunStore
from ageml.worker import FILE_MODEL, FILE_OUTCOME, OUTCOME, Job, Mode

TEST_WORKSPACE = "final-test"


def select(
    request: Request, partition: Partition, configurations: Sequence[ConfigurationReport]
) -> SelectionRecord | None:
    """Choose on complete validation aggregates only; None when nothing is eligible."""
    winner = best_configuration(request.evaluation.metric, configurations)
    if winner is None:
        return None
    final = request.seeds.final
    seed = request.seeds.estimator[0] if final is None else final
    return SelectionRecord(
        metric=request.evaluation.metric,
        partition=partition.fingerprint,
        eligible=tuple(
            EligibleConfiguration(configuration=c.configuration.fingerprint, score=c.score)
            for c in configurations
            if c.score is not None
        ),
        winner=winner.configuration.fingerprint,
        refit_seed=seed,
        seeds=assign_seeds(winner.plan, seed),
    )


class Finalizer:
    """Continues finalization from whatever step was last committed."""

    def __init__(
        self,
        store: RunStore,
        request: Request,
        data: pd.DataFrame,
        partition: Partition,
        backend: Backend,
        cancel: Flag,
        emit: Callable[[str], None],
    ) -> None:
        self.store, self.request, self.partition = store, request, partition
        self.backend, self.cancel, self.emit = backend, cancel, emit
        positional = data.reset_index(drop=True)
        self.features = positional[list(request.columns.features)]
        self.target = reference(positional, request.columns, request.task, partition)

    def run(self, configurations: Sequence[ConfigurationReport]) -> None:
        selection = self.store.find("selection", SelectionRecord)
        if selection is None:
            selection = select(self.request, self.partition, configurations)
            if selection is None:
                return
            self.store.commit({"selection": selection})
            self.emit("winner-selected")
        model = self.store.find("final-model", FinalModel) or self._refit(selection)
        if model is None or model.artifact is None:
            return
        if self.store.find("final-evaluation", FinalEvaluation) is not None:
            return
        if self.store.find("test-started", TestAccess) is not None:
            outcome = self._recovered()
        else:
            outcome = self._test(selection, model.artifact, model.fingerprint)
        self.store.commit({"final-evaluation": self._evaluate(model, outcome)})
        self.store.discard_workspace(TEST_WORKSPACE)
        self.emit("test-ended")

    def _job(self, selection: SelectionRecord, mode: Mode) -> Job:
        winner = next(c for c in self.store.configurations() if c.fingerprint == selection.winner)
        return Job(
            mode=mode,
            source=self._source(winner),
            bindings=winner.bindings + selection.seeds,
            columns=self.request.columns,
            probabilities=METRICS[selection.metric].needs_probabilities,
        )

    def _source(self, winner: Configuration) -> str:
        revision = self.store.get_object(winner.revision, CodeRevision)
        self.store.get_object(winner.plan, PipelinePlan)  # verifies the plan is intact
        return self.store.get_artifact(revision.source_digest).decode()

    def _refit(self, selection: SelectionRecord) -> FinalModel | None:
        """Fit the frozen configuration on every development row, retrying only lost workers."""
        subject, rows = selection.fingerprint, list(self.partition.development)
        limit = self.request.execution.max_attempts
        while not self.cancel.is_set():
            attempt_id = self.store.start(subject, fold=0)
            workspace = self.store.workspace(attempt_id)
            job = self._job(selection, "refit")
            labels = self.target.iloc[rows] if isinstance(self.target, pd.Series) else None
            job.write(workspace, train=self.features.iloc[rows], labels=labels)
            outcome = self.backend.execute(
                workspace, self.request.execution.max_fit_time, self.cancel
            )
            if not isinstance(outcome, Failure) and outcome.observed != job.bindings:
                message = "the worker did not confirm the selected bindings"
                outcome = Failure(kind="code-defect", message=message)
            if not isinstance(outcome, Failure):
                artifact = self.store.put_artifact((workspace / FILE_MODEL).read_bytes())
                model = FinalModel(selection=subject, artifact=artifact)
                self.store.succeed(attempt_id, None, {"final-model": model})
                self.store.discard_workspace(attempt_id)
                self.emit("model-frozen")
                return model
            cancelled = outcome.kind == "cancelled"
            self.store.fail(attempt_id, "cancelled" if cancelled else "failed", outcome)
            self.store.discard_workspace(attempt_id)
            attempts = [a for a in self.store.attempts() if a.trial == subject]
            if fold_status(attempts, limit) == "failed":
                model = FinalModel(selection=subject, failure=outcome)
                self.store.commit({"final-model": model})
                return model
        return None

    def _test(self, selection: SelectionRecord, artifact: str, model: str) -> Outcome:
        """Grant access to test features once; the commit precedes the first exposure."""
        self.store.commit({"test-started": TestAccess(model=model)})
        workspace = self.store.workspace(TEST_WORKSPACE)
        self._job(selection, "predict").write(
            workspace,
            features=self.features.iloc[list(self.partition.test)],
            model=self.store.get_artifact(artifact),
        )
        return self.backend.execute(workspace, self.request.execution.max_fit_time, self.cancel)

    def _recovered(self) -> Outcome:
        file: Path = self.store.workspace_path(TEST_WORKSPACE) / FILE_OUTCOME
        try:
            return OUTCOME.validate_json(file.read_bytes())
        except (OSError, ValidationError):
            message = "test access began but no durable outcome survived; it is not repeated"
            return Failure(kind="cancelled", message=message)

    def _evaluate(self, model: FinalModel, outcome: Outcome) -> FinalEvaluation:
        lineage = self.store.find("lineage", Lineage)
        exposed = lineage is not None and lineage.test_exposed
        judged = (
            outcome
            if isinstance(outcome, Failure)
            else judge_output(
                self.request.evaluation.metric,
                self.target,
                self.partition.test,
                self.partition.classes,
                outcome,
                role="post-hoc-test" if exposed else "test",
            )
        )
        if isinstance(judged, Failure):
            status = "interrupted" if judged.kind == "cancelled" else "failed"
            return FinalEvaluation.model_validate(
                {"model": model.fingerprint, "status": status, "failure": judged}
            )
        return FinalEvaluation(model=model.fingerprint, status="complete", result=judged)
