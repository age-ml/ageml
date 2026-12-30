"""Freeze a winner, refit it on development data and open the test partition at most once.

Every step commits a write-once record before the next one starts:
selection -> final-model -> test-started -> final-evaluation.
"""

from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from ageml.domain import (
    CodeRevision,
    EligibleConfiguration,
    Failure,
    FinalEvaluation,
    FinalModel,
    Lineage,
    Outcome,
    Partition,
    PipelinePlan,
    ScoreRole,
    SelectionRecord,
    TestAccess,
)
from ageml.execution import FILE_MODEL, FILE_OUTCOME, OUTCOME, Job, Mode
from ageml.pipelines import assign_seeds
from ageml.runs.reports import ConfigurationReport, Request, best_configuration, fold_status
from ageml.runs.session import Session, confirmed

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

    def __init__(self, session: Session) -> None:
        self.session, self.store = session, session.store
        self.request, self.partition = session.request, session.partition

    def run(self, configurations: Sequence[ConfigurationReport]) -> None:
        selection = self.store.find("selection", SelectionRecord)
        if selection is None:
            selection = select(self.request, self.partition, configurations)
            if selection is None:
                return
            self.store.commit({"selection": selection})
            self.session.emit("winner-selected")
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
        self.session.emit("test-ended")

    def _job(self, selection: SelectionRecord, mode: Mode) -> Job:
        winner = next(c for c in self.store.configurations() if c.fingerprint == selection.winner)
        revision = self.store.get_object(winner.revision, CodeRevision)
        self.store.get_object(winner.plan, PipelinePlan)  # verifies the plan is intact
        source = self.store.get_artifact(revision.source_digest).decode()
        return self.session.job(source, winner.bindings + selection.seeds, mode)

    def _refit(self, selection: SelectionRecord) -> FinalModel | None:
        """Fit the frozen configuration on every development row, retrying only lost workers."""
        subject, rows = selection.fingerprint, self.partition.development
        limit = self.request.execution.max_attempts
        while not self.session.cancel.is_set():
            attempt_id = self.store.start(subject, fold=0)
            workspace = self.store.workspace(attempt_id)
            job = self._job(selection, "refit")
            train = self.session.features.iloc[list(rows)]
            job.write(workspace, train=train, labels=self.session.labels(rows))
            outcome = confirmed(self._execute(workspace), job.bindings)
            if not isinstance(outcome, Failure):
                artifact = self.store.put_artifact((workspace / FILE_MODEL).read_bytes())
                model = FinalModel(selection=subject, artifact=artifact)
                self.store.succeed(attempt_id, None, {"final-model": model})
                self.store.discard_workspace(attempt_id)
                self.session.emit("model-frozen")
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
            features=self.session.features.iloc[list(self.partition.test)],
            model=self.store.get_artifact(artifact),
        )
        return self._execute(workspace)

    def _execute(self, workspace: Path) -> Outcome:
        seconds = self.request.execution.max_fit_time
        return self.session.backend.execute(workspace, seconds, self.session.cancel)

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
        role: ScoreRole = "post-hoc-test" if exposed else "test"
        judged = self.session.judge(outcome, self.partition.test, role)
        if isinstance(judged, Failure):
            status = "interrupted" if judged.kind == "cancelled" else "failed"
            return FinalEvaluation.model_validate(
                {"model": model.fingerprint, "status": status, "failure": judged}
            )
        return FinalEvaluation(model=model.fingerprint, status="complete", result=judged)
