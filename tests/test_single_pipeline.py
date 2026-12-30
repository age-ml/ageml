"""S1 acceptance: one explicit template pipeline through the public API."""

from pathlib import Path
from threading import Event

import numpy as np
import pandas as pd
import pytest

from ageml.api import RunReport, load_run, run_plan
from ageml.domain import (
    Binding,
    Choices,
    ColumnRoles,
    EvaluationPlan,
    FoldResult,
    Outcome,
    ParameterDomain,
    ParameterKey,
    PipelinePlan,
    PlanNode,
)
from ageml.execution import Backend, LocalBackend
from ageml.runs.reports import TrialReport

STRATEGY = ParameterKey(node_id="imputer", candidate_id="simple_imputer@1", name="strategy")
MAX_ITER = ParameterKey(node_id="classifier", candidate_id="logistic_regression@1", name="max_iter")
COLUMNS = ColumnRoles(target="target", numeric=("signal", "noise"))
PLAN = PipelinePlan(
    task="classification",
    nodes=(
        PlanNode(node_id="imputer", candidate_id="simple_imputer@1"),
        PlanNode(node_id="scaler", candidate_id="standard_scaler@1"),
        PlanNode(node_id="classifier", candidate_id="logistic_regression@1"),
    ),
    domains=(
        ParameterDomain(key=STRATEGY, domain=Choices(values=("mean", "median"))),
        ParameterDomain(key=MAX_ITER, domain=Choices(values=(200,))),
    ),
)
BINDINGS = (Binding(key=STRATEGY, value="median"), Binding(key=MAX_ITER, value=200))
EVALUATION = EvaluationPlan(metric="accuracy", split_seed=7)


@pytest.fixture
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    target = np.repeat(["no", "yes"], 40)
    signal = np.where(target == "yes", 2.0, -2.0) + rng.normal(size=80)
    data = pd.DataFrame({"signal": signal, "target": target, "noise": rng.normal(size=80)})
    data.loc[::9, "noise"] = np.nan
    return data


def execute(
    frame: pd.DataFrame, directory: Path, seed: int = 3, backend: Backend | None = None
) -> RunReport:
    return run_plan(
        frame,
        columns=COLUMNS,
        plan=PLAN,
        bindings=BINDINGS,
        evaluation=EVALUATION,
        estimator_seed=seed,
        backend=backend,
        runs_dir=directory,
    )


def only_trial(report: RunReport) -> TrialReport:
    (configuration,) = report.configurations
    (trial,) = configuration.trials
    return trial


def accepted(report: RunReport) -> FoldResult:
    (attempt,) = only_trial(report).attempts
    assert attempt.result is not None
    return attempt.result


def test_score_is_labelled_as_validation_evidence(frame: pd.DataFrame, tmp_path: Path) -> None:
    result = accepted(execute(frame, tmp_path))
    assert result.score_role == "validation"
    assert 0.8 <= result.score <= 1.0


class SpyBackend(LocalBackend):
    """Records exactly what a worker can see."""

    def __init__(self) -> None:
        super().__init__()
        self.files: set[str] = set()

    def execute(self, workspace: Path, seconds: float, cancel: Event) -> Outcome:
        self.files = {path.name for path in workspace.iterdir()}
        self.train = pd.read_pickle(workspace / "train.pkl")
        self.labels = pd.read_pickle(workspace / "labels.pkl")
        self.features = pd.read_pickle(workspace / "features.pkl")
        return super().execute(workspace, seconds, cancel)


def test_workers_receive_only_training_rows_and_unlabeled_validation_rows(
    frame: pd.DataFrame, tmp_path: Path
) -> None:
    spy = SpyBackend()
    report = execute(frame, tmp_path, backend=spy)
    (fold,) = report.partition.folds
    assert spy.files == {"job.json", "train.pkl", "labels.pkl", "features.pkl"}
    assert tuple(spy.train.index) == tuple(spy.labels.index) == fold.train
    assert tuple(spy.features.index) == fold.validation
    assert list(spy.features.columns) == ["signal", "noise"]
    expected = frame.iloc[list(fold.train)][["signal", "noise"]]
    pd.testing.assert_frame_equal(spy.train, expected, check_column_type=False)


def test_test_rows_are_reserved_and_never_predicted(frame: pd.DataFrame, tmp_path: Path) -> None:
    report = execute(frame, tmp_path)
    (fold,) = report.partition.folds
    test = set(report.partition.test)
    assert test and not test & (set(fold.train) | set(fold.validation))
    assert test | set(fold.train) | set(fold.validation) == set(range(len(frame)))
    assert tuple(p.row_id for p in accepted(report).predictions) == fold.validation


def test_run_is_recoverable_from_its_directory(frame: pd.DataFrame, tmp_path: Path) -> None:
    report = execute(frame, tmp_path)
    assert report.directory.parent == tmp_path
    recovered = load_run(report.directory)
    assert recovered == report
    trial = only_trial(recovered).spec
    assert trial.bindings == BINDINGS
    assert recovered.configurations[0].plan == PLAN
    assert "def build_pipeline(" in recovered.configurations[0].source
    assert {seed.key.node_id for seed in trial.seeds} == {"classifier"}


def test_fingerprints_repeat_while_execution_ids_do_not(
    frame: pd.DataFrame, tmp_path: Path
) -> None:
    first, second = execute(frame, tmp_path), execute(frame, tmp_path)
    identity = only_trial(first).spec.fingerprint
    assert first.run_id != second.run_id
    assert only_trial(second).spec.fingerprint == identity
    assert accepted(first) == accepted(second)
    assert only_trial(execute(frame, tmp_path, seed=4)).spec.fingerprint != identity
    changed = frame.assign(noise=frame["noise"].fillna(0.0))
    assert only_trial(execute(changed, tmp_path)).spec.fingerprint != identity


def test_unknown_or_foreign_bindings_reject(frame: pd.DataFrame, tmp_path: Path) -> None:
    foreign = Binding(key=MAX_ITER.model_copy(update={"node_id": "imputer"}), value=5)
    with pytest.raises(ValueError, match=r"imputer.*max_iter"):
        run_plan(
            frame,
            columns=COLUMNS,
            plan=PLAN,
            bindings=(foreign,),
            evaluation=EVALUATION,
            estimator_seed=0,
            runs_dir=tmp_path,
        )
    assert list(tmp_path.iterdir()) == []


def test_a_metric_the_model_cannot_support_rejects(frame: pd.DataFrame, tmp_path: Path) -> None:
    nodes = (PLAN.nodes[0], PlanNode(node_id="classifier", candidate_id="svc@1"))
    with pytest.raises(ValueError, match=r"svc@1 gives no probabilities.*log_loss"):
        run_plan(
            frame,
            columns=COLUMNS,
            plan=PipelinePlan(task="classification", nodes=nodes),
            evaluation=EvaluationPlan(metric="log_loss"),
            runs_dir=tmp_path,
        )
    assert list(tmp_path.iterdir()) == []
