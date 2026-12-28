"""S1 acceptance: one explicit template pipeline through the public API."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from ageml.api import RunResult, load_run, run_plan
from ageml.domain import (
    Binding,
    Choices,
    ColumnRoles,
    EvaluationPlan,
    ParameterDomain,
    ParameterKey,
    PipelinePlan,
    PlanNode,
)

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


def execute(frame: pd.DataFrame, directory: Path, seed: int = 3) -> RunResult:
    return run_plan(
        frame,
        columns=COLUMNS,
        plan=PLAN,
        bindings=BINDINGS,
        evaluation=EVALUATION,
        estimator_seed=seed,
        runs_dir=directory,
    )


def test_score_is_labelled_as_validation_evidence(frame: pd.DataFrame, tmp_path: Path) -> None:
    result = execute(frame, tmp_path)
    assert result.trial_result.score_role == "validation"
    assert 0.8 <= result.trial_result.score <= 1.0


def test_learned_steps_fit_only_training_rows(
    frame: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fitted: list[np.ndarray] = []
    original = StandardScaler.fit

    def spy(self: StandardScaler, X: np.ndarray, *args: object, **kwargs: object) -> object:
        fitted.append(np.asarray(X))
        return original(self, X, *args, **kwargs)

    monkeypatch.setattr(StandardScaler, "fit", spy)
    result = execute(frame, tmp_path)
    (fold,) = result.partition.folds
    assert len(fitted) == 1
    np.testing.assert_array_equal(fitted[0][:, 0], frame["signal"].to_numpy()[list(fold.train)])


def test_test_rows_are_reserved_and_never_predicted(frame: pd.DataFrame, tmp_path: Path) -> None:
    result = execute(frame, tmp_path)
    (fold,) = result.partition.folds
    test = set(result.partition.test)
    assert test and not test & (set(fold.train) | set(fold.validation))
    assert test | set(fold.train) | set(fold.validation) == set(range(len(frame)))
    assert tuple(p.row_id for p in result.trial_result.predictions) == fold.validation


def test_run_is_recoverable_from_its_directory(frame: pd.DataFrame, tmp_path: Path) -> None:
    result = execute(frame, tmp_path)
    assert result.directory.parent == tmp_path
    recovered = load_run(result.directory)
    assert recovered == result
    assert recovered.trial.bindings == BINDINGS
    assert recovered.plan == PLAN
    assert "def build_pipeline(" in recovered.source
    seeds = {seed.key.node_id: seed.value for seed in recovered.trial.seeds}
    assert set(seeds) == {"classifier"}


def test_fingerprints_repeat_while_execution_ids_do_not(
    frame: pd.DataFrame, tmp_path: Path
) -> None:
    first, second = execute(frame, tmp_path), execute(frame, tmp_path)
    assert first.run_id != second.run_id
    assert first.trial.fingerprint == second.trial.fingerprint
    assert first.trial_result == second.trial_result
    assert execute(frame, tmp_path, seed=4).trial.fingerprint != first.trial.fingerprint
    changed = frame.assign(noise=frame["noise"].fillna(0.0))
    assert execute(changed, tmp_path).trial.fingerprint != first.trial.fingerprint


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
