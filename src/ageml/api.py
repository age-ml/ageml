"""Stable user operations."""

import platform
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from ageml.compilation import assign_seeds, render, validate_bindings, validate_plan
from ageml.domain import (
    Binding,
    CodeRevision,
    DatasetSnapshot,
    Environment,
    EvaluationPlan,
    Partition,
    PipelinePlan,
    Prediction,
    TrialResult,
    TrialSpec,
)
from ageml.evaluation import METRICS, fit_predict, partition, score, snapshot
from ageml.factory import BuildContext
from ageml.store import RunStore

PACKAGES = ("age-ml", "numpy", "pandas", "scikit-learn", "scipy")


@dataclass(frozen=True)
class RunResult:
    directory: Path
    dataset: DatasetSnapshot
    evaluation: EvaluationPlan
    partition: Partition
    environment: Environment
    plan: PipelinePlan
    revision: CodeRevision
    source: str
    trial: TrialSpec
    trial_result: TrialResult

    @property
    def run_id(self) -> str:
        return self.directory.name


def run(
    data: pd.DataFrame,
    *,
    target: str,
    plan: PipelinePlan,
    evaluation: EvaluationPlan,
    runs_dir: Path,
    bindings: tuple[Binding, ...] = (),
    estimator_seed: int = 0,
) -> RunResult:
    """Execute one explicit plan and persist its complete provenance in a new run directory."""
    validate_plan(plan)
    validate_bindings(plan, bindings)
    if evaluation.metric not in METRICS:
        raise ValueError(f"unknown metric {evaluation.metric!r}")
    dataset = snapshot(data, target)
    split = partition(data[target], plan, evaluation)
    environment = Environment(
        python=platform.python_version(),
        platform=platform.platform(),
        packages=tuple((name, version(name)) for name in PACKAGES),
    )
    source, revision = render(plan)
    trial = TrialSpec(
        dataset=dataset.fingerprint,
        evaluation=evaluation.fingerprint,
        partition=split.fingerprint,
        plan=plan.fingerprint,
        revision=revision.fingerprint,
        environment=environment.fingerprint,
        bindings=bindings,
        estimator_seed=estimator_seed,
        seeds=assign_seeds(plan, estimator_seed),
    )
    store = RunStore.create(Path(runs_dir))
    store.put_artifact(source.encode())
    store.commit(
        {
            "dataset": dataset,
            "evaluation": evaluation,
            "partition": split,
            "environment": environment,
            "plan": plan,
            "revision": revision,
            "trial": trial,
        }
    )
    (fold,) = split.folds
    features = data[list(dataset.features)]
    train = list(fold.train)
    labels = fit_predict(
        source,
        BuildContext(trial.bindings + trial.seeds),
        (features.iloc[train], data[target].iloc[train]),
        features.iloc[list(fold.validation)],
    )
    predictions = tuple(
        Prediction(row_id=row, label=label)
        for row, label in zip(fold.validation, labels, strict=True)
    )
    result = TrialResult(
        trial=trial.fingerprint,
        metric=evaluation.metric,
        score=score(evaluation.metric, data[target], fold.validation, predictions),
        predictions=predictions,
    )
    store.commit({"result": result})
    return load_run(store.directory)


def load_run(directory: Path) -> RunResult:
    """Recover a completed run using only its directory."""
    store = RunStore.open(Path(directory))
    revision = store.load("revision", CodeRevision)
    return RunResult(
        directory=store.directory,
        dataset=store.load("dataset", DatasetSnapshot),
        evaluation=store.load("evaluation", EvaluationPlan),
        partition=store.load("partition", Partition),
        environment=store.load("environment", Environment),
        plan=store.load("plan", PipelinePlan),
        revision=revision,
        source=store.get_artifact(revision.source_digest).decode(),
        trial=store.load("trial", TrialSpec),
        trial_result=store.load("result", TrialResult),
    )
