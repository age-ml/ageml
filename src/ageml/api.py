"""Stable user operations."""

import platform
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from ageml.compilation import (
    assign_seeds,
    render,
    validate_bindings,
    validate_plan,
)
from ageml.domain import (
    Binding,
    Choices,
    CodeRevision,
    ColumnRoles,
    DatasetSnapshot,
    Environment,
    EvaluationPlan,
    Partition,
    PipelinePlan,
    Prediction,
    TrialResult,
    TrialSpec,
)
from ageml.evaluation import fit_predict, partition, score, snapshot
from ageml.factory import BuildContext
from ageml.planning import PlanningReport, enumerate_plans, profile
from ageml.registry import METRICS
from ageml.specification import Specification, SpecificationError, data_defects, preflight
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
    specification: Specification | None = None
    planning: PlanningReport | None = None

    @property
    def run_id(self) -> str:
        return self.directory.name


def plan(data: pd.DataFrame, specification: Specification) -> PlanningReport:
    """Enumerate admissible plans from facts about the development rows only."""
    preflight(specification, data)
    split = partition(
        data[specification.columns.target], specification.task, specification.evaluation
    )
    development = data.iloc[list(split.development)]
    return enumerate_plans(specification, profile(specification, development))


def run(data: pd.DataFrame, specification: Specification, *, runs_dir: Path) -> RunResult:
    """Plan a specification and execute its first proposed pipeline."""
    planning = plan(data, specification)
    if not planning.plans:
        rules = ", ".join(planning.conflicting_rules) or "none"
        raise ValueError(f"no admissible plan ({planning.status}); conflicting rules: {rules}")
    chosen = planning.plans[0].plan
    bindings = []
    for declared in chosen.domains:
        if not isinstance(declared.domain, Choices) or len(declared.domain.values) > 1:
            raise ValueError(f"{declared.key} has several values; searching them comes with S4")
        bindings.append(Binding(key=declared.key, value=declared.domain.values[0]))
    return run_plan(
        data,
        columns=specification.columns,
        plan=chosen,
        bindings=tuple(bindings),
        evaluation=specification.evaluation,
        runs_dir=runs_dir,
        specification=specification,
        planning=planning,
    )


def run_plan(
    data: pd.DataFrame,
    *,
    columns: ColumnRoles,
    plan: PipelinePlan,
    evaluation: EvaluationPlan,
    runs_dir: Path,
    bindings: tuple[Binding, ...] = (),
    estimator_seed: int = 0,
    specification: Specification | None = None,
    planning: PlanningReport | None = None,
) -> RunResult:
    """Execute one explicit plan and persist its complete provenance in a new run directory."""
    validate_plan(plan)
    validate_bindings(plan, bindings)
    metric = METRICS.get(evaluation.metric)
    if metric is None or metric.task != plan.task:
        raise ValueError(f"{evaluation.metric!r} is not a {plan.task} metric")
    if issues := list(data_defects(plan.task, columns, data)):
        raise SpecificationError(issues)
    dataset = snapshot(data, columns)
    split = partition(data[columns.target], plan.task, evaluation)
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
        | ({"specification": specification} if specification else {})
        | ({"planning": planning} if planning else {})
    )
    (fold,) = split.folds
    features = data[list(columns.features)]
    train = list(fold.train)
    labels = fit_predict(
        source,
        BuildContext(trial.bindings + trial.seeds, columns),
        (features.iloc[train], data[columns.target].iloc[train]),
        features.iloc[list(fold.validation)],
    )
    predictions = tuple(
        Prediction(row_id=row, label=label)
        for row, label in zip(fold.validation, labels, strict=True)
    )
    result = TrialResult(
        trial=trial.fingerprint,
        metric=evaluation.metric,
        score=score(evaluation.metric, data[columns.target], fold.validation, predictions),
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
        specification=store.find("specification", Specification),
        planning=store.find("planning", PlanningReport),
    )


def read_csv(path: Path, specification: Specification) -> pd.DataFrame:
    """Read a CSV file without letting it reinterpret declared categorical values."""
    return pd.read_csv(path, dtype=dict.fromkeys(specification.columns.categorical, "str"))
