"""Partitions, fold execution and trusted scoring."""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from ageml.domain import (
    DatasetSnapshot,
    EvaluationPlan,
    Fold,
    Partition,
    PipelinePlan,
    Prediction,
    digest,
)
from ageml.factory import BuildContext, Estimator

METRICS: dict[str, Callable[[Sequence[Any], Sequence[Any]], float]] = {"accuracy": accuracy_score}


def snapshot(data: pd.DataFrame, target: str) -> DatasetSnapshot:
    """Identify data by content; rows are identified by position, so duplicates stay distinct."""
    if not data.columns.is_unique or not all(isinstance(name, str) for name in data.columns):
        raise ValueError("column names must be unique strings")
    if target not in data.columns:
        raise ValueError(f"target column {target!r} is not in the data")
    if data[target].isna().any():
        raise ValueError(f"target column {target!r} has missing values")
    dtypes = tuple(str(dtype) for dtype in data.dtypes)
    content = data.to_csv(index=False, na_rep="\0missing", lineterminator="\n")
    return DatasetSnapshot(
        content_digest=digest("\n".join([*dtypes, content]).encode()),
        target=target,
        features=tuple(name for name in data.columns if name != target),
        dtypes=dtypes,
        rows=len(data),
    )


def partition(target: pd.Series, plan: PipelinePlan, evaluation: EvaluationPlan) -> Partition:
    """Reserve test rows first, then split the remaining development rows."""
    labels = target.to_numpy()

    def split(rows: Any, fraction: float) -> tuple[Any, Any]:
        stratify = labels[rows] if plan.task == "classification" else None
        kept, held = train_test_split(
            rows, test_size=fraction, random_state=evaluation.split_seed, stratify=stratify
        )
        return np.sort(kept), np.sort(held)

    development, test = split(np.arange(len(labels)), evaluation.test_fraction)
    train, validation = split(development, evaluation.validation_fraction)
    fold = Fold(train=tuple(train.tolist()), validation=tuple(validation.tolist()))
    return Partition(test=tuple(test.tolist()), folds=(fold,))


def build(source: str, context: BuildContext) -> Estimator:
    """Execute a reviewed factory in this process."""
    namespace: dict[str, Any] = {"__name__": "ageml_generated_pipeline"}
    exec(compile(source, "<ageml pipeline>", "exec"), namespace)
    estimator: Estimator = namespace["build_pipeline"](context)
    return estimator


def fit_predict(
    source: str,
    context: BuildContext,
    train: tuple[pd.DataFrame, pd.Series],
    validation: pd.DataFrame,
) -> list[Any]:
    """Fit on training rows only and predict unlabeled validation rows."""
    estimator = build(source, context)
    estimator.fit(*train)
    labels: list[Any] = np.asarray(estimator.predict(validation)).tolist()
    return labels


def score(
    metric: str, target: pd.Series, rows: tuple[int, ...], predictions: Sequence[Prediction]
) -> float:
    """Score one complete, ordered prediction set against labels the pipeline never received."""
    if tuple(prediction.row_id for prediction in predictions) != rows:
        raise ValueError("predictions do not cover the expected rows exactly once, in order")
    truth = target.iloc[list(rows)].tolist()
    return float(METRICS[metric](truth, [prediction.label for prediction in predictions]))
