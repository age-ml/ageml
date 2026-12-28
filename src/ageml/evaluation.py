"""Partitions, fold execution and trusted scoring."""

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split

from ageml.domain import (
    ColumnRoles,
    DatasetSnapshot,
    EvaluationPlan,
    Failure,
    Fold,
    FoldResult,
    Partition,
    Prediction,
    Success,
    Task,
    digest,
)

SCORERS: dict[str, Callable[[Sequence[Any], Sequence[Any]], float]] = {
    "accuracy": accuracy_score,
    "balanced_accuracy": balanced_accuracy_score,
    "f1_macro": partial(f1_score, average="macro"),
    "r2": r2_score,
    "rmse": root_mean_squared_error,
    "mae": mean_absolute_error,
}


def snapshot(data: pd.DataFrame, columns: ColumnRoles) -> DatasetSnapshot:
    """Identify data by content; rows are identified by position, so duplicates stay distinct."""
    dtypes = tuple(str(dtype) for dtype in data.dtypes)
    content = data.to_csv(index=False, na_rep="\0missing", lineterminator="\n")
    return DatasetSnapshot(
        content_digest=digest("\n".join([*dtypes, content]).encode()),
        columns=columns,
        names=tuple(data.columns),
        dtypes=dtypes,
        rows=len(data),
    )


def partition(target: pd.Series, task: Task, evaluation: EvaluationPlan) -> Partition:
    """Reserve test rows first, then split the remaining development rows."""
    labels = target.to_numpy()

    def split(rows: Any, fraction: float) -> tuple[Any, Any]:
        stratify = labels[rows] if task == "classification" else None
        kept, held = train_test_split(
            rows, test_size=fraction, random_state=evaluation.split_seed, stratify=stratify
        )
        return np.sort(kept), np.sort(held)

    development, test = split(np.arange(len(labels)), evaluation.test_fraction)
    train, validation = split(development, evaluation.validation_fraction)
    fold = Fold(train=tuple(train.tolist()), validation=tuple(validation.tolist()))
    return Partition(test=tuple(test.tolist()), folds=(fold,))


def score(
    metric: str, target: pd.Series, rows: tuple[int, ...], predictions: Sequence[Prediction]
) -> float:
    """Score one complete, ordered prediction set against labels the pipeline never received."""
    if tuple(prediction.row_id for prediction in predictions) != rows:
        raise ValueError("predictions do not cover the expected rows exactly once, in order")
    truth = target.iloc[list(rows)].tolist()
    return float(SCORERS[metric](truth, [prediction.label for prediction in predictions]))


def judge_output(
    metric: str, target: pd.Series, rows: tuple[int, ...], output: Success
) -> FoldResult | Failure:
    """Turn untrusted worker output into a scored result, or into a truthful failure."""
    try:
        predictions = tuple(
            Prediction(row_id=row, label=label)
            for row, label in zip(output.row_ids, output.labels, strict=True)
        )
        return FoldResult(
            metric=metric, score=score(metric, target, rows, predictions), predictions=predictions
        )
    except ValueError as error:
        return Failure(kind="invalid-output", message=str(error))


def aggregate(scores: Sequence[float | None]) -> float | None:
    """Average a complete set; a missing member leaves no aggregate rather than a partial one."""
    complete = [value for value in scores if value is not None]
    return sum(complete) / len(complete) if len(complete) == len(scores) > 0 else None
