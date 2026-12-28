"""Partitions, trusted scoring and aggregation."""

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)

from ageml.domain import (
    ColumnRoles,
    DatasetSnapshot,
    EvaluationPlan,
    Failure,
    Fold,
    FoldResult,
    Label,
    Partition,
    Prediction,
    Success,
    Task,
    digest,
)
from ageml.registry import METRICS
from ageml.specification import Issue, SpecificationError

type Rows = Any  # a sorted integer array of row positions


def _roc_auc(truth: Any, probabilities: Any, *, labels: list[Any]) -> float:
    if len(labels) == 2:
        return float(roc_auc_score([label == labels[1] for label in truth], probabilities[:, 1]))
    return float(roc_auc_score(truth, probabilities, multi_class="ovr", labels=labels))


LABEL_SCORERS: dict[str, Callable[[Sequence[Any], Sequence[Any]], float]] = {
    "accuracy": accuracy_score,
    "balanced_accuracy": balanced_accuracy_score,
    "f1_macro": partial(f1_score, average="macro"),
    "r2": r2_score,
    "rmse": root_mean_squared_error,
    "mae": mean_absolute_error,
}
PROBABILITY_SCORERS: dict[str, Callable[..., float]] = {"log_loss": log_loss, "roc_auc": _roc_auc}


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


def partition(
    data: pd.DataFrame, columns: ColumnRoles, task: Task, evaluation: EvaluationPlan
) -> Partition:
    """Reserve test rows first, then derive the folds every configuration shares."""
    labels = data[columns.target].to_numpy()
    stratify = task == "classification"
    if columns.time is not None and columns.group is not None:
        raise _defect("columns", "group and time cannot be used together")
    if columns.time is not None:
        test, folds = _by_time(_complete(data, columns.time, "time"), evaluation)
    elif columns.group is not None:
        groups = _complete(data, columns.group, "group")
        test, folds = _by_group(groups, labels, stratify, evaluation)
    else:
        test, folds = _by_row(labels, stratify, evaluation)
    classes: tuple[Label, ...] = ()
    if stratify:
        classes = tuple(np.unique(np.concatenate([labels[t] for t, _ in folds])).tolist())
        _require_classes(labels, classes, test, folds)
    return Partition(
        test=tuple(test.tolist()),
        folds=tuple(
            Fold(train=tuple(train.tolist()), validation=tuple(validation.tolist()))
            for train, validation in folds
        ),
        classes=classes,
    )


def _defect(path: str, message: str) -> SpecificationError:
    return SpecificationError([Issue(path=path, message=message)])


def _complete(data: pd.DataFrame, name: str, role: str) -> Any:
    if data[name].isna().any():
        raise _defect(f"columns.{role}", f"column {name!r} has missing values")
    return data[name].to_numpy()


def _by_row(labels: Any, stratify: bool, plan: EvaluationPlan) -> tuple[Rows, list[Any]]:
    def split(rows: Rows, fraction: float) -> tuple[Rows, Rows]:
        kept, held = train_test_split(
            rows,
            test_size=fraction,
            random_state=plan.split_seed,
            stratify=labels[rows] if stratify else None,
        )
        return np.sort(kept), np.sort(held)

    if stratify:
        # Each class must reach the test rows, every validation fold and every training fold.
        values, counts = np.unique(labels, return_counts=True)
        needed = max(plan.folds, 2) + 1
        for value, count in zip(values.tolist(), counts.tolist(), strict=True):
            if count < needed:
                message = f"class {value!r} has {count} rows; this evaluation needs {needed}"
                raise _defect("evaluation", message)
    try:
        development, test = split(np.arange(len(labels)), plan.test_fraction)
        if plan.folds == 1:
            return test, [split(development, plan.validation_fraction)]
        kind = StratifiedKFold if stratify else KFold
        folds = kind(plan.folds, shuffle=True, random_state=plan.split_seed)
        positions = folds.split(development, labels[development])
        return test, [(development[t], development[v]) for t, v in positions]
    except ValueError as error:
        raise _defect("evaluation", str(error)) from error


def _by_group(
    groups: Any, labels: Any, stratify: bool, plan: EvaluationPlan
) -> tuple[Rows, list[Any]]:
    def split(rows: Rows, fraction: float) -> tuple[Rows, Rows]:
        splitter = GroupShuffleSplit(1, test_size=fraction, random_state=plan.split_seed)
        ((kept, held),) = splitter.split(rows, groups=groups[rows])
        return rows[kept], rows[held]

    try:
        development, test = split(np.arange(len(labels)), plan.test_fraction)
        if plan.folds == 1:
            return test, [split(development, plan.validation_fraction)]
        kind = StratifiedGroupKFold if stratify else GroupKFold
        folds = kind(plan.folds, shuffle=True, random_state=plan.split_seed)
        positions = folds.split(development, labels[development], groups[development])
        return test, [(development[t], development[v]) for t, v in positions]
    except ValueError as error:
        raise _defect("columns.group", f"cannot split by group: {error}") from error


def _by_time(times: Any, plan: EvaluationPlan) -> tuple[Rows, list[Any]]:
    """Split between distinct instants, so simultaneous rows never straddle a boundary."""
    instants, position = np.unique(times, return_inverse=True)
    held = int(np.ceil(len(instants) * plan.test_fraction))
    development = len(instants) - held
    if development < plan.folds + 1:
        message = f"{len(instants)} distinct time values cannot form this evaluation"
        raise _defect("columns.time", message)
    if plan.folds == 1:
        cut = min(development - int(np.ceil(development * plan.validation_fraction)), development)
        bounds = [(max(cut, 1), development)]
    else:
        splits = TimeSeriesSplit(plan.folds).split(np.arange(development))
        bounds = [(int(v[0]), int(v[-1]) + 1) for _, v in splits]
    folds = [
        (np.flatnonzero(position < start), np.flatnonzero((position >= start) & (position < end)))
        for start, end in bounds
    ]
    return np.flatnonzero(position >= development), folds


def _require_classes(labels: Any, classes: tuple[Label, ...], test: Rows, folds: list[Any]) -> None:
    for index, (train, validation) in enumerate(folds):
        if missing := set(classes) - set(labels[train].tolist()):
            message = f"fold {index} has no training rows of class {sorted(missing, key=str)}"
            raise _defect("evaluation", message)
        if unseen := set(labels[validation].tolist()) - set(classes):
            message = f"fold {index} validates unseen class {sorted(unseen, key=str)}"
            raise _defect("evaluation", message)
    if unseen := set(labels[test].tolist()) - set(classes):
        message = f"the test rows hold a class absent from training: {sorted(unseen, key=str)}"
        raise _defect("evaluation", message)


def judge_output(
    metric: str,
    target: pd.Series,
    rows: tuple[int, ...],
    classes: tuple[Label, ...],
    output: Success,
    role: Literal["validation", "test"] = "validation",
) -> FoldResult | Failure:
    """Turn untrusted worker output into a scored result, or into a truthful failure."""
    try:
        return _scored(metric, target, rows, classes, output, role)
    except ValueError as error:
        return Failure(kind="invalid-output", message=str(error))


def _scored(
    metric: str,
    target: pd.Series,
    rows: tuple[int, ...],
    classes: tuple[Label, ...],
    output: Success,
    role: Literal["validation", "test"],
) -> FoldResult:
    if output.row_ids != rows:
        raise ValueError("predictions do not cover the expected rows exactly once, in order")
    if classes and not set(output.labels) <= set(classes):
        raise ValueError("a predicted label is not a known class")
    truth = target.iloc[list(rows)].tolist()
    probabilistic = METRICS[metric].needs_probabilities
    if probabilistic:
        matrix = _probabilities(output, classes)
        value = PROBABILITY_SCORERS[metric](truth, matrix, labels=list(classes))
    else:
        if len(output.labels) != len(rows):
            raise ValueError("the label column is shorter or longer than the expected rows")
        value = LABEL_SCORERS[metric](truth, output.labels)
    distributions = output.probabilities if probabilistic else None
    return FoldResult(
        score_role=role,
        metric=metric,
        score=float(value),
        classes=classes if probabilistic else (),
        observed=output.observed,
        predictions=tuple(
            Prediction(row_id=row, label=label, probabilities=distribution)
            for row, label, distribution in zip(
                rows, output.labels, distributions or (None,) * len(rows), strict=True
            )
        ),
    )


def _probabilities(output: Success, classes: tuple[Label, ...]) -> Any:
    if output.probabilities is None:
        raise ValueError("this metric needs class probabilities")
    if len(output.labels) != len(output.row_ids):
        raise ValueError("the label column is shorter or longer than the expected rows")
    if output.classes != classes:
        raise ValueError(f"the class columns are {output.classes}, not {classes}")
    if len(output.probabilities) != len(output.row_ids) or any(
        len(distribution) != len(classes) for distribution in output.probabilities
    ):
        raise ValueError("the probabilities do not have one value per row and class")
    matrix = np.asarray(output.probabilities)
    if (matrix < 0).any() or (matrix > 1).any():
        raise ValueError("probabilities must lie between 0 and 1")
    if not np.allclose(matrix.sum(axis=1), 1, atol=1e-6):
        raise ValueError("the probabilities of a row must sum to 1")
    return matrix


def aggregate(scores: Sequence[float | None]) -> float | None:
    """Average a complete set; a missing member leaves no aggregate rather than a partial one."""
    complete = [value for value in scores if value is not None]
    return sum(complete) / len(complete) if len(complete) == len(scores) > 0 else None
