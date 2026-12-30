"""Partitions of the data: test rows first, then the folds all configurations share."""

from typing import Any

import numpy as np
import pandas as pd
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
    Fold,
    Label,
    Partition,
    Task,
    digest,
)
from ageml.specification import Issue, SpecificationError

type Rows = Any  # a sorted integer array of row positions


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
    labels = np.zeros(len(data)) if columns.target is None else data[columns.target].to_numpy()
    stratify = task == "classification"
    if columns.time is not None and columns.group is not None:
        raise _defect("columns", "group and time cannot be used together")
    if columns.time is not None:
        test, folds = _by_time(_instants(data, columns.time), evaluation)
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


def _instants(data: pd.DataFrame, name: str) -> Any:
    """Values in the order of time. Dates written as text are parsed, as text sorts them wrongly."""
    times = _complete(data, name, "time")
    if not pd.api.types.is_string_dtype(data[name]):
        return times
    text = data[name].astype("str")
    parts = text.str.extract(r"^(\d{1,2})[-/.](\d{1,2})[-/.]\d{4}\b")
    if parts.notna().all(axis=None):
        first, second = (parts[column].astype(int).max() > 12 for column in parts)
        if first == second:
            message = f"it is unclear whether {name!r} writes the day or the month first"
            raise _defect("columns.time", f"{message}; write dates as YYYY-MM-DD")
        day_first = bool(first)
    elif text.str.match(r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}\b").all():
        day_first = False
    else:
        return times  # other text, such as 2024-Q1, in its own order
    try:
        return pd.to_datetime(text, format="mixed", utc=True, dayfirst=day_first).to_numpy()
    except ValueError as error:
        raise _defect("columns.time", f"column {name!r} has invalid dates: {error}") from error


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
