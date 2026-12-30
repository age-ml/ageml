"""Trusted scoring of untrusted worker output, and aggregation."""

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
    silhouette_score,
)

from ageml.components import METRICS
from ageml.domain import (
    ColumnRoles,
    Failure,
    FoldResult,
    Label,
    Partition,
    Prediction,
    ScoreRole,
    Success,
    Task,
)
from ageml.specification import as_features, day_first_by_name

type Reference = pd.Series[Any] | pd.DataFrame  # what predictions are compared with


def _roc_auc(truth: Any, probabilities: Any, *, labels: list[Any]) -> float:
    if len(labels) == 2:
        return float(roc_auc_score([label == labels[1] for label in truth], probabilities[:, 1]))
    return float(roc_auc_score(truth, probabilities, multi_class="ovr", labels=labels))


def _silhouette(space: Any, clusters: Sequence[Any]) -> float:
    # shortcut: distances between 10,000 sampled rows, as time grows with the square of their
    # number; raise it if larger validation folds ever need a finer score.
    sample = min(len(clusters), 10_000)
    return float(silhouette_score(space, clusters, sample_size=sample, random_state=0))


LABEL_SCORERS: dict[str, Callable[[Sequence[Any], Sequence[Any]], float]] = {
    "accuracy": accuracy_score,
    "balanced_accuracy": balanced_accuracy_score,
    "f1_macro": partial(f1_score, average="macro"),
    "r2": r2_score,
    "rmse": root_mean_squared_error,
    "mae": mean_absolute_error,
    "silhouette": _silhouette,
    "calinski_harabasz": calinski_harabasz_score,
    "davies_bouldin": davies_bouldin_score,
}
PROBABILITY_SCORERS: dict[str, Callable[..., float]] = {"log_loss": log_loss, "roc_auc": _roc_auc}


def reference(data: pd.DataFrame, columns: ColumnRoles, task: Task, split: Partition) -> Reference:
    """The target or, for clustering, one space in which every pipeline's clusters are scored.

    Pipelines transform data differently, so scores in their own spaces could not be compared.
    Here numeric columns are imputed and standardized, and rows with different categories are one
    unit apart. Only development rows determine the space.
    """
    if task != "clustering":
        return data[str(columns.target)]
    development = list(split.development)
    parts = []
    data = as_features(data, columns, day_first_by_name(data, columns))
    # Dates count as days, while text has no place in this space.
    for name in columns.datetime:
        data[name] = (data[name] - data[name].min()).dt.total_seconds() / 86400
    names = [*columns.of_kind("numeric"), *columns.datetime]
    if names:
        numeric = data[names].astype(float)
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        filled = imputer.fit(numeric.iloc[development]).transform(numeric)
        known = filled[development]
        spread = known.std(axis=0)
        # A constant column can still have a spread of rounding errors.
        spread[spread < 1e-12 * np.abs(known).max(axis=0, initial=1)] = 1
        scaled = (filled - known.mean(axis=0)) / spread
        parts.append(pd.DataFrame(scaled, data.index, names))
    for name in columns.categorical:
        values = data[name].astype(object).where(data[name].notna(), None)
        levels = values.iloc[development].drop_duplicates()
        for level in levels:
            same = values.isna() if level is None else values == level
            parts.append((same.astype(float) / np.sqrt(2)).rename(f"{name}={level}").to_frame())
    if not parts:
        raise ValueError("clusters of text alone cannot be compared; add columns of other kinds")
    return pd.concat(parts, axis=1)


def judge_output(
    metric: str,
    target: Reference,
    rows: tuple[int, ...],
    classes: tuple[Label, ...],
    output: Success,
    role: ScoreRole = "validation",
) -> FoldResult | Failure:
    """Turn untrusted worker output into a scored result, or into a truthful failure."""
    try:
        return _scored(metric, target, rows, classes, output, role)
    except ValueError as error:
        return Failure(kind="invalid-output", message=str(error))


def _scored(
    metric: str,
    target: Reference,
    rows: tuple[int, ...],
    classes: tuple[Label, ...],
    output: Success,
    role: ScoreRole,
) -> FoldResult:
    if output.row_ids != rows:
        raise ValueError("predictions do not cover the expected rows exactly once, in order")
    if classes and not set(output.labels) <= set(classes):
        raise ValueError("a predicted label is not a known class")
    known = target.iloc[list(rows)]
    truth: Any = known if isinstance(known, pd.DataFrame) else known.tolist()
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
