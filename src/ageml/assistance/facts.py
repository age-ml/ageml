"""What a model is told about a dataset: names, aggregates and how public columns are spread."""

import json
from collections.abc import Iterator
from typing import get_args

import pandas as pd

from ageml.domain import ColumnKind, DataProfile
from ageml.specification import BoundSpecification, as_dates, as_text, day_first, is_numeric

DESCRIBED = 40  # columns; those after them are only named
SHOWN_LEVELS = 10  # of a category, from the most frequent
MIN_ROWS = 5  # with a level before it is shown, as a rare one can point to a person


def profile(spec: BoundSpecification, development: pd.DataFrame) -> DataProfile:
    """Summarize development rows; callers must have removed the test partition."""
    columns = spec.columns
    features = development[list(columns.features)]
    shares = None
    if spec.task == "classification":
        shares = development[columns.target].value_counts(normalize=True)
    return DataProfile(
        rows=len(development),
        numeric_features=len(columns.of_kind("numeric")),
        categorical_features=len(columns.categorical),
        columns_with_missing=int(features.isna().any().sum()),
        numeric_with_missing=int(features[list(columns.of_kind("numeric"))].isna().any().sum()),
        max_categories=max((int(features[n].nunique()) for n in columns.categorical), default=0),
        classes=None if shares is None else len(shares),
        minority_fraction=None if shares is None else float(shares.min()),
        distributions=dict(_distributions(spec, development)),
    )


def _distributions(
    spec: BoundSpecification, development: pd.DataFrame
) -> Iterator[tuple[str, str]]:
    for name in spec.public[:DESCRIBED]:
        column = development[name]
        values = column.dropna()
        if values.empty:
            continue
        gaps = f"; {column.isna().mean():.0%} missing" if column.isna().any() else ""
        classes = name == spec.columns.target and spec.task == "classification"
        listed = classes or name in (*spec.columns.categorical, *spec.columns.ordinal)
        yield name, _spread(values, listed=listed, dates=name in spec.columns.datetime) + gaps


def _spread(values: pd.Series, *, listed: bool, dates: bool) -> str:
    if dates:
        moments = as_dates(values, day_first(values))
        return f"from {moments.min():%Y-%m} to {moments.max():%Y-%m}"
    if is_numeric(values) and not listed:
        numbers = values.astype(float)
        low, first, middle, third, high = numbers.quantile([0.01, 0.25, 0.5, 0.75, 0.99]).tolist()
        skewness = float(numbers.skew()) if len(numbers) > 2 else float("nan")  # type: ignore[arg-type]
        skew = f"; skewness {skewness:.2g}" if pd.notna(skewness) else ""
        return (
            f"98% from {low:.4g} to {high:.4g}; quartiles {first:.4g}, {middle:.4g}, {third:.4g}"
            f"; {numbers.nunique()} distinct{skew}"
        )
    counts = as_text(values).value_counts()
    common = counts[counts >= MIN_ROWS][:SHOWN_LEVELS]
    shares = {str(level)[:40]: count / len(values) for level, count in common.items()}
    levels = ", ".join(f"{level} {share:.0%}" for level, share in shares.items())
    more = len(counts) - len(common)
    return levels + (f"{', and ' if levels else ''}{more} rarer values" if more else "")


def describe(spec: BoundSpecification, facts: DataProfile) -> str:
    """All that a model may learn about the data."""
    shown = {
        "task": spec.task,
        "target column": spec.columns.target,
        **{
            f"{kind} feature columns": names
            for kind in get_args(ColumnKind.__value__)
            if (names := spec.columns.of_kind(kind)) or kind in ("numeric", "categorical")
        },
        "development rows": facts.model_dump(mode="json"),
    }
    return json.dumps(shown, indent=1, ensure_ascii=False)
