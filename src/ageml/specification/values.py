"""One representation for the values of a column, whatever type a table has for them."""

from collections.abc import Mapping
from typing import TYPE_CHECKING

from ageml.domain import ColumnRoles

if TYPE_CHECKING:
    import pandas as pd

ISO = r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}\b"
YEAR_LAST = r"^(\d{1,2})[-/.](\d{1,2})[-/.]\d{4}\b"


def as_text(column: "pd.Series") -> "pd.Series":
    """Categories as text. A whole number has one, as a missing value nearby turns 1 into 1.0."""
    import pandas as pd

    if isinstance(column.dtype, pd.StringDtype):
        return column

    def text(value: object) -> str:
        return str(int(value) if isinstance(value, float) and value.is_integer() else value)

    return column.astype(object).map(text, na_action="ignore").astype("str")


def day_first(column: "pd.Series") -> bool:
    """Whether dates such as 31/01/2024 start with the day; ValueError if nothing tells."""
    from pandas.api.types import is_datetime64_any_dtype

    if is_datetime64_any_dtype(column):
        return False
    parts = as_text(column.dropna()).str.extract(YEAR_LAST).dropna()
    first, second = (bool((parts[index].astype(int) > 12).any()) for index in parts)
    if len(parts) and first == second:
        raise ValueError(
            "it is unclear whether dates start with the day or the month; write them as YYYY-MM-DD"
        )
    return first


def as_dates(column: "pd.Series", first: bool) -> "pd.Series":
    """Dates and times, in UTC if they name a zone; ValueError for anything else."""
    import pandas as pd
    from pandas.api.types import is_datetime64_any_dtype

    if not is_datetime64_any_dtype(column):
        text = as_text(column)
        known = text.dropna()
        if not (known.str.match(ISO) | known.str.match(YEAR_LAST)).all():
            raise ValueError("it has values that are not dates")
        try:
            column = pd.to_datetime(text, format="mixed", dayfirst=first, utc=True)
        except ValueError as error:
            raise ValueError(f"it has invalid dates: {error}") from error
    return column.dt.tz_convert(None) if column.dt.tz is not None else column


def day_first_by_name(data: "pd.DataFrame", columns: ColumnRoles) -> dict[str, bool]:
    return {name: day_first(data[name]) for name in columns.datetime}


def as_features(
    data: "pd.DataFrame", columns: ColumnRoles, day_first: Mapping[str, bool]
) -> "pd.DataFrame":
    """The feature columns as pipelines receive them.

    Numbers are left as they are, categories and text become text, ordered categories their rank
    and dates timestamps. A level outside the declared order is missing.
    """
    changed = {name: as_text(data[name]) for name in (*columns.categorical, *columns.text)}
    for name, levels in columns.ordinal.items():
        ranks = {level: float(rank) for rank, level in enumerate(levels)}
        changed[name] = as_text(data[name]).astype(object).map(ranks).astype(float)
    changed |= {name: as_dates(data[name], day_first[name]) for name in columns.datetime}
    return data[list(columns.features)].assign(**changed)
