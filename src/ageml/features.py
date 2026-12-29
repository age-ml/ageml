"""Feature steps whose library form needs an argument that a factory cannot write literally."""

from sklearn.feature_selection import SelectKBest, f_regression


class SelectKBestRegression(SelectKBest):  # type: ignore[misc]
    """Keep the columns that a univariate linear regression on the target finds strongest."""

    def __init__(self, *, k: int = 10) -> None:
        super().__init__(f_regression, k=k)
