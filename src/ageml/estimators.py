"""Components whose library form does not suit a factory or its defaults as it is."""

from typing import Any, Self

import numpy as np
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR


class SelectKBestRegression(SelectKBest):  # type: ignore[misc]
    """Keep the columns that a univariate linear regression on the target finds strongest."""

    def __init__(self, *, k: int = 10) -> None:
        super().__init__(f_regression, k=k)


class _StandardizedTarget:
    """Learns the target in units of its spread, as these models assume, and predicts it in its own.

    Otherwise the unit of the target decides how much they learn: with prices they barely do.
    """

    def fit(self, X: Any, y: Any) -> Self:
        y = np.asarray(y, dtype=float)
        self.target_mean_, self.target_scale_ = y.mean(), y.std() or 1.0
        super().fit(X, (y - self.target_mean_) / self.target_scale_)  # type: ignore[misc]
        return self

    def predict(self, X: Any) -> Any:
        return super().predict(X) * self.target_scale_ + self.target_mean_  # type: ignore[misc]


class StandardizedTargetSVR(_StandardizedTarget, SVR):  # type: ignore[misc]
    pass


class StandardizedTargetMLPRegressor(_StandardizedTarget, MLPRegressor):  # type: ignore[misc]
    pass
