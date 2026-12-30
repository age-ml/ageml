"""Components whose library form does not suit a factory or its defaults as it is."""

from typing import Any, Self

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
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


class DateFeatures(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Describe dates with numbers of similar size, so that they need no scaling.

    For each column: the time elapsed as a share of the span seen in training, and how far each
    date is in its year, month, week and day. `cyclical` puts those four on circles, where December
    is next to January. What never changes in training is left out, and a missing date gets the
    median of each number.
    """

    def __init__(self, *, cyclical: bool = False) -> None:
        self.cyclical = cyclical

    def fit(self, X: Any, y: Any = None) -> Self:
        self.start_ = X.min()
        self.span_ = (X.max() - self.start_).dt.total_seconds().fillna(0).replace(0, 1)
        numbers = self._numbers(X)
        known = np.isfinite(numbers)
        self.kept_ = np.flatnonzero(
            [len(np.unique(c[k])) > 1 for c, k in zip(numbers.T, known.T, strict=True)]
        )
        self.fill_ = np.nanmedian(numbers[:, self.kept_], axis=0)
        return self

    def transform(self, X: Any) -> Any:
        numbers = self._numbers(X)[:, self.kept_]
        return np.where(np.isfinite(numbers), numbers, self.fill_)

    def _numbers(self, X: Any) -> Any:
        columns = []
        for name in X:
            when = X[name].dt
            elapsed = (X[name] - self.start_[name]).dt.total_seconds() / self.span_[name]
            hour = when.hour + when.minute / 60 + when.second / 3600
            columns.append(elapsed)
            for part in (
                (when.day_of_year - 1) / 366,
                (when.day - 1) / 31,
                when.day_of_week / 7,
                hour / 24,
            ):
                angle = 2 * np.pi * part
                columns += [np.sin(angle), np.cos(angle)] if self.cyclical else [part]
        return np.column_stack([np.asarray(column, dtype=float) for column in columns])


class TextFeatures(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Weigh the words of each column (TF-IDF) and compress them to a few numbers (SVD)."""

    def __init__(
        self,
        *,
        n_components: int = 20,
        max_features: int | None = 10_000,
        analyzer: str = "word",
        random_state: Any = None,
    ) -> None:
        self.n_components = n_components
        self.max_features = max_features
        self.analyzer = analyzer
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None) -> Self:
        self.fit_transform(X)
        return self

    def fit_transform(self, X: Any, y: Any = None) -> Any:
        self.readers_ = {}
        for name in X:
            words = TfidfVectorizer(
                analyzer=self.analyzer, max_features=self.max_features, sublinear_tf=True
            )
            try:
                weights = words.fit_transform(X[name].fillna(""))
            except ValueError:  # there is no word at all
                continue
            limit = min(self.n_components, *weights.shape)
            compress = TruncatedSVD(limit, random_state=self.random_state).fit(weights)
            self.readers_[name] = (words, compress)
        return self.transform(X)

    def transform(self, X: Any) -> Any:
        parts = [
            compress.transform(words.transform(X[name].fillna("")))
            for name, (words, compress) in self.readers_.items()
        ]
        return np.hstack([np.empty((len(X), 0)), *parts])
