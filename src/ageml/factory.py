"""The data-free contract between AGE-ML and pipeline source code."""

from collections.abc import Mapping
from typing import Any, Protocol

from ageml.domain import Binding


class Estimator(Protocol):
    def fit(self, X: Any, y: Any) -> Any: ...

    def predict(self, X: Any) -> Any: ...


class BuildContext:
    """Resolved parameters and seeds available to a factory; it carries no rows or labels."""

    def __init__(self, bindings: tuple[Binding, ...]) -> None:
        self._bindings = bindings

    def arguments(self, node_id: str) -> Mapping[str, Any]:
        """Constructor arguments owned by exactly one plan node."""
        return {b.key.name: b.value for b in self._bindings if b.key.node_id == node_id}
