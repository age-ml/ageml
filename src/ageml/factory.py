"""The data-free contract between AGE-ML and pipeline source code."""

from collections.abc import Mapping
from typing import Any, Protocol

from ageml.domain import Binding, ColumnKind, ColumnRoles


class Estimator(Protocol):
    def fit(self, X: Any, y: Any = None) -> Any: ...

    def predict(self, X: Any) -> Any: ...


class BuildContext:
    """Resolved parameters and seeds available to a factory; it carries no rows or labels."""

    def __init__(self, bindings: tuple[Binding, ...], columns: ColumnRoles | None = None) -> None:
        self._bindings = bindings
        self._columns = columns

    def arguments(self, node_id: str) -> Mapping[str, Any]:
        """Constructor arguments owned by exactly one plan node."""
        return {b.key.name: b.value for b in self._bindings if b.key.node_id == node_id}

    def columns(self, kind: ColumnKind) -> list[str]:
        """Approved feature names of one kind, in declaration order."""
        if self._columns is None:
            raise ValueError("this context declares no column roles")
        return list(getattr(self._columns, kind))
