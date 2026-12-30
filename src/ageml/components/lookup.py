"""Finding components by name, and the native values of their parameters."""

from collections.abc import Iterable
from functools import cache
from typing import Any

from pydantic import ConfigDict, TypeAdapter, ValidationError

from ageml.components.discovery import discovered, is_path
from ageml.components.registry import COMPONENTS, Component


def component(candidate_id: str) -> Component:
    """A component of the catalog, or one described by the class at a path."""
    if candidate_id in COMPONENTS:
        return COMPONENTS[candidate_id]
    if is_path(candidate_id):
        return discovered(candidate_id)
    raise ValueError(
        f"unknown candidate {candidate_id!r}; see `ageml candidates list`, or write the path of "
        "a class, such as sklearn.ensemble.ExtraTreesClassifier"
    )


def class_path(candidate_id: str) -> str:
    """Where the class of a candidate is, without importing it."""
    return candidate_id if is_path(candidate_id) else component(candidate_id).path


def folded(name: str) -> str:
    """What spellings such as `KMeans`, `k_means` and `k-means` have in common."""
    return name.replace("_", "").replace("-", "").lower()


def latest(name: str) -> str:
    """The full name of a component in any spelling, by default with its latest version.

    A name that matches nothing is returned as it is.
    """
    plain, _, version = name.partition("@")
    found = [use for use in COMPONENTS if folded(use.partition("@")[0]) == folded(plain)]
    if "@" in name:
        return next((use for use in found if use.partition("@")[2] == version), name)
    return max(found, key=lambda use: int(use.partition("@")[2]), default=name)


def pipeline_path(candidate_ids: Iterable[str]) -> str:
    """The pipeline class of a plan: only imbalanced-learn's lets a step change the rows."""
    library = "imblearn" if any(component(c).resamples for c in candidate_ids) else "sklearn"
    return f"{library}.pipeline.Pipeline"


@cache
def _codec(candidate_id: str, name: str) -> TypeAdapter[Any]:
    declared = component(candidate_id)
    if name not in declared.parameters:
        if name == declared.seed_parameter:
            raise ValueError(f"{name!r} is a seed controlled by AGE-ML and cannot be bound")
        raise ValueError(f"unknown parameter {name!r} of {candidate_id}")
    return TypeAdapter(
        declared.parameters[name], config=ConfigDict(strict=True, allow_inf_nan=False)
    )


def canonical_value(candidate_id: str, name: str, value: object) -> Any:
    """Decode a declared value into the parameter's native type, or reject it."""
    try:
        return _codec(candidate_id, name).validate_python(value)
    except ValidationError as error:
        reasons = dict.fromkeys(detail["msg"] for detail in error.errors())
        raise ValueError(f"{'; '.join(reasons)} (got {value!r})") from None
