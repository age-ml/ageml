"""Strict loading of a specification from YAML and overrides."""

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

from pydantic import (
    ValidationError,
)
from ruamel.yaml import YAML
from ruamel.yaml.constructor import DuplicateKeyError
from ruamel.yaml.error import MarkedYAMLError, YAMLError

from ageml.specification.defects import Issue, SpecificationError, defects
from ageml.specification.records import Specification, as_tuples


def load_specification(
    source: str | Path, overrides: Mapping[str, object] = MappingProxyType({})
) -> Specification:
    """Load YAML text, or a file given as a Path, reporting every located defect.

    `overrides` replaces settings by path, such as `{"budget.trials": 50}`.
    """
    text = source.read_text(encoding="utf-8") if isinstance(source, Path) else source
    try:
        document = YAML(typ="safe", pure=True).load(text)
    except DuplicateKeyError as error:
        raise SpecificationError([_located(error, "duplicate key")]) from None
    except MarkedYAMLError as error:
        raise SpecificationError([_located(error, error.problem or "invalid YAML")]) from None
    except YAMLError as error:
        raise SpecificationError([Issue(path="document", message=str(error))]) from None
    try:
        spec = Specification.model_validate(_overridden(as_tuples(document), overrides))
    except ValidationError as error:
        issues = [
            Issue(path=_path(detail["loc"]), message=detail["msg"]) for detail in error.errors()
        ]
        raise SpecificationError(issues) from None
    if issues := list(defects(spec)):
        raise SpecificationError(issues)
    return spec


def _overridden(document: Any, overrides: Mapping[str, object]) -> Any:
    if not isinstance(document, dict):
        return document  # validation reports it
    for path, value in overrides.items():
        section, name = path.split(".")
        if isinstance(settings := document.get(section, {}) or {}, dict):
            document[section] = {**settings, name: value}
    return document


def _located(error: MarkedYAMLError, message: str) -> Issue:
    line = error.problem_mark.line + 1 if error.problem_mark else 0
    detail = (error.problem or "").splitlines()[:1]
    return Issue(path=f"line {line}", message=": ".join([message, *detail]))


def _path(location: tuple[int | str, ...]) -> str:
    # The union tag that follows a parameter name is not part of the document.
    parts = [
        str(part)
        for index, part in enumerate(location)
        if index < 2 or location[index - 2] != "parameters" or part not in ("choices", "range")
    ]
    return ".".join(parts) or "document"
