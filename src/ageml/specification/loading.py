"""Strict loading of specifications and dataset inputs from YAML."""

import io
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

from ageml.domain import Record
from ageml.resources import FILE_DEFAULT_SPECIFICATION
from ageml.specification.defects import Issue, SpecificationError, defects
from ageml.specification.records import BoundSpecification, Inputs, Specification, as_tuples

# Mistakes that deserve more than "not permitted".
GIVEN = {
    "task": "it is not part of a specification; give it with the data, if it cannot be inferred",
    "columns": "they are not part of a specification; give the target with the data",
}


def load_specification(
    source: str | Path = FILE_DEFAULT_SPECIFICATION,
    overrides: Mapping[str, object] = MappingProxyType({}),
) -> Specification:
    """Load YAML text, or a file given as a Path, reporting every located defect.

    Without a source, it is the default specification, which covers every task.

    `overrides` replaces settings by path, such as `{"budget.trials": 50}`.
    """
    spec = _validated(Specification, _overridden(_document(source), overrides), GIVEN)
    if issues := list(defects(spec)):
        raise SpecificationError(issues)
    return spec


def load_inputs(source: str | Path) -> Inputs:
    """Load what is known about a dataset from YAML text, or from a file given as a Path."""
    return _validated(Inputs, _document(source))


def dump_inputs(bound: BoundSpecification) -> str:
    """The inputs of a completed specification as YAML, with what was guessed as comments."""
    known = {"task": bound.task, **bound.columns.model_dump(mode="json")}
    buffer = io.StringIO()
    yaml = YAML(typ="safe", pure=True)
    yaml.sort_base_mapping_type_on_output = False  # type: ignore[assignment]
    yaml.default_flow_style = False
    yaml.allow_unicode = True
    yaml.dump({name: value for name, value in known.items() if value}, buffer)
    guesses = [
        f"#   {item.path.partition('.')[2]!r}: {item.answer}, or maybe {item.alternative}"
        f" ({item.reason})\n"
        for item in bound.inferred
        if item.source == "guess"
    ]
    heading = "# Guessed; move a column to correct it:\n" if guesses else ""
    return "".join([heading, *guesses, buffer.getvalue()])


def _document(source: str | Path) -> Any:
    text = source.read_text(encoding="utf-8") if isinstance(source, Path) else source
    try:
        return as_tuples(YAML(typ="safe", pure=True).load(text))
    except DuplicateKeyError as error:
        raise SpecificationError([_located(error, "duplicate key")]) from None
    except MarkedYAMLError as error:
        raise SpecificationError([_located(error, error.problem or "invalid YAML")]) from None
    except YAMLError as error:
        raise SpecificationError([Issue(path="document", message=str(error))]) from None


def _validated[T: Record](
    model: type[T], document: Any, explained: Mapping[str, str] = MappingProxyType({})
) -> T:
    try:
        return model.model_validate(document)
    except ValidationError as error:
        issues = [
            Issue(path=path, message=explained.get(path, detail["msg"]))
            for detail in error.errors()
            for path in [_path(detail["loc"])]
        ]
        raise SpecificationError(issues) from None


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
    # Tags of unions, and pydantic's mark of a key, are not part of the document.
    parts = [str(part) for part in location if part != "[key]" and str(part)[:1] != "<"]
    return ".".join(parts) or "document"
