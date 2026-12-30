"""Readable descriptions of the components a specification can name."""

import inspect
import json
from collections.abc import Iterator
from importlib import import_module
from typing import Any

from pydantic import TypeAdapter

from ageml.components.registry import (
    COLUMN_TRANSFORMER,
    COMPONENTS,
    Component,
    canonical_value,
    latest,
)
from ageml.domain import Task


def table(task: Task | None = None) -> Iterator[str]:
    """One line for each candidate, or only for those that suit a task."""
    items = [
        item
        for name, item in COMPONENTS.items()
        # A parallel block is what adds the column transformer.
        if name != COLUMN_TRANSFORMER
        and (task is None or {item.estimates, item.task} <= {None, task})
    ]
    rows = [("CANDIDATE", "KIND", "TASK", "COLUMNS", "MISSING VALUES")]
    rows += [
        (item.candidate_id, _kind(item), _task(item), _columns(item), item.missing)
        for item in items
    ]
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    for row in rows:
        yield "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()


def describe(name: str) -> Iterator[str]:
    """Everything a specification's author can know or choose about a candidate."""
    chosen = latest(name)
    if chosen not in COMPONENTS or chosen == COLUMN_TRANSFORMER:
        raise ValueError(f"unknown candidate {name!r}; see `ageml candidates list`")
    item = COMPONENTS[chosen]
    newest = latest(chosen.partition("@")[0])
    yield f"{chosen} (latest{'' if chosen == newest else f' is {newest}'})"
    yield f"  kind:            {_kind(item)}"
    yield f"  builds:          {item.path}"
    yield f"  task:            {_task(item)}"
    yield f"  columns:         {_columns(item)}"
    yield f"  missing values:  {item.missing}"
    if item.estimates == "classification":
        yield f"  probabilities:   {'yes' if item.probabilities else 'no'}"
    if item.seed_parameter:
        yield f"  seed:            {item.seed_parameter}, set by AGE-ML"
    if item.fixed:
        fixed = ", ".join(f"{key}: {json.dumps(value)}" for key, value in item.fixed.items())
        yield f"  always:          {fixed}"
    if not item.parameters:
        yield "  parameters:      none"
        return
    yield "  parameters:"
    listed = list(parameters(chosen))
    wide, wider = (max(len(row[column]) for row in listed) for column in (0, 1))
    for key, values, default in listed:
        yield f"    {key:<{wide}}  {values:<{wider}}  default {default}"


def parameters(candidate_id: str) -> Iterator[tuple[str, str, str]]:
    """Each parameter that can be set, what it accepts and its default."""
    item = COMPONENTS[candidate_id]
    for name, kind in item.parameters.items():
        yield name, _accepted(kind), _default(item, name)


def _kind(item: Component) -> str:
    return "model" if item.estimates else "sampler" if item.resamples else "transformer"


def _task(item: Component) -> str:
    return item.estimates or item.task or "any"


def _columns(item: Component) -> str:
    accepted = ", ".join(sorted(item.accepts))
    return f"{accepted} to {item.produces}" if item.produces else accepted


def _default(item: Component, name: str) -> str:
    if name in item.defaults:
        return json.dumps(item.defaults[name])
    try:
        built = getattr(import_module(item.module), item.name)
    except ModuleNotFoundError as error:
        return f"unknown until {error.name} is installed"
    value = inspect.signature(built).parameters[name].default
    try:
        canonical_value(item.candidate_id, name, value)
    except ValueError:
        return f"{json.dumps(value)}, only by leaving it out"
    return json.dumps(value)


def _accepted(kind: Any) -> str:
    *others, last = _options(TypeAdapter(kind).json_schema())
    comma = "," if len(others) > 1 else ""
    return f"{', '.join(others)}{comma} or {last}" if others else last


def _options(schema: dict[str, Any]) -> list[str]:
    """The alternatives of the few JSON Schema forms that parameter types produce."""
    if "anyOf" in schema:
        return [option for part in schema["anyOf"] for option in _options(part)]
    if "enum" in schema:
        return [json.dumps(value) for value in schema["enum"]]
    if schema["type"] == "boolean":
        return ["true", "false"]
    if "prefixItems" in schema:
        return [f"[{', '.join(' or '.join(_options(part)) for part in schema['prefixItems'])}]"]
    if schema["type"] == "array":
        return [f"[{' or '.join(_options(schema['items']))}, ...]"]
    signs = {"minimum": ">=", "exclusiveMinimum": ">", "maximum": "<=", "exclusiveMaximum": "<"}
    bounds = [f"{sign} {schema[key]}" for key, sign in signs.items() if key in schema]
    return [" ".join([schema["type"], " and ".join(bounds)]).strip()]
