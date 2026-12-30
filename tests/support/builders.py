"""Shared specification and dataset builders."""

import io
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ruamel.yaml import YAML

from ageml.domain import ColumnRoles, PipelinePlan
from ageml.pipelines import build_plan
from ageml.resources import DIR_EXAMPLES
from ageml.specification import BoundSpecification, bind, load_specification

MIXED = {"target": "y", "numeric": ("x",), "categorical": ("colour",), "ignored": ("row",)}


def load_bound(
    source: str | Path,
    overrides: Mapping[str, object] | None = None,
    task: str = "classification",
    columns: Mapping[str, Any] | None = None,
) -> BoundSpecification:
    """Load a specification and bind it to a task and columns, which its text may also state."""
    text = source.read_text(encoding="utf-8") if isinstance(source, Path) else source
    sections = {"task": task, "columns": columns or MIXED}
    for section in sections:
        pattern = rf"^{section}:.*\n(?:[ ]+.*\n)*"
        if found := re.search(pattern, text, re.MULTILINE):
            sections |= YAML(typ="safe", pure=True).load(found[0])
            text = text.replace(found[0], "", 1)
    roles = {k: tuple(v) if isinstance(v, list) else v for k, v in sections["columns"].items()}  # type: ignore[union-attr]
    spec = load_specification(text, overrides or {})
    return bind(spec, sections["task"], ColumnRoles.model_validate(roles))  # type: ignore[arg-type]


def make_specification(
    grid: dict[str, Any] | None = None,
    seeds: list[int] | None = None,
    use: str = "logistic_regression@1",
    **sections: Any,
) -> BoundSpecification:
    """A one-plan classification specification over `numeric_frame`."""
    content: dict[str, Any] = {
        "version": 1,
        "task": "classification",
        "columns": {"target": "target", "numeric": ["signal", "noise"]},
        "evaluation": {"metric": "accuracy"},
        "seeds": {"estimator": seeds or [0]},
        # Of all a model can do, only what a test asks for.
        "assistance": {"columns": False, "values": "never", "ranges": False},
        "steps": {
            "imputer": {"candidates": {"simple_imputer@1": {}}},
            "model": {"candidates": {use: grid or {}}},
        },
        **sections,
    }
    content["search"] = {"prioritizer": "none", **content.get("search", {})}
    content.setdefault("pipeline", list(content["steps"]))  # by default, one step after another
    stream = io.StringIO()
    YAML(typ="safe", pure=True).dump(content, stream)
    return load_bound(stream.getvalue())


def make_frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    target = np.repeat(["no", "yes"], 40)
    signal = np.where(target == "yes", 2.0, -2.0) + rng.normal(size=80)
    data = pd.DataFrame({"signal": signal, "target": target, "noise": rng.normal(size=80)})
    data.loc[::9, "noise"] = np.nan
    return data


def example_plan() -> PipelinePlan:
    spec = load_bound(DIR_EXAMPLES / "mixed-classification.yaml")
    return build_plan(
        spec, {name: next(iter(step.candidates)) for name, step in spec.steps.items()}
    )
