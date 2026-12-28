"""Shared specification and dataset builders."""

import io
from typing import Any

import numpy as np
import pandas as pd
from ruamel.yaml import YAML

from ageml.specification import Specification, load_specification


def make_specification(
    grid: dict[str, list[Any]] | None = None,
    seeds: list[int] | None = None,
    use: str = "logistic_regression@1",
    **sections: Any,
) -> Specification:
    """A one-plan classification specification over `numeric_frame`."""
    content = {
        "version": 1,
        "task": "classification",
        "columns": {"target": "target", "numeric": ["signal", "noise"]},
        "evaluation": {"metric": "accuracy"},
        "seeds": {"estimator": seeds or [0]},
        "pipeline": [
            {"id": "imputer", "candidates": [{"use": "simple_imputer@1"}]},
            {"id": "model", "candidates": [{"use": use, "parameters": grid or {}}]},
        ],
        **sections,
    }
    stream = io.StringIO()
    YAML(typ="safe", pure=True).dump(content, stream)
    return load_specification(stream.getvalue())


def make_frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    target = np.repeat(["no", "yes"], 40)
    signal = np.where(target == "yes", 2.0, -2.0) + rng.normal(size=80)
    data = pd.DataFrame({"signal": signal, "target": target, "noise": rng.normal(size=80)})
    data.loc[::9, "noise"] = np.nan
    return data
