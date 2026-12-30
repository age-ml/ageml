"""Specifications exported for a dataset, edited and loaded again."""

from pathlib import Path

import pandas as pd
import pytest

from ageml import api
from ageml.cli import main
from ageml.resources import DIR_EXAMPLES
from ageml.specification import (
    BoundSpecification,
    Inputs,
    applicable,
    dump_inputs,
    dump_specification,
    load_inputs,
    load_specification,
)

DATASETS = Path(__file__).parent / "data" / "uci"
DEFAULT = (DIR_EXAMPLES / "default.yaml").read_text(encoding="utf-8")
ELABORATE = """
version: 1
name: "a: study"
evaluation: {metric: rmse, folds: 3}
budget: {max_time: 90s}
search: {strategy: grid}
llm: {model: some-model}
pipeline: [preprocessing, {optional: true, sequence: [compression]}, models]
blocks:
  preprocessing:
    parallel:
      numeric: [{choice: [fill, {optional: true, sequence: [model-gaps, scale]}]}]
      categorical: {choice: [encode]}
  models: {choice: [linear, "true"]}
steps:
  fill: {candidates: {simple_imputer: {strategy: [mean, median]}}}
  model-gaps: {candidates: {iterative_imputer: }}
  scale: {optional: true, candidates: {min_max_scaler: {feature_range: [[0.0, 1.0]]}}}
  encode: {candidates: {one_hot_encoder: {min_frequency: [null, 5]}}}
  compression: {candidates: {pca: {n_components: [2]}}}
  linear: {candidates: {ridge: {alpha: {low: 0.00001, high: 1, log: true}}, linear_regression: }}
  "true": {candidates: {random_forest_regressor: {max_features: [sqrt, 0.5, null]}}}
constraints:
  "a # rule":
    if: {linear: ridge, data: {rows: {min: 10}}, semantic: "it's: noisy # data"}
    require: {fill: [simple_imputer]}
    soft: true
  other: {if: {"true": any}, forbid: {compression: any}}
"""


def bind(name: str, target: str | None, text: str, task: str | None = None) -> BoundSpecification:
    inputs = Inputs.model_validate({"target": target, "task": task})
    return api.inspect(read(name), load_specification(text), inputs)


def read(name: str) -> pd.DataFrame:
    return api.read_csv(DATASETS / f"{name}.csv")


@pytest.mark.parametrize(
    ("name", "target", "text", "task"),
    [
        ("adult", "income", DEFAULT, None),
        ("bike-sharing", "cnt", DEFAULT, None),
        ("iris", None, DEFAULT, "clustering"),
        ("bike-sharing", "cnt", ELABORATE, None),
        ("adult", "age", ELABORATE, None),
    ],
)
def test_an_export_loads_as_the_same_specification(
    name: str, target: str | None, text: str, task: str | None
) -> None:
    bound = bind(name, target, text, task)
    exported = load_specification(dump_specification(bound))
    again = api.inspect(read(name), exported, load_inputs(dump_inputs(bound)))
    reduced, _ = applicable(bound)
    same = set(type(exported).model_fields) - {"pipeline", "blocks"}  # a choice of one is that one
    assert dump_specification(again) == dump_specification(bound)
    concrete = {n: s.model_copy(update={"automatic": {}}) for n, s in reduced.steps.items()}
    reduced = reduced.model_copy(update={"steps": concrete})
    assert again.model_dump(include=same) == reduced.model_dump(include=same)
    if bound.llm is None:
        plans = [
            {planned.plan.fingerprint for planned in api.plan(read(name), spec).plans}
            for spec in (bound, again)
        ]
        assert plans[0] == plans[1] and plans[0]
    assert applicable(again)[1] == ()  # nothing is left that does not apply


def test_an_export_holds_only_what_applies_and_shows_what_can_be_set() -> None:
    text = dump_specification(bind("iris", "class", DEFAULT))
    assert "regress" not in text.replace("logistic_regression", "") and "encoder" not in text
    assert "metric: balanced_accuracy" in text
    assert "        # min_samples_split: integer >= 2; default 2\n" in text
    edited = text.replace("# min_samples_split: integer >= 2; default 2", "min_samples_split: [4]")
    tree = (
        load_specification(edited).steps["classification"].candidates["decision_tree_classifier@1"]
    )
    assert "min_samples_split" in tree


def test_the_command_exports_both_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset, spec = tmp_path / "dataset.yaml", tmp_path / "spec.yaml"
    data = ["--data", str(DATASETS / "iris.csv")]
    command = ["inspect", *data, "--target", "class", "--save", str(dataset)]
    assert main([*command, "--save-spec", str(dataset)]) == 2
    assert not dataset.exists()
    assert main([*command, "--save-spec", str(spec), "--budget-trials", "3"]) == 0
    assert load_specification(spec).budget.trials == 3
    assert main(["plan", *data, "--dataset", str(dataset), "--spec", str(spec)]) == 0
    dataset.unlink()
    assert main([*command, "--save-spec", str(spec)]) == 2  # it may have been edited
    assert not dataset.exists()
    assert "already exists" in capsys.readouterr().err
