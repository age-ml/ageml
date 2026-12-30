"""What a dataset adds to a specification, and what AGE-ML refuses to guess."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ageml import api
from ageml.cli import main
from ageml.components import METRICS, TASKS
from ageml.specification import (
    BoundSpecification,
    Inputs,
    SpecificationError,
    infer,
    load_specification,
)

ROWS = 120
MODELS = """
version: 1
pipeline: [model]
steps:
  model: {candidates: {MODELS}}
"""


def frame(**columns: Any) -> pd.DataFrame:
    return pd.DataFrame({"x": np.linspace(0, 1, ROWS), **columns})


def cycle(*values: object) -> list[object]:
    return [values[i % len(values)] for i in range(ROWS)]


def specified(*models: str, metric: str | None = None) -> str:
    text = MODELS.replace("MODELS", ": , ".join(models) + ": ")
    return text + (f"evaluation: {{metric: {metric}}}\n" if metric else "")


def test_every_task_has_a_default_metric_that_measures_it() -> None:
    for task, info in TASKS.items():
        assert METRICS[info.metric].task == task


@pytest.mark.parametrize(
    ("values", "role", "reason"),
    [
        ([i / 7 for i in range(ROWS)], "numeric", "numbers"),
        (cycle(1, 2, 3), "numeric", "few distinct whole numbers"),
        (cycle(*range(24)), "numeric", "few distinct whole numbers"),
        (cycle(0, 1), "numeric", "numbers"),
        (cycle("007", "012"), "categorical", "numbers kept as text"),
        ([i * i for i in range(ROWS)], "numeric", "numbers"),  # distinct, but not consecutive
        (cycle(1.5, None), "numeric", "numbers"),
        (list(reversed(range(5, 5 + ROWS))), "ignored", "row number"),
        (cycle("it", "fr", None), "categorical", "text"),
        (cycle(True, False), "categorical", "true or false"),
        (cycle(True, False, None), "categorical", "true or false"),
        (pd.Categorical(cycle("s", "m")), "categorical", "text"),
        (pd.date_range("2024-01-01", periods=ROWS), "datetime", "dates"),
        (cycle("2024-01-31", "2024-02-01 10:30"), "datetime", "dates"),
        (cycle("31/01/2024", "01/02/2024"), "datetime", "dates"),
        ([f"person {i}" for i in range(ROWS)], "ignored", "distinct text"),
        ([None] * ROWS, "ignored", "no values"),
    ],
)
def test_the_role_of_a_column_follows_from_its_values(values: Any, role: str, reason: str) -> None:
    data = frame(column=values, y=cycle("a", "b"))
    bound = infer(load_specification(), data, Inputs(target="y"))
    assert "column" in getattr(bound.columns, role)
    (decision,) = [d for d in bound.inferred if d.path == "columns.column"]
    assert decision.answer == role and reason in decision.reason


@pytest.mark.parametrize(
    ("values", "task"),
    [
        (cycle("yes", "no", "maybe"), "classification"),
        (cycle(True, False), "classification"),
        (cycle(0, 1), "classification"),
        (cycle(1.5, 2.25, 3.0), "regression"),
        ([i * 3 for i in range(ROWS)], "regression"),
    ],
)
def test_the_task_follows_from_the_target(values: Any, task: str) -> None:
    bound = infer(load_specification(), frame(y=values), Inputs(target="y"))
    assert bound.task == task and bound.evaluation.metric == TASKS[bound.task].metric
    assert {d.path: d.answer for d in bound.inferred}["task"] == task
    declared = infer(load_specification(), frame(y=values), Inputs(target="y", task="prediction"))
    assert declared == bound


def test_an_ambiguous_target_is_a_question_and_not_a_guess() -> None:
    data = frame(quality=cycle(*range(3, 9)))
    with pytest.raises(SpecificationError, match=r"task: quality has 6 distinct whole numbers"):
        infer(load_specification(), data, Inputs(target="quality"))
    for task in ("classification", "regression"):
        inputs = Inputs.model_validate({"target": "quality", "task": task})
        bound = infer(load_specification(), data, inputs)
        assert bound.task == task and "task" not in {d.path for d in bound.inferred}
    # The models or the metric of a specification can settle it as well.
    for text in (
        specified("random_forest_regressor"),
        specified("random_forest_regressor", "random_forest_classifier", metric="mae"),
    ):
        bound = infer(load_specification(text), data, Inputs(target="quality"))
        assert bound.task == "regression"


def test_a_forgotten_target_is_not_a_clustering() -> None:
    data = frame(y=cycle("a", "b"))
    with pytest.raises(SpecificationError, match=r"name the target column.*clustering"):
        infer(load_specification(), data)
    for task in ("clustering", "structure"):
        assert infer(load_specification(), data, Inputs.model_validate({"task": task})).task == (
            "clustering"
        )
    assert infer(load_specification(specified("k_means")), data[["x"]]).task == "clustering"


@pytest.mark.parametrize(
    ("text", "inputs", "message"),
    [
        (None, {"target": "z"}, r"columns.target: column 'z' is not in the data"),
        (None, {"task": "prediction"}, r"columns.target: prediction needs a target"),
        (None, {"task": "clustering", "target": "y"}, r"clustering has no target"),
        (None, {"target": "y", "numeric": ("w",)}, r"columns.numeric.0: column 'w' is not"),
        (None, {"target": "y", "ignored": ("x",)}, r"at least one feature"),
        (specified("k_means"), {"target": "y"}, r"task: .*clustering, which is not prediction"),
        (specified("ridge"), {"target": "y", "task": "classification"}, r"no candidate performs"),
    ],
)
def test_impossible_inputs_are_explained(
    text: str | None, inputs: dict[str, Any], message: str
) -> None:
    spec = load_specification() if text is None else load_specification(text)
    with pytest.raises(SpecificationError, match=message):
        api.plan(frame(y=cycle("a", "b")), spec, Inputs.model_validate(inputs))


def test_a_declaration_outranks_what_the_values_suggest() -> None:
    data = frame(code=cycle(40126, 10121), day=cycle("2024-01-01", "2024-02-01"), y=cycle("a", "b"))
    inputs = Inputs(target="y", categorical=("code",), time="day", ignored=("x",))
    bound = infer(load_specification(), data, inputs)
    assert bound.columns.categorical == ("code",) and bound.columns.time == "day"
    assert bound.columns.ignored == ("x",) and not bound.columns.numeric
    assert not any(d.path.startswith("columns.") for d in bound.inferred)


@pytest.mark.parametrize(
    ("name", "role"),
    [
        *((name, "ignored") for name in ("id", "ID", "customer_id", "Id number", "customerID")),
        *((name, "numeric") for name in ("paid", "humid", "idle", "population")),
    ],
)
def test_distinct_numbers_are_identifiers_only_if_named_so(name: str, role: str) -> None:
    data = frame(**{name: [i * i for i in range(ROWS)]}, y=cycle("a", "b"))
    bound = infer(load_specification(), data, Inputs(target="y"))
    assert name in getattr(bound.columns, role)
    repeated = data.assign(**{name: [i // 2 for i in range(ROWS)]})  # rather a group
    assert name in infer(load_specification(), repeated, Inputs(target="y")).columns.numeric


def test_a_question_mark_is_a_missing_value(tmp_path: Path) -> None:
    file = tmp_path / "data.csv"
    file.write_text("power,fuel\n130,?\n?,gas\n95, ?\n", encoding="utf-8")
    data = api.read_csv(file)
    assert data["power"].tolist()[::2] == [130, 95]
    assert data.isna().sum().to_dict() == {"power": 1, "fuel": 2}


def test_a_file_keeps_codes_with_leading_zeros(tmp_path: Path) -> None:
    file = tmp_path / "data.csv"
    file.write_text("zip,size,level\n00121,07,1\n40126,12,2\n,3,3\n", encoding="utf-8")
    data = api.read_csv(file, Inputs(numeric=("size",), categorical=("level",)))
    assert list(data["zip"].dropna()) == ["00121", "40126"]
    assert list(data["size"]) == [7, 12, 3]
    assert list(data["level"]) == ["1", "2", "3"]


def test_a_specification_for_any_dataset_must_suit_at_least_one() -> None:
    both = """
version: 1
pipeline: [scaling, model]
steps:
  scaling: {candidates: {standard_scaler: }}
  model: {candidates: {ridge: , logistic_regression: }}
constraints:
  few-classes: {if: {data: {classes: {max: 2}}}, require: {scaling: any}}
"""
    spec = load_specification(both)  # right for numbers, which is all it can take
    numbers = frame(y=[i / 7 for i in range(ROWS)])
    assert api.plan(numbers, spec, Inputs(target="y")).plans  # its rule on classes is idle
    with pytest.raises(SpecificationError, match="cannot receive"):
        infer(spec, frame(y=numbers["y"], colour=cycle("r", "g")), Inputs(target="y"))
    with pytest.raises(SpecificationError, match="only for classification"):
        load_specification(both.replace(", logistic_regression: ", ""))
    with pytest.raises(SpecificationError, match="which no candidate performs"):
        load_specification(specified("ridge", metric="accuracy"))
    with pytest.raises(SpecificationError, match="task: it is not part of a specification"):
        load_specification(both + "task: regression\n")


def test_a_run_records_what_was_inferred_and_repeats_without_inferring(tmp_path: Path) -> None:
    flags = cycle(True, False, None)
    data = frame(flag=flags, y=["b" if i > 60 else "a" for i in range(ROWS)])
    spec = load_specification(overrides={"budget.trials": 2, "evaluation.folds": 1})
    report = api.run(data, spec, Inputs(target="y"), runs_dir=tmp_path)
    assert [c.status for c in report.configurations] == ["complete"] * 2
    bound = report.specification
    assert isinstance(bound, BoundSpecification)
    assert {d.path for d in bound.inferred} == {
        *("task", "evaluation.metric", "columns.x", "columns.flag", "assistance")
    }
    assert api.load_run(report.directory).specification == bound
    assert api.plan(data, bound) == report.planning
    with pytest.raises(ValueError, match="already has"):
        api.plan(data, bound, Inputs(target="y"))


def test_the_command_line_needs_only_a_file_and_a_target(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    file = tmp_path / "churn.csv"
    columns: dict[str, Any] = {f"n{i:02}": np.linspace(0, i + 1, ROWS) for i in range(10)}
    frame(**columns, country=cycle("it", "fr"), churned=cycle("yes", "no")).to_csv(
        file, index=False
    )
    command = ["plan", "--data", str(file), "--budget-plans", "3"]
    assert main([*command, "--target", "churned"]) == 0
    output = capsys.readouterr().out
    assert "task: classification (churned has values that are not numbers)" in output
    assert "metric: balanced_accuracy" in output and "categorical: country (text)" in output
    assert "and 3 more (numbers)" in output and "3 plans" in output
    assert main([*command, "--target", "churned", "--categorical", "n00, n01"]) == 0
    assert "n00" not in capsys.readouterr().out  # only what was inferred is explained
    assert main([*command, "--task", "clustering", "--ignored", "churned"]) == 0
    assert "k_means@1" in capsys.readouterr().out
    assert main(command) == 2
    assert "name the target column" in capsys.readouterr().err
