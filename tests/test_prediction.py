"""Predicting new rows with the final model of a run."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ageml import api
from ageml.cli import main
from ageml.domain import Environment
from ageml.runs import RunStore
from ageml.specification import Inputs, SpecificationError, load_specification

SPEC = """
version: 1
evaluation: {folds: 1}
pipeline:
  - parallel: {numeric: impute, categorical: encode}
  - choice: [classification, regression, clustering]
steps:
  impute: {candidates: {simple_imputer: }}
  encode: {candidates: {one_hot_encoder: }}
  classification: {candidates: {decision_tree_classifier: }}
  regression: {candidates: {linear_regression: }}
  clustering: {candidates: {k_means: {n_clusters: [2]}}}
"""


def make_data(rows: int = 120) -> pd.DataFrame:
    level = [i % 3 + 1 for i in range(rows)]
    return pd.DataFrame(
        {
            "customer": [f"00{i}" for i in range(rows)],
            "x": np.linspace(0, 1, rows),
            "level": level,  # alone decides the class
            "y": ["high" if value == 3 else "low" for value in level],
            "amount": [10.0 * value + i / rows for i, value in enumerate(level)],
        }
    )


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Path:
    inputs = Inputs(target="y", categorical=("level",), ignored=("customer", "amount"))
    folder = tmp_path_factory.mktemp("runs")
    return api.run(make_data(), load_specification(SPEC), inputs, runs_dir=folder).directory


def test_new_rows_are_predicted_whatever_their_order_and_index(trained: Path) -> None:
    data = make_data()[["level", "x"]].iloc[[5, 3, 4]].set_axis(["a", "b", "a"])
    answer = api.predict(trained, data)
    assert answer["prediction"].tolist() == ["high", "low", "low"]
    assert answer.index.tolist() == ["a", "b", "a"]
    assert list(answer.columns) == ["prediction", "probability of high", "probability of low"]
    assert answer.iloc[:, 1:].sum(axis=1).tolist() == [1, 1, 1]


@pytest.mark.parametrize("levels", [[3, 1], [3.0, 1.0], ["3", "1"], pd.Categorical([3, 1])])
def test_a_category_is_the_same_in_every_type(levels: object, trained: Path) -> None:
    answer = api.predict(trained, pd.DataFrame({"x": [0.5, None], "level": levels}))
    assert answer["prediction"].tolist() == ["high", "low"]


def test_a_column_may_have_no_value_at_all(trained: Path) -> None:
    data = pd.DataFrame({"x": [None, None], "level": ["3", None]})
    assert api.predict(trained, data)["prediction"].tolist()[0] == "high"


def test_unusable_data_is_refused(trained: Path) -> None:
    with pytest.raises(SpecificationError, match=r"columns\.level: the model needs this column"):
        api.predict(trained, pd.DataFrame({"x": [1.0]}))
    with pytest.raises(SpecificationError, match=r"columns\.x: it had numbers"):
        api.predict(trained, pd.DataFrame({"x": ["a"], "level": ["3"]}))


@pytest.mark.parametrize(("task", "target"), [("regression", "amount"), ("clustering", None)])
def test_other_tasks_have_no_probabilities(task: str, target: str | None, tmp_path: Path) -> None:
    ignored = tuple({"customer", "y", "amount"} - {target})
    inputs = Inputs.model_validate({"task": task, "target": target, "ignored": ignored})
    data = make_data()
    report = api.run(data, load_specification(SPEC), inputs, runs_dir=tmp_path)
    answer = api.predict(report.directory, data)
    assert list(answer.columns) == ["prediction"] and len(answer) == len(data)
    if target is not None:
        assert np.allclose(answer["prediction"], data[target], atol=2)


def test_files_are_predicted_in_parts(trained: Path, tmp_path: Path) -> None:
    data, whole, parts = make_data(25), tmp_path / "whole.csv", tmp_path / "parts.csv"
    data.to_csv(tmp_path / "new.csv", index=False)
    assert api.predict_csv(trained, tmp_path / "new.csv", whole, keep=("customer",)) == 25
    command = ["predict", str(trained), "--data", str(tmp_path / "new.csv")]
    assert main([*command, "--output", str(parts), "--keep", "customer"]) == 0
    assert whole.read_bytes() == parts.read_bytes()
    parts.unlink()
    api.predict_csv(trained, tmp_path / "new.csv", parts, keep=("customer",), rows=10)
    assert whole.read_bytes() == parts.read_bytes()
    answer = pd.read_csv(whole, dtype="str")
    assert answer["customer"].tolist() == data["customer"].tolist()
    assert answer["prediction"].tolist() == data["y"].tolist()


def test_nothing_is_written_over_or_by_half(
    trained: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    file, output = tmp_path / "new.csv", tmp_path / "out.csv"
    file.write_text("x,level\n" + "1,3\n" * 10 + "oops,3\n", encoding="utf-8")
    with pytest.raises(SpecificationError, match=r"columns\.x"):
        api.predict_csv(trained, file, output, rows=5)
    assert [f.name for f in tmp_path.iterdir()] == ["new.csv"]
    output.write_text("mine", encoding="utf-8")
    command = ["predict", str(trained), "--data", str(file), "--output"]
    assert main([*command, str(output)]) == 2
    assert "already exists" in capsys.readouterr().err
    assert main([*command, str(tmp_path / "b.csv"), "--keep", "name"]) == 2
    assert "no column name" in capsys.readouterr().err


def test_a_run_without_a_final_model_says_what_to_do(tmp_path: Path) -> None:
    inputs = Inputs(target="y", ignored=("customer", "amount"))
    spec = load_specification(SPEC, {"seeds.repeats": 2})
    report = api.repeat(make_data(), spec, inputs, runs_dir=tmp_path, finalize=False)
    with pytest.raises(ValueError, match="ageml finalize"):
        api.predict(report.runs[0].directory, make_data())
    with pytest.raises(ValueError, match="repeated runs"):
        api.predict(report.runs[0].directory.parent, make_data())


@pytest.mark.parametrize(
    ("change", "message"),
    [({"python": "3.11.0"}, "python 3.11.0 is now"), ({"image": "abc"}, "--image")],
)
def test_the_model_needs_the_environment_it_was_trained_in(
    change: dict[str, str],
    message: str,
    trained: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    copy = shutil.copytree(trained, tmp_path / trained.name)
    recorded = RunStore.open(copy).load("environment", Environment)
    load = RunStore.load

    def changed(self: RunStore, role: str, kind: type) -> object:
        return (
            recorded.model_copy(update=change) if role == "environment" else load(self, role, kind)
        )

    monkeypatch.setattr(RunStore, "load", changed)
    with pytest.raises(ValueError, match=message):
        api.predict(copy, make_data())
