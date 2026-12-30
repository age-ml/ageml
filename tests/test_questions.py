"""Doubts about a dataset: who is asked, what is guessed, and how answers are kept."""

import os
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ageml import api
from ageml.cli import main, questions
from ageml.specification import (
    Inputs,
    Question,
    SpecificationError,
    infer,
    load_inputs,
    load_specification,
)

ROWS = 120
INPUTS = Inputs(target="y")
GUESSES = {
    "columns.season": "numeric",
    "columns.zip": "categorical",
    "columns.day": "datetime",
    "columns.patient_id": "numeric",
    "columns.name": "ignored",
}


@pytest.fixture
def doubtful() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x": np.linspace(0, 1, ROWS),
            "season": [i % 4 + 1 for i in range(ROWS)],
            "zip": [f"0{i % 7}" for i in range(ROWS)],
            "day": [f"{i % 28 + 1:02}/{i // 28 + 1:02}/2024" for i in range(ROWS)],
            "patient_id": [1000 + 7 * (i % 40) for i in range(ROWS)],
            "name": [f"person {i % 90}" for i in range(ROWS)],
            "y": ["a", "b", "b"] * (ROWS // 3),
        }
    )


@pytest.fixture
def terminal(monkeypatch: pytest.MonkeyPatch) -> Callable[..., Iterator[str]]:
    """Plays a user who types these lines, and then ends the input."""

    def play(*lines: str) -> Iterator[str]:
        typed = iter(lines)

        def reply(prompt: str) -> str:
            print(prompt)
            try:
                return next(typed)
            except StopIteration:
                raise EOFError from None

        monkeypatch.setattr("builtins.input", reply)
        monkeypatch.setattr(questions, "interactive", lambda: True)
        return typed

    return play


def test_everything_in_doubt_is_asked_at_once(doubtful: pd.DataFrame) -> None:
    asked: list[tuple[Question, ...]] = []

    def decide(found: tuple[Question, ...]) -> Mapping[str, str]:
        asked.append(found)
        return {"columns.season": "categorical", "columns.day": "time"}

    bound = infer(load_specification(), doubtful, INPUTS, decide)
    (found,) = asked
    assert {q.path: q.guess for q in found} == GUESSES
    assert bound.columns.time == "day" and "season" in bound.columns.categorical
    by_path = {d.path: d for d in bound.inferred}
    assert by_path["columns.season"].source == by_path["columns.day"].source == "user"
    zipped = by_path["columns.zip"]
    assert (zipped.source, zipped.alternative) == ("guess", "numeric")
    assert by_path["columns.x"].source == "rule"


def test_without_anyone_to_ask_guesses_are_taken_unless_strict(doubtful: pd.DataFrame) -> None:
    bound = infer(load_specification(), doubtful, INPUTS)
    assert {d.path: d.answer for d in bound.inferred if d.source == "guess"} == GUESSES
    with pytest.raises(SpecificationError) as error:
        infer(load_specification(), doubtful, INPUTS, strict=True)
    assert {issue.path for issue in error.value.issues} == set(GUESSES)
    assert "numeric or categorical" in str(error.value)
    settled = Inputs(target="y", ignored=("name", "patient_id"), categorical=("season", "zip"))
    settled = settled.model_copy(update={"time": "day"})
    assert infer(load_specification(), doubtful, settled, strict=True).columns.time == "day"


def test_a_guess_is_never_a_group_or_a_time(doubtful: pd.DataFrame) -> None:
    bound = infer(load_specification(), doubtful, INPUTS)
    assert bound.columns.group is None and bound.columns.time is None
    # Once the way to split is settled, nothing asks about it again.
    grouped = Inputs(target="y", group="patient_id")
    asked = {
        d.path
        for d in infer(load_specification(), doubtful, grouped).inferred
        if d.source == "guess"
    }
    assert "columns.day" not in asked


@pytest.mark.parametrize(
    ("answers", "error", "message"),
    [
        ({"columns.season": "group"}, ValueError, "expected numeric or categorical"),
        ({"columns.x": "categorical"}, ValueError, "it is not in doubt"),
        ({"columns.day": "time", "columns.patient_id": "group"}, SpecificationError, "already"),
    ],
)
def test_impossible_answers_are_refused(
    answers: dict[str, str], error: type[Exception], message: str, doubtful: pd.DataFrame
) -> None:
    with pytest.raises(error, match=message):
        api.inspect(doubtful, load_specification(), INPUTS, decide=lambda _: answers)


def test_a_terminal_asks_once_per_doubt(
    doubtful: pd.DataFrame,
    terminal: Callable[..., Iterator[str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    left = terminal("seasons", "season", "", "day", "all")
    bound = api.inspect(doubtful, load_specification(), INPUTS, decide=questions.ask)
    assert next(left, None) is None
    assert "not among them: seasons" in capsys.readouterr().out
    assert set(bound.columns.categorical) == {"season", "zip", "name"}
    assert bound.columns.time == "day"  # so nothing asks for a group
    assert all(d.source != "guess" for d in bound.inferred if d.path != "columns.patient_id")


def test_the_end_of_the_input_leaves_the_rest_to_guesses(
    doubtful: pd.DataFrame, terminal: Callable[..., Iterator[str]]
) -> None:
    terminal("season")
    bound = api.inspect(doubtful, load_specification(), INPUTS, decide=questions.ask)
    assert "season" in bound.columns.categorical
    assert len([d for d in bound.inferred if d.source == "guess"]) == 4


def test_answers_are_saved_once_and_reused(
    doubtful: pd.DataFrame,
    tmp_path: Path,
    terminal: Callable[..., Iterator[str]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data, file = tmp_path / "data.csv", tmp_path / "inputs.yaml"
    levels = doubtful["season"].map({1: 3, 2: 4, 3: 5, 4: 6})
    doubtful.assign(y=levels).to_csv(data, index=False)
    terminal("x", "r", "season", "zip", "", "", "")
    command = ["--data", str(data), "--spec", str(_small(tmp_path))]
    assert main(["inspect", *command, "--target", "y", "--save", str(file)]) == 0
    saved = load_inputs(file)
    assert saved.task == "regression" and saved.categorical == ("season",)
    assert {"zip", "patient_id"} <= set(saved.numeric)  # corrected, and confirmed

    monkeypatch.undo()  # nobody is there any more, and nothing is in doubt
    monkeypatch.setenv("AGEML_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("AGEML_TRACK", "no")
    reuse = [*command, "--dataset", str(file), "--strict"]
    capsys.readouterr()
    assert main(["run", *reuse]) == 0
    (directory,) = (tmp_path / "home" / "runs").iterdir()
    report = api.load_run(directory)
    assert report.request.columns.model_dump() == saved.model_dump(
        exclude={"task", "public", "private"}
    )
    assert all(c.status == "complete" for c in report.configurations)
    assert main(["inspect", *reuse, "--save", str(file)]) == 2  # it may hold corrections
    assert "already exists" in capsys.readouterr().err


def _small(folder: Path) -> Path:
    file = folder / "spec.yaml"
    text = (Path(api.__file__).parent / "resources/examples/default.yaml").read_text("utf-8")
    text = text.replace("trials: 40", "trials: 2").replace("folds: 5", "folds: 1")
    file.write_text(text, encoding="utf-8")
    return file


def test_options_outrank_the_file(
    doubtful: pd.DataFrame, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data, file = tmp_path / "data.csv", tmp_path / "inputs.yaml"
    doubtful.to_csv(data, index=False)
    file.write_text(
        "target: y\ntask: classification\ntime: day\nnumeric: [x, season, zip]\n"
        "ignored: [patient_id, name]\n",
        encoding="utf-8",
    )
    command = ["inspect", "--data", str(data), "--dataset", str(file)]
    again = tmp_path / "again.yaml"
    options = ["--categorical", "season", "--ignored", "day", "--save", str(again)]
    assert main([*command, *options]) == 0
    merged = load_inputs(again)
    assert merged.categorical == ("season",) and merged.numeric == ("x", "zip")
    assert merged.time is None and set(merged.ignored) == {"patient_id", "name", "day"}
    capsys.readouterr()
    file.write_text("target: y\ncolour: [x]\n", encoding="utf-8")
    assert main(command) == 2
    assert "colour" in capsys.readouterr().err


def test_a_saved_file_says_what_was_guessed(doubtful: pd.DataFrame, tmp_path: Path) -> None:
    data, file = tmp_path / "data.csv", tmp_path / "inputs.yaml"
    odd = "a: b\n# c"
    doubtful.rename(columns={"season": odd}).to_csv(data, index=False)
    assert main(["inspect", "--data", str(data), "--target", "y", "--save", str(file)]) == 0
    text = file.read_text(encoding="utf-8")
    assert "'day': datetime, or maybe time (dates)" in text
    assert odd in load_inputs(file).numeric


@pytest.mark.skipif(os.name != "posix", reason="needs a pseudo-terminal")
def test_a_real_terminal_is_asked_and_a_pipe_is_not(doubtful: pd.DataFrame, tmp_path: Path) -> None:
    import pty

    data, file = tmp_path / "data.csv", tmp_path / "inputs.yaml"
    doubtful[["x", "season", "y"]].to_csv(data, index=False)
    command = [sys.executable, "-m", "ageml", "inspect", "--data", str(data), "--target", "y"]
    ours, theirs = pty.openpty()
    os.write(ours, b"season\n")
    asked = [*command, "--save", str(file)]
    subprocess.run(asked, stdin=theirs, stdout=theirs, check=True, timeout=60)
    os.close(theirs)
    os.close(ours)
    assert load_inputs(file).categorical == ("season",)
    piped = subprocess.run(command, capture_output=True, text=True, check=True, timeout=60)
    assert "numeric, or maybe categorical: season" in piped.stdout
    assert "columns guessed: 1" in piped.stderr


@pytest.mark.parametrize("values", [[1, 2, 3, 4], [True, False], [1.0, None, 2.0]])
def test_categories_need_not_be_text(values: list[Any], tmp_path: Path) -> None:
    data = pd.DataFrame({"c": values * 60, "x": range(len(values) * 60)})
    data["y"] = ["a", "b"] * (len(data) // 2)
    text = """
version: 1
evaluation: {folds: 1}
pipeline: [{parallel: {categorical: [fill, encode], numeric: impute}}, model]
steps:
  impute: {candidates: {simple_imputer: }}
  fill: {candidates: {categorical_imputer: {strategy: [constant, most_frequent]}}}
  encode: {candidates: {one_hot_encoder: }}
  model: {candidates: {logistic_regression: }}
"""
    inputs = Inputs(target="y", categorical=("c",), numeric=("x",))
    report = api.run(data, load_specification(text), inputs, runs_dir=tmp_path)
    assert [c.status for c in report.configurations] == ["complete"] * 2
    assert report.final_evaluation is not None and report.final_evaluation.status == "complete"
