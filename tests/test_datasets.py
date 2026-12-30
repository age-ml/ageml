"""What is inferred from established datasets, against the types that UCI documents for them."""

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from ruamel.yaml import YAML

from ageml import api
from ageml.specification import (
    Inputs,
    Question,
    SpecificationError,
    dump_inputs,
    infer,
    load_inputs,
    load_specification,
)

DIR = Path(__file__).parent / "data" / "uci"
DATASETS: dict[str, dict[str, Any]] = YAML(typ="safe", pure=True).load(
    (DIR / "datasets.yaml").read_text(encoding="utf-8")
)
SMALL = {"budget.plans": 2, "budget.trials": 2, "evaluation.folds": 1}


def read(name: str) -> pd.DataFrame:
    """The rows whose target is known, since the others are refused."""
    data = api.read_csv(DIR / f"{name}.csv")
    return data.dropna(subset=[DATASETS[name]["target"]]).reset_index(drop=True)


def inputs(name: str) -> Inputs:
    """What a user gives: the target, and the task only when asked for it."""
    known = DATASETS[name]
    return Inputs(target=known["target"], task=known["task"] if known.get("ask") else None)


def test_every_dataset_is_described_and_credited() -> None:
    assert {file.stem for file in DIR.glob("*.csv")} == set(DATASETS)
    assert all(known["doi"] and known["creators"] and known["uci"] for known in DATASETS.values())


@pytest.mark.parametrize("name", DATASETS)
def test_the_task_is_inferred_or_asked(name: str) -> None:
    known, data = DATASETS[name], read(name)
    if known.get("ask"):
        with pytest.raises(SpecificationError, match="classification or regression"):
            infer(load_specification(), data, Inputs(target=known["target"]))
    assert infer(load_specification(), data, inputs(name)).task == known["task"]


@pytest.mark.parametrize("name", DATASETS)
def test_columns_have_their_documented_kinds(name: str) -> None:
    known, data = DATASETS[name], read(name)
    padded = tuple(known.get("padded", ()))
    bound = infer(load_specification(), data, inputs(name))
    ignored = known.get("ignored", {})
    assert set(bound.columns.categorical) == {*known.get("categorical", ()), *padded}
    assert set(bound.columns.ignored) == set(ignored)
    dates = known.get("datetime", ())
    assert set(bound.columns.datetime) == set(dates)
    named = {known["target"], *bound.columns.categorical, *ignored, *dates}
    assert set(bound.columns.numeric) == set(data.columns) - named
    reasons = {d.path.removeprefix("columns."): d.reason for d in bound.inferred}
    assert all(reason in reasons[column] for column, reason in ignored.items())

    assert set(known.get("coded", ())) <= set(bound.columns.numeric)


@pytest.mark.parametrize("name", DATASETS)
def test_what_values_cannot_reveal_is_asked(name: str) -> None:
    known, data = DATASETS[name], read(name)
    coded = {column for column in known.get("coded", ()) if data[column].nunique() > 2}
    padded = set(known.get("padded", ()))
    corrections = {
        **{f"columns.{column}": "categorical" for column in coded},
        **{f"columns.{column}": "numeric" for column in padded},
    }

    def documented(questions: tuple[Question, ...]) -> dict[str, str]:
        guesses = {question.path: str(question.guess) for question in questions}
        assert corrections.keys() <= guesses.keys()
        assert ("task" in guesses) == known.get("ask", False)
        return guesses | corrections | ({"task": known["task"]} if "task" in guesses else {})

    target = Inputs(target=known["target"])
    bound = infer(load_specification(), data, target, documented, strict=True)
    assert bound.task == known["task"]
    assert padded <= set(bound.columns.numeric)
    assert set(bound.columns.categorical) == {*known.get("categorical", ()), *coded}
    saved = load_inputs(dump_inputs(bound))
    assert saved == Inputs(task=bound.task, **bound.columns.model_dump())


@pytest.mark.parametrize("name", DATASETS)
def test_the_default_specification_has_plans_for_it(name: str) -> None:
    report = api.plan(read(name), load_specification(overrides=SMALL), inputs(name))
    assert len(report.plans) == 2


# Missing values in both kinds of columns, a regression with gaps, dates with a row number.
@pytest.mark.parametrize("name", ["adult", "automobile", "bike-sharing"])
def test_pipelines_run_on_what_was_inferred(name: str, tmp_path: Path) -> None:
    spec = load_specification(overrides=SMALL)
    report = api.run(read(name), spec, inputs(name), runs_dir=tmp_path)
    assert [c.status for c in report.configurations] == ["complete"] * 2
    assert report.final_evaluation is not None and report.final_evaluation.status == "complete"


def test_rows_without_a_target_are_refused() -> None:
    data = api.read_csv(DIR / "automobile.csv")
    with pytest.raises(SpecificationError, match="the target has missing values"):
        api.plan(data, load_specification(), inputs("automobile"))
