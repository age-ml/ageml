"""Ordered categories, dates and text: declared or inferred, and turned into numbers."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ageml import api
from ageml.cli import main
from ageml.domain import ColumnRoles
from ageml.estimators import DateFeatures, TextFeatures
from ageml.specification import (
    Inputs,
    SpecificationError,
    as_features,
    dump_inputs,
    dump_specification,
    load_inputs,
    load_specification,
)

ROWS = 120
SIZES = ("S", "M", "L")
SMALL = {"budget.trials": 3, "evaluation.folds": 1}
COMPLAINTS = ("the parcel arrived late and broken", "the parcel was never delivered to me")
PRAISE = ("very fast delivery and a kind courier", "great service I will order again soon")


@pytest.fixture
def orders() -> pd.DataFrame:
    """What each column says about the target `late` is said by no other."""
    rng = np.random.default_rng(0)
    late = rng.integers(0, 2, ROWS)
    days = pd.date_range("2023-01-02", periods=ROWS, freq="D")
    return pd.DataFrame(
        {
            "price": rng.normal(size=ROWS),
            "size": rng.choice(SIZES, ROWS),
            "ordered": days.strftime("%d/%m/%Y"),
            "comment": [f"{(PRAISE, COMPLAINTS)[v][i % 2]} {i}" for i, v in enumerate(late)],
            "late": np.where(late == 1, "yes", "no"),
        }
    )


def test_dates_and_text_are_inferred_when_a_specification_has_a_place_for_them(
    orders: pd.DataFrame,
) -> None:
    bound = api.inspect(orders, load_specification(), Inputs(target="late"))
    assert bound.columns.datetime == ("ordered",) and bound.columns.text == ("comment",)
    guesses = {d.path: (d.answer, d.alternative) for d in bound.inferred if d.source == "guess"}
    assert guesses == {
        "columns.ordered": ("datetime", "time"),
        "columns.comment": ("text", "ignored"),
    }
    plain = """
version: 1
pipeline: [{parallel: {numeric: impute, categorical: encode}}, model]
steps:
  impute: {candidates: {simple_imputer: }}
  encode: {candidates: {one_hot_encoder: }}
  model: {candidates: {logistic_regression: }}
"""
    columns = api.inspect(orders, load_specification(plain), Inputs(target="late")).columns
    assert set(columns.ignored) == {"ordered", "comment"}


def test_every_kind_reaches_the_model_and_the_predictions(
    orders: pd.DataFrame, tmp_path: Path
) -> None:
    inputs = Inputs(target="late", ordinal={"size": SIZES})
    spec = load_specification(overrides=SMALL)
    report = api.run(orders, spec, inputs, runs_dir=tmp_path)
    assert all(c.status == "complete" for c in report.configurations)
    assert report.best is not None and report.best.score is not None
    assert report.best.score > 0.9  # only the comments tell
    # These few dates alone could start with the day or the month; the training data settles it.
    dates = pd.Series(["01/02/2024", None, "02/03/2024"])
    new = orders.iloc[:3].assign(size=pd.Series(["S", "XL", None]), ordered=dates)
    answer = api.predict(report.directory, new)
    assert answer["prediction"].tolist() == orders["late"].iloc[:3].tolist()


def test_values_have_one_representation_in_every_table() -> None:
    columns = ColumnRoles(
        categorical=("c",), ordinal={"o": ("1", "2", "3")}, datetime=("d",), text=("t",)
    )
    typed = pd.DataFrame(
        {
            "c": [1.0, None, 2.5],
            "o": [3, 1, 2],
            "d": pd.Series(["2024-01-31", "2024-02-01", None], dtype="datetime64[ns]"),
            "t": ["a", None, "b"],
        }
    )
    written = pd.DataFrame(
        {
            "c": ["1", None, "2.5"],
            "o": ["3", "1", "2"],
            "d": ["31/01/2024", "01/02/2024 00:00", None],
            "t": ["a", None, "b"],
        }
    )
    frames = [as_features(typed, columns, {"d": False}), as_features(written, columns, {"d": True})]
    assert (
        frames[0].astype({"d": "datetime64[ns]"}).equals(frames[1].astype({"d": "datetime64[ns]"}))
    )
    assert frames[0]["o"].tolist() == [2.0, 0.0, 1.0]


def test_an_order_known_to_pandas_is_kept(orders: pd.DataFrame) -> None:
    sizes = pd.Categorical(orders["size"], categories=SIZES, ordered=True)
    bound = api.inspect(orders.assign(size=sizes), load_specification(), Inputs(target="late"))
    assert bound.columns.ordinal == {"size": SIZES}
    assert "size" in bound.columns.of_kind("numeric")
    unordered = orders.assign(size=sizes.as_unordered())
    bound = api.inspect(unordered, load_specification(), Inputs(target="late"))
    assert bound.columns.categorical == ("size",)


@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        ({"ordinal": {"size": ("S", "M")}}, r"columns\.ordinal\.\S+: values outside its order: L"),
        ({"datetime": ("size",)}, "values that are not dates"),
        ({"ordinal": {"size": SIZES}, "categorical": ("size",)}, "size"),
    ],
)
def test_wrong_declarations_are_located(
    inputs: dict[str, object], message: str, orders: pd.DataFrame
) -> None:
    given = Inputs.model_validate({"target": "late", **inputs})
    with pytest.raises(SpecificationError, match=message):
        api.plan(orders, load_specification(overrides=SMALL), given)


def test_ambiguous_dates_are_refused(orders: pd.DataFrame) -> None:
    dates = [f"{i % 12 + 1:02}/{i // 12 + 1:02}/2024" for i in range(ROWS)]
    data = orders.assign(ordered=dates)
    guessed = api.inspect(data, load_specification(), Inputs(target="late"))
    assert guessed.columns.ignored == ("ordered",)  # a guess never stops a run
    with pytest.raises(SpecificationError, match="day or the month"):
        api.plan(data, load_specification(), Inputs(target="late", datetime=("ordered",)))


def test_the_command_line_takes_and_saves_orders(orders: pd.DataFrame, tmp_path: Path) -> None:
    data, file, again = (tmp_path / name for name in ("data.csv", "inputs.yaml", "again.yaml"))
    orders.assign(risk=["low", "high"] * (ROWS // 2)).to_csv(data, index=False)
    command = ["inspect", "--data", str(data), "--target", "late"]
    options = ["--ordinal", "size=S,M,L", "--ordinal", "risk=low,high", "--ignored", "comment"]
    assert main([*command, *options, "--save", str(file)]) == 0
    saved = load_inputs(file)
    assert saved.ordinal == {"size": SIZES, "risk": ("low", "high")}
    assert saved.datetime == ("ordered",)
    options = ["--dataset", str(file), "--categorical", "risk", "--save", str(again)]
    assert main([*command, *options]) == 0
    assert load_inputs(again).ordinal == {"size": SIZES}
    with pytest.raises(SystemExit):
        main([*command, "--ordinal", "size"])


def test_exports_keep_the_new_kinds(orders: pd.DataFrame) -> None:
    inputs = Inputs(target="late", ordinal={"size": SIZES})
    bound = api.inspect(orders, load_specification(), inputs)
    assert load_inputs(dump_inputs(bound)).ordinal == {"size": SIZES}
    text = dump_specification(bound)
    assert "datetime: date-reading" in text and "text: text-reading" in text
    assert dump_specification(api.inspect(orders, load_specification(text), inputs)) == text


def test_clusters_are_compared_by_dates_too(orders: pd.DataFrame, tmp_path: Path) -> None:
    dates = pd.to_datetime(["2020-01-01", "2024-01-01"] * (ROWS // 2)) + pd.to_timedelta(
        np.arange(ROWS), unit="h"
    )
    data = pd.DataFrame({"when": dates, "size": orders["size"]})
    inputs = Inputs(task="clustering", ordinal={"size": SIZES})
    report = api.run(data, load_specification(overrides=SMALL), inputs, runs_dir=tmp_path)
    assert report.best is not None and report.best.score is not None
    with pytest.raises(ValueError, match="text alone"):
        text = Inputs(task="clustering", text=("comment",))
        api.run(orders[["comment"]], load_specification(overrides=SMALL), text, runs_dir=tmp_path)


def test_dates_become_numbers_of_similar_size() -> None:
    days = pd.DataFrame({"d": pd.date_range("2024-01-01 06:00", periods=400, freq="D")})
    model = DateFeatures().fit(days)
    numbers = model.transform(days)
    assert numbers.shape == (400, 4)  # the hour never changes
    assert numbers.min() >= 0 and numbers.max() <= 1
    later = pd.DataFrame({"d": pd.Series(["2026-01-01", None], dtype="datetime64[ns]")})
    answer = model.transform(later)
    assert answer[0, 0] > 1 and np.allclose(answer[1], np.median(numbers, axis=0))
    circles = DateFeatures(cyclical=True).fit_transform(days)
    assert circles.shape == (400, 7)
    assert np.linalg.norm(circles[365, 1:3] - circles[0, 1:3]) < 0.1


def test_text_becomes_few_numbers() -> None:
    text = pd.DataFrame({"a": [*COMPLAINTS, *PRAISE, None], "b": [None] * 5}).astype("str")
    text = text.where(text != "nan")
    model = TextFeatures(n_components=3, random_state=0)
    numbers = model.fit_transform(text)
    assert numbers.shape == (5, 3) and np.isfinite(numbers).all()  # b has no word
    unseen = pd.DataFrame({"a": ["zzz", None], "b": ["now a word", None]})
    assert np.allclose(model.transform(unseen), 0)
