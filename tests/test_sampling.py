"""Files that do not fit in memory."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ageml import api, sampling
from ageml.cli import main
from ageml.specification import Inputs, load_specification

ROWS = 2000


@pytest.fixture
def file(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    x = rng.normal(size=ROWS)
    data = pd.DataFrame(
        {
            "row": range(ROWS),
            "code": [f"0{i % 7}" for i in range(ROWS)],
            "note": ['a "quoted", text\nin two lines' if i % 3 else "?" for i in range(ROWS)],
            "x": x,
            "y": np.where(x > 0, "up", "down"),
        }
    )
    path = tmp_path / "data.csv"
    data.to_csv(path, index=False)
    return path


def test_a_sample_holds_whole_rows_in_order(file: Path) -> None:
    whole, data = api.read_csv(file), api.read_csv(api.sample_csv(file, 300))
    assert len(data) == 300 and data["row"].is_monotonic_increasing and data["row"].is_unique
    assert data["code"].str.startswith("0").all()
    pd.testing.assert_frame_equal(data, whole.iloc[data["row"]].reset_index(drop=True))
    everything = api.read_csv(api.sample_csv(file, ROWS * 2))
    pd.testing.assert_frame_equal(everything, whole)


def test_every_row_has_the_same_chance_in_chunks_of_any_size(
    file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    once = api.sample_csv(file, 300)
    monkeypatch.setattr(sampling, "CHUNK_BYTES", 1)
    assert api.sample_csv(file, 300) == once  # and it is the same every time
    assert api.sample_csv(file, 300, seed=1) != once
    counts = np.zeros(ROWS)
    for seed in range(40):
        drawn = api.read_csv(api.sample_csv(file, 500, seed=seed))["row"]
        counts[drawn] += 1
    blocks = counts.reshape(10, -1).mean(axis=1)  # each row is expected 10 times
    assert blocks.min() > 9 and blocks.max() < 11


def test_a_class_never_disappears_silently(file: Path) -> None:
    data = pd.read_csv(file, dtype="str")
    data.loc[5, "y"] = "rare"
    data.to_csv(file, index=False)
    with pytest.raises(ValueError, match="none with y = rare"):
        api.sample_csv(file, 50, target="y")
    assert api.sample_csv(file, 50, target="x").rows == ROWS  # numbers are not classes
    with pytest.raises(ValueError, match="at least one row"):
        api.sample_csv(file, 0)


def test_a_file_that_does_not_fit_is_refused_before_it_is_read(
    file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sampling, "_available", lambda: 1000)
    with pytest.raises(ValueError, match="--rows"):
        api.read_csv(file)
    assert len(api.read_csv(api.sample_csv(file, 10))) == 10
    monkeypatch.setattr(sampling, "_available", lambda: None)  # nothing tells
    assert len(api.read_csv(file)) == ROWS


def test_the_memory_of_this_machine_is_known_or_not() -> None:
    available = sampling._available()
    assert available is None or available > 1 << 20


def test_a_run_on_a_sample_says_so(
    file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    options = ["--data", str(file), "--target", "y", "--rows", "300", "--ignored", "note"]
    command = ["run", *options, "--runs-dir", str(tmp_path / "runs"), "--track", "no"]
    assert main([*command, "--budget-trials", "1", "--evaluation-folds", "1"]) == 0
    assert "sample: 300 random rows of 2000" in capsys.readouterr().out
    (directory,) = (tmp_path / "runs").iterdir()
    dataset = api.load_run(directory).dataset
    assert (dataset.rows, dataset.source_rows) == (300, ROWS)
    assert api.predict_csv(directory, file, tmp_path / "all.csv", rows=700) == ROWS


def test_repeats_remember_the_sample(file: Path, tmp_path: Path) -> None:
    small = {"budget.trials": 1, "evaluation.folds": 1, "seeds.repeats": 2}
    data = api.read_csv(api.sample_csv(file, 300))
    inputs = Inputs(target="y", ignored=("note",))
    spec = load_specification(overrides=small)
    first = api.repeat(data, spec, inputs, runs_dir=tmp_path, finalize=False)
    again = api.resume_repeats(first.directory)
    assert {run.dataset.source_rows for run in again.runs} == {ROWS}
