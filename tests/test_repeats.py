"""Whole experiments repeated under different seeds, summarized without hiding missing ones."""

import statistics
import threading
from pathlib import Path

import pandas as pd
import pytest
from builders import make_specification
from scoring import ScoringBackend

from ageml import api
from ageml.__main__ import main
from ageml.runtime import Event
from ageml.settings import Seeds
from ageml.specification import Specification, SpecificationError

GRID = {"alpha": [1.0, 100.0]}


def spec() -> Specification:
    evaluation = {"metric": "accuracy", "split_seed": 5}
    seeds = Seeds(repeats=3, estimator=(0, 1))
    return make_specification(GRID, evaluation=evaluation).model_copy(update={"seeds": seeds})


def test_every_repeat_changes_every_seed(numeric_frame: pd.DataFrame, tmp_path: Path) -> None:
    numeric_frame.loc[::7, "signal"] = 0.0  # scores must differ between splits
    report = api.repeat(numeric_frame, spec(), runs_dir=tmp_path, backend=ScoringBackend())
    assert report.expected == 3 and len(report.runs) == 3
    seeds = [run.request.seeds for run in report.runs]
    assert [run.request.evaluation.split_seed for run in report.runs] == [5, 6, 7]
    assert [s.planning for s in seeds] == [s.search for s in seeds] == [0, 1, 2]
    used = [seed for s in seeds for seed in s.estimator]
    assert len(set(used)) == 6  # no repeat shares an estimator seed with another
    assert len({run.partition.test for run in report.runs}) == 3
    assert {run.directory.parent for run in report.runs} == {report.directory}

    scores = [r.final_evaluation.result.score for r in report.runs]  # type: ignore[union-attr]
    (summary,) = [s for s in report.summaries if s.role == "test"]
    assert summary.metric == "accuracy" and summary.scores == tuple(scores)
    assert len(set(scores)) > 1
    assert summary.mean == pytest.approx(statistics.fmean(scores))
    assert summary.deviation == pytest.approx(statistics.stdev(scores))
    assert api.load_repeats(report.directory) == report


def test_interrupted_repeats_continue(numeric_frame: pd.DataFrame, tmp_path: Path) -> None:
    cancel = threading.Event()
    ended: list[str] = []

    def stop(event: Event) -> None:
        if event.kind == "run-ended":
            ended.append(event.run_id)
        if ended and event.kind == "test-ended":
            cancel.set()

    first = api.repeat(
        numeric_frame,
        spec(),
        runs_dir=tmp_path,
        backend=ScoringBackend(),
        observer=stop,
        cancel=cancel,
    )
    assert first.expected == 3 and len(first.runs) == 1
    assert [s.deviation for s in first.summaries] == [None, None]

    backend = ScoringBackend()
    whole = api.resume_repeats(first.directory, backend=backend)
    assert len(whole.runs) == 3 and whole.runs[0] == first.runs[0]
    calls = backend.calls
    assert api.resume_repeats(first.directory, backend=backend) == whole
    assert backend.calls == calls


def test_a_single_run_refuses_a_repeated_specification(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    with pytest.raises(SpecificationError, match="repeat"):
        api.run(numeric_frame, spec(), runs_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_repeats_from_the_command_line(
    numeric_frame: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    numeric_frame.to_csv("data.csv", index=False)
    Path("spec.yaml").write_text(
        """
version: 1
task: classification
columns: {target: target, numeric: [signal, noise]}
evaluation: {metric: accuracy}
pipeline:
  - {id: imputer, candidates: [{use: simple_imputer@1}]}
  - {id: model, candidates: [{use: logistic_regression@1}]}
""",
        encoding="utf-8",
    )
    command = ["run", "spec.yaml", "--data", "data.csv", "--seeds-repeats", "2"]
    assert main([*command, "--search-only"]) == 0
    output = capsys.readouterr().out
    assert "over 2 of 2 repeats" in output and "test accuracy" not in output
    (directory,) = Path("runs").iterdir()
    assert main(["resume", str(directory)]) == 0
    assert "test accuracy" in capsys.readouterr().out
