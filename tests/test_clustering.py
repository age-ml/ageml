"""Clustering: no target, new rows can be assigned, and every pipeline is scored in one space."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ageml import api
from ageml.components import COMPONENTS, METRICS
from ageml.domain import ColumnRoles, EvaluationPlan, Partition, Success
from ageml.evaluation import judge_output, partition, reference
from ageml.pipelines import verify
from ageml.resources import DIR_EXAMPLES
from ageml.specification import Specification, SpecificationError, load_specification

COLUMNS = ColumnRoles(numeric=("a", "b"), categorical=("kind",), ignored=("truth",))
CLUSTERERS = [name for name, item in COMPONENTS.items() if item.estimates == "clustering"]


@pytest.fixture
def blobs() -> pd.DataFrame:
    """Three separated groups whose columns have very different scales."""
    rng = np.random.default_rng(0)
    truth = np.arange(150) % 3
    data = pd.DataFrame(
        {
            "a": truth * 10 + rng.normal(size=150),
            "b": (truth == 1) * 10_000 + rng.normal(scale=900, size=150),
            "kind": np.where(truth == 2, "x", "y"),
            "truth": truth,
        }
    )
    data.loc[::17, "b"] = np.nan
    return data


def space_of(data: pd.DataFrame, split: Partition) -> pd.DataFrame:
    space = reference(data, COLUMNS, "clustering", split)
    assert isinstance(space, pd.DataFrame)
    return space


def specify(**overrides: Any) -> Specification:
    text = (DIR_EXAMPLES / "default-clustering.yaml").read_text(encoding="utf-8")
    text = text.replace("[number_1, number_2]", "[a, b]").replace(
        "categorical: [category_1]", "categorical: [kind]\n  ignored: [truth]"
    )
    changes = {"budget.trials": 8, "evaluation.folds": 2, "budget.plans": 100}
    return load_specification(text, {**changes, **overrides})


def test_the_default_profile_finds_known_groups(blobs: pd.DataFrame, tmp_path: Path) -> None:
    report = api.run(blobs, specify(), runs_dir=tmp_path)
    assert report.best is not None and report.best.score is not None
    assert report.best.score > 0.6
    assert report.final_evaluation is not None and report.final_evaluation.result is not None
    result = report.final_evaluation.result
    pairs = {(blobs["truth"][p.row_id], p.label) for p in result.predictions}
    assert len(pairs) == 3  # unseen rows fall in the group they belong to
    assert api.load_run(report.directory) == report

    revised = api.revise(report.directory, metric="davies_bouldin")
    assert revised.best is not None and revised.best.score != report.best.score
    scored = {c.configuration.fingerprint for c in report.configurations if c.score is not None}
    kept = {
        attempt.run
        for item in revised.configurations
        if item.configuration.fingerprint in scored
        for trial in item.trials
        for attempt in trial.attempts
    }
    assert kept == {report.run_id}  # labels are scored again without fitting


@pytest.mark.parametrize("use", CLUSTERERS)
def test_every_clusterer_labels_unseen_rows(use: str, blobs: pd.DataFrame, tmp_path: Path) -> None:
    text = f"""
version: 1
task: clustering
columns: {{numeric: [a], ignored: [b, kind, truth]}}
evaluation: {{metric: silhouette}}
pipeline: [model]
steps:
  model: {{candidates: {{{use}: }}}}
"""
    report = api.run(blobs, load_specification(text), runs_dir=tmp_path)
    (item,) = report.configurations
    assert verify(item.source, item.plan).admitted
    assert item.status == "complete", item.trials
    assert report.final_evaluation is not None and report.final_evaluation.result is not None


def test_scores_do_not_depend_on_units_or_test_rows(blobs: pd.DataFrame) -> None:
    split = partition(blobs, COLUMNS, "clustering", EvaluationPlan(metric="silhouette", folds=3))
    space = space_of(blobs, split)
    assert not np.isnan(space.to_numpy()).any()
    assert "truth" not in space.columns
    rescaled = blobs.assign(b=blobs["b"] * 1000 - 5)
    pd.testing.assert_frame_equal(space, space_of(rescaled, split))
    development = list(split.development)
    altered = blobs.copy()
    altered.loc[list(split.test), ["a", "b"]] = 1e6
    pd.testing.assert_frame_equal(
        space.iloc[development],
        space_of(altered, split).iloc[development],
    )
    # Two rows that differ in one category only are one standard deviation apart.
    pair = pd.DataFrame({"a": [1.0] * 40, "b": [1.0] * 40, "kind": ["x", "y"] * 20, "truth": 0})
    split = partition(pair, COLUMNS, "clustering", EvaluationPlan(metric="silhouette"))
    rows = space_of(pair, split).to_numpy()
    assert np.linalg.norm(rows[0] - rows[1]) == pytest.approx(1)


def test_metrics_rank_a_good_grouping_first(blobs: pd.DataFrame) -> None:
    metrics = [name for name, metric in METRICS.items() if metric.task == "clustering"]
    assert len(metrics) == 3
    split = partition(blobs, COLUMNS, "clustering", EvaluationPlan(metric="silhouette"))
    space = space_of(blobs, split)
    rows = split.folds[0].validation
    good = tuple(int(blobs["truth"][row]) for row in rows)
    poor = tuple(row % 2 for row in rows)
    for metric in metrics:
        scores = [
            judge_output(metric, space, rows, (), Success(row_ids=rows, labels=labels))
            for labels in (good, poor)
        ]
        better, worse = (s.score for s in scores)  # type: ignore[union-attr]
        assert (better > worse) == METRICS[metric].greater_is_better, metric
    one = Success(row_ids=rows, labels=(0,) * len(rows))
    single = judge_output("silhouette", space, rows, (), one)
    assert single.kind == "invalid-output"  # type: ignore[union-attr]


def test_targets_belong_to_supervised_tasks_only(blobs: pd.DataFrame) -> None:
    text = (DIR_EXAMPLES / "default-clustering.yaml").read_text(encoding="utf-8")
    with pytest.raises(SpecificationError, match=r"columns.target: clustering has no target"):
        load_specification(text.replace("columns:\n", "columns:\n  target: truth\n"))
    text = (DIR_EXAMPLES / "default-regression.yaml").read_text(encoding="utf-8")
    with pytest.raises(SpecificationError, match=r"columns.target: .*needs"):
        load_specification(text.replace("  target: target\n", ""))
    with pytest.raises(SpecificationError, match="does not measure"):
        specify(**{"evaluation.metric": "accuracy"})
