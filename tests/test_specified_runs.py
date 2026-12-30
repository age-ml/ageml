"""S2 acceptance: specification-driven runs, bindings and preflight."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from builders import MIXED, load_bound
from sklearn.impute import IterativeImputer
from sklearn.neural_network import MLPClassifier

from ageml.__main__ import main
from ageml.api import run
from ageml.domain import Binding, ParameterKey, PipelinePlan, PlanNode
from ageml.execution.worker import build
from ageml.factory import BuildContext
from ageml.pipelines import render
from ageml.resources import DIR_EXAMPLES
from ageml.specification import SpecificationError


def key(node: str, candidate: str, name: str) -> ParameterKey:
    return ParameterKey(node_id=node, candidate_id=candidate, name=name)


def test_shared_names_and_repeated_candidates_bind_independently() -> None:
    imputer, scaler, mlp = "iterative_imputer@1", "min_max_scaler@1", "mlp_classifier@1"
    plan = PipelinePlan(
        task="classification",
        nodes=(
            PlanNode(node_id="imputer", candidate_id=imputer),
            PlanNode(node_id="first", candidate_id=scaler),
            PlanNode(node_id="second", candidate_id=scaler),
            PlanNode(node_id="classifier", candidate_id=mlp),
        ),
    )
    bindings = (
        Binding(key=key("imputer", imputer, "max_iter"), value=10),
        Binding(key=key("first", scaler, "feature_range"), value=(0.0, 1.0)),
        Binding(key=key("second", scaler, "feature_range"), value=(-1.0, 1.0)),
        Binding(key=key("classifier", mlp, "max_iter"), value=300),
        Binding(key=key("classifier", mlp, "hidden_layer_sizes"), value=(8, 4)),
    )
    source, _ = render(plan)
    steps = build(source, BuildContext(bindings)).named_steps  # type: ignore[attr-defined]
    assert isinstance(steps["imputer"], IterativeImputer)
    assert isinstance(steps["classifier"], MLPClassifier)
    assert (steps["imputer"].max_iter, steps["classifier"].max_iter) == (10, 300)
    assert steps["first"].feature_range == (0.0, 1.0)
    assert steps["second"].feature_range == (-1.0, 1.0)
    assert steps["classifier"].hidden_layer_sizes == (8, 4)


def mixed(task: str) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    size = 90
    colour = rng.choice(["red", "green"], size=size)
    x = rng.normal(size=size)
    signal = x + (colour == "red") * 2.0
    y = np.where(signal > 1, "high", "low") if task == "classification" else signal
    frame = pd.DataFrame({"y": y, "x": x, "colour": colour, "row": range(size)})
    frame.loc[::10, "x"] = np.nan
    frame.loc[::11, "colour"] = None
    frame.loc[5, "colour"] = "seen-once"
    return frame


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_mixed_examples_run(task: str, tmp_path: Path) -> None:
    spec = load_bound(DIR_EXAMPLES / f"mixed-{task}.yaml", task=task)
    result = run(mixed(task), spec, runs_dir=tmp_path)
    kept = set(type(spec).model_fields) - {"assisted", "inferred", "llm"}  # no model is there
    assert result.specification is not None
    assert result.specification.model_dump(include=kept) == spec.model_dump(include=kept)
    assert result.best is not None and result.best.score is not None
    assert np.isfinite(result.best.score)
    node_ids = {binding.key.node_id for binding in result.best.configuration.bindings}
    assert {"numeric-imputation", "categorical-imputation"} <= node_ids


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda f: f.drop(columns="x"), r"columns.numeric.0.*'x'"),
        (lambda f: f.assign(extra=1), r"undeclared.*extra"),
        (lambda f: f.assign(x="text"), r"columns.numeric.0.*numeric"),
        (lambda f: f.assign(y="one"), r"columns.target.*class"),
    ],
)
def test_preflight_rejects_mismatched_data(change: object, message: str, tmp_path: Path) -> None:
    spec = load_bound(DIR_EXAMPLES / "mixed-classification.yaml")
    with pytest.raises(SpecificationError, match=message):
        run(change(mixed("classification")), spec, runs_dir=tmp_path)  # type: ignore[operator]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("role", ["sample_weight"])
def test_unsupported_column_roles_fail_preflight(role: str, tmp_path: Path) -> None:
    columns = {**{k: v for k, v in MIXED.items() if k != "ignored"}, role: "row"}
    spec = load_bound(DIR_EXAMPLES / "mixed-classification.yaml", columns=columns)
    with pytest.raises(SpecificationError, match=rf"columns.{role}.*not supported"):
        run(mixed("classification"), spec, runs_dir=tmp_path)


def test_cli_validates_runs_and_prints_schema(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    example = str(DIR_EXAMPLES / "mixed-classification.yaml")
    data = tmp_path / "data.csv"
    mixed("classification").to_csv(data, index=False)
    assert main(["validate", example]) == 0
    assert main(["schema"]) == 0
    assert '"title": "Specification"' in capsys.readouterr().out
    runs = tmp_path / "runs"
    command = ["run", "--spec", example, "--data", str(data)]
    assert main([*command, "--target", "y", "--runs-dir", str(runs)]) == 0
    (directory,) = runs.iterdir()
    output = capsys.readouterr().out
    assert str(directory) in output and "validation balanced_accuracy" in output

    broken = tmp_path / "broken.yaml"
    broken.write_text("version: 1\n", encoding="utf-8")
    assert main(["validate", str(broken)]) == 2
    assert "pipeline" in capsys.readouterr().err
