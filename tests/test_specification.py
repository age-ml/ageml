"""S2 acceptance: strict loading with field paths and qualified parameter ownership."""

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from ruamel.yaml import YAML

from ageml.components import COMPONENTS, canonical_value
from ageml.domain import Choices
from ageml.resources import DIR_EXAMPLES
from ageml.specification import Specification, SpecificationError, load_specification

BASE = """
version: 1
task: classification
columns:
  target: y
  numeric: [a, b]
evaluation:
  metric: accuracy
pipeline:
  - id: imputer
    candidates:
      - use: iterative_imputer@1
        parameters:
          max_iter: [10]
  - id: classifier
    candidates:
      - use: mlp_classifier@1
        parameters:
          max_iter: [300]
          hidden_layer_sizes: [[8], [8, 4]]
"""


def rejected(text: str) -> dict[str, str]:
    with pytest.raises(SpecificationError) as error:
        load_specification(text)
    for issue in error.value.issues:
        assert issue.path in str(error.value)
    return {issue.path: issue.message for issue in error.value.issues}


def test_base_specification_loads() -> None:
    spec = load_specification(BASE)
    domain = spec.pipeline[1].candidates[0].parameters["hidden_layer_sizes"]
    assert domain == Choices(values=((8,), (8, 4)))
    assert Specification.model_validate_json(spec.canonical_payload()) == spec


@pytest.mark.parametrize(
    ("old", "new", "path", "message"),
    [
        ("  metric: accuracy", "  metric: accuracy\n  metric: accuracy", "line 9", "duplicate key"),
        ("task: classification", "tsak: classification", "tsak", "not permitted"),
        ("version: 1", "version: 2", "version", "1"),
        ("version: 1", "version: '1'", "version", "1"),
        ("id: classifier", "id: imputer", "pipeline.1.id", "duplicate"),
        ("max_iter: [10]", "max_iter: []", "pipeline.0.candidates.0.parameters.max_iter", "empty"),
        (
            "max_iter: [10]",
            "max_iter: ['10']",
            "pipeline.0.candidates.0.parameters.max_iter.0",
            "integer",
        ),
        (
            "max_iter: [10]",
            "max_iter: [true]",
            "pipeline.0.candidates.0.parameters.max_iter.0",
            "integer",
        ),
        (
            "max_iter: [10]",
            "max_iter: [10, 10]",
            "pipeline.0.candidates.0.parameters.max_iter",
            "repeated",
        ),
        (
            "max_iter: [10]",
            "max_iter: {low: 9, high: 3}",
            "pipeline.0.candidates.0.parameters.max_iter",
            "low",
        ),
        (
            "max_iter: [10]",
            "max_iter: {low: 1.5, high: 3}",
            "pipeline.0.candidates.0.parameters.max_iter.low",
            "integer",
        ),
        ("max_iter: [10]", "depth: [10]", "pipeline.0.candidates.0.parameters.depth", "unknown"),
        (
            "max_iter: [10]",
            "random_state: [10]",
            "pipeline.0.candidates.0.parameters.random_state",
            "seed",
        ),
        ("iterative_imputer@1", "nope@1", "pipeline.0.candidates.0.use", "unknown"),
        ("iterative_imputer@1", "ridge@1", "pipeline.0.candidates.0.use", "estimator"),
        ("mlp_classifier@1", "ridge@1", "pipeline.1.candidates.0.use", "classification"),
        ("mlp_classifier@1", "min_max_scaler@1", "pipeline.1.candidates.0.use", "estimator"),
        ("metric: accuracy", "metric: rmse", "evaluation.metric", "classification"),
        ("metric: accuracy", "metric: nope", "evaluation.metric", "unknown"),
        ("numeric: [a, b]", "numeric: [a, y]", "columns.numeric.1", "target"),
        ("numeric: [a, b]", "numeric: []", "columns", "feature"),
        ("pipeline:", "budget: {trials: 0}\npipeline:", "budget.trials", "greater"),
        ("pipeline:", "budget: {trials: 2.5}\npipeline:", "budget.trials", "integer"),
        ("pipeline:", "budget: {plans: '3'}\npipeline:", "budget.plans", "integer"),
    ],
)
def test_defects_reject_with_field_paths(old: str, new: str, path: str, message: str) -> None:
    assert old in BASE
    issues = rejected(BASE.replace(old, new, 1))
    assert path in issues
    assert message in issues[path].lower()


def test_final_stage_cannot_be_optional_or_missing() -> None:
    text = BASE.replace("- id: classifier", "- id: classifier\n    optional: true")
    assert "optional" in rejected(text)["pipeline.1.optional"]
    assert "pipeline" in rejected(BASE.split("pipeline:")[0] + "pipeline: []\n")


def test_unrouted_columns_and_incompatible_kinds_reject() -> None:
    issues = rejected(BASE.replace("numeric: [a, b]", "numeric: [a]\n  categorical: [b]"))
    assert "categorical" in issues["pipeline.0.candidates.0.use"]


def test_loading_does_not_change_a_file(tmp_path: Path) -> None:
    file = tmp_path / "spec.yaml"
    file.write_text(BASE, encoding="utf-8")
    assert load_specification(file) == load_specification(BASE)
    assert file.read_text(encoding="utf-8") == BASE


@pytest.mark.parametrize(
    ("candidate", "name", "value"),
    [
        ("min_max_scaler@1", "feature_range", (0.0, 1.0)),
        ("mlp_classifier@1", "hidden_layer_sizes", (8, 4)),
        ("simple_imputer@1", "strategy", "median"),
        ("random_forest_classifier@1", "max_depth", None),
        ("logistic_regression@1", "alpha", 0.5),
    ],
)
def test_native_values_survive_serialization(candidate: str, name: str, value: object) -> None:
    assert repr(canonical_value(candidate, name, value)) == repr(value)


def test_packaged_examples_are_valid() -> None:
    examples = sorted(DIR_EXAMPLES.glob("*.yaml"))
    assert len(examples) >= 2
    for example in examples:
        load_specification(example)


def test_schema_is_generated_from_the_validated_model() -> None:
    schema = Specification.model_json_schema()
    assert json.dumps(schema)
    assert set(schema["required"]) == {"version", "task", "columns", "evaluation", "pipeline"}


@pytest.mark.parametrize("metric", ["roc_auc", "log_loss"])
def test_a_probability_metric_rejects_models_without_probabilities(metric: str) -> None:
    text = BASE.replace("metric: accuracy", f"metric: {metric}")
    assert load_specification(text)
    issues = rejected(text + "      - use: svc@1\n")
    assert list(issues) == ["pipeline.1.candidates.1.use"]
    assert "probabilities" in issues["pipeline.1.candidates.1.use"]


def test_an_unknown_model_is_reported_once() -> None:
    with pytest.raises(SpecificationError) as error:
        text = BASE.replace("metric: accuracy", "metric: roc_auc")
        load_specification(text.replace("mlp_classifier@1", "magic@1"))
    assert [issue.path for issue in error.value.issues] == ["pipeline.1.candidates.0.use"]


MODEL = "mlp_classifier@1"
RULE = """
constraints:
  - id: any
    when: {steps: [{step: classifier, use: [mlp_classifier@1]}]}
    require: [{step: classifier, use: [mlp_classifier@1]}]
"""


def test_a_name_without_a_version_means_the_same_as_the_full_one() -> None:
    full = load_specification(BASE + RULE)
    brief = load_specification((BASE + RULE).replace("@1", ""))
    assert brief == full and brief.fingerprint == full.fingerprint
    assert "mlp_classifier@1" in brief.model_dump_json()  # so runs record what they used


def test_a_name_without_a_version_means_the_latest(monkeypatch: pytest.MonkeyPatch) -> None:
    for later in ("mlp_classifier@10", "mlp_classifier@9"):
        monkeypatch.setitem(COMPONENTS, later, replace(COMPONENTS[MODEL], candidate_id=later))
    brief = load_specification((BASE + RULE).replace("@1", ""))
    assert brief.pipeline[-1].candidates[0].use == "mlp_classifier@10"
    assert brief.constraints[0].require[0].use == ("mlp_classifier@10",)
    pinned = load_specification(BASE + RULE)
    assert pinned.pipeline[-1].candidates[0].use == MODEL
    assert Specification.model_validate_json(pinned.model_dump_json()) == pinned


def test_the_same_candidate_with_and_without_a_version_is_a_duplicate() -> None:
    issues = rejected(BASE + "      - use: mlp_classifier\n")
    assert issues == {"pipeline.1.candidates.1.use": f"duplicate candidate {MODEL}"}


@pytest.mark.parametrize("name", ["magic", "mlp_classifier@", "mlp_classifier@2", ""])
def test_unknown_names_and_versions_are_refused(name: str) -> None:
    issues = rejected(BASE.replace(MODEL, f"'{name}'"))
    assert issues == {"pipeline.1.candidates.0.use": f"unknown candidate {name!r}"}


def test_packaged_examples_name_versions() -> None:
    def uses(node: Any) -> Iterator[str]:
        if isinstance(node, dict):
            found = node.get("use", [])
            yield from [found] if isinstance(found, str) else found
        for child in node.values() if isinstance(node, dict) else node:
            if isinstance(child, dict | list):
                yield from uses(child)

    for file in DIR_EXAMPLES.glob("*.yaml"):
        named = list(uses(YAML(typ="safe", pure=True).load(file.read_text(encoding="utf-8"))))
        assert named and set(named) <= set(COMPONENTS), file.name
