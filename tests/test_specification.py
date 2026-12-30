"""S2 acceptance: strict loading with field paths and qualified parameter ownership."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from builders import load_bound
from ruamel.yaml import YAML

from ageml.components import COMPONENTS, canonical_value
from ageml.domain import Choices
from ageml.resources import DIR_EXAMPLES
from ageml.specification import (
    BoundSpecification,
    Specification,
    SpecificationError,
    load_specification,
)

MODEL = "mlp_classifier@1"
NETWORK = """  mlp_classifier@1:
        max_iter: [300]
        hidden_layer_sizes: [[8], [8, 4]]"""
BASE = """
version: 1
task: classification
columns:
  target: y
  numeric: [a, b]
evaluation:
  metric: accuracy
pipeline: [imputer, classifier]
steps:
  imputer:
    candidates:
      iterative_imputer@1:
        max_iter: [10]
  classifier:
    candidates:
      mlp_classifier@1:
        max_iter: [300]
        hidden_layer_sizes: [[8], [8, 4]]
"""

HOW = (
    "; see `ageml candidates list`, or write the path of a class, such as "
    "sklearn.ensemble.ExtraTreesClassifier"
)


def rejected(text: str) -> dict[str, str]:
    with pytest.raises(SpecificationError) as error:
        load_bound(text)
    for issue in error.value.issues:
        assert issue.path in str(error.value)
    return {issue.path: issue.message for issue in error.value.issues}


def test_base_specification_loads() -> None:
    spec = load_bound(BASE)
    domain = spec.steps["classifier"].candidates[MODEL]["hidden_layer_sizes"]
    assert domain == Choices(values=((8,), (8, 4)))
    assert BoundSpecification.model_validate_json(spec.canonical_payload()) == spec


@pytest.mark.parametrize(
    ("old", "new", "path", "message"),
    [
        ("  metric: accuracy", "  metric: accuracy\n  metric: accuracy", "line 5", "duplicate key"),
        ("version: 1", "version: 1\ntsak: 2", "tsak", "not permitted"),
        ("version: 1", "version: 2", "version", "1"),
        ("version: 1", "version: '1'", "version", "1"),
        ("  classifier:", "  imputer:", "line 11", "duplicate key"),
        (
            "max_iter: [10]",
            "max_iter: []",
            "steps.imputer.candidates.iterative_imputer@1.max_iter",
            "empty",
        ),
        (
            "max_iter: [10]",
            "max_iter: ['10']",
            "steps.imputer.candidates.iterative_imputer@1.max_iter.0",
            "integer",
        ),
        (
            "max_iter: [10]",
            "max_iter: [true]",
            "steps.imputer.candidates.iterative_imputer@1.max_iter.0",
            "integer",
        ),
        (
            "max_iter: [10]",
            "max_iter: [10, 10]",
            "steps.imputer.candidates.iterative_imputer@1.max_iter",
            "repeated",
        ),
        (
            "max_iter: [10]",
            "max_iter: {low: 9, high: 3}",
            "steps.imputer.candidates.iterative_imputer@1.max_iter",
            "low",
        ),
        (
            "max_iter: [10]",
            "max_iter: {low: 1.5, high: 3}",
            "steps.imputer.candidates.iterative_imputer@1.max_iter.low",
            "integer",
        ),
        (
            "max_iter: [10]",
            "depth: [10]",
            "steps.imputer.candidates.iterative_imputer@1.depth",
            "unknown",
        ),
        (
            "max_iter: [10]",
            "random_state: [10]",
            "steps.imputer.candidates.iterative_imputer@1.random_state",
            "seed",
        ),
        ("iterative_imputer@1", "nope@1", "steps.imputer.candidates.nope@1", "unknown"),
        (
            "  iterative_imputer@1:\n        max_iter: [10]",
            "  ridge@1:",
            "steps.imputer.candidates.ridge@1",
            "not a model",
        ),
        (NETWORK, "  ridge@1:", "evaluation.metric", "no candidate performs"),
        (NETWORK, "  pca@1:", "steps.classifier.candidates.pca@1", "needs a model"),
        ("metric: accuracy", "metric: rmse", "evaluation.metric", "no candidate performs"),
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
    text = BASE.replace("  classifier:", "  classifier:\n    optional: true")
    assert "optional" in rejected(text)["steps.classifier.optional"]
    assert "pipeline" in rejected(BASE.replace("[imputer, classifier]", "[]"))


def test_unrouted_columns_and_incompatible_kinds_reject() -> None:
    issues = rejected(BASE.replace("numeric: [a, b]", "numeric: [a]\n  categorical: [b]"))
    assert "categorical" in issues["steps.imputer.candidates.iterative_imputer@1"]


def test_loading_does_not_change_a_file(tmp_path: Path) -> None:
    file = tmp_path / "spec.yaml"
    file.write_text(BASE, encoding="utf-8")
    assert load_bound(file) == load_bound(BASE)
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
    assert set(schema["required"]) == {"version", "pipeline", "steps"}


@pytest.mark.parametrize("metric", ["roc_auc", "log_loss"])
def test_a_probability_metric_rejects_models_without_probabilities(metric: str) -> None:
    text = BASE.replace("metric: accuracy", f"metric: {metric}")
    assert load_bound(text)
    issues = rejected(text + "      svc@1: {}\n")
    assert list(issues) == ["steps.classifier.candidates.svc@1"]
    assert "probabilities" in issues["steps.classifier.candidates.svc@1"]


def test_an_unknown_model_is_reported_once() -> None:
    with pytest.raises(SpecificationError) as error:
        text = BASE.replace("metric: accuracy", "metric: roc_auc")
        load_bound(text.replace("mlp_classifier@1", "magic@1"))
    assert [issue.path for issue in error.value.issues] == ["steps.classifier.candidates.magic@1"]


RULE = """
constraints:
  always:
    if: {classifier: mlp_classifier@1}
    require: {classifier: [mlp_classifier@1]}
"""


def test_a_name_without_a_version_means_the_same_as_the_full_one() -> None:
    full = load_bound(BASE + RULE)
    brief = load_bound((BASE + RULE).replace("@1", ""))
    assert brief == full and brief.fingerprint == full.fingerprint
    assert "mlp_classifier@1" in brief.model_dump_json()  # so runs record what they used


def test_a_name_without_a_version_means_the_latest(monkeypatch: pytest.MonkeyPatch) -> None:
    for later in ("mlp_classifier@10", "mlp_classifier@9"):
        monkeypatch.setitem(COMPONENTS, later, replace(COMPONENTS[MODEL], candidate_id=later))
    brief = load_bound((BASE + RULE).replace("@1", ""))
    assert list(brief.steps["classifier"].candidates) == ["mlp_classifier@10"]
    assert brief.constraints["always"].require["classifier"] == ("mlp_classifier@10",)
    pinned = load_bound(BASE + RULE)
    assert list(pinned.steps["classifier"].candidates) == [MODEL]
    assert BoundSpecification.model_validate_json(pinned.model_dump_json()) == pinned


def test_the_same_candidate_with_and_without_a_version_is_a_duplicate() -> None:
    (issue,) = rejected(BASE + "      mlp_classifier: {}\n").items()
    assert issue == ("steps.classifier.candidates", f"Value error, duplicate candidate {MODEL}")


@pytest.mark.parametrize("name", ["magic", "mlp_classifier@", "mlp_classifier@2", ""])
def test_unknown_names_and_versions_are_refused(name: str) -> None:
    issues = rejected(BASE.replace(MODEL, f"'{name}'"))
    assert issues == {f"steps.classifier.candidates.{name}": f"unknown candidate {name!r}{HOW}"}


def test_packaged_examples_name_versions() -> None:
    for file in DIR_EXAMPLES.glob("*.yaml"):
        content = YAML(typ="safe", pure=True).load(file.read_text(encoding="utf-8"))
        named = {use for step in content["steps"].values() for use in step["candidates"]}
        assert named and named <= set(COMPONENTS), file.name
