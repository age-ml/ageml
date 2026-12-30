"""Every candidate a specification can name can be looked up from the command line."""

import json
from dataclasses import replace
from typing import Any

import pytest

from ageml.__main__ import main
from ageml.components import COLUMN_TRANSFORMER, COMPONENTS, canonical_value

USABLE = [name for name in COMPONENTS if name != COLUMN_TRANSFORMER]


def shown(capsys: pytest.CaptureFixture[str], *arguments: str) -> str:
    assert main(["candidates", *arguments]) == 0
    return capsys.readouterr().out


def parameters(text: str) -> dict[str, tuple[str, str]]:
    """Accepted values and default of each parameter."""
    lines = text.partition("parameters:\n")[2].splitlines()
    rows = [line.strip().rpartition("  default ") for line in lines if "  default " in line]
    return {left.split()[0]: (left.partition(" ")[2].strip(), default) for left, _, default in rows}


def test_the_list_has_every_candidate_once(capsys: pytest.CaptureFixture[str]) -> None:
    rows = [line.split() for line in shown(capsys, "list").splitlines()[1:]]
    assert [row[0] for row in rows] == USABLE
    kinds = {row[0]: row[1] for row in rows}
    assert kinds["robust_scaler@1"] == "transformer"
    assert kinds["smote@1"] == "sampler"
    assert kinds["svc@1"] == "model"


def test_the_list_can_be_limited_to_a_task(capsys: pytest.CaptureFixture[str]) -> None:
    names = {line.split()[0] for line in shown(capsys, "list", "--task", "regression").splitlines()}
    assert {"ridge@1", "robust_scaler@1", "select_k_best_regression@1"} <= names
    assert not names & {"svc@1", "k_means@1", "smote@1", "select_k_best_classification@1"}


@pytest.mark.parametrize("name", USABLE)
def test_every_parameter_is_shown_with_a_valid_default(
    name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    text = shown(capsys, "show", name)
    assert COMPONENTS[name].path in text
    listed = parameters(text)
    assert set(listed) == set(COMPONENTS[name].parameters)
    for parameter, (accepted, default) in listed.items():
        assert accepted
        if default == '"auto", only by leaving it out':
            assert parameter == "n_init"
            continue
        value: Any = json.loads(default)
        value = tuple(value) if isinstance(value, list) else value
        canonical_value(name, parameter, value)


def test_a_candidate_is_described(capsys: pytest.CaptureFixture[str]) -> None:
    text = shown(capsys, "show", "pca")
    assert text.startswith("pca@1")
    listed = parameters(text)
    assert listed["n_components"][0] == "integer >= 1, number > 0 and < 1, or null"
    assert listed["whiten"] == ("true or false", "false")
    forest = parameters(shown(capsys, "show", "random_forest_classifier"))
    assert forest["max_features"][0] == '"sqrt", "log2", number > 0 and <= 1, or null'
    scaler = parameters(shown(capsys, "show", "min_max_scaler"))
    assert scaler["feature_range"] == ("[number, number]", "[0, 1]")
    network = parameters(shown(capsys, "show", "mlp_classifier"))
    assert network["hidden_layer_sizes"][0] == "[integer >= 1, ...]"


def test_values_that_age_ml_chooses_are_visible(capsys: pytest.CaptureFixture[str]) -> None:
    text = shown(capsys, "show", "categorical_imputer")
    assert parameters(text)["strategy"][1] == '"most_frequent"'  # not the library's "mean"
    assert 'fill_value: "missing"' in text
    assert "probabilities" in shown(capsys, "show", "svc")


def test_versions_can_be_told_apart(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    later = replace(COMPONENTS["pca@1"], candidate_id="pca@2")
    monkeypatch.setitem(COMPONENTS, "pca@2", later)
    assert shown(capsys, "show", "pca").startswith("pca@2 (latest)")
    assert shown(capsys, "show", "pca@1").startswith("pca@1 (latest is pca@2)")


@pytest.mark.parametrize("name", ["magic", "pca@7", "column_transformer"])
def test_an_unknown_candidate_is_an_error(name: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["candidates", "show", name]) == 2
    error = capsys.readouterr().err
    assert "unknown candidate" in error and "ageml candidates list" in error


def test_a_missing_library_is_explained(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = replace(COMPONENTS["smote@1"], path="not_installed.SMOTE")
    monkeypatch.setitem(COMPONENTS, "smote@1", broken)
    assert "default unknown until not_installed is installed" in shown(capsys, "show", "smote")
