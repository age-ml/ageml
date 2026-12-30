"""Components that specifications name by the path of their class."""

import sys
from collections.abc import Iterator
from importlib import import_module
from pathlib import Path
from threading import Event

import pandas as pd
import pytest

from ageml import api
from ageml.cli import main
from ageml.components import COMPONENTS, allow_libraries, component, discovery
from ageml.domain import Outcome
from ageml.execution import LocalBackend
from ageml.execution.worker import execute
from ageml.pipelines import verify
from ageml.specification import BoundSpecification, Inputs, SpecificationError, load_specification

TREES = "sklearn.ensemble.ExtraTreesClassifier"
SPEC = """
version: 1
evaluation: {{folds: 1}}
search: {{strategy: grid}}
pipeline: [impute, prepare, model]
steps:
  impute: {{candidates: {{simple_imputer: }}}}
  prepare: {{candidates: {{{prepare}: }}}}
  model: {{candidates: {{{model}: }}}}
"""
LIBRARY = """
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.preprocessing import StandardScaler as Original

class StandardScaler(Original):
    pass

class Shift(TransformerMixin, BaseEstimator):
    def __init__(self, by=1.0): self.by = by
    def fit(self, X, y=None): self.fitted_ = True; return self
    def transform(self, X): return X + self.by

class Lengths(TransformerMixin, BaseEstimator):
    __ageml__ = {"accepts": ["categorical"], "produces": "numeric", "missing": "removes"}
    def fit(self, X, y=None): self.fitted_ = True; return self
    def transform(self, X): return X.map(lambda text: len(str(text)))

class Wrong(Shift):
    __ageml__ = {"accept": ["numeric"]}

class Needy(Shift):
    def __init__(self, by): self.by = by
"""


class InProcess(LocalBackend):
    """Runs jobs here, where a package made by a test can be imported."""

    def execute(self, workspace: Path, seconds: float, cancel: Event) -> Outcome:
        return execute(workspace)


@pytest.fixture
def library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    (tmp_path / "homemade.py").write_text(LIBRARY, encoding="utf-8")
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setattr(discovery, "_allowed", {*discovery.OWN})
    yield "homemade"
    discovery._described.cache_clear()
    sys.modules.pop("homemade", None)


def bound(data: pd.DataFrame, **names: str) -> BoundSpecification:
    text = SPEC.format(**{"prepare": "standard_scaler", "model": TREES, **names})
    return api.inspect(data, load_specification(text), Inputs(target="target"))


@pytest.mark.parametrize("name", COMPONENTS)
def test_a_class_says_of_itself_what_the_catalog_says(name: str) -> None:
    known = COMPONENTS[name]
    if not known.path.startswith(("sklearn", "imblearn")) or name == "column_transformer@1":
        pytest.skip("not a class one would name by its path")
    found = component(known.path)
    assert (found.estimates, found.resamples) == (known.estimates, known.resamples)
    assert known.seed_parameter in (None, found.seed_parameter)
    if name == "categorical_imputer@1":
        return  # the class suits both kinds of columns, and is described as numeric
    assert (found.accepts, found.produces) == (known.accepts, known.produces)
    if known.produces is None:  # the catalog's encoders are set to remove missing values
        assert found.missing == known.missing
    if known.estimates == "classification":
        assert found.probabilities == known.probabilities


def test_a_scikit_learn_class_is_searched_like_any_component(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    text = SPEC.format(prepare="sklearn.preprocessing.SplineTransformer", model=TREES)
    text = text.replace(f"{TREES}: ", f"{TREES}: {{n_estimators: [5, 10], max_features: [0.5]}}")
    spec = load_specification(text, {"budget.trials": 4})
    report = api.run(numeric_frame, spec, Inputs(target="target"), runs_dir=tmp_path)
    assert [c.status for c in report.configurations] == ["complete"] * 2
    assert report.best is not None and report.best.score is not None and report.best.score > 0.9
    assert f"import {TREES.rpartition('.')[2]}" in report.best.source
    seeds = {b.key.name for t in report.best.trials for b in t.spec.seeds}
    assert seeds == {"random_state"}
    assert len(api.predict(report.directory, numeric_frame)) == len(numeric_frame)


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ("{n_estimators: [0]}", "greater than or equal to 1"),
        ("{criterion: [best]}", "'gini'"),
        ("{trees: [5]}", "unknown parameter 'trees'"),
        ("{random_state: [1]}", "a seed controlled by AGE-ML"),
        ("{n_jobs: [4]}", "unknown parameter 'n_jobs'"),
    ],
)
def test_its_parameters_are_checked_before_a_run(parameters: str, message: str) -> None:
    text = SPEC.format(prepare="pca", model=TREES).replace(f"{TREES}: ", f"{TREES}: {parameters}")
    with pytest.raises(SpecificationError, match=message):
        load_specification(text)


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("sklearn.ensemble.NoSuchTrees", "cannot be imported"),
        ("sklearn.nowhere.Trees", "cannot be imported"),
        ("sklearn.metrics.accuracy_score", "not a class"),
        ("sklearn.ensemble.StackingClassifier", "without arguments"),
        ("sklearn.cluster.DBSCAN", "no `predict` method"),
        ("os.path.join", "'os' is not allowed"),
        ("ExtraTreesClassifier", "write the path of a class"),
        (f"{TREES}@1", "unknown candidate"),
    ],
)
def test_unusable_names_are_explained(name: str, message: str) -> None:
    with pytest.raises(SpecificationError, match=message):
        load_specification(SPEC.format(prepare="pca", model=name))


def test_a_library_is_not_even_imported_unless_allowed(library: str) -> None:
    with pytest.raises(SpecificationError, match="--allow-libraries homemade"):
        load_specification(SPEC.format(prepare=f"{library}.Shift", model=TREES))
    assert library not in sys.modules
    with pytest.raises(ValueError, match="importable package"):
        allow_libraries("home-made")


def test_own_components_run_and_their_library_is_recorded(
    library: str, numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    allow_libraries(library)
    spec = bound(numeric_frame, prepare=f"{library}.Shift")
    runs = tmp_path / "runs"
    report = api.run(numeric_frame, spec, runs_dir=runs, backend=InProcess(), finalize=False)
    assert [c.status for c in report.configurations] == ["complete"]
    (recorded,) = (version for name, version in report.environment.packages if name == library)
    assert recorded.startswith("source ")
    final = api.finalize(report.directory, backend=InProcess())
    assert final.final_evaluation is not None and final.final_evaluation.status == "complete"
    with (tmp_path / "homemade.py").open("a", encoding="utf-8") as stream:
        stream.write("# changed\n")
    with pytest.raises(ValueError, match="homemade source"):
        api.predict(report.directory, numeric_frame, backend=InProcess())


def test_a_class_declares_what_it_cannot_reveal(library: str) -> None:
    allow_libraries(library)
    found = component(f"{library}.Lengths")
    assert (found.accepts, found.produces) == (frozenset({"categorical"}), "numeric")
    assert found.missing == "removes"
    for name, message in (("Wrong", "unknown entries: accept"), ("Needy", "without arguments")):
        with pytest.raises(ValueError, match=message):
            component(f"{library}.{name}")


def test_classes_with_one_name_are_told_apart(library: str, numeric_frame: pd.DataFrame) -> None:
    allow_libraries(library)
    text = SPEC.format(prepare=f"{library}.StandardScaler", model=TREES)
    text = text.replace("impute, prepare", "impute, scale, prepare")
    text += "  scale: {candidates: {standard_scaler: }}\n"
    spec = load_specification(text)
    (planned,) = api.plan(numeric_frame, spec, Inputs(target="target")).plans
    from ageml.pipelines import render

    source, _ = render(planned.plan)
    assert "from homemade import StandardScaler\n" in source
    assert "import StandardScaler as StandardScaler2\n" in source
    assert verify(source, planned.plan).admitted
    swapped = source.replace("StandardScaler2(", "StandardScaler(")
    assert not verify(swapped, planned.plan).admitted


def test_the_command_line_describes_and_allows(
    library: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["candidates", "show", TREES]) == 0
    shown = capsys.readouterr().out
    assert "kind:            model" in shown and "n_estimators" in shown
    show = ["candidates", "show", f"{library}.Shift"]
    assert main(show) == 2
    assert "not allowed" in capsys.readouterr().err
    monkeypatch.setenv("AGEML_ALLOW_LIBRARIES", f"{library},sklearn")
    assert main(show) == 0
    assert "any value" in capsys.readouterr().out


def test_records_that_name_paths_load_without_importing_them(library: str) -> None:
    allow_libraries(library)
    text = SPEC.format(prepare=f"{library}.Shift", model=TREES)
    payload = load_specification(text).model_dump_json()
    sys.modules.pop(library)
    type(load_specification(text.replace(library + ".Shift", "pca"))).model_validate_json(payload)
    assert library not in sys.modules
    assert import_module(library).__name__ == library
