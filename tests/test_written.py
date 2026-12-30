"""Components that a language model writes: what may enter a pipeline, and what may not."""

import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scripted import LLM_SETTINGS, ScriptedBroker

from ageml import api
from ageml.assistance.vetting import vet
from ageml.cli import questions
from ageml.components import Written, component, latest
from ageml.domain import Failure, Success
from ageml.execution import LocalBackend
from ageml.execution.checking import check, look
from ageml.llm import LLMRequest
from ageml.specification import (
    BoundSpecification,
    Inputs,
    Specification,
    SpecificationError,
    dump_specification,
    load_specification,
    received,
)

GROUPER = '''
"""Rare categories, together."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class RareGrouper(TransformerMixin, BaseEstimator):
    def __init__(self, min_rows=10):
        self.min_rows = min_rows

    def fit(self, X, y=None):
        table = pd.DataFrame(np.asarray(X))
        self.kept_ = []
        for name in table:
            counts = table[name].value_counts()
            self.kept_.append(sorted(counts[counts >= self.min_rows].index))
        self.n_features_in_ = table.shape[1]
        return self

    def transform(self, X):
        table = pd.DataFrame(np.asarray(X))
        found = [table[n].where(table[n].isin(k), "other") for n, k in zip(table, self.kept_)]
        return np.column_stack(found).astype(object)
'''
CENTROID = """
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class CentroidClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, power=2.0):
        self.power = power

    def fit(self, X, y):
        table, y = np.asarray(X, dtype=float), np.asarray(y)
        self.classes_ = np.unique(y)
        self.centers_ = np.array([table[y == c].mean(axis=0) for c in self.classes_])
        self.scale_ = table.std(axis=0) + 1e-9
        return self

    def predict(self, X):
        gaps = np.abs(np.asarray(X, dtype=float)[:, None] - self.centers_) / self.scale_
        return self.classes_[(gaps ** self.power).sum(axis=2).argmin(axis=1)]
"""
TEXT = """
version: 1
pipeline:
  - parallel: {numeric: imputing, categorical: [grouping, encoding]}
  - model
steps:
  imputing: {candidates: {simple_imputer: }}
  grouping:
    candidates:
      rare_grouper:
        describe: Replace categories seen in fewer than min_rows rows with "other".
        min_rows: [2, 5]
  encoding: {candidates: {one_hot_encoder: }}
  model:
    candidates:
      centroid_classifier: {describe: Predict the class whose mean row is nearest., power: [1.0]}
      logistic_regression:
constraints:
  no-power: {if: {model: centroid_classifier}, require: {grouping: rare_grouper}}
"""
SOURCES = {"RareGrouper": GROUPER, "CentroidClassifier": CENTROID}
SETTINGS = {f"llm.{name}": value for name, value in LLM_SETTINGS.items()} | {
    "budget.trials": 4,
    "evaluation.folds": 1,
    "search.prioritizer": "none",
    "generation.approval": "checks",
    "assistance.columns": False,
    "assistance.values": "never",
    "assistance.ranges": False,
}
TARGET = Inputs(target="y", numeric=("a", "b"), categorical=("c",))


class PretendContainer(LocalBackend):
    """Stands in for isolation, because these sources are the test's own."""

    image = "pretend"


def table(rows: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    y = rng.choice(["no", "yes"], rows)
    signal = np.where(y == "yes", 2.0, -2.0)
    return pd.DataFrame(
        {"a": signal + rng.normal(size=rows), "b": rng.normal(size=rows)}
        | {"c": rng.choice(["x", "y", "z"], rows), "y": y}
    )


def load(text: str = TEXT, **overrides: Any) -> Specification:
    changes = {name.replace("__", "."): value for name, value in overrides.items()}
    return load_specification(text, SETTINGS | changes)


def author(request: LLMRequest) -> Any:
    if request.purpose == "review":
        return {"analysis": "It does what it should.", "problems": [], "verdict": "correct"}
    assert request.purpose == "component"
    return {
        "source": next(s for name, s in SOURCES.items() if f"Class name: {name}" in request.text)
    }


def inspected(spec: Specification, script: Any = author, **options: Any) -> BoundSpecification:
    options.setdefault("backend", PretendContainer())
    return api.inspect(table(), spec, TARGET, broker=ScriptedBroker(script), **options)


def draft(name: str = "rare_grouper", **fields: Any) -> Written:
    given = {"describe": "d", "accepts": ("categorical",), "parameters": ("min_rows",), **fields}
    return Written(name=name, **given)


def note(bound: BoundSpecification, name: str) -> str:
    return next(i.answer + ": " + i.reason for i in bound.inferred if i.path == f"written.{name}")


def test_described_candidates_are_named_after_their_content() -> None:
    spec = load()
    (grouper,), (centroid, ridge) = (
        tuple(spec.steps[name].candidates) for name in ("grouping", "model")
    )
    assert grouper.startswith("rare_grouper@") and ridge == "logistic_regression@1"
    assert component(centroid).estimates == "classification"  # by its name
    assert component(grouper).estimates is None
    rule = spec.constraints["no-power"]
    assert rule.when.selected["model"] == (centroid,) and rule.require["grouping"] == (grouper,)
    assert Specification.model_validate_json(spec.model_dump_json()) == spec
    other = load(TEXT.replace("nearest", "closest")).steps["model"].candidates
    assert centroid not in other


@pytest.mark.parametrize(
    ("candidate", "message"),
    [
        ("ridge: {describe: x}", "already ridge@1"),
        ("thing: {runtime: 'a; rm -rf'}", "runtime"),
        ("thing: {describe: x, task: cooking}", "task"),
        ("thing: ", "unknown candidate"),
    ],
)
def test_wrong_descriptions_are_located(candidate: str, message: str) -> None:
    text = f"version: 1\npipeline: [m]\nsteps: {{m: {{candidates: {{{candidate}}}}}}}"
    with pytest.raises(SpecificationError, match=message):
        load_specification(text)


def test_without_a_runtime_short_names_are_of_scikit_learn() -> None:
    path = "sklearn.ensemble.ExtraTreesClassifier"
    assert latest("extra_trees_classifier") == latest("ExtraTreesClassifier") == path
    text = "version: 1\npipeline: [m]\nsteps: {m: {candidates: {ExtraTreesClassifier: "
    for runtime in ("scikit-learn", "sklearn"):
        spec = load_specification(text + f"{{runtime: {runtime}, n_estimators: [5]}}}}}}}}")
        assert [*spec.steps["m"].candidates] == [path] and not spec.written


def test_steps_receive_what_can_reach_them() -> None:
    bound = inspected(load())
    assert received(bound, "grouping") == received(bound, "encoding") == ("categorical",)
    assert received(bound, "model") == ("numeric",)


def test_written_components_run_predict_and_are_exported(tmp_path: Path) -> None:
    broker, backend = ScriptedBroker(author), PretendContainer()
    data = table()
    text = TEXT.replace("      logistic_regression:\n", "")
    options: dict[str, Any] = {"backend": backend, "broker": broker}
    report = api.run(data, load(text), TARGET, runs_dir=tmp_path, **options)
    assert report.best is not None and report.best.score is not None and report.best.score > 0.8
    assert report.final_evaluation is not None and report.final_evaluation.result is not None
    assert [r.purpose for r in broker.requests] == ["component", "review"] * 2
    assert len(report.exchanges) == 4 and "ageml_written.m" in report.best.source
    found = api.predict(report.directory, data, backend=backend)
    assert (found["prediction"] == data["y"]).mean() > 0.8
    api.export_pipeline(report.directory, tmp_path / "edit")
    exported = {file.read_text() for file in (tmp_path / "edit" / "ageml_written").iterdir()}
    assert exported == {source.strip() + "\n" for source in SOURCES.values()}


def test_requests_describe_no_data() -> None:
    broker = ScriptedBroker(author)
    api.inspect(table(), load(), TARGET, broker=broker, backend=PretendContainer())
    first = broker.requests[0].text
    assert "fewer than min_rows" in first and "categorical columns" in first
    assert "'y'" not in first and '"c"' not in first


def test_a_saved_specification_holds_the_source_and_asks_nothing(tmp_path: Path) -> None:
    bound = inspected(load())
    text = dump_specification(bound)
    assert "rare_grouper:" in text and "rare_grouper@" not in text
    assert "        return np.column_stack(found)" in text  # readable, on its own lines
    saved = load_specification(text, {"assistance.mode": "off"})
    assert saved.written == bound.written and saved.steps.keys() == bound.steps.keys()
    with pytest.raises(ValueError, match="only in a container"):
        api.run(table(), saved, TARGET, runs_dir=tmp_path)
    plans = [
        {p.plan.fingerprint for p in api.plan(table(), spec, *given).plans}
        for spec, given in ((saved, (TARGET,)), (bound, ()))
    ]
    assert plans[0] == plans[1]


MODEL_ONLY = """
version: 1
pipeline: [model]
steps:
  model: {candidates: {centroid_classifier: {describe: Nearest mean.}, logistic_regression: }}
"""


def test_what_cannot_be_written_is_left_out_with_its_reason() -> None:
    spec, data = load(MODEL_ONLY), table().drop(columns="c")
    given = Inputs(target="y", numeric=("a", "b"))
    broker, inside = ScriptedBroker(author), PretendContainer()
    unattended = spec.model_copy(update={"generation": person()})
    for reason, bound in {
        "only in a container": api.inspect(data, spec, given, broker=broker),
        "nobody": api.inspect(data, unattended, given, broker=broker, backend=inside),
        "no language model": api.inspect(data, spec, given, backend=inside),
    }.items():
        said = note(bound, "centroid_classifier")
        assert said.startswith("left out") and reason in said
        report = api.plan(data, bound, broker=broker if bound.llm else None)
        assert {p.selection[-1].candidate_id for p in report.plans} == {"logistic_regression@1"}
        assert any("centroid_classifier" in ignored for ignored in report.ignored)
    required = load(MODEL_ONLY, assistance__mode="required")
    with pytest.raises(ValueError, match="only in a container"):
        api.inspect(data, required, given, broker=broker)


def person() -> Any:
    return load(generation__approval="person").generation


def test_a_person_has_the_last_word() -> None:
    seen: list[Written] = []

    def approve(item: Written) -> bool:
        seen.append(item)
        return item.name == "rare_grouper"

    bound = inspected(load(generation__approval="person"), approve=approve)
    assert [item.name for item in seen] == ["rare_grouper", "centroid_classifier"]
    assert "approved by you" in note(bound, "rare_grouper")
    assert note(bound, "centroid_classifier") == "left out: you refused it"
    assert [item.reviewed for item in bound.written] == [True, False]
    assert "no person reviewed it" in note(inspected(load()), "rare_grouper")


def test_findings_go_back_to_the_author_until_repairs_end() -> None:
    wrong = [
        GROUPER.replace("import numpy as np", "import os\nimport numpy as np"),
        GROUPER.replace(">= self.min_rows", "> self.min_row"),
        GROUPER,
    ]
    texts: list[str] = []
    doubt = {"case": "a", "problem": "Hm.", "confidence": 0.3}
    mistake = {"case": "c", "problem": "It counts missing values too.", "confidence": 0.9}
    verdicts = iter([[doubt, mistake], [doubt]])

    def script(request: LLMRequest) -> Any:
        if "RareGrouper" not in request.text:
            return author(request)
        if request.purpose == "review":
            return {"analysis": "", "problems": next(verdicts), "verdict": "wrong"}
        texts.append(request.text)
        return {"source": wrong[min(len(texts) - 1, 2)]}

    bound = inspected(load(generation__repairs=3), script)
    assert note(bound, "rare_grouper").startswith("written")
    assert "importing os is not allowed" in texts[1]
    assert "change nothing: min_rows" in texts[2]
    assert "It counts missing values too." in texts[3]
    texts.clear()
    verdicts = iter([[mistake]] * 9)
    assert "still had problems after 2 attempts" in note(
        inspected(load(generation__repairs=1), script), "rare_grouper"
    )


def test_what_the_tests_find_is_known_to_the_planner() -> None:
    found = check(draft(accepts=("categorical",)), {"min_rows": (2, 5)})
    assert isinstance(found, Failure)  # there is no source yet
    found = check(draft(source=GROUPER), {"min_rows": (2, 5)})
    assert isinstance(found, Success), found
    assert dict(found.facts) == {"produces": "", "missing": "removes"}
    model = draft("centroid_classifier", task="classification", accepts=("numeric",))
    found = check(model.updated(source=CENTROID), {"power": (1.0,)})
    assert isinstance(found, Success) and found.facts["missing"] in ("rejects", "keeps")


@pytest.mark.parametrize(
    ("before", "after", "finding"),
    [
        ("return np.column_stack(found)", "return np.column_stack(found)[:5]", "5 rows came out"),
        ("        return self\n", "        return None\n", "must return self"),
        ("where(table[n].isin(k)", "where(table[n] == table[n].iloc[0]", "the other rows"),
        (
            "        self.kept_ = []\n",
            "        X.iloc[0] = 'x'\n        self.kept_ = []\n",
            "chang",
        ),
        ("[counts >= self.min_rows]", "[counts >= self.min_rows + 1 / 0]", "at line"),
    ],
)
def test_components_that_misbehave_are_found_out(before: str, after: str, finding: str) -> None:
    assert before in GROUPER
    found = check(draft(source=GROUPER.replace(before, after)), {"min_rows": (2,)})
    assert isinstance(found, Failure) and finding in found.message, found


def test_a_model_must_learn_something() -> None:
    source = CENTROID.replace("argmin", "argmax")
    item = draft("centroid_classifier", task="classification", accepts=("numeric",), source=source)
    found = check(item, {})
    assert isinstance(found, Failure) and "learns almost nothing" in found.message


@pytest.mark.parametrize(
    ("line", "finding"),
    [
        ("import subprocess", "importing subprocess"),
        ("from . import x", "is not allowed"),
        ("from numpy import load", "importing load"),
        ("x = open('/etc/passwd')", "only imports"),
        ("def f(): return open('x')", "open is not allowed"),
        ("def f(): return pd.read_csv('x')", ".read_csv"),
        ("def f(): return np.lib.os.system('x')", ".os"),
        ("def f(x): return x.__globals__", ".__globals__"),
        ("def f(x): return getattr(x, '__globals__')", "'__globals__'"),
        ("def (", "not Python"),
        ("\n" * 400, "more than 400"),
    ],
)
def test_sources_reach_for_nothing_but_numbers(line: str, finding: str) -> None:
    assert vet(draft(), GROUPER) == ()
    assert any(finding in problem for problem in vet(draft(), GROUPER + line + "\n"))


@pytest.mark.parametrize(
    ("before", "after", "finding"),
    [
        ("class RareGrouper", "class Other", "define the class RareGrouper"),
        ("def transform", "def change", "no method transform"),
        ("min_rows=10", "min_rows", "needs a default"),
        ("min_rows=10", "min_rows=10, **others", "without * or **"),
        ("self.min_rows = min_rows", "self.min_rows = int(min_rows)", "only store"),
        ("X, y=None", "X, y=None, more=1", "fit must take X and y"),
        ("min_rows=10", "rows=10", "lacks the parameters min_rows"),
    ],
)
def test_classes_keep_to_the_conventions(before: str, after: str, finding: str) -> None:
    problems = vet(draft(), GROUPER.replace(before, after))
    assert any(finding in problem for problem in problems), problems


def test_a_library_must_be_in_the_image_and_describes_itself() -> None:
    found = look(draft("logistic_regression", runtime="scikit-learn"))
    assert isinstance(found, Success) and found.facts["imports"] == "sklearn"
    assert "sklearn.linear_model.LogisticRegression(" in found.facts["signature"]
    assert found.facts["documentation"]
    missing = look(draft(runtime="not-there"))
    assert isinstance(missing, Failure) and "--install" in missing.message
    other = look(draft(runtime="scikit-learn==0.1"))
    assert isinstance(other, Failure) and "not 0.1" in other.message


def test_a_component_can_adapt_a_library() -> None:
    adapter = textwrap.dedent("""
        import numpy as np
        from pydantic import BaseModel
        from sklearn.base import BaseEstimator, TransformerMixin


        class BaseModelScaler(TransformerMixin, BaseEstimator):
            def __init__(self, factor=2.0):
                self.factor = factor

            def fit(self, X, y=None):
                self.seen_ = BaseModel.__name__
                return self

            def transform(self, X):
                return np.asarray(X, dtype=float) * self.factor
    """)
    text = """
version: 1
pipeline: [scaling, model]
steps:
  scaling: {candidates: {base_model_scaler: {runtime: pydantic, factor: [3.0]}}}
  model: {candidates: {logistic_regression: }}
"""
    texts: list[str] = []

    def script(request: LLMRequest) -> Any:
        texts.append(request.text)
        return {"source": adapter} if request.purpose == "component" else author(request)

    spec = load(text)
    data = table().drop(columns="c")
    broker = ScriptedBroker(script)
    given = Inputs(target="y", numeric=("a", "b"))
    bound = api.inspect(data, spec, given, broker=broker, backend=PretendContainer())
    assert note(bound, "base_model_scaler").startswith("written")
    assert "pydantic.BaseModel" in texts[0]
    (item,) = bound.written
    assert item.produces == "numeric" and item.accepts == ("numeric",)


def test_a_person_sees_the_source_before_approving(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for reply, expected in (("y", True), ("", False), ("no", False)):
        monkeypatch.setattr("builtins.input", lambda _, said=reply: said)
        assert questions.approve(draft(source=GROUPER)) is expected
    shown = capsys.readouterr().out
    assert "self.kept_ = []" in shown and "rejects" in shown
