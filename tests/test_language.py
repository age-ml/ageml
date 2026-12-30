"""The specification language: steps, blocks and constraints that combine freely."""

import io
import itertools
from collections.abc import Iterator, Mapping
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ruamel.yaml import YAML

from ageml.domain import DataProfile
from ageml.planning.planner import enumerate_plans, propose
from ageml.planning.rules import admissible
from ageml.specification import (
    Specification,
    SpecificationError,
    applicable,
    load_specification,
)

FACTS = DataProfile(
    rows=100,
    numeric_features=1,
    categorical_features=1,
    columns_with_missing=0,
    numeric_with_missing=0,
    max_categories=2,
    classes=2,
    minority_fraction=0.4,
)
GENERAL = """
version: 1
task: classification
columns: {target: churned, numeric: [age], categorical: [country]}
evaluation: {metric: accuracy}
pipeline:
  - parallel:
      numeric: [imputation, scaling]
      categorical: encoding
  - choice: [classification, regression]
steps:
  imputation:
    candidates: {simple_imputer: {strategy: [median, mean]}}
  scaling:
    optional: true
    candidates: {standard_scaler: {}, robust_scaler: {}}
  encoding:
    candidates: {one_hot_encoder: }
  classification:
    candidates:
      random_forest_classifier: {n_estimators: [100, 300]}
      k_neighbors_classifier: {n_neighbors: [3, 10, 30]}
  regression:
    candidates: {random_forest_regressor: {}, ridge: {}}
constraints:
  neighbors-need-scaling:
    if: {classification: k_neighbors_classifier}
    require: {scaling: any}
"""
Selection = dict[str, str | None]


def load(content: Mapping[str, Any]) -> Specification:
    stream = io.StringIO()
    YAML(typ="safe", pure=True).dump(content, stream)
    return load_specification(stream.getvalue())


def selections(spec: Specification, facts: DataProfile = FACTS) -> list[Selection]:
    report = enumerate_plans(applicable(spec)[0], facts)
    assert report.status in ("complete", "unsatisfiable")
    return [{c.step_id: c.candidate_id for c in p.selection} for p in report.plans]


def rejected(text: str) -> dict[str, str]:
    with pytest.raises(SpecificationError) as error:
        load_specification(text)
    return {issue.path: issue.message for issue in error.value.issues}


def test_one_specification_covers_several_tasks() -> None:
    found = selections(load_specification(GENERAL))
    assert {s["classification"] for s in found} == {
        "random_forest_classifier@1",
        "k_neighbors_classifier@1",
    }
    assert len(found) == 3 + 2  # neighbours only with one of the scalers
    regression = GENERAL.replace("task: classification", "task: regression")
    found = selections(load_specification(regression.replace("accuracy", "rmse")))
    assert {s["regression"] for s in found} == {"random_forest_regressor@1", "ridge@1"}
    assert len(found) == 3 * 2


def test_what_does_not_apply_is_left_out_and_reported() -> None:
    text = GENERAL.replace("categorical: [country]", "ignored: [country]")
    spec = load_specification(text)
    reduced, ignored = applicable(spec)
    assert list(reduced.steps) == ["classification", "imputation", "scaling"]
    assert [line.partition(":")[0] for line in ignored] == ["encoding", "regression"]
    assert "categorical" in ignored[0] and "classification" in ignored[1]
    assert applicable(reduced) == (reduced, ())
    report = enumerate_plans(reduced, FACTS)
    (route,) = report.plans[0].plan.nodes[0].routes
    assert route.columns == "numeric"


def test_requirements_on_what_does_not_apply_count_as_met() -> None:
    rules = """
  impossible: {require: {encoding: any, regression: ridge}}
  partly: {require: {encoding: any, scaling: standard_scaler}}
  never: {if: {encoding: any}, forbid: {scaling: any}}
"""
    text = GENERAL.replace("categorical: [country]", "ignored: [country]") + rules.lstrip("\n")
    reduced, ignored = applicable(load_specification(text))
    assert set(reduced.constraints) == {"neighbors-need-scaling", "partly"}
    assert dict(reduced.constraints["partly"].require) == {"scaling": ("standard_scaler@1",)}
    assert {"impossible", "never"} <= {line.partition(":")[0] for line in ignored}


def test_the_planning_report_says_what_was_ignored() -> None:
    import pandas as pd

    data = pd.DataFrame({"churned": ["y", "n"] * 20, "age": [1.0] * 40, "country": ["a"] * 40})
    report = propose(load_specification(GENERAL), data, None)
    assert [line.partition(":")[0] for line in report.ignored] == ["regression"]


def test_the_order_of_names_has_no_meaning() -> None:
    spec = load_specification(GENERAL)
    document = YAML(typ="safe", pure=True).load(GENERAL)
    for section in ("steps", "constraints"):
        document[section] = dict(reversed(document[section].items()))
    for step in document["steps"].values():
        step["candidates"] = dict(reversed(step["candidates"].items()))
    again = load(document)
    assert again == spec and again.fingerprint == spec.fingerprint
    assert selections(again) == selections(spec)


def test_a_specification_survives_being_stored() -> None:
    named = load_specification(GENERAL).model_dump_json()
    assert '"if"' in named and '"any"' in named
    spec = Specification.model_validate_json(named)
    assert spec == load_specification(GENERAL)
    assert selections(spec) == selections(load_specification(GENERAL))
    assert load_specification(named) == spec  # what is stored is itself a specification


def test_a_named_block_means_what_it_means_in_place() -> None:
    named = GENERAL.replace(
        """  - parallel:
      numeric: [imputation, scaling]
      categorical: encoding
  - choice: [classification, regression]
""",
        """  - preparation
  - classification-or-regression
blocks:
  preparation: {parallel: {numeric: impute-then-scale, categorical: encoding}}
  impute-then-scale: {sequence: [imputation, scaling]}
  classification-or-regression: {choice: [classification, regression]}
""",
    )
    spec = load_specification(named)
    assert selections(spec) == selections(load_specification(GENERAL))
    (planned, *_) = enumerate_plans(applicable(spec)[0], FACTS).plans
    assert planned.plan.nodes[0].node_id == "preparation"
    without = named + "  bare: {forbid: {preparation: any}}\n"
    assert enumerate_plans(applicable(load_specification(without))[0], FACTS).plans == ()


@pytest.mark.parametrize(
    "name", ["RandomForestClassifier", "random-forest-classifier", "randomForest_Classifier@1"]
)
def test_names_match_whatever_their_spelling(name: str) -> None:
    other = GENERAL.replace("random_forest_classifier", name).replace(
        "n_estimators", "N-Estimators"
    )
    assert load_specification(other) == load_specification(GENERAL)


@pytest.mark.parametrize(
    ("old", "new", "path", "message"),
    [
        ("[classification, regression]", "[classification, magic]", "pipeline.1.choice.1", "magic"),
        ("[imputation, scaling]", "[scaling, imputation, scaling]", "pipeline.0.parallel.numeric.2",
         "once"),
        ("[imputation, scaling]", "imputation", "steps.scaling", "not used"),
        ("[imputation, scaling]", "[]", "pipeline.0.parallel.numeric", "at least 1"),
        ("choice: [", "chioce: [", "pipeline.1.chioce", "permitted"),
        ("  - choice: ", "  - sequence: [scaling]\n    choice: ", "pipeline.1", "exactly one"),
        ("numeric: [imp", "numerical: [imp", "pipeline.0.parallel.numerical", "numeric"),
        ("ridge: {}", "Ridge@1: {}, ridge: {}", "steps.regression.candidates", "duplicate"),
        ("n_neighbors: [3", "k: [3", "steps.classification.candidates.k_neighbors_classifier@1.k",
         "unknown parameter"),
        ("{scaling: any}", "{scaling: []}", "constraints.neighbors-need-scaling.require.scaling",
         "any"),
        ("{scaling: any}", "{magic: any}", "constraints.neighbors-need-scaling.require.magic",
         "unknown"),
        ("{scaling: any}", "{scaling: ridge}", "constraints.neighbors-need-scaling.require.scaling",
         "not a candidate"),
        ("  regression:\n", "  data:\n", "steps.data", "reserved"),
    ],
)  # fmt: skip
def test_mistakes_are_located(old: str, new: str, path: str, message: str) -> None:
    assert GENERAL.count(old) >= 1
    issues = rejected(GENERAL.replace(old, new, 1))
    assert path in issues, issues
    assert message in issues[path]


def test_blocks_cannot_contain_themselves_or_repeat_steps() -> None:
    loop = GENERAL.replace("  - choice: [classification, regression]", "  - a") + (
        "blocks:\n  a: {choice: [b, classification]}\n  b: {sequence: [a, regression]}\n"
    )
    assert "itself" in rejected(loop)["blocks.b.sequence.0"]


def test_the_model_comes_last_and_columns_are_split_first() -> None:
    late = GENERAL.replace("  - parallel:", "  - encoding2\n  - parallel:").replace(
        "steps:\n", "steps:\n  encoding2: {optional: true, candidates: {pca: }}\n"
    )
    assert "first" in rejected(late)["pipeline.1.parallel"]
    ending = GENERAL.replace("  - choice: [classification, regression]\n", "")
    assert (
        "end"
        in rejected(
            ending.replace("encoding\n", "[encoding, {choice: [classification, regression]}]\n", 1)
        )["pipeline"]
    )
    optional = GENERAL.replace("regression]\n", "regression]\n    optional: true\n", 1)
    assert "optional" in rejected(optional)["pipeline.1.optional"]


def test_a_task_needs_a_model() -> None:
    text = GENERAL.replace("[classification, regression]", "[regression]")
    text = text.replace("  classification:\n    candidates:\n      random_forest_classifier: "
                        "{n_estimators: [100, 300]}\n      k_neighbors_classifier: "
                        "{n_neighbors: [3, 10, 30]}\n", "")  # fmt: skip
    text = text.partition("constraints:")[0]
    assert rejected(text) == {"pipeline": "no candidate performs classification"}


# A naive interpreter of the documented semantics, which shares no code with the product.
CANDIDATES = {
    "a": ("standard_scaler@1", "robust_scaler@1"),
    "b": ("min_max_scaler@1",),
    "c": ("power_transformer@1",),
    "d": ("pca@1",),
}
MODEL = ("gaussian_nb@1", "decision_tree_classifier@1")


def flat(part: Any) -> list[str]:
    if isinstance(part, str):
        return [part]
    listed = part if isinstance(part, list) else part.get("sequence") or part["choice"]
    return [name for item in listed for name in flat(item)]


def legal(part: Any, optional: set[str], chosen: Selection) -> bool:
    if isinstance(part, str):
        return chosen[part] is not None or part in optional
    if isinstance(part, list):
        return all(legal(item, optional, chosen) for item in part)
    if part.get("optional") and all(chosen[name] is None for name in flat(part)):
        return True
    if "sequence" in part:
        return legal(part["sequence"], optional, chosen)
    return any(
        legal(item, optional, chosen)
        and all(chosen[n] is None for other in part["choice"] if other != item for n in flat(other))
        for item in part["choice"]
    )


def reference(content: Mapping[str, Any]) -> Iterator[Selection]:
    *parts, last = content["pipeline"]
    assert last == "model"
    names = [*flat(parts), "model"]
    optional = {n for n, step in content["steps"].items() if step.get("optional")}
    options = [[None, *content["steps"][name]["candidates"]] for name in names]
    blocks = {name: flat(block) for name, block in content.get("blocks", {}).items()}

    def holds(name: str, wanted: Any, chosen: Selection) -> bool:
        used = [chosen[step] for step in blocks.get(name, [name]) if chosen[step] is not None]
        return bool(used) and (wanted == "any" or used[0] in wanted)

    for combination in itertools.product(*options):
        chosen: Selection = dict(zip(names, combination, strict=True))
        if not legal([*parts, last], optional, chosen):
            continue
        for rule in content["constraints"].values():
            if all(holds(n, w, chosen) for n, w in rule["if"].items()) and not (
                all(holds(n, w, chosen) for n, w in rule["require"].items())
                and not any(holds(n, w, chosen) for n, w in rule["forbid"].items())
            ):
                break
        else:
            yield chosen


def arranged(names: list[str]) -> st.SearchStrategy[Any]:
    """Every name once, in blocks of any shape."""
    if len(names) == 1:
        return st.just(names[0])

    def split(at: int) -> st.SearchStrategy[Any]:
        parts = st.tuples(arranged(names[:at]), arranged(names[at:])).map(list)
        forms = [st.fixed_dictionaries({f: parts}, optional={"optional": st.booleans()})
                 for f in ("sequence", "choice")]  # fmt: skip
        return st.one_of(parts, *forms)

    return st.integers(1, len(names) - 1).flatmap(split)


targets = st.one_of(
    *(
        st.dictionaries(st.just(n), st.sampled_from(["any", [uses[0]]]), max_size=1)
        for n, uses in {**CANDIDATES, "model": MODEL}.items()
    ),
)
constraints = st.dictionaries(
    st.sampled_from(["r1", "r2", "r3"]),
    st.fixed_dictionaries({"if": targets, "require": targets, "forbid": targets}).filter(
        lambda rule: rule["require"] or rule["forbid"]
    ),
    max_size=3,
)


@settings(deadline=None, max_examples=80)
@given(arranged(list(CANDIDATES)), st.sets(st.sampled_from(list(CANDIDATES))), constraints)
def test_solver_validator_and_reference_agree_on_any_structure(
    part: Any, optional: set[str], rules: dict[str, Any]
) -> None:
    content = {
        "version": 1,
        "task": "classification",
        "columns": {"target": "t", "numeric": ["x"]},
        "evaluation": {"metric": "accuracy"},
        "budget": {"plans": 500},
        "pipeline": [part, "model"],
        "steps": {
            **{
                name: {"optional": name in optional, "candidates": dict.fromkeys(uses)}
                for name, uses in CANDIDATES.items()
            },
            "model": {"candidates": dict.fromkeys(MODEL)},
        },
        "constraints": rules,
    }
    spec = load(content)

    def as_set(items: Any) -> set[tuple[tuple[str, str | None], ...]]:
        return {tuple(sorted(item.items())) for item in items}

    expected = as_set(reference(content))
    found = selections(spec)
    assert len(found) == len(expected) and as_set(found) == expected
    options = [[None, *uses] for uses in (*CANDIDATES.values(), MODEL)]
    every = [dict(zip([*CANDIDATES, "model"], c, strict=True)) for c in itertools.product(*options)]
    assert as_set(s for s in every if admissible(spec, s, FACTS)) == expected
