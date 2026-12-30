"""S3 acceptance: candidate-aware rules, bounded enumeration and independent validation."""

import io
import itertools
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from builders import load_bound
from hypothesis import given, settings
from hypothesis import strategies as st
from ruamel.yaml import YAML

from ageml.__main__ import main
from ageml.api import plan as plan_specification
from ageml.api import run
from ageml.assistance import profile
from ageml.domain import DataProfile
from ageml.planning.planner import enumerate_plans
from ageml.planning.rules import admissible
from ageml.specification import BoundSpecification, SpecificationError

SCALERS = ("standard_scaler@1", "min_max_scaler@1")
MODELS = ("logistic_regression@1", "mlp_classifier@1")
IMPUTERS = ("simple_imputer@1", "iterative_imputer@1")
PROFILE = DataProfile(
    rows=100,
    numeric_features=2,
    categorical_features=0,
    columns_with_missing=1,
    numeric_with_missing=1,
    max_categories=0,
    classes=2,
    minority_fraction=0.4,
)
Selection = dict[str, str | None]


def document(constraints: dict[str, Any] | None = None, **budget: Any) -> dict[str, Any]:
    """Three steps A -> optional B -> C, with two candidates each."""
    return {
        "version": 1,
        "task": "classification",
        "columns": {"target": "outcome", "numeric": ["a", "b"]},
        "evaluation": {"metric": "accuracy"},
        "budget": {"plans": 50, **budget},
        "pipeline": ["imputer", "scaler", "model"],
        "steps": {
            "imputer": {"candidates": dict.fromkeys(IMPUTERS)},
            "scaler": {"optional": True, "candidates": dict.fromkeys(SCALERS)},
            "model": {"candidates": dict.fromkeys(MODELS)},
        },
        "constraints": constraints or {},
    }


def specification(content: dict[str, Any]) -> BoundSpecification:
    stream = io.StringIO()
    YAML(typ="safe", pure=True).dump(content, stream)
    return load_bound(stream.getvalue())


def selections(spec: BoundSpecification, facts: DataProfile = PROFILE) -> list[Selection]:
    report = enumerate_plans(spec, facts)
    assert report.status in ("complete", "unsatisfiable")
    return [{c.step_id: c.candidate_id for c in p.selection} for p in report.plans]


def reference(content: dict[str, Any], facts: DataProfile) -> Iterator[Selection]:
    """A deliberately naive interpreter of the documented semantics; shares no product code."""

    def holds(selected: dict[str, Any], selection: Selection) -> list[bool]:
        return [
            selection[step] is not None and (wanted == "any" or selection[step] in wanted)
            for step, wanted in selected.items()
        ]

    steps = content["steps"]
    options = [
        [*steps[name]["candidates"], *([None] if steps[name].get("optional") else [])]
        for name in content["pipeline"]
    ]
    for combination in itertools.product(*options):
        selection = dict(zip(content["pipeline"], combination, strict=True))
        valid = True
        for rule in content["constraints"].values():
            when = dict(rule.get("if", {}))
            if rule.get("soft"):
                continue
            applies = True
            for name, bounds in when.pop("data", {}).items():
                value = getattr(facts, name)
                applies &= bounds.get("min", value) <= value <= bounds.get("max", value)
            if applies and all(holds(when, selection)):
                valid &= all(holds(rule.get("require", {}), selection))
                valid &= not any(holds(rule.get("forbid", {}), selection))
        if valid:
            yield selection


def as_set(items: Any) -> set[tuple[tuple[str, str | None], ...]]:
    return {tuple(sorted(item.items())) for item in items}


def test_unconstrained_space_is_enumerated_once() -> None:
    found = selections(specification(document()))
    assert len(found) == len(as_set(found)) == 2 * 3 * 2


def test_requiring_one_candidate_rejects_its_sibling() -> None:
    rule = {"require": {"scaler": SCALERS[0]}}
    found = selections(specification(document({"r": rule})))
    assert {s["scaler"] for s in found} == {SCALERS[0]}


def test_forbidding_one_candidate_keeps_its_sibling() -> None:
    rule = {"forbid": {"scaler": SCALERS[0]}}
    found = selections(specification(document({"r": rule})))
    assert {s["scaler"] for s in found} == {SCALERS[1], None}


def test_omitting_an_optional_step_preserves_order_and_one_estimator() -> None:
    rule = {"forbid": {"scaler": "any"}}
    report = enumerate_plans(specification(document({"r": rule})), PROFILE)
    assert [[n.node_id for n in p.plan.nodes] for p in report.plans] == [["imputer", "model"]] * 4


def test_conditions_combine_steps_and_data() -> None:
    rule = {
        "if": {"model": MODELS[1], "data": {"rows": {"max": 1000}}},
        "require": {"scaler": "any"},
    }
    spec = specification(document({"r": rule}))
    found = selections(spec)
    assert len(found) == 10
    assert not any(s["model"] == MODELS[1] and s["scaler"] is None for s in found)
    assert len(selections(spec, PROFILE.model_copy(update={"rows": 5000}))) == 12


USES = {"imputer": IMPUTERS, "scaler": SCALERS, "model": MODELS}
selected = st.fixed_dictionaries(
    {},
    optional={
        name: st.one_of(st.just("any"), st.lists(st.sampled_from(uses), min_size=1, unique=True))
        for name, uses in USES.items()
    },
)
conditions = st.tuples(
    selected, st.sampled_from([{}, {"rows": {"min": 100}}, {"rows": {"min": 101}}])
).map(lambda parts: {**parts[0], "data": parts[1]})
rules = st.fixed_dictionaries(
    {
        "if": conditions,
        "require": selected,
        "forbid": selected.filter(bool),
        "soft": st.booleans(),
    }
)


@settings(deadline=None, max_examples=60)
@given(st.lists(rules, max_size=4))
def test_solver_validator_and_reference_agree(generated: list[dict[str, Any]]) -> None:
    content = document({f"r{i}": rule for i, rule in enumerate(generated)})
    spec = specification(content)
    expected = as_set(reference(content, PROFILE))
    assert as_set(selections(spec)) == expected
    everything = reference(document(), PROFILE)
    assert as_set(s for s in everything if admissible(spec, s, PROFILE)) == expected


def test_missing_values_need_an_imputer_only_before_a_model_that_rejects_them() -> None:
    content, tree = document(), "decision_tree_classifier@1"
    content["steps"]["imputer"]["optional"] = True
    content["steps"]["model"]["candidates"] = {MODELS[0]: None, tree: None}
    spec = specification(content)
    found = selections(spec)
    assert {s["model"] for s in found if s["imputer"] is None} == {tree}
    assert len(found) == 2 * 3 * 2 + 3
    complete = PROFILE.model_copy(update={"numeric_with_missing": 0})
    assert len(selections(spec, complete)) == 3 * 3 * 2


def test_either_of_two_imputers_is_enough() -> None:
    content = document()
    content["steps"]["imputer"]["optional"] = True
    content["steps"]["again"] = {"optional": True, "candidates": {IMPUTERS[0]: None}}
    content["pipeline"].insert(1, "again")
    found = selections(specification(content))
    assert not any(s["imputer"] is None and s["again"] is None for s in found)
    assert len(found) == (3 * 2 - 1) * 3 * 2


def test_one_of_several_alternatives_can_impute() -> None:
    content = document()
    content["steps"]["again"] = {"candidates": {"min_max_scaler@1": None}}
    content["pipeline"] = [{"choice": ["imputer", "again"]}, "scaler", "model"]
    found = selections(specification(content))
    assert len(found) == 2 * 3 * 2 and all(s["again"] is None for s in found)


def test_an_imputer_after_the_rejecting_step_or_beside_it_does_not_help() -> None:
    content = document()
    content["columns"]["categorical"] = ["colour"]
    content["steps"] = {
        "imputer": {"optional": True, "candidates": {IMPUTERS[0]: None}},
        "fill": {"candidates": {"categorical_imputer@1": None}},
        "encode": {"candidates": {"one_hot_encoder@1": None}},
        "model": content["steps"]["model"],
    }
    content["pipeline"] = [
        {"parallel": {"numeric": "imputer", "categorical": ["fill", "encode"]}},
        "model",
    ]
    found = selections(specification(content))
    assert len(found) == 2 and all(s["imputer"] == IMPUTERS[0] for s in found)


def test_impossible_imputation_is_named() -> None:
    content = document()
    del content["pipeline"][0], content["steps"]["imputer"]
    report = enumerate_plans(specification(content), PROFILE)
    assert report.status == "unsatisfiable"
    assert report.conflicting_rules == ("missing-values-need-imputation",)


def test_contradiction_names_the_rules_involved() -> None:
    contradiction = {
        "needs-scaler": {"require": {"scaler": "any"}},
        "no-scaler": {"forbid": {"scaler": "any"}},
        "irrelevant": {"forbid": {"model": MODELS[0]}},
    }
    report = enumerate_plans(specification(document(contradiction)), PROFILE)
    assert report.status == "unsatisfiable"
    assert set(report.conflicting_rules) == {"needs-scaler", "no-scaler"}
    assert report.plans == ()


def test_plan_limit_bounds_work_and_is_reported() -> None:
    report = enumerate_plans(specification(document(plans=3)), PROFILE)
    assert (report.status, len(report.plans)) == ("bounded", 3)
    exact = enumerate_plans(specification(document(plans=12)), PROFILE)
    assert (exact.status, len(exact.plans)) == ("complete", 12)


@pytest.mark.parametrize(
    ("trials", "seeds", "plans"), [(5, [0], 5), (9, [0, 1], 4), (1, [0, 1], 1), (99, [0], 12)]
)
def test_there_are_as_many_plans_as_the_trials_can_try(
    trials: int, seeds: list[int], plans: int
) -> None:
    content = document(plans=None, trials=trials) | {"seeds": {"estimator": seeds}}
    assert len(enumerate_plans(specification(content), PROFILE).plans) == plans


def test_deadline_stops_the_solver_and_reports_truncation() -> None:
    ticks = itertools.count(step=0.4)
    spec = specification(document(max_planning_time=5.0))
    report = enumerate_plans(spec, PROFILE, clock=lambda: next(ticks))
    assert report.status == "truncated"
    assert len(report.plans) < 12


def test_planning_seed_reproduces_and_varies_the_sample() -> None:
    def sample(seed: int) -> list[str]:
        content = document(plans=4) | {"seeds": {"planning": seed}}
        report = enumerate_plans(specification(content), PROFILE)
        return [planned.plan.fingerprint for planned in report.plans]

    assert sample(1) == sample(1)
    assert len({tuple(sample(seed)) for seed in range(5)}) > 1


def test_soft_preferences_order_but_never_exclude() -> None:
    rule = {
        "soft": True,
        "require": {"scaler": SCALERS[1]},
    }
    report = enumerate_plans(specification(document({"r": rule})), PROFILE)
    assert len(report.plans) == 12
    outcomes = [planned.outcomes[0].outcome for planned in report.plans]
    assert outcomes == ["satisfied"] * 4 + ["violated"] * 8


def test_unresolved_semantic_condition_is_unknown_and_never_a_pass() -> None:
    rule = {
        "if": {"semantic": "the columns are pixel intensities"},
        "forbid": {"scaler": SCALERS[0]},
    }
    spec = specification(document({"r": rule}))
    report = enumerate_plans(spec, PROFILE)
    assert all(SCALERS[0] not in {c.candidate_id for c in p.selection} for p in report.plans)
    assert report.unresolved_rules == ("r",)
    assert not admissible(
        spec, {"imputer": IMPUTERS[0], "scaler": SCALERS[0], "model": MODELS[0]}, PROFILE
    )


@pytest.mark.parametrize(
    ("rule", "path", "message"),
    [
        ({"require": {"nope": "any"}}, "constraints.r.require.nope", "unknown"),
        ({"forbid": {"scaler": "ridge@1"}}, "constraints.r.forbid.scaler", "not a candidate"),
        ({}, "constraints.r", "require or forbid"),
        (
            {"if": {"data": {"rows": {}}}, "forbid": {"scaler": "any"}},
            "constraints.r.if.data.rows",
            "min or max",
        ),
        (
            {"if": {"data": {"cols": {"min": 1}}}, "forbid": {"scaler": "any"}},
            "constraints.r.if.data.cols",
            "permitted",
        ),
    ],
)
def test_defective_rules_reject(
    rule: dict[str, Any], path: str, message: str, tmp_path: Path
) -> None:
    with pytest.raises(SpecificationError) as error:
        specification(document({"r": rule}))
    (issue,) = error.value.issues
    assert issue.path == path
    assert message in issue.message


def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"a": rng.normal(size=60), "b": rng.normal(size=60)})
    data.loc[:3, "b"] = np.nan
    # A non-final target whose name does not mention classes.
    data.insert(0, "outcome", np.where(data["a"] > 0, 1, 0))
    return data


def test_profile_summarizes_only_the_rows_it_receives() -> None:
    spec = specification(document())
    summary = profile(spec, frame().iloc[10:40])
    assert (summary.rows, summary.columns_with_missing, summary.classes) == (30, 0, 2)
    assert profile(spec, frame()).columns_with_missing == 1
    assert profile(spec, frame()).numeric_with_missing == 1


def test_public_planning_profiles_development_rows_only() -> None:
    report = plan_specification(frame(), specification(document()))
    assert report.profile.rows == 48


def test_row_identity_does_not_depend_on_index_labels() -> None:
    relabelled = frame().set_axis([0] * 60, axis="index")
    spec = specification(document())
    assert plan_specification(relabelled, spec) == plan_specification(frame(), spec)


def test_cli_lists_admissible_plans(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data, spec = tmp_path / "data.csv", tmp_path / "spec.yaml"
    frame().to_csv(data, index=False)
    content = document(plans=2)
    del content["task"], content["columns"]
    YAML(typ="safe", pure=True).dump(content, spec)
    assert main(["plan", "--spec", str(spec), "--data", str(data), "--target", "outcome"]) == 0
    output = capsys.readouterr().out
    assert "bounded: 2 plans" in output
    assert "imputer=" in output


def test_run_executes_a_planned_pipeline(tmp_path: Path) -> None:
    rule = {"require": {"model": MODELS[0]}}
    result = run(frame(), specification(document({"r": rule})), runs_dir=tmp_path / "runs")
    assert result.planning is not None and result.best is not None
    planned = [item.plan.fingerprint for item in result.planning.plans]
    assert [c.configuration.plan for c in result.configurations] == planned
    assert result.best.plan.nodes[-1].candidate_id == MODELS[0]
