"""S3 acceptance: candidate-aware rules, bounded enumeration and independent validation."""

import io
import itertools
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ruamel.yaml import YAML

from ageml.__main__ import main
from ageml.api import plan as plan_specification
from ageml.api import run
from ageml.domain import DataProfile
from ageml.planning.planner import enumerate_plans, profile
from ageml.planning.rules import admissible
from ageml.specification import Specification, SpecificationError, load_specification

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


def document(constraints: list[Any] | None = None, **budget: Any) -> dict[str, Any]:
    """Three stages A -> optional B -> C, with two candidates each."""

    def candidates(uses: tuple[str, ...]) -> list[dict[str, str]]:
        return [{"use": use} for use in uses]

    return {
        "version": 1,
        "task": "classification",
        "columns": {"target": "outcome", "numeric": ["a", "b"]},
        "evaluation": {"metric": "accuracy"},
        "budget": {"plans": 50, **budget},
        "pipeline": [
            {"id": "imputer", "candidates": candidates(IMPUTERS)},
            {"id": "scaler", "optional": True, "candidates": candidates(SCALERS)},
            {"id": "model", "candidates": candidates(MODELS)},
        ],
        "constraints": constraints or [],
    }


def specification(content: dict[str, Any]) -> Specification:
    stream = io.StringIO()
    YAML(typ="safe", pure=True).dump(content, stream)
    return load_specification(stream.getvalue())


def selections(spec: Specification, facts: DataProfile = PROFILE) -> list[Selection]:
    report = enumerate_plans(spec, facts)
    assert report.status in ("complete", "unsatisfiable")
    return [{c.step_id: c.candidate_id for c in p.selection} for p in report.plans]


def reference(content: dict[str, Any], facts: DataProfile) -> Iterator[Selection]:
    """A deliberately naive interpreter of the documented semantics; shares no product code."""

    def holds(atom: dict[str, Any], selection: Selection) -> bool:
        chosen = selection[atom["step"]]
        return chosen is not None and ("use" not in atom or chosen in atom["use"])

    options = [
        [c["use"] for c in stage["candidates"]] + ([None] if stage.get("optional") else [])
        for stage in content["pipeline"]
    ]
    for combination in itertools.product(*options):
        selection = dict(zip([s["id"] for s in content["pipeline"]], combination, strict=True))
        valid = True
        for rule in content["constraints"]:
            when = rule.get("when", {})
            if rule.get("soft"):
                continue
            applies = all(holds(atom, selection) for atom in when.get("steps", []))
            for name, bounds in when.get("data", {}).items():
                value = getattr(facts, name)
                applies &= bounds.get("min", value) <= value <= bounds.get("max", value)
            if applies:
                valid &= all(holds(atom, selection) for atom in rule.get("require", []))
                valid &= not any(holds(atom, selection) for atom in rule.get("forbid", []))
        if valid:
            yield selection


def as_set(items: Any) -> set[tuple[tuple[str, str | None], ...]]:
    return {tuple(sorted(item.items())) for item in items}


def test_unconstrained_space_is_enumerated_once() -> None:
    found = selections(specification(document()))
    assert len(found) == len(as_set(found)) == 2 * 3 * 2


def test_requiring_one_candidate_rejects_its_sibling() -> None:
    rule = {"id": "r", "require": [{"step": "scaler", "use": [SCALERS[0]]}]}
    found = selections(specification(document([rule])))
    assert {s["scaler"] for s in found} == {SCALERS[0]}


def test_forbidding_one_candidate_keeps_its_sibling() -> None:
    rule = {"id": "r", "forbid": [{"step": "scaler", "use": [SCALERS[0]]}]}
    found = selections(specification(document([rule])))
    assert {s["scaler"] for s in found} == {SCALERS[1], None}


def test_omitting_an_optional_step_preserves_order_and_one_estimator() -> None:
    rule = {"id": "r", "forbid": [{"step": "scaler"}]}
    report = enumerate_plans(specification(document([rule])), PROFILE)
    assert [[n.node_id for n in p.plan.nodes] for p in report.plans] == [["imputer", "model"]] * 4


def test_conditions_combine_steps_and_data() -> None:
    rule = {
        "id": "mlp-on-small-data-needs-scaling",
        "when": {
            "steps": [{"step": "model", "use": [MODELS[1]]}],
            "data": {"rows": {"max": 1000}},
        },
        "require": [{"step": "scaler"}],
    }
    spec = specification(document([rule]))
    found = selections(spec)
    assert len(found) == 10
    assert not any(s["model"] == MODELS[1] and s["scaler"] is None for s in found)
    assert len(selections(spec, PROFILE.model_copy(update={"rows": 5000}))) == 12


atoms = st.one_of(
    st.fixed_dictionaries({"step": st.sampled_from(["imputer", "scaler", "model"])}),
    *(
        st.fixed_dictionaries(
            {
                "step": st.just(step),
                "use": st.lists(st.sampled_from(uses), min_size=1, unique=True),
            }
        )
        for step, uses in (("imputer", IMPUTERS), ("scaler", SCALERS), ("model", MODELS))
    ),
)
rules = st.fixed_dictionaries(
    {
        "require": st.lists(atoms, max_size=2),
        "forbid": st.lists(atoms, min_size=1, max_size=2),
        "when": st.fixed_dictionaries(
            {"steps": st.lists(atoms, max_size=2)},
            optional={"data": st.sampled_from([{"rows": {"min": 100}}, {"rows": {"min": 101}}])},
        ),
        "soft": st.booleans(),
    }
)


@settings(deadline=None, max_examples=60)
@given(st.lists(rules, max_size=4))
def test_solver_validator_and_reference_agree(generated: list[dict[str, Any]]) -> None:
    content = document([{"id": f"r{i}", **rule} for i, rule in enumerate(generated)])
    spec = specification(content)
    expected = as_set(reference(content, PROFILE))
    assert as_set(selections(spec)) == expected
    everything = reference(document(), PROFILE)
    assert as_set(s for s in everything if admissible(spec, s, PROFILE)) == expected


def optional_imputers(content: dict[str, Any], *positions: int) -> dict[str, Any]:
    for position in positions:
        content["pipeline"][position]["optional"] = True
    return content


def test_missing_values_need_an_imputer_only_before_a_model_that_rejects_them() -> None:
    content, tree = optional_imputers(document(), 0), "decision_tree_classifier@1"
    content["pipeline"][2]["candidates"] = [{"use": MODELS[0]}, {"use": tree}]
    spec = specification(content)
    found = selections(spec)
    assert {s["model"] for s in found if s["imputer"] is None} == {tree}
    assert len(found) == 2 * 3 * 2 + 3
    complete = PROFILE.model_copy(update={"numeric_with_missing": 0})
    assert len(selections(spec, complete)) == 3 * 3 * 2


def test_either_of_two_imputers_is_enough() -> None:
    content = optional_imputers(document(), 0)
    second = {"id": "again", "optional": True, "candidates": [{"use": IMPUTERS[0]}]}
    content["pipeline"].insert(1, second)
    found = selections(specification(content))
    assert not any(s["imputer"] is None and s["again"] is None for s in found)
    assert len(found) == (3 * 2 - 1) * 3 * 2


def test_an_imputer_after_the_rejecting_step_or_on_another_route_does_not_help() -> None:
    encoded = [
        {"id": "fill", "candidates": [{"use": "categorical_imputer@1"}]},
        {"id": "encode", "candidates": [{"use": "one_hot_encoder@1"}]},
    ]
    routes = [
        {
            "id": "n",
            "columns": "numeric",
            "steps": [
                {"id": "imputer", "optional": True, "candidates": [{"use": IMPUTERS[0]}]},
            ],
        },
        {"id": "c", "columns": "categorical", "steps": encoded},
    ]
    content = document()
    content["columns"]["categorical"] = ["colour"]
    content["pipeline"] = [{"id": "routing", "routes": routes}, content["pipeline"][2]]
    found = selections(specification(content))
    assert len(found) == 2 and all(s["imputer"] == IMPUTERS[0] for s in found)


def test_impossible_imputation_is_named() -> None:
    content = document()
    del content["pipeline"][0]
    report = enumerate_plans(specification(content), PROFILE)
    assert report.status == "unsatisfiable"
    assert report.conflicting_rules == ("missing-values-need-imputation",)


def test_contradiction_names_the_rules_involved() -> None:
    contradiction = [
        {"id": "needs-scaler", "require": [{"step": "scaler"}]},
        {"id": "no-scaler", "forbid": [{"step": "scaler"}]},
        {"id": "irrelevant", "forbid": [{"step": "model", "use": [MODELS[0]]}]},
    ]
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
        "id": "prefer-minmax",
        "soft": True,
        "require": [{"step": "scaler", "use": SCALERS[1:]}],
    }
    report = enumerate_plans(specification(document([rule])), PROFILE)
    assert len(report.plans) == 12
    outcomes = [planned.outcomes[0].outcome for planned in report.plans]
    assert outcomes == ["satisfied"] * 4 + ["violated"] * 8


def test_unresolved_semantic_condition_is_unknown_and_never_a_pass() -> None:
    rule = {
        "id": "images",
        "when": {"semantic": "the columns are pixel intensities"},
        "forbid": [{"step": "scaler", "use": [SCALERS[0]]}],
    }
    spec = specification(document([rule]))
    report = enumerate_plans(spec, PROFILE)
    assert all(SCALERS[0] not in {c.candidate_id for c in p.selection} for p in report.plans)
    assert report.unresolved_rules == ("images",)
    assert not admissible(
        spec, {"imputer": IMPUTERS[0], "scaler": SCALERS[0], "model": MODELS[0]}, PROFILE
    )


@pytest.mark.parametrize(
    ("rule", "path", "message"),
    [
        ({"id": "r", "require": [{"step": "nope"}]}, "constraints.0.require.0.step", "unknown"),
        (
            {"id": "r", "forbid": [{"step": "scaler", "use": ["ridge@1"]}]},
            "constraints.0.forbid.0.use.0",
            "not a candidate",
        ),
        ({"id": "r"}, "constraints.0", "require or forbid"),
        (
            {"id": "r", "when": {"data": {"rows": {}}}, "forbid": [{"step": "scaler"}]},
            "constraints.0.when.data.rows",
            "min or max",
        ),
        (
            {"id": "r", "when": {"data": {"cols": {"min": 1}}}, "forbid": [{"step": "scaler"}]},
            "constraints.0.when.data.cols",
            "permitted",
        ),
    ],
)
def test_defective_rules_reject(
    rule: dict[str, Any], path: str, message: str, tmp_path: Path
) -> None:
    with pytest.raises(SpecificationError) as error:
        specification(document([rule]))
    (issue,) = error.value.issues
    assert issue.path == path
    assert message in issue.message


def test_duplicate_rule_ids_reject() -> None:
    rule = {"id": "r", "forbid": [{"step": "scaler"}]}
    with pytest.raises(SpecificationError, match=r"constraints\.1\.id: duplicate"):
        specification(document([rule, rule]))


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
    YAML(typ="safe", pure=True).dump(document(plans=2), spec)
    assert main(["plan", str(spec), "--data", str(data)]) == 0
    output = capsys.readouterr().out
    assert "bounded: 2 plans" in output
    assert "imputer=" in output


def test_run_executes_a_planned_pipeline(tmp_path: Path) -> None:
    rule = {"id": "logistic", "require": [{"step": "model", "use": [MODELS[0]]}]}
    result = run(frame(), specification(document([rule])), runs_dir=tmp_path / "runs")
    assert result.planning is not None and result.best is not None
    planned = [item.plan.fingerprint for item in result.planning.plans]
    assert [c.configuration.plan for c in result.configurations] == planned
    assert result.best.plan.nodes[-1].candidate_id == MODELS[0]
