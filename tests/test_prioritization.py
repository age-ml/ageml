"""E4 acceptance: a model may say which admissible plans come first, and nothing else."""

import json
import threading
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from builders import make_specification
from scoring import ScoringBackend
from scripted import LLM_SETTINGS, ScriptedBroker

from ageml import api
from ageml.__main__ import main
from ageml.domain import Choices, ParameterDomain, ParameterKey, PipelinePlan, PlanNode
from ageml.llm import LLMFailure, LLMRequest
from ageml.planning import PlannedPipeline, PlanningReport
from ageml.runtime import Event
from ageml.search import Proposal, Search
from ageml.settings import SearchPolicy
from ageml.specification import Specification, SpecificationError

LOGISTIC, FOREST, TREE = MODELS = (
    "logistic_regression@1",
    "random_forest_classifier@1",
    "decision_tree_classifier@1",
)
SCALERS = ("standard_scaler@1", "min_max_scaler@1")


def make_ranked(**sections: Any) -> Specification:
    """Nine plans, of which six can be proposed and two preferred."""
    settings: dict[str, Any] = {
        "llm": LLM_SETTINGS,
        "search": {"strategy": "random", "prioritizer": "llm", "shortlist": 2},
        "budget": {"trials": 4, "plans": 6},
        "pipeline": [
            {"id": "imputer", "candidates": [{"use": "simple_imputer@1"}]},
            {"id": "scaler", "candidates": [{"use": use} for use in SCALERS], "optional": True},
            {"id": "model", "candidates": [{"use": use} for use in MODELS]},
        ],
    }
    return make_specification(**{**settings, **sections})


def prefer(confidence: Any = 0.8, **options: list[str]) -> dict[str, Any]:
    """An answer about some steps."""
    return {
        "preferences": [
            {"step": step, "options": uses, "reason": "it fits", "confidence": confidence}
            for step, uses in options.items()
        ]
    }


def chosen(planned: PlannedPipeline) -> dict[str, str | None]:
    return {c.step_id: c.candidate_id for c in planned.selection}


def preferred(report: PlanningReport) -> list[dict[str, str | None]]:
    plans = {p.plan.fingerprint: chosen(p) for p in report.plans}
    return [plans[name] for name in report.shortlist]


def make_plans(count: int, values: int = 20) -> list[PipelinePlan]:
    use = "logistic_regression@1"
    domain = Choices(values=tuple(float(v + 1) for v in range(values)))
    return [
        PipelinePlan(
            task="classification",
            nodes=(PlanNode(node_id=f"n{i}", candidate_id=use),),
            domains=(
                ParameterDomain(
                    key=ParameterKey(node_id=f"n{i}", candidate_id=use, name="alpha"),
                    domain=domain,
                ),
            ),
        )
        for i in range(count)
    ]


def turns(
    plans: list[PipelinePlan],
    shortlist: list[int],
    count: int,
    exploration: float = 0.25,
    recorded: tuple[Proposal, ...] = (),
    strategy: str = "random",
) -> list[Proposal]:
    policy = SearchPolicy.model_validate({"strategy": strategy, "exploration": exploration})
    search = Search(
        plans,
        policy,
        0,
        greater_is_better=True,
        recorded=recorded,
        shortlist=[plans[i].fingerprint for i in shortlist],
    )
    asked: list[Proposal] = []
    while len(asked) < count and (proposal := search.ask()) is not None:
        search.tell(proposal, 0.0)
        asked.append(proposal)
    return asked


def names(proposals: list[Proposal]) -> list[str]:
    return [p.plan.nodes[0].node_id for p in proposals]


def test_the_shortlist_gets_every_turn_that_exploration_does_not() -> None:
    asked = names(turns(make_plans(5), [1, 3], 8))
    # Every fourth turn goes to all plans, whatever the model thinks of them.
    assert asked == ["n1", "n3", "n1", "n0", "n3", "n1", "n3", "n2"]


def test_exploration_reaches_every_plan() -> None:
    asked = Counter(names(turns(make_plans(5), [0], 40, exploration=0.1)))
    assert set(asked) == {f"n{i}" for i in range(5)}


def test_exploration_turns_go_first_to_plans_that_are_not_shortlisted() -> None:
    assert names(turns(make_plans(6), [0, 1, 2, 3], 4)) == ["n0", "n1", "n2", "n4"]


@pytest.mark.parametrize("strategy", ["grid", "random"])
def test_without_a_shortlist_or_with_full_exploration_all_plans_take_turns(strategy: str) -> None:
    plans = make_plans(4)
    baseline = names(turns(plans, [], 10, strategy=strategy))
    assert baseline == ["n0", "n1", "n2", "n3"] * 2 + ["n0", "n1"]
    explored = names(turns(plans, [0], 8, exploration=1.0, strategy=strategy))
    assert Counter(explored) == dict.fromkeys(["n0", "n1", "n2", "n3"], 2)


@pytest.mark.parametrize("strategy", ["grid", "random"])
def test_a_covered_shortlist_leaves_its_turns_to_the_others(strategy: str) -> None:
    asked = turns(make_plans(3, values=2), [1], 100, strategy=strategy)
    assert Counter(names(asked)) == {"n0": 2, "n1": 2, "n2": 2}


def test_a_resumed_search_continues_the_same_schedule() -> None:
    plans = make_plans(5)
    whole = turns(plans, [3, 1], 9)
    for cut in range(9):
        # Recorded proposals without an outcome are offered again before any new one.
        assert turns(plans, [3, 1], 9, recorded=tuple(whole[:cut])) == whole


@pytest.mark.parametrize("policy", [{"exploration": 0}, {"exploration": 1.5}, {"shortlist": 0}])
def test_exploration_cannot_be_switched_off(policy: dict[str, Any]) -> None:
    with pytest.raises(SpecificationError, match="search"):
        make_ranked(search=policy)


def test_a_prioritizer_needs_a_model() -> None:
    with pytest.raises(SpecificationError, match=r"llm\.model"):
        make_ranked(llm=None)


def test_preferred_candidates_are_mandatory_for_the_shortlist_only(
    numeric_frame: pd.DataFrame,
) -> None:
    broker = ScriptedBroker(lambda _: prefer(model=[FOREST, TREE], scaler=["none"]))
    report = api.plan(numeric_frame, make_ranked(), broker=broker)
    assert len(report.plans) == 6 and len(broker.requests) == 1
    assert {c["model"] for c in preferred(report)} == {FOREST, TREE}
    assert all(c["scaler"] is None for c in preferred(report))
    assert LOGISTIC in {chosen(p)["model"] for p in report.plans}  # the others stay free
    assert report.advice is not None and report.advice.answer is not None
    assert report.advice.request == broker.requests[0].fingerprint
    first = report.advice.answer.preferences[0]
    assert (first.step, first.reason, first.confidence) == ("model", "it fits", 0.8)


def test_other_plans_follow_the_seeded_order(numeric_frame: pd.DataFrame) -> None:
    broker = ScriptedBroker(lambda _: prefer(model=[TREE]))
    report = api.plan(numeric_frame, make_ranked(), broker=broker)
    seeded = [p.plan for p in api.plan(numeric_frame, make_ranked(search={})).plans]
    others = [p.plan for p in report.plans if p.plan.fingerprint not in report.shortlist]
    # Seeded sampling skips what is taken, so the start of the order is shared.
    assert len(others) == 4 and others[0] == next(
        p for p in seeded if p.fingerprint not in report.shortlist
    )


def test_hard_constraints_outrank_preferences(numeric_frame: pd.DataFrame) -> None:
    rule = {"id": "no-forest", "forbid": [{"step": "model", "use": [FOREST]}]}
    broker = ScriptedBroker(lambda _: prefer(model=[FOREST], scaler=[SCALERS[1]]))
    report = api.plan(numeric_frame, make_ranked(constraints=[rule]), broker=broker)
    assert FOREST not in {chosen(p)["model"] for p in report.plans}
    # The impossible preference is dropped, the other one still counts.
    assert [c["scaler"] for c in preferred(report)] == [SCALERS[1]] * 2


def test_soft_rules_of_the_user_outrank_preferences(numeric_frame: pd.DataFrame) -> None:
    rule = {"id": "scaled", "require": [{"step": "scaler"}], "soft": True}
    broker = ScriptedBroker(lambda _: prefer(scaler=["none"], model=[TREE]))
    report = api.plan(numeric_frame, make_ranked(constraints=[rule]), broker=broker)
    assert all(c["scaler"] and c["model"] == TREE for c in preferred(report))


def test_the_most_confident_of_two_conflicting_preferences_wins(
    numeric_frame: pd.DataFrame,
) -> None:
    when = {"steps": [{"step": "model", "use": [FOREST]}]}
    rule = {"id": "unscaled-forest", "when": when, "forbid": [{"step": "scaler"}]}
    items = [
        *prefer(scaler=[*SCALERS], confidence=0.6)["preferences"],
        *prefer(model=[FOREST], confidence=0.9)["preferences"],
    ]
    broker = ScriptedBroker(lambda _: {"preferences": items})
    spec = make_ranked(constraints=[rule], search={"prioritizer": "llm", "shortlist": 1})
    (found,) = preferred(api.plan(numeric_frame, spec, broker=broker))
    assert (found["model"], found["scaler"]) == (FOREST, None)


def test_narrow_preferences_are_widened_from_the_least_confident(
    numeric_frame: pd.DataFrame,
) -> None:
    broker = ScriptedBroker(lambda _: prefer(model=[TREE], scaler=[SCALERS[0]]))
    search = {"prioritizer": "llm", "shortlist": 4}
    spec = make_ranked(search=search, budget={"plans": 9})
    found = preferred(api.plan(numeric_frame, spec, broker=broker))
    assert found[0] == {"imputer": "simple_imputer@1", "scaler": SCALERS[0], "model": TREE}
    assert [c["model"] for c in found] == [TREE] * 3  # all there are; the model is never given up
    assert len({c["scaler"] for c in found}) == 3


@pytest.mark.parametrize(("plans", "size"), [(1, 1), (2, 1), (4, 3), (8, 6)])
def test_some_plans_are_always_left_to_exploration(
    plans: int, size: int, numeric_frame: pd.DataFrame
) -> None:
    broker = ScriptedBroker(lambda _: prefer(model=[TREE, FOREST]))
    spec = make_ranked(search={"prioritizer": "llm"}, budget={"plans": plans})
    report = api.plan(numeric_frame, spec, broker=broker)
    assert (len(report.plans), len(report.shortlist)) == (plans, size)


@pytest.mark.parametrize(
    "answer",
    [
        prefer(model=["crystal_ball@1"]),
        prefer(model=[TREE, "crystal_ball@1"]),
        prefer(model=["none"]),  # this step cannot be left out
        prefer(model=[]),
        prefer(ensemble=[TREE]),
        {"preferences": prefer(model=[TREE])["preferences"] * 2},
        prefer(model=[TREE], confidence=7),
        prefer(model=[TREE], confidence="high"),
        prefer(),
        {},
        {"preferences": [TREE]},
        {**prefer(model=[TREE]), "constraints": []},
        LLMFailure(kind="rejected", message="no"),
    ],
)
def test_an_unusable_answer_falls_back_to_the_baseline(
    answer: Any, numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    def run(spec: Specification, **options: Any) -> api.RunReport:
        return api.run(
            numeric_frame,
            spec,
            runs_dir=tmp_path,
            backend=ScoringBackend(),
            finalize=False,
            **options,
        )

    report = run(make_ranked(), broker=ScriptedBroker(lambda _: answer))
    assert report.planning is not None and report.planning.advice is not None
    assert report.planning.shortlist == () and report.planning.advice.failure is not None
    assert report.proposals == run(make_ranked(search={"strategy": "random"})).proposals


def test_requests_hold_options_and_development_facts_only(numeric_frame: pd.DataFrame) -> None:
    data = numeric_frame.assign(private=[f"secret-{i}" for i in range(80)])
    data.loc[0, "signal"] = 123456.789
    columns = {"target": "target", "numeric": ["signal", "noise"], "ignored": ["private"]}
    broker = ScriptedBroker(lambda _: prefer(model=[TREE]))
    api.plan(data, make_ranked(columns=columns), broker=broker)
    (request,) = broker.requests
    assert request.purpose == "preference"
    assert '"rows": 64' in request.text and "accuracy" in request.text  # no test rows
    assert all(use in request.text for use in (*MODELS, *SCALERS))
    assert "simple_imputer@1" not in request.text  # there is nothing to choose
    for hidden in ("private", "secret", "123456"):
        assert hidden not in request.canonical_payload()


def test_nothing_is_asked_when_there_is_no_choice(numeric_frame: pd.DataFrame) -> None:
    broker = ScriptedBroker(lambda _: prefer(model=[TREE]))
    spec = make_ranked(pipeline=[{"id": "model", "candidates": [{"use": TREE}]}])
    data = numeric_frame.fillna(0.0)
    report = api.plan(data, spec, broker=broker)
    assert not broker.requests and report.advice is None


def test_the_request_shares_the_budget(numeric_frame: pd.DataFrame) -> None:
    rule = {
        "id": "images",
        "when": {"semantic": "these are pixels"},
        "forbid": [{"step": "scaler", "use": [SCALERS[0]]}],
    }
    verdict = {"verdict": "does-not-apply", "confidence": 0.9, "evidence": "names"}

    def script(request: LLMRequest) -> Any:
        return verdict if request.purpose == "judgment" else prefer(model=[TREE])

    spec = make_ranked(constraints=[rule], budget={"plans": 6, "llm_requests": 1})
    report = api.plan(numeric_frame, spec, broker=ScriptedBroker(script))
    assert report.advice is not None and report.advice.failure is not None
    assert report.advice.failure.kind == "budget-exhausted"
    assert report.judgments[0].resolution == "does-not-apply"


def test_a_run_replays_its_shortlist_without_asking_again(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    broker = ScriptedBroker(lambda _: prefer(model=[TREE], scaler=["none"]))
    spec = make_ranked(budget={"trials": 5, "plans": 6})
    options: dict[str, Any] = {"backend": ScoringBackend(), "broker": broker, "finalize": False}
    whole = api.run(numeric_frame, spec, runs_dir=tmp_path, **options)
    cancel = threading.Event()

    def stop(event: Event) -> None:
        if event.kind == "attempt-succeeded":
            cancel.set()

    halted = api.run(
        numeric_frame, spec, runs_dir=tmp_path, observer=stop, cancel=cancel, **options
    )
    assert halted.state == "interrupted" and len(halted.proposals) < len(whole.proposals)
    resumed = api.resume(halted.directory, **options)
    assert resumed.proposals == whole.proposals
    assert len(broker.requests) == 2 and len(resumed.exchanges) == 1
    assert resumed.planning is not None
    tried = [p.plan.fingerprint for p in resumed.proposals]
    assert tuple(tried[:2]) == resumed.planning.shortlist


def test_the_command_line_shows_preferences(
    numeric_frame: pd.DataFrame,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data, file = tmp_path / "data.csv", tmp_path / "spec.yaml"
    numeric_frame.to_csv(data, index=False)
    file.write_text(json.dumps(make_ranked().model_dump(mode="json")), encoding="utf-8")
    broker = ScriptedBroker(lambda _: prefer(model=[TREE, FOREST]))
    monkeypatch.setattr("ageml.api.Broker.open", lambda _: broker)
    assert main(["plan", str(file), "--data", str(data), "--search-shortlist", "1"]) == 0
    output = capsys.readouterr().out
    assert f"scripted prefers model={TREE} or {FOREST} (0.8): it fits" in output
    assert [line[:2] for line in output.splitlines()[1:7]].count("* ") == 1
    broker.script = lambda _: {}
    assert main(["plan", str(file), "--data", str(data)]) == 0
    assert "no preferences (invalid-response)" in capsys.readouterr().out
