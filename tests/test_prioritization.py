"""E4 acceptance: a model may reorder admissible plans, and nothing else."""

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
from ageml.runtime import Event
from ageml.search import Proposal, Search
from ageml.settings import SearchPolicy
from ageml.specification import Specification, SpecificationError

MODELS = ("logistic_regression@1", "random_forest_classifier@1", "decision_tree_classifier@1")
SCALERS = ("standard_scaler@1", "min_max_scaler@1")


def make_ranked(**sections: Any) -> Specification:
    """Six plans, of which the default shortlist can hold five."""
    settings: dict[str, Any] = {
        "llm": LLM_SETTINGS,
        "search": {"strategy": "random", "prioritizer": "llm", "shortlist": 2},
        "budget": {"trials": 4, "plans": 6},
        "pipeline": [
            {"id": "imputer", "candidates": [{"use": "simple_imputer@1"}]},
            {"id": "scaler", "candidates": [{"use": use} for use in SCALERS]},
            {"id": "model", "candidates": [{"use": use} for use in MODELS]},
        ],
    }
    return make_specification(**{**settings, **sections})


def ranking(*names: str, confidence: Any = 0.8) -> dict[str, Any]:
    return {"ranking": [{"plan": n, "reason": "it fits", "confidence": confidence} for n in names]}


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
    asked = names(turns(make_plans(5), [3, 1], 8))
    # Every fourth turn follows the seeded order, whatever the model thinks of it.
    assert asked == ["n3", "n1", "n3", "n0", "n1", "n3", "n1", "n2"]


def test_exploration_reaches_every_plan() -> None:
    asked = Counter(names(turns(make_plans(5), [0], 40, exploration=0.1)))
    assert set(asked) == {f"n{i}" for i in range(5)}


@pytest.mark.parametrize("strategy", ["grid", "random"])
def test_without_a_shortlist_or_with_full_exploration_the_baseline_is_unchanged(
    strategy: str,
) -> None:
    plans = make_plans(4)
    baseline = turns(plans, [], 10, strategy=strategy)
    assert names(baseline) == ["n0", "n1", "n2", "n3"] * 2 + ["n0", "n1"]
    assert turns(plans, [2], 10, exploration=1.0, strategy=strategy) == baseline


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


def test_a_valid_ranking_orders_known_plans(numeric_frame: pd.DataFrame) -> None:
    broker = ScriptedBroker(lambda _: ranking("p4", "p2"))
    report = api.plan(numeric_frame, make_ranked(), broker=broker)
    baseline = api.plan(numeric_frame, make_ranked(search={}))
    assert report.plans == baseline.plans  # neither the plans nor their order change
    found = report.ranking
    assert found is not None and found.answer is not None and found.failure is None
    assert found.shortlist == tuple(report.plans[i].plan.fingerprint for i in (3, 1))
    assert found.request == broker.requests[0].fingerprint
    assert found.answer.ranking[0].reason == "it fits"
    assert found.answer.ranking[0].confidence == 0.8


def test_only_the_first_plans_of_a_long_ranking_are_shortlisted(
    numeric_frame: pd.DataFrame,
) -> None:
    broker = ScriptedBroker(lambda _: ranking("p6", "p1", "p3"))
    report = api.plan(numeric_frame, make_ranked(), broker=broker)
    assert report.ranking is not None
    assert report.ranking.shortlist == tuple(report.plans[i].plan.fingerprint for i in (5, 0))


@pytest.mark.parametrize(
    "answer",
    [
        ranking("p1", "p7"),
        ranking("p0"),
        ranking("logistic_regression@1"),
        ranking("p1", "p1"),
        ranking("p1", confidence=7),
        ranking("p1", confidence="high"),
        ranking(),
        {},
        {"ranking": ["p1"]},
        {**ranking("p1"), "constraints": []},
        LLMFailure(kind="rejected", message="no"),
    ],
)
def test_an_unusable_ranking_falls_back_to_the_baseline(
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
    assert report.planning is not None and report.planning.ranking is not None
    assert report.planning.ranking.shortlist == ()
    assert report.planning.ranking.failure is not None
    assert report.proposals == run(make_ranked(search={"strategy": "random"})).proposals


def test_requests_hold_plans_and_development_facts_only(numeric_frame: pd.DataFrame) -> None:
    data = numeric_frame.assign(private=[f"secret-{i}" for i in range(80)])
    data.loc[0, "signal"] = 123456.789
    columns = {"target": "target", "numeric": ["signal", "noise"], "ignored": ["private"]}
    broker = ScriptedBroker(lambda _: ranking("p1"))
    api.plan(data, make_ranked(columns=columns), broker=broker)
    (request,) = broker.requests
    assert request.purpose == "ranking"
    assert '"rows": 64' in request.text and "accuracy" in request.text  # no test rows
    assert all(use in request.text for use in (*MODELS, *SCALERS))
    assert "p6" in request.text and "p7" not in request.text
    for hidden in ("private", "secret", "123456"):
        assert hidden not in request.canonical_payload()


def test_a_single_plan_is_not_ranked(numeric_frame: pd.DataFrame) -> None:
    broker = ScriptedBroker(lambda _: ranking("p1"))
    report = api.plan(numeric_frame, make_ranked(budget={"plans": 1}), broker=broker)
    assert not broker.requests and report.ranking is None


def test_the_ranking_shares_the_request_budget(numeric_frame: pd.DataFrame) -> None:
    rule = {
        "id": "images",
        "when": {"semantic": "these are pixels"},
        "forbid": [{"step": "scaler", "use": [SCALERS[0]]}],
    }
    verdict = {"verdict": "does-not-apply", "confidence": 0.9, "evidence": "names"}

    def script(request: LLMRequest) -> Any:
        return verdict if request.purpose == "judgment" else ranking("p1")

    spec = make_ranked(constraints=[rule], budget={"plans": 6, "llm_requests": 1})
    report = api.plan(numeric_frame, spec, broker=ScriptedBroker(script))
    assert report.ranking is not None and report.ranking.failure is not None
    assert report.ranking.failure.kind == "budget-exhausted"
    assert len(report.plans) == 6  # the judgment still counted


def test_a_run_replays_its_ranking_without_asking_again(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    broker = ScriptedBroker(lambda _: ranking("p4", "p2"))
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
    plans = [p.plan for p in resumed.planning.plans]
    # Without parameters each plan has one configuration: the shortlist, then the seeded order.
    assert [plans.index(p.plan) for p in resumed.proposals] == [3, 1, 0, 2, 4]


def test_the_command_line_shows_the_ranking(
    numeric_frame: pd.DataFrame,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data, file = tmp_path / "data.csv", tmp_path / "spec.yaml"
    numeric_frame.to_csv(data, index=False)
    file.write_text(json.dumps(make_ranked().model_dump(mode="json")), encoding="utf-8")
    broker = ScriptedBroker(lambda _: ranking("p4", "p2"))
    monkeypatch.setattr("ageml.api.Broker.open", lambda _: broker)
    assert main(["plan", str(file), "--data", str(data), "--search-shortlist", "1"]) == 0
    output = capsys.readouterr().out
    assert "shortlisted by scripted:" in output
    assert "p4 (0.8): it fits" in output and "p2" not in output
    broker.script = lambda _: {}
    assert main(["plan", str(file), "--data", str(data)]) == 0
    assert "no ranking" in capsys.readouterr().out
