"""S8 acceptance: every strategy proposes through one ask/tell contract and one trial loop."""

import math
import os
import subprocess
import sys
import threading
from collections import Counter
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from builders import make_specification
from hypothesis import given, settings
from hypothesis import strategies as st
from scoring import ScoringBackend
from scripted import LLM_SETTINGS, ScriptedBroker

from ageml import api
from ageml.domain import (
    Choices,
    Failure,
    ParameterDomain,
    ParameterKey,
    PipelinePlan,
    PlanNode,
    Range,
)
from ageml.execution import LocalBackend
from ageml.pipelines import validate_bindings
from ageml.runs import Event
from ageml.search import Proposal, Search
from ageml.specification import SearchPolicy, Seeds

ADAPTIVE = ["random", "tpe"]
LOG_C = {"low": 0.001, "high": 1000.0, "log": True}
run = partial(api.run, finalize=False)
resume = partial(api.resume, finalize=False)


def make_plan(node: str = "model", **domains: Choices | Range) -> PipelinePlan:
    use = "logistic_regression@1"
    return PipelinePlan(
        task="classification",
        nodes=(PlanNode(node_id=node, candidate_id=use),),
        domains=tuple(
            ParameterDomain(key=ParameterKey(node_id=node, candidate_id=use, name=name), domain=d)
            for name, d in domains.items()
        ),
    )


def make_search(
    *plans: PipelinePlan, strategy: str, seed: int = 0, batch: int = 4, **options: Any
) -> Search:
    policy = SearchPolicy.model_validate({"strategy": strategy, "batch": batch})
    return Search(plans, policy, seed, **{"greater_is_better": True, **options})


def value(proposal: Proposal) -> Any:
    return proposal.bindings[0].value


def drive(
    search: Search, count: int, objective: Callable[[Proposal], float | None] = lambda _: 0.0
) -> list[Proposal]:
    """Evaluate proposals one at a time, as a single worker would."""
    asked: list[Proposal] = []
    while len(asked) < count and (proposal := search.ask()) is not None:
        search.tell(proposal, objective(proposal))
        asked.append(proposal)
    return asked


def closeness(proposal: Proposal) -> float:
    return -abs(math.log10(value(proposal)) - 2)


@pytest.mark.parametrize("strategy", ["grid", *ADAPTIVE])
def test_a_finite_space_is_covered_exactly_once(strategy: str) -> None:
    plans = [
        make_plan(
            "first", alpha=Choices(values=(0.1, 1.0)), fit_intercept=Choices(values=(True, 1))
        ),
        make_plan("second", max_iter=Range(low=1, high=3)),
    ]
    if strategy == "grid":
        plans[1] = make_plan("second", max_iter=Choices(values=(1, 2, 3)))
    asked = drive(make_search(*plans, strategy=strategy), 100)
    assert len(asked) == 7  # True and 1 are different values
    assert len({repr(p.bindings) for p in asked}) == 7
    # Plans take turns until one of them is covered.
    assert [p.plan.nodes[0].node_id for p in asked] == ["first", "second"] * 3 + ["first"]


def test_grid_order_is_the_declared_order_and_rejects_ranges() -> None:
    plan = make_plan(alpha=Choices(values=(0.1, 1.0)), max_iter=Choices(values=(5, 6)))
    asked = drive(make_search(plan, strategy="grid"), 9)
    pairs = [tuple(b.value for b in p.bindings) for p in asked]
    assert pairs == [(0.1, 5), (0.1, 6), (1.0, 5), (1.0, 6)]
    with pytest.raises(ValueError, match="random or tpe"):
        make_search(make_plan(alpha=Range(low=0.1, high=1.0)), strategy="grid")


@pytest.mark.parametrize("strategy", ADAPTIVE)
@settings(max_examples=15, deadline=None)
@given(
    seed=st.integers(0, 2**32),
    low=st.floats(1e-6, 1.0),
    span=st.floats(1.001, 1e6),
    first=st.integers(1, 1000),
    width=st.integers(1, 10**6),
    log=st.booleans(),
)
def test_values_stay_typed_and_inside_their_domains(
    strategy: str, seed: int, low: float, span: float, first: int, width: int, log: bool
) -> None:
    plans = [
        make_plan(
            "first",
            alpha=Range(low=low, high=low * span, log=log),
            max_iter=Range(low=first, high=first + width, log=log),
            class_weight=Choices(values=(None, "balanced", True, 1, 1.0, (1, 2))),
        ),
        make_plan("second"),  # a parameter exists only in the plans that select its owner
    ]
    search = make_search(*plans, strategy=strategy, seed=seed, batch=2)
    asked = drive(search, 14, lambda p: float(len(p.bindings)))
    assert len(asked) == 14
    for proposal in asked:
        validate_bindings(proposal.plan, proposal.bindings)


@pytest.mark.parametrize("strategy", ADAPTIVE)
def test_seeds_reproduce_and_distinguish_proposals(strategy: str) -> None:
    plan = make_plan(alpha=Range(low=0.001, high=1000.0, log=True))

    def values(seed: int) -> list[Any]:
        return [value(p) for p in drive(make_search(plan, strategy=strategy, seed=seed), 15)]

    assert values(1) == values(1)
    assert values(1) != values(2)


def test_random_ranges_are_covered_on_their_own_scale() -> None:
    logarithmic = make_plan(alpha=Range(low=0.001, high=1000.0, log=True))
    drawn = [value(p) for p in drive(make_search(logarithmic, strategy="random"), 400)]
    assert 150 < sum(v < 1.0 for v in drawn) < 250
    linear = make_plan(max_iter=Range(low=1, high=1000))
    drawn = [value(p) for p in drive(make_search(linear, strategy="random"), 400)]
    assert 150 < sum(v <= 500 for v in drawn) < 250


@pytest.mark.parametrize("greater_is_better", [True, False])
def test_tpe_learns_from_observations(greater_is_better: bool) -> None:
    plan = make_plan(alpha=Range(low=0.001, high=1000.0, log=True))
    sign = 1 if greater_is_better else -1
    search = make_search(plan, strategy="tpe", greater_is_better=greater_is_better)
    distances = [-closeness(p) for p in drive(search, 40, lambda p: sign * closeness(p))]
    assert sum(distances[-10:]) < sum(distances[:10]) / 2


def test_tpe_prints_nothing_and_keeps_the_callers_verbosity() -> None:
    """Run apart, since Optuna's handler holds on to the stream it started with."""
    script = (
        "import optuna; from test_search import *;"
        "optuna.logging.set_verbosity(optuna.logging.DEBUG);"
        "drive(make_search(make_plan(max_iter=Range(low=1, high=99)), strategy='tpe'), 12);"
        "assert optuna.logging.get_verbosity() == optuna.logging.DEBUG"
    )
    path = os.pathsep.join([str(Path(__file__).parent), str(Path(__file__).parent / "support")])
    ran = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONPATH": path},
        capture_output=True,
        text=True,
        check=False,
    )
    assert (ran.returncode, ran.stdout, ran.stderr) == (0, "", "")


def test_tpe_treats_failures_as_the_worst_feedback() -> None:
    """Failing everywhere above 1 steers proposals below it, with no score ever invented."""
    plan = make_plan(alpha=Range(low=0.001, high=1000.0, log=True))
    search = make_search(plan, strategy="tpe")
    asked = drive(search, 40, lambda p: None if value(p) > 1 else 0.5)
    assert sum(value(p) > 1 for p in asked[-15:]) <= 3


def test_tpe_waits_for_a_whole_batch_and_ignores_completion_order() -> None:
    plan = make_plan(alpha=Range(low=0.001, high=1000.0, log=True))
    sequential = drive(make_search(plan, strategy="tpe"), 24, closeness)

    search = make_search(plan, strategy="tpe")
    asked: list[Proposal] = []
    while len(asked) < 24:
        batch = [p for _ in range(4) if (p := search.ask()) is not None]
        assert len(batch) == 4 and search.ask() is None
        for proposal in reversed(batch):
            assert search.ask() is None
            search.tell(proposal, closeness(proposal))
        asked += batch
    assert asked == sequential


@pytest.mark.parametrize("strategy", ["grid", *ADAPTIVE])
@pytest.mark.parametrize("cut", [1, 4, 13, 22])
def test_recorded_proposals_and_observations_replay(strategy: str, cut: int) -> None:
    domain = (
        Choices(values=tuple(i / 7 for i in range(1, 40)))
        if strategy == "grid"
        else Range(low=0.001, high=1000.0, log=True)
    )
    plans = [make_plan("first", alpha=domain), make_plan("second", alpha=domain)]
    whole = drive(make_search(*plans, strategy=strategy), 30, closeness)

    recorded = whole[:cut]
    search = make_search(*plans, strategy=strategy, recorded=recorded)
    # Recorded proposals come back first, since their work may not have started.
    assert drive(search, 30, closeness) == whole


@pytest.mark.parametrize("strategy", ["grid", *ADAPTIVE])
def test_a_dropped_plan_is_never_proposed_again(strategy: str) -> None:
    domain = Choices(values=(0.1, 0.2, 0.3, 0.4, 0.5))
    first, second = make_plan("first", alpha=domain), make_plan("second", alpha=domain)
    search = make_search(first, second, strategy=strategy, batch=2)
    for _ in range(2):
        proposal = search.ask()
        assert proposal is not None
        if proposal.plan == second:
            search.tell(proposal, 1.0)
    search.drop(first.fingerprint)  # its unanswered proposal must not block the search
    assert [p.plan for p in drive(search, 9)] == [second] * 4


GOOD = {"n2": 0.9, "n0": 0.6, "n3": 0.5, "n1": None}  # n1 always fails


def make_adaptive(strategy: str = "random", **options: Any) -> Search:
    values = Choices(values=tuple(i / 100 for i in range(1, 80)))
    plans = [make_plan(f"n{i}", alpha=values) for i in range(4)]
    policy = SearchPolicy.model_validate({"strategy": strategy, "turns": "adaptive"})
    return Search(plans, policy, 0, **{"greater_is_better": True, **options})


def owner(proposal: Proposal) -> str:
    return proposal.plan.nodes[0].node_id


@pytest.mark.parametrize("strategy", ["grid", *ADAPTIVE])
@pytest.mark.parametrize("greater_is_better", [True, False])
def test_adaptive_turns_favour_plans_that_score_well(
    strategy: str, greater_is_better: bool
) -> None:
    def objective(proposal: Proposal) -> float | None:
        score = GOOD[owner(proposal)]
        return score if greater_is_better or score is None else -score

    search = make_adaptive(strategy, greater_is_better=greater_is_better)
    asked = [owner(p) for p in drive(search, 52, objective)]
    assert asked[:4] == ["n0", "n1", "n2", "n3"]  # each is tried before any is favoured
    counts = Counter(asked)
    assert [name for name, _ in counts.most_common()] == list(GOOD)
    # Turns are shared as 1, 1/2, 1/3 and 1/4, so no plan is given up.
    assert counts["n2"] in (24, 25, 26) and counts["n1"] >= 5


def test_adaptive_turns_follow_the_best_score_of_a_plan() -> None:
    """A plan whose luck changes overtakes one that only started well."""
    search = make_adaptive()
    tries: Counter[str] = Counter()

    def objective(proposal: Proposal) -> float:
        tries[owner(proposal)] += 1
        return {"n0": 0.6, "n1": 0.1 if tries["n1"] < 3 else 0.9}.get(owner(proposal), 0.0)

    late = [owner(p) for p in drive(search, 80, objective)][-20:]
    assert Counter(late).most_common(1)[0][0] == "n1"


def test_adaptive_turns_learn_between_batches_only() -> None:
    def objective(proposal: Proposal) -> float | None:
        return GOOD[owner(proposal)]

    sequential = drive(make_adaptive(), 24, objective)
    search = make_adaptive()
    asked: list[Proposal] = []
    while len(asked) < 24:
        batch = [p for _ in range(4) if (p := search.ask()) is not None]
        assert len(batch) == 4 and search.ask() is None
        for proposal in reversed(batch):
            search.tell(proposal, objective(proposal))
        asked += batch
    assert asked == sequential
    for cut in (1, 4, 6, 13):
        assert drive(make_adaptive(recorded=sequential[:cut]), 24, objective) == sequential


@pytest.mark.parametrize("policy", [{"strategy": "tpe"}, {"turns": "adaptive"}])
def test_a_batch_of_one_is_waited_for_too(policy: dict[str, Any]) -> None:
    plans = [make_plan(f"n{i}", alpha=Choices(values=(0.1, 0.2, 0.3))) for i in range(2)]
    settings = SearchPolicy.model_validate({"batch": 1, **policy})
    search = Search(plans, settings, 0, greater_is_better=True)
    first = search.ask()
    assert first is not None and search.ask() is None
    search.tell(first, 0.5)
    assert search.ask() is not None


def test_adaptive_turns_still_cover_a_finite_space() -> None:
    plans = [make_plan(f"n{i}", alpha=Choices(values=(0.1, 0.2, 0.3))) for i in range(3)]
    policy = SearchPolicy(turns="adaptive")
    asked = drive(Search(plans, policy, 0, greater_is_better=True), 99, lambda _: 0.5)
    assert Counter(map(owner, asked)) == {"n0": 3, "n1": 3, "n2": 3}


def test_a_shortlist_keeps_its_turns_when_they_are_adaptive() -> None:
    first = make_adaptive()
    names = {owner(p): p.plan.fingerprint for p in drive(first, 4)}
    search = make_adaptive(shortlist=[names["n0"], names["n1"]])
    asked = [owner(p) for p in drive(search, 40, lambda p: GOOD[owner(p)])]
    assert set(asked[:3]) == {"n0", "n1"}
    counts = Counter(asked)
    assert counts["n0"] > counts["n1"] and counts["n0"] + counts["n1"] == 30


@pytest.mark.parametrize("strategy", ["random", "tpe"])
def test_workers_do_not_change_adaptive_turns(
    strategy: str, numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    search = {"strategy": strategy, "batch": 3, "turns": "adaptive"}
    one, four = (
        run(
            numeric_frame,
            make_ranged(strategy, search=search, execution={"workers": workers}),
            runs_dir=tmp_path,
            backend=ScoringBackend(),
        )
        for workers in (1, 4)
    )
    assert one.proposals == four.proposals and len(one.proposals) == 14
    assert one.request.search.turns == "adaptive"


def make_ranged(strategy: str, **sections: Any) -> Any:
    settings = {"search": {"strategy": strategy, "batch": 3}, "budget": {"trials": 14}}
    return make_specification({"alpha": LOG_C}, **{**settings, **sections})


@pytest.mark.parametrize("strategy", ADAPTIVE)
def test_ranges_run_and_the_number_of_workers_changes_nothing(
    strategy: str, numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    reports = [
        run(
            numeric_frame,
            make_ranged(strategy, execution={"workers": workers}),
            runs_dir=tmp_path,
            backend=ScoringBackend(),
        )
        for workers in (1, 4)
    ]
    one, four = reports
    assert len(one.configurations) == 14
    assert [c.score for c in one.configurations] == [c.score for c in four.configurations]
    assert one.proposals == four.proposals
    assert [p.bindings for p in one.proposals] == [
        c.configuration.bindings for c in one.configurations
    ]
    assert all(p.proposer.startswith(strategy) for p in one.proposals)
    assert len({c.revision.fingerprint for c in one.configurations}) == 1


@pytest.mark.parametrize("strategy", ADAPTIVE)
def test_resume_continues_exactly_where_an_uninterrupted_run_would(
    strategy: str, numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    spec = make_ranged(strategy)
    whole = run(numeric_frame, spec, runs_dir=tmp_path, backend=ScoringBackend())
    cancel, done = threading.Event(), 0

    def stop(event: Event) -> None:
        nonlocal done
        done += event.kind == "attempt-succeeded"
        if done == 8:
            cancel.set()

    backend = ScoringBackend()
    stopped = run(
        numeric_frame, spec, runs_dir=tmp_path, backend=backend, observer=stop, cancel=cancel
    )
    assert stopped.state == "interrupted"
    finished = resume(stopped.directory, backend=backend)
    assert finished.proposals == whole.proposals
    assert [c.score for c in finished.configurations] == [c.score for c in whole.configurations]
    assert backend.calls == 14  # nothing accepted is fitted again


def observed(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Proposal, float | None]]:
    told = []
    original = Search.tell

    def tell(self: Search, proposal: Proposal, score: float | None) -> None:
        told.append((proposal, score))
        original(self, proposal, score)

    monkeypatch.setattr(Search, "tell", tell)
    return told


def test_search_sees_one_aggregate_per_complete_group(
    numeric_frame: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    told = observed(monkeypatch)
    broken = Failure(kind="fitting-failure", message="boom")
    spec = make_ranged(
        "tpe",
        seeds=[0, 1],
        evaluation={"metric": "accuracy", "folds": 3},
        budget={"trials": 8},
        execution={"workers": 4},
    )
    backend = ScoringBackend(lambda call: broken if call <= 2 else None)  # one group
    report = run(numeric_frame, spec, runs_dir=tmp_path, backend=backend)
    assert sorted(c.status for c in report.configurations) == ["complete"] * 3 + ["failed"]
    assert len(told) == 4
    scores = {repr(proposal.bindings): score for proposal, score in told}
    assert scores == {repr(c.configuration.bindings): c.score for c in report.configurations}
    assert report.generations == ()  # a failed candidate never asks for new source
    assert len({c.revision.fingerprint for c in report.configurations}) == 1


def test_groups_in_parallel_leave_the_refit_affordable(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    spec = make_ranged(
        "tpe",
        seeds=[0, 1],
        evaluation={"metric": "accuracy", "folds": 2},
        budget={"fits": 15, "trials": 100},
        execution={"workers": 5},
    )
    backend = ScoringBackend()
    report = run(numeric_frame, spec, runs_dir=tmp_path, backend=backend)
    assert backend.calls == 12  # three groups of four; a fourth would take the refit's place
    assert [c.status for c in report.configurations] == ["complete"] * 3
    assert report.reason == "the fit budget ended"


def test_a_group_that_cannot_be_finished_does_not_block_the_search(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    """A lost worker's retry would take the refit's place, so its group is observed as failed."""
    lost = Failure(kind="infrastructure-failure", message="worker lost")
    spec = make_ranged("tpe", budget={"fits": 4, "trials": 100})
    backend = ScoringBackend(lambda call: lost if call == 3 else None)
    report = run(numeric_frame, spec, runs_dir=tmp_path, backend=backend)
    assert [c.status for c in report.configurations] == ["complete", "complete", "incomplete"]
    assert report.state == "complete" and report.reason == "the fit budget ended"

    spec = make_ranged("tpe", seeds=[0, 1], budget={"fits": 3, "trials": 100})
    backend = ScoringBackend(lambda call: lost if call == 1 else None)
    run(numeric_frame, spec, runs_dir=tmp_path, backend=backend)
    assert backend.calls == 1  # the second seed alone could never give an aggregate


def test_tpe_searches_and_finalizes_with_real_workers(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    spec = make_ranged("tpe", budget={"trials": 4}, execution={"workers": 4})
    report = api.run(numeric_frame, spec, runs_dir=tmp_path, backend=LocalBackend())
    assert [c.status for c in report.configurations] == ["complete"] * 4
    assert report.final_evaluation is not None and report.final_evaluation.status == "complete"


def test_the_strategy_changes_only_what_is_proposed(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    """Every strategy covers this space, so partitions, trials and scores must coincide."""
    reports = [
        run(
            numeric_frame,
            make_specification({"alpha": [0.1, 10.0, 100.0]}, search={"strategy": strategy}),
            runs_dir=tmp_path,
            backend=ScoringBackend(),
        )
        for strategy in ("grid", *ADAPTIVE)
    ]
    assert len({r.partition.fingerprint for r in reports}) == 1
    trials = [
        {t.spec.fingerprint: t.score for c in r.configurations for t in c.trials} for r in reports
    ]
    assert trials[0] == trials[1] == trials[2] and len(trials[0]) == 3


def test_missing_optuna_is_reported_before_any_output(
    numeric_frame: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "optuna", None)
    with pytest.raises(ValueError, match=r"age-ml\[tpe\]"):
        run(numeric_frame, make_ranged("tpe"), runs_dir=tmp_path / "runs")
    assert not (tmp_path / "runs").exists()


def test_search_settings_are_checked_and_used(numeric_frame: pd.DataFrame, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"search\.strategy"):
        make_ranged("annealing")
    spec = make_ranged("random", budget={"trials": 3})
    reseeded = spec.model_copy(update={"seeds": Seeds(search=3)})
    first, second = (
        run(numeric_frame, s, runs_dir=tmp_path, backend=ScoringBackend()) for s in (spec, reseeded)
    )
    assert first.proposals != second.proposals


@pytest.mark.parametrize("strategy", ADAPTIVE)
def test_an_endless_space_without_source_ends_the_search(
    strategy: str, numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    spec = make_ranged(strategy, generation={"source": "llm", "repairs": 0}, llm=LLM_SETTINGS)
    broker = ScriptedBroker(lambda _: {"source": "import os\n"})
    report = run(
        numeric_frame,
        spec,
        runs_dir=tmp_path,
        backend=ScoringBackend(image="pretend"),
        broker=broker,
    )
    assert report.state == "complete" and report.configurations == ()
    assert report.reason == "every proposal was evaluated"
