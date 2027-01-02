"""Configurations clearly worse than the best are given up after a few folds."""

from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from builders import make_specification
from scoring import ScoringBackend

from ageml import api
from ageml.domain import ParameterDomain, ParameterKey, PipelinePlan, PlanNode, Range
from ageml.runs import Event
from ageml.runs.reports import RunReport
from ageml.search import Search
from ageml.specification import SearchPolicy, SpecificationError

run = partial(api.run, finalize=False)
FOLDS = 5


def race(alpha: Any, **search: Any) -> Any:
    return make_specification(
        {"alpha": alpha},
        evaluation={"metric": "log_loss", "folds": FOLDS},
        search={"strategy": "grid", "batch": 1, "stop_after": 2, **search},
        budget={"trials": 14},
    )


def attempts(report: RunReport) -> list[int]:
    return [sum(len(t.attempts) for t in c.trials) for c in report.configurations]


def test_clearly_worse_configurations_are_given_up(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    alphas = [1.0, 100.0, 0.001]  # ScoringBackend prefers 100
    report = run(numeric_frame, race(alphas), runs_dir=tmp_path, backend=ScoringBackend())
    assert [c.status for c in report.configurations] == ["complete", "complete", "stopped"]
    assert attempts(report) == [FOLDS, FOLDS, 2]
    given_up = report.configurations[2]
    assert given_up.score is None and given_up.stop is not None
    assert given_up.stop.rival == report.configurations[1].configuration.fingerprint
    assert min(given_up.stop.scores) > max(given_up.stop.rival_scores)
    assert report.state == "complete" and report.best == report.configurations[1]


def test_every_configuration_gets_all_folds_by_default(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    spec = race([100.0, 0.001], stop_after=None)
    report = run(numeric_frame, spec, runs_dir=tmp_path, backend=ScoringBackend())
    assert attempts(report) == [FOLDS, FOLDS]


@pytest.mark.parametrize("strategy", ["random", "tpe"])
def test_neither_workers_nor_an_interruption_change_what_is_given_up(
    strategy: str, numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    alpha = {"low": 0.001, "high": 1000.0, "log": True}
    spec = race(alpha, strategy=strategy, batch=3)

    def outline(report: RunReport) -> Any:
        return [(c.configuration.bindings, c.status, c.score) for c in report.configurations]

    one, four = (
        run(
            numeric_frame,
            spec.model_copy(
                update={"execution": spec.execution.model_copy(update={"workers": workers})}
            ),
            runs_dir=tmp_path,
            backend=ScoringBackend(),
        )
        for workers in (1, 4)
    )
    assert outline(one) == outline(four) and len(one.configurations) == 14
    assert "stopped" in [c.status for c in one.configurations]
    assert sum(attempts(four)) < 14 * FOLDS

    seen = 0

    def leave(event: Event) -> None:
        nonlocal seen
        seen += event.kind == "attempt-succeeded"
        if seen == 27:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run(
            numeric_frame, spec, runs_dir=tmp_path / "cut", backend=ScoringBackend(), observer=leave
        )
    (directory,) = (d for d in (tmp_path / "cut").iterdir() if d.is_dir())
    resumed = api.resume(directory, backend=ScoringBackend(), finalize=False)
    assert outline(resumed) == outline(one)


def test_tpe_still_learns_from_those_given_up() -> None:
    key = ParameterKey(node_id="model", candidate_id="logistic_regression@1", name="alpha")
    values = Range(low=0.0, high=1.0)
    plan = PipelinePlan(
        task="classification",
        nodes=(PlanNode(node_id=key.node_id, candidate_id=key.candidate_id),),
        domains=(ParameterDomain(key=key, domain=values),),
    )
    policy = SearchPolicy(strategy="tpe", batch=1, stop_after=2)

    def late(informed: bool) -> float:
        """How far from the best value the later choices are, if nothing ever completes."""
        distance = 0.0
        for seed in range(5):
            search = Search([plan], policy, seed, greater_is_better=True)
            for turn in range(40):
                proposal = search.ask()
                assert proposal is not None
                chosen = proposal.bindings[0].value
                assert isinstance(chosen, float)
                far = abs(chosen - 0.8)
                if informed:
                    search.give_up(proposal, 2, -far)
                else:
                    search.tell(proposal, None)
                distance += far if turn >= 20 else 0
        return distance / 100

    assert late(informed=True) < 0.75 * late(informed=False)


def test_runs_made_before_this_setting_can_still_be_read() -> None:
    # Records are checked against a digest of their content.
    assert "stop_after" not in SearchPolicy().canonical_payload()
    assert "stop_after" in SearchPolicy(stop_after=5).canonical_payload()


def test_stopping_must_leave_folds_to_save() -> None:
    with pytest.raises(SpecificationError, match="stop_after"):
        race([1.0], stop_after=FOLDS)


@pytest.mark.parametrize(
    ("search", "folds", "expected"),
    [
        ({"strategy": "guided"}, 10, ("adaptive", 5)),
        ({"strategy": "guided"}, 5, ("adaptive", None)),  # nothing would be saved
        ({"strategy": "guided", "turns": "equal", "stop_after": 3}, 10, ("equal", 3)),
        ({"strategy": "guided", "stop_after": "never"}, 10, ("adaptive", None)),
        ({"strategy": "tpe"}, 10, ("equal", None)),
        ({"strategy": "tpe", "stop_after": "never"}, 10, ("equal", None)),
    ],
)
def test_guided_search_combines_what_saves_budget_unless_told_otherwise(
    search: dict[str, Any], folds: int, expected: tuple[str, int | None]
) -> None:
    spec = make_specification({"alpha": [1.0]}, search=search, evaluation={"folds": folds})
    assert (spec.search.turns, spec.search.first_folds) == expected
    assert spec.search.settled(folds) == spec.search  # also when it is read from a run


def test_guided_search_learns_like_tpe(numeric_frame: pd.DataFrame, tmp_path: Path) -> None:
    alpha = {"low": 0.001, "high": 1000.0, "log": True}
    explicit, guided = (
        run(
            numeric_frame,
            race(alpha, **{"batch": 3, **search}),
            runs_dir=tmp_path,
            backend=ScoringBackend(),
        )
        for search in (
            {"strategy": "tpe", "turns": "adaptive"},
            {"strategy": "guided"},
        )
    )
    assert guided.proposals == explicit.proposals
    assert [c.status for c in guided.configurations] == [c.status for c in explicit.configurations]
