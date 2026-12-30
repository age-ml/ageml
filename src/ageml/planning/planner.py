"""Bounded, seeded production of admissible plans with an independently checked solver."""

import itertools
import math
import random
import time
from collections.abc import Callable, Sequence
from typing import Literal

import pandas as pd

from ageml.domain import DataProfile, PipelinePlan, Record
from ageml.llm import Ask
from ageml.pipelines import build_plan, unhandled_missing, validate_plan
from ageml.planning.judgments import Judgment, assess, resolve
from ageml.planning.prioritization import Advice, Preference, advise
from ageml.planning.rules import Outcome, admissible, data_holds, judge, members
from ageml.planning.solver import DeadlineError, Solver
from ageml.specification import BoundSpecification, applicable


class Choice(Record):
    step_id: str
    candidate_id: str | None


class RuleOutcome(Record):
    rule_id: str
    outcome: Outcome


class PlannedPipeline(Record):
    plan: PipelinePlan
    selection: tuple[Choice, ...]
    outcomes: tuple[RuleOutcome, ...]


class PlanningReport(Record):
    """Plans in proposal order. The order is a seeded sample, not a uniform one."""

    status: Literal["complete", "bounded", "truncated", "unsatisfiable"]
    plans: tuple[PlannedPipeline, ...]
    profile: DataProfile
    conflicting_rules: tuple[str, ...] = ()
    unresolved_rules: tuple[str, ...] = ()
    ignored: tuple[str, ...] = ()  # what the data or the task made pointless, and why
    judgments: tuple[Judgment, ...] = ()
    advice: Advice | None = None
    shortlist: tuple[str, ...] = ()  # fingerprints of the plans that follow the advice


def profile(spec: BoundSpecification, development: pd.DataFrame) -> DataProfile:
    """Summarize development rows; callers must have removed the test partition."""
    columns = spec.columns
    features = development[list(columns.features)]
    shares = None
    if spec.task == "classification":
        shares = development[columns.target].value_counts(normalize=True)
    return DataProfile(
        rows=len(development),
        numeric_features=len(columns.of_kind("numeric")),
        categorical_features=len(columns.categorical),
        columns_with_missing=int(features.isna().any().sum()),
        numeric_with_missing=int(features[list(columns.of_kind("numeric"))].isna().any().sum()),
        max_categories=max((int(features[n].nunique()) for n in columns.categorical), default=0),
        classes=None if shares is None else len(shares),
        minority_fraction=None if shares is None else float(shares.min()),
    )


def propose(spec: BoundSpecification, development: pd.DataFrame, ask: Ask | None) -> PlanningReport:
    """Enumerate plans, after a model has judged conditions and, if wanted, given preferences."""
    facts = profile(spec, development)
    spec, ignored = applicable(spec)
    if ask is None or spec.llm is None:
        return enumerate_plans(spec, facts).model_copy(update={"ignored": ignored})
    judgments = assess(spec, facts, spec.llm, ask)
    advice = None
    if spec.search.prioritizer == "llm":
        advice = advise(spec, facts, spec.llm, ask)
    preferences = advice.answer.preferences if advice and advice.answer else ()
    report = enumerate_plans(resolve(spec, judgments), facts, preferences)
    return report.model_copy(update={"ignored": ignored, "judgments": judgments, "advice": advice})


def enumerate_plans(
    spec: BoundSpecification,
    facts: DataProfile,
    preferences: Sequence[Preference] = (),
    *,
    clock: Callable[[], float] = time.monotonic,
) -> PlanningReport:
    """Propose admissible plans, those meeting every soft rule first, within the budget.

    Plans that follow the preferences form a shortlist before all others, never the whole report.
    """
    deadline = clock() + spec.budget.max_planning_time
    # A configuration takes one trial for each estimator seed.
    limit = spec.budget.plans or max(1, spec.budget.trials // len(spec.seeds.estimator))
    rng = random.Random(spec.seeds.planning)
    plans: list[PlannedPipeline] = []
    conflicts: tuple[str, ...] = ()
    status: Literal["complete", "bounded", "truncated", "unsatisfiable"] = "complete"
    solver = Solver(spec, facts, lambda: deadline - clock())
    shortlisted = 0
    try:
        if not solver.satisfiable():
            status, conflicts = "unsatisfiable", solver.conflicting_rules()
        elif preferences:
            others = math.ceil(limit * spec.search.exploration)
            room = max(1, limit - others)
            size = min(spec.search.shortlist or room, room)
            # Its own generator leaves the other plans in their usual order.
            separate = random.Random(f"{spec.seeds.planning}/preferred")
            for wanted in itertools.islice(solver.preferred(preferences, separate), size):
                plans.append(_planned(spec, wanted, facts))
                shortlisted += 1
            solver.wanted = []
        for preferring in (True, False) if solver.soft else (False,):
            if status != "complete":
                break
            solver.prefer(preferring)
            while (selection := solver.sample(rng)) is not None:
                if len(plans) == limit:
                    status = "bounded"
                    break
                plans.append(_planned(spec, selection, facts))
    except DeadlineError:
        status = "truncated"
    unresolved = (
        name
        for name, rule in spec.constraints.items()
        if rule.when.semantic and data_holds(rule, facts)
    )
    return PlanningReport(
        status=status,
        plans=tuple(plans),
        profile=facts,
        conflicting_rules=conflicts,
        unresolved_rules=tuple(unresolved),
        shortlist=tuple(planned.plan.fingerprint for planned in plans[:shortlisted]),
    )


def _planned(
    spec: BoundSpecification, selection: dict[str, str | None], facts: DataProfile
) -> PlannedPipeline:
    if not admissible(spec, selection, facts):
        raise RuntimeError(f"the solver proposed an inadmissible selection: {selection}")
    plan = build_plan(spec, selection)
    validate_plan(plan)
    if facts.numeric_with_missing and (node := unhandled_missing(plan)):
        raise RuntimeError(f"the solver sent missing values to {node}: {selection}")
    known = members(spec)
    return PlannedPipeline(
        plan=plan,
        selection=tuple(
            Choice(step_id=step, candidate_id=chosen) for step, chosen in selection.items()
        ),
        outcomes=tuple(
            RuleOutcome(rule_id=name, outcome=judge(rule, selection, facts, known))
            for name, rule in spec.constraints.items()
        ),
    )
