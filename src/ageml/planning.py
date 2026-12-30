"""Bounded, seeded production of admissible plans with an independently checked solver."""

import itertools
import math
import random
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Literal

import pandas as pd
import z3

from ageml.compilation import build_plan, unhandled_missing, validate_plan
from ageml.domain import DataProfile, PipelinePlan, Record
from ageml.judgments import Judgment
from ageml.prioritization import OMITTED, Advice, Preference
from ageml.registry import component
from ageml.rules import Outcome, Slot, admissible, data_holds, judge, slots
from ageml.specification import Atom, Rule, Specification

IMPUTATION = "missing-values-need-imputation"  # a built-in rule, named in conflicts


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
    judgments: tuple[Judgment, ...] = ()
    advice: Advice | None = None
    shortlist: tuple[str, ...] = ()  # fingerprints of the plans that follow the advice


def profile(spec: Specification, development: pd.DataFrame) -> DataProfile:
    """Summarize development rows; callers must have removed the test partition."""
    columns = spec.columns
    features = development[list(columns.features)]
    shares = None
    if spec.task == "classification":
        shares = development[columns.target].value_counts(normalize=True)
    return DataProfile(
        rows=len(development),
        numeric_features=len(columns.numeric),
        categorical_features=len(columns.categorical),
        columns_with_missing=int(features.isna().any().sum()),
        numeric_with_missing=int(features[list(columns.numeric)].isna().any().sum()),
        max_categories=max((int(features[n].nunique()) for n in columns.categorical), default=0),
        classes=None if shares is None else len(shares),
        minority_fraction=None if shares is None else float(shares.min()),
    )


class _Deadline(Exception):
    pass


class _Solver:
    """Z3 translation of the rule semantics over one Boolean per step option."""

    def __init__(self, spec: Specification, facts: DataProfile, remaining: Callable[[], float]):
        self.slots = list(slots(spec))
        self.remaining = remaining
        # Z3's default context is not thread-safe, and runs may plan concurrently.
        self.context = z3.Context()
        self.solver: Any = z3.Solver(ctx=self.context)
        self.phase: tuple[Any, ...] = ()
        self.wanted: list[Any] = []
        self.options: dict[tuple[str, str | None], Any] = {
            (slot.step_id, option): z3.Bool(f"{index}/{position}", self.context)
            for index, slot in enumerate(self.slots)
            for position, option in enumerate(slot.options)
        }
        for slot in self.slots:
            self._structure(slot)
        if facts.numeric_with_missing:
            tracker = z3.Bool(IMPUTATION, self.context)
            self.solver.assert_and_track(self._imputation(spec), tracker)
        rules = [rule for rule in spec.constraints if data_holds(rule, facts)]
        self.soft = [self._translate(rule) for rule in rules if rule.soft]
        for rule in rules:
            if not rule.soft:
                tracker = z3.Bool(f"rule/{rule.id}", self.context)
                self.solver.assert_and_track(self._translate(rule), tracker)

    def _structure(self, slot: Slot) -> None:
        self.solver.add(z3.PbEq([(self.options[slot.step_id, o], 1) for o in slot.options], 1))
        if slot.parent is None or None not in slot.options:
            return
        omitted = self.options[slot.step_id, None]
        parent_omitted = self.options.get((slot.parent, None), z3.BoolVal(False, self.context))
        self.solver.add(z3.Implies(parent_omitted, omitted))
        if not slot.optional:
            self.solver.add(z3.Implies(omitted, parent_omitted))

    def _imputation(self, spec: Specification) -> Any:
        """Along the numeric columns' path, whatever rejects missing values follows an imputer."""
        clauses: list[Any] = []
        imputers: list[Any] = []
        for stage in spec.pipeline:
            routed = [s for r in stage.routes if r.columns == "numeric" for s in r.steps]
            for step in routed or [stage]:
                found = []
                for use in (candidate.use for candidate in step.candidates):
                    if component(use).missing == "rejects":
                        chosen = self.options[step.id, use]
                        clauses.append(z3.Implies(chosen, z3.Or(*imputers, self.context)))
                    elif component(use).missing == "removes":
                        found.append(self.options[step.id, use])
                imputers += found
        return z3.And(*clauses, self.context)

    def _atom(self, atom: Atom) -> Any:
        return z3.Or(
            *(
                variable
                for (step, option), variable in self.options.items()
                if step == atom.step and option is not None and (not atom.use or option in atom.use)
            ),
            self.context,
        )

    def _translate(self, rule: Rule) -> Any:
        # An unresolved semantic condition is assumed to apply, so it can never relax a rule.
        return z3.Implies(
            z3.And(*(self._atom(atom) for atom in rule.when.steps), self.context),
            z3.And(
                *(self._atom(atom) for atom in rule.require),
                *(z3.Not(self._atom(atom)) for atom in rule.forbid),
                self.context,
            ),
        )

    def satisfiable(self, *assumptions: Any) -> bool:
        remaining = self.remaining()
        if remaining <= 0:
            raise _Deadline
        self.solver.set("timeout", max(1, int(remaining * 1000)))
        answer = self.solver.check(*self.phase, *self.wanted, *assumptions)
        if answer == z3.unknown:
            raise _Deadline
        return bool(answer == z3.sat)

    def sample(self, rng: random.Random) -> dict[str, str | None] | None:
        """Fix steps in random order to random feasible options, independently of Z3 heuristics."""
        if not self.satisfiable():
            return None
        fixed: list[Any] = []
        chosen: dict[str, str | None] = {}
        for slot in rng.sample(self.slots, len(self.slots)):
            for option in rng.sample(slot.options, len(slot.options)):
                variable = self.options[slot.step_id, option]
                if self.satisfiable(*fixed, variable):
                    fixed.append(variable)
                    chosen[slot.step_id] = option
                    break
        self.solver.add(z3.Not(z3.And(*fixed, self.context)))
        return {slot.step_id: chosen[slot.step_id] for slot in self.slots}

    def prefer(self, active: bool) -> None:
        """Restrict the following samples to those meeting every soft rule, or lift that."""
        preferred = z3.Bool("preferred", self.context)
        self.solver.add(z3.Implies(preferred, z3.And(*self.soft, self.context)))
        self.phase = (preferred,) if active else ()

    def preferred(
        self, preferences: Sequence[Preference], rng: random.Random
    ) -> Iterator[dict[str, str | None]]:
        """Sample plans as if the preferences were rules, giving up the least confident first.

        Soft rules outrank preferences, and one that contradicts a surer one is ignored.
        """
        self.prefer(bool(self.soft))
        if not self.satisfiable():
            self.prefer(False)
        # Models tend to list steps in pipeline order, whatever order they are asked for.
        for preference in sorted(preferences, key=lambda p: -p.confidence):
            options = (None if option == OMITTED else option for option in preference.options)
            wanted = z3.Or(*(self.options[preference.step, o] for o in options), self.context)
            # Assumptions must be literals.
            literal = z3.Bool(f"preference/{preference.step}", self.context)
            self.solver.add(z3.Implies(literal, wanted))
            if self.satisfiable(literal):
                self.wanted.append(literal)
        while self.wanted:
            if (selection := self.sample(rng)) is not None:
                yield selection
            else:
                self.wanted.pop()

    def conflicting_rules(self) -> tuple[str, ...]:
        """Rules of the latest unsatisfiable core."""
        names = (str(name) for name in self.solver.unsat_core())
        return tuple(sorted(name.removeprefix("rule/") for name in names))


def enumerate_plans(
    spec: Specification,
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
    solver = _Solver(spec, facts, lambda: deadline - clock())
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
    except _Deadline:
        status = "truncated"
    unresolved = (r.id for r in spec.constraints if r.when.semantic and data_holds(r, facts))
    return PlanningReport(
        status=status,
        plans=tuple(plans),
        profile=facts,
        conflicting_rules=conflicts,
        unresolved_rules=tuple(unresolved),
        shortlist=tuple(planned.plan.fingerprint for planned in plans[:shortlisted]),
    )


def _planned(
    spec: Specification, selection: dict[str, str | None], facts: DataProfile
) -> PlannedPipeline:
    if not admissible(spec, selection, facts):
        raise RuntimeError(f"the solver proposed an inadmissible selection: {selection}")
    plan = build_plan(spec, selection)
    validate_plan(plan)
    if facts.numeric_with_missing and (node := unhandled_missing(plan)):
        raise RuntimeError(f"the solver sent missing values to {node}: {selection}")
    return PlannedPipeline(
        plan=plan,
        selection=tuple(
            Choice(step_id=step, candidate_id=chosen) for step, chosen in selection.items()
        ),
        outcomes=tuple(
            RuleOutcome(rule_id=rule.id, outcome=judge(rule, selection, facts))
            for rule in spec.constraints
        ),
    )
