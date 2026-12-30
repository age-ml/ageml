"""The Z3 view of the rules. Whatever it proposes is checked again by `rules`."""

import random
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import z3

from ageml.components import component
from ageml.domain import DataProfile
from ageml.planning.prioritization import OMITTED, Preference
from ageml.planning.rules import Slot, data_holds, slots
from ageml.specification import Atom, Rule, Specification

IMPUTATION = "missing-values-need-imputation"  # a built-in rule, named in conflicts


class DeadlineError(Exception):
    pass


class Solver:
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
            raise DeadlineError
        self.solver.set("timeout", max(1, int(remaining * 1000)))
        answer = self.solver.check(*self.phase, *self.wanted, *assumptions)
        if answer == z3.unknown:
            raise DeadlineError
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
