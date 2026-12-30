"""The Z3 view of the rules. Whatever it proposes is checked again by `rules`."""

import random
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any

import z3

from ageml.components import component
from ageml.domain import DataProfile
from ageml.planning.prioritization import OMITTED, Preference
from ageml.planning.rules import data_holds, members, slots
from ageml.specification import BoundSpecification, Node, Rule, structure

IMPUTATION = "missing-values-need-imputation"  # a built-in rule, named in conflicts


class DeadlineError(Exception):
    pass


class Solver:
    """Z3 translation of the rule semantics over one Boolean per step option."""

    def __init__(
        self, spec: BoundSpecification, facts: DataProfile, remaining: Callable[[], float]
    ):
        self.slots, self.members = slots(spec), members(spec)
        self.remaining = remaining
        # Z3's default context is not thread-safe, and runs may plan concurrently.
        self.context = z3.Context()
        self.solver: Any = z3.Solver(ctx=self.context)
        self.phase: tuple[Any, ...] = ()
        self.wanted: list[Any] = []
        self.steps: dict[str, dict[str | None, Any]] = {
            slot.step_id: {
                option: z3.Bool(f"{index}/{position}", self.context)
                for position, option in enumerate(slot.options)
            }
            for index, slot in enumerate(self.slots)
        }
        for options in self.steps.values():
            self.solver.add(z3.PbEq([(variable, 1) for variable in options.values()], 1))
        pipeline = structure(spec)
        self.solver.add(self._complete(pipeline))
        if facts.numeric_with_missing:
            tracker = z3.Bool(IMPUTATION, self.context)
            self.solver.assert_and_track(self._imputation(pipeline), tracker)
        rules = {n: rule for n, rule in spec.constraints.items() if data_holds(rule, facts)}
        self.soft = [self._translate(rule) for rule in rules.values() if rule.soft]
        for name, rule in rules.items():
            if not rule.soft:
                tracker = z3.Bool(f"rule/{name}", self.context)
                self.solver.assert_and_track(self._translate(rule), tracker)

    def _any(self, variables: Iterable[Any]) -> Any:
        return z3.Or(*variables, self.context)

    def _runs(self, names: Iterable[str], uses: Sequence[str] = ()) -> Any:
        """Whether any of these steps runs, with one of the candidates if some are given."""
        return self._any(
            variable
            for name in names
            for option, variable in self.steps[name].items()
            if option is not None and (not uses or option in uses)
        )

    def _complete(self, node: Node) -> Any:
        """Whether a part of the pipeline has all it needs, given that it is there."""
        runs = self._runs(str(step.name) for step in node.steps)
        if node.form == "step":
            complete = runs
        else:
            parts = [self._complete(part) for part in node.parts]
            complete = z3.And(*parts, self.context)
            if node.form == "choice":
                alternatives = []
                for part, whole in zip(node.parts, parts, strict=True):
                    others = (o for other in node.parts if other is not part for o in other.steps)
                    none = z3.Not(self._runs(str(step.name) for step in others))
                    alternatives.append(z3.And(whole, none))
                complete = self._any(alternatives)
        return z3.Or(z3.Not(runs), complete) if node.optional else complete

    def _imputation(self, pipeline: Node) -> Any:
        """Along the numeric columns' path, whatever rejects missing values follows an imputer.

        Alternatives never run together, so the imputers of one cannot excuse another.
        """
        clauses: list[Any] = []
        imputers: list[Any] = []

        def visit(node: Node) -> None:
            for kind, part in zip(node.kinds or [None] * len(node.parts), node.parts, strict=True):
                if kind in (None, "numeric"):
                    visit(part)
            found = []
            for use in node.candidates:
                chosen = self.steps[str(node.name)][use]
                if component(use).missing == "rejects":
                    clauses.append(z3.Implies(chosen, self._any(imputers)))
                elif component(use).missing == "removes":
                    found.append(chosen)
            imputers.extend(found)

        visit(pipeline)
        return z3.And(*clauses, self.context)

    def _translate(self, rule: Rule) -> Any:
        def holding(selected: Mapping[str, tuple[str, ...]]) -> list[Any]:
            return [self._runs(self.members[name], uses) for name, uses in selected.items()]

        # An unresolved semantic condition is assumed to apply, so it can never relax a rule.
        return z3.Implies(
            z3.And(*holding(rule.when.selected), self.context),
            z3.And(*holding(rule.require), z3.Not(self._any(holding(rule.forbid))), self.context),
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
                variable = self.steps[slot.step_id][option]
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
            wanted = z3.Or(*(self.steps[preference.step][o] for o in options), self.context)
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
