"""Pure semantics of pipeline structure and constraints; the authority the solver must match."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from ageml.domain import DataProfile
from ageml.specification import BoundSpecification, Node, Rule, structure

type Outcome = Literal["satisfied", "violated", "unknown"]
type Selection = Mapping[str, str | None]


@dataclass(frozen=True)
class Slot:
    """One decision: exactly one option is chosen; None leaves the step out."""

    step_id: str
    options: tuple[str | None, ...]


def slots(spec: BoundSpecification) -> tuple[Slot, ...]:
    """Every decision of a specification, in pipeline order."""

    def visit(node: Node, avoidable: bool) -> tuple[Slot, ...]:
        avoidable = avoidable or node.optional or (node.form == "choice" and len(node.parts) > 1)
        if node.form == "step":
            return (Slot(str(node.name), (*node.candidates, *((None,) if avoidable else ()))),)
        return tuple(slot for part in node.parts for slot in visit(part, avoidable))

    return visit(structure(spec), False)


def members(spec: BoundSpecification) -> Mapping[str, tuple[str, ...]]:
    """The steps behind every name that a rule can use."""
    named = (node for node in structure(spec).walk() if node.name is not None)
    return {str(node.name): tuple(str(step.name) for step in node.steps) for node in named}


def well_formed(spec: BoundSpecification, selection: Selection) -> bool:
    options = {slot.step_id: slot.options for slot in slots(spec)}
    return (
        set(selection) == set(options)
        and all(chosen in options[step] for step, chosen in selection.items())
        and _complete(structure(spec), selection)
    )


def _runs(node: Node, selection: Selection) -> bool:
    return any(selection[str(step.name)] is not None for step in node.steps)


def _complete(node: Node, selection: Selection) -> bool:
    """Whether a part of the pipeline has all it needs, given that it is there."""
    if node.optional and not _runs(node, selection):
        return True
    if node.form == "step":
        return _runs(node, selection)
    if node.form == "choice":
        running = [part for part in node.parts if _runs(part, selection)]
        candidates = running or node.parts  # a part of optional steps may be empty
        return len(running) <= 1 and any(_complete(part, selection) for part in candidates)
    return all(_complete(part, selection) for part in node.parts)


type Members = Mapping[str, tuple[str, ...]]


def _holds(name: str, uses: tuple[str, ...], selection: Selection, known: Members) -> bool:
    """A step or block holds when any of its steps runs, with one of the candidates if given."""
    running = [selection[step] for step in known[name] if selection[step] is not None]
    return any(not uses or use in uses for use in running)


def data_holds(rule: Rule, facts: DataProfile) -> bool:
    """Whether every condition on the data holds; none does on a fact that the task lacks."""
    return all(
        (value := getattr(facts, name)) is not None and bounds.contains(value)
        for name, bounds in rule.when.data.declared()
    )


def judge(rule: Rule, selection: Selection, facts: DataProfile, known: Members) -> Outcome:
    """Three-valued implication: an unresolved condition only passes if it cannot matter."""

    def holding(selected: Mapping[str, tuple[str, ...]]) -> list[bool]:
        return [_holds(name, uses, selection, known) for name, uses in selected.items()]

    if not data_holds(rule, facts) or not all(holding(rule.when.selected)):
        return "satisfied"
    if all(holding(rule.require)) and not any(holding(rule.forbid)):
        return "satisfied"
    return "violated" if rule.when.semantic is None else "unknown"


def admissible(spec: BoundSpecification, selection: Selection, facts: DataProfile) -> bool:
    """Whether a selection is well formed and every hard rule is known to be satisfied."""
    known = members(spec)
    return well_formed(spec, selection) and all(
        rule.soft or judge(rule, selection, facts, known) == "satisfied"
        for rule in spec.constraints.values()
    )
