"""Pure semantics of pipeline structure and constraints; the authority the solver must match."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Literal

from ageml.components import COLUMN_TRANSFORMER
from ageml.domain import DataProfile
from ageml.specification import Atom, Rule, Specification

type Outcome = Literal["satisfied", "violated", "unknown"]
type Selection = Mapping[str, str | None]


@dataclass(frozen=True)
class Slot:
    """One decision: exactly one option is chosen; None omits the step."""

    step_id: str
    options: tuple[str | None, ...]
    optional: bool
    parent: str | None = None


def slots(spec: Specification) -> Iterator[Slot]:
    """Every decision of a specification, in pipeline order."""
    for stage in spec.pipeline:
        omitted = (None,) if stage.optional else ()
        if not stage.routes:
            uses = tuple(candidate.use for candidate in stage.candidates)
            yield Slot(stage.id, uses + omitted, stage.optional)
            continue
        yield Slot(stage.id, (COLUMN_TRANSFORMER, *omitted), stage.optional)
        for step in (step for route in stage.routes for step in route.steps):
            uses = tuple(candidate.use for candidate in step.candidates)
            # Nested steps disappear together with an omitted routing stage.
            nested = (None,) if step.optional or stage.optional else ()
            yield Slot(step.id, uses + nested, step.optional, parent=stage.id)


def well_formed(spec: Specification, selection: Selection) -> bool:
    declared = {slot.step_id: slot for slot in slots(spec)}
    if set(selection) != set(declared):
        return False
    for step_id, slot in declared.items():
        chosen = selection[step_id]
        if chosen not in slot.options:
            return False
        if slot.parent is not None and selection[slot.parent] is None:
            if chosen is not None:
                return False
        elif chosen is None and not slot.optional:
            return False
    return True


def holds(atom: Atom, selection: Selection) -> bool:
    chosen = selection[atom.step]
    return chosen is not None and (not atom.use or chosen in atom.use)


def data_holds(rule: Rule, facts: DataProfile) -> bool:
    return all(bounds.contains(getattr(facts, name)) for name, bounds in rule.when.data.declared())


def judge(rule: Rule, selection: Selection, facts: DataProfile) -> Outcome:
    """Three-valued implication: an unresolved condition only passes if it cannot matter."""
    if not data_holds(rule, facts) or not all(holds(a, selection) for a in rule.when.steps):
        return "satisfied"
    if all(holds(a, selection) for a in rule.require) and not any(
        holds(a, selection) for a in rule.forbid
    ):
        return "satisfied"
    return "violated" if rule.when.semantic is None else "unknown"


def admissible(spec: Specification, selection: Selection, facts: DataProfile) -> bool:
    """Whether a selection is well formed and every hard rule is known to be satisfied."""
    return well_formed(spec, selection) and all(
        rule.soft or judge(rule, selection, facts) == "satisfied" for rule in spec.constraints
    )
