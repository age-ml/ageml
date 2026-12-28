"""Concrete parameter assignments proposed for admissible plans."""

import itertools
from collections.abc import Iterator, Sequence

from ageml.domain import Binding, Choices, PipelinePlan, Record


class Proposal(Record):
    plan: PipelinePlan
    bindings: tuple[Binding, ...]


def grid(plans: Sequence[PipelinePlan]) -> Iterator[Proposal]:
    """Take one assignment from each plan in turn, lazily, until every finite grid is covered."""
    for plan in plans:
        for declared in plan.domains:
            if not isinstance(declared.domain, Choices):
                raise ValueError(f"{declared.key} is a range, which a grid cannot enumerate")
    pending = [_assignments(plan) for plan in plans]
    while pending:
        remaining = []
        for assignments in pending:
            if (proposal := next(assignments, None)) is not None:
                yield proposal
                remaining.append(assignments)
        pending = remaining


def _assignments(plan: PipelinePlan) -> Iterator[Proposal]:
    values = [d.domain.values for d in plan.domains if isinstance(d.domain, Choices)]
    for combination in itertools.product(*values):
        bindings = tuple(
            Binding(key=declared.key, value=value)
            for declared, value in zip(plan.domains, combination, strict=True)
        )
        yield Proposal(plan=plan, bindings=bindings)
