"""The pipeline of a specification as one tree, and the part of it that applies to a dataset."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from ageml.components import METRICS, TASKS, component
from ageml.domain import ColumnKind, Task
from ageml.specification.records import (
    ANY,
    Block,
    BoundSpecification,
    Condition,
    Part,
    Rule,
    Specification,
    Step,
)


@dataclass(frozen=True)
class Node:
    """A step or a block in its place, with every name replaced by what it stands for."""

    path: str  # where the document declares it
    form: Literal["step", "sequence", "parallel", "choice"]
    name: str | None = None
    optional: bool = False
    parts: tuple["Node", ...] = ()
    kinds: tuple[ColumnKind, ...] = ()  # the columns that each part of a parallel block takes
    candidates: tuple[str, ...] = ()

    def walk(self) -> Iterator["Node"]:
        yield self
        for part in self.parts:
            yield from part.walk()

    @property
    def steps(self) -> tuple["Node", ...]:
        """Every step inside, in pipeline order."""
        return tuple(node for node in self.walk() if node.form == "step")


def structure(spec: Specification) -> Node:
    """The whole pipeline; its names must have been checked."""

    def resolve(part: Part, path: str) -> Node:
        if isinstance(part, tuple):
            return sequence(part, path)
        if isinstance(part, Block):
            return block(part, path, None)
        if part in spec.blocks:
            return block(spec.blocks[part], f"blocks.{part}", part)
        step = spec.steps[part]
        return Node(f"steps.{part}", "step", part, step.optional, candidates=(*step.candidates,))

    def sequence(parts: tuple[Part, ...], path: str) -> Node:
        return Node(path, "sequence", parts=_each(parts, path))

    def _each(parts: tuple[Part, ...], path: str) -> tuple[Node, ...]:
        return tuple(resolve(part, f"{path}.{index}") for index, part in enumerate(parts))

    def block(declared: Block, path: str, name: str | None) -> Node:
        if declared.parallel is not None:
            parts = tuple(resolve(p, f"{path}.parallel.{k}") for k, p in declared.parallel.items())
            kinds = tuple(declared.parallel)
            return Node(path, "parallel", name, declared.optional, parts, kinds)
        if declared.choice is not None:
            parts = _each(declared.choice, f"{path}.choice")
            return Node(path, "choice", name, declared.optional, parts)
        parts = _each(declared.sequence or (), f"{path}.sequence")
        return Node(path, "sequence", name, declared.optional, parts)

    return sequence(spec.pipeline, "pipeline")


def suits(use: str, task: Task) -> bool:
    return {component(use).estimates, component(use).task} <= {None, task}


def last_steps(node: Node) -> tuple[Node, ...]:
    """The steps a pipeline can end with."""
    if node.form == "step":
        return (node,)
    ends = {"sequence": node.parts[-1:], "choice": node.parts, "parallel": ()}[node.form]
    return tuple(step for part in ends for step in last_steps(part))


def taken(spec: Specification) -> frozenset[ColumnKind]:
    """The kinds of columns its pipelines have a place for."""
    whole = structure(spec)
    if kinds := {kind for node in whole.walk() for kind in node.kinds}:
        return frozenset(kinds)
    first = [component(use) for step in whole.steps[:1] for use in step.candidates]
    return frozenset(kind for item in first for kind in item.accepts)


def received(spec: BoundSpecification, name: str) -> tuple[ColumnKind, ...]:
    """The kinds of columns that can reach a step."""
    found: set[ColumnKind] = set()

    def through(node: Node, kinds: set[ColumnKind]) -> set[ColumnKind]:
        """What comes out of a node, noting what enters the step."""
        entering = kinds
        if node.form == "step":
            if node.name == name:
                found.update(kinds)
            made = {component(use).produces for use in node.candidates}
            kinds = {kind for kind in made if kind} | (kinds if None in made else set())
        elif node.form == "sequence":
            for part in node.parts:
                kinds = through(part, kinds)
        elif node.form == "choice":
            kinds = set().union(*(through(part, entering) for part in node.parts))
        else:
            routes = zip(node.kinds, node.parts, strict=True)
            kinds = set().union(*(through(p, {k}) for k, p in routes if spec.columns.of_kind(k)))
        return kinds | (entering if node.optional else set())

    kinds: tuple[ColumnKind, ...] = ("numeric", "categorical", "datetime", "text")
    through(structure(spec), {kind for kind in kinds if spec.columns.of_kind(kind)})
    return tuple(kind for kind in kinds if kind in found)


def tasks(spec: Specification) -> tuple[Task, ...]:
    """The tasks its models can perform and its metric, if it names one, can measure."""
    models = {component(u).estimates for s in last_steps(structure(spec)) for u in s.candidates}
    metric = spec.evaluation.metric
    measured = {*TASKS} if metric is None else {METRICS[metric].task}
    return tuple(task for task in TASKS if task in models & measured)


def applicable(spec: BoundSpecification) -> tuple[BoundSpecification, tuple[str, ...]]:
    """The specification without what the task and the columns make pointless, and what that was.

    A requirement on something left out counts as met.
    """
    return _Reduction(spec).result()


@dataclass
class _Reduction:
    spec: BoundSpecification
    blocks: dict[str, Block] = field(default_factory=dict)
    steps: dict[str, Step] = field(default_factory=dict)
    ignored: dict[str, str] = field(default_factory=dict)  # reasons

    def result(self) -> tuple[BoundSpecification, tuple[str, ...]]:
        pipeline = self._sequence(self.spec.pipeline, last=True) or ()
        reached = set(_names(pipeline, self.blocks))
        blocks = {name: b for name, b in sorted(self.blocks.items()) if name in reached}
        steps = {name: step for name, step in sorted(self.steps.items()) if name in reached}
        for name in self.spec.steps.keys() - steps.keys():
            self.ignored.setdefault(name, f"it leads to no {self.spec.task} model")
        rules = dict(self._rules(blocks, steps))
        if not self.ignored:
            return self.spec, ()
        update = {"pipeline": pipeline, "blocks": blocks, "steps": steps, "constraints": rules}
        listed = tuple(f"{name}: {why}" for name, why in sorted(self.ignored.items()))
        return self.spec.model_copy(update=update), listed

    def _part(self, part: Part, last: bool) -> Part | None:
        """What is left of a part; `last` tells that it has to end with the model."""
        if isinstance(part, tuple):
            return self._sequence(part, last)
        if isinstance(part, Block):
            return self._block(part, last)
        if part in self.spec.blocks:
            if (block := self._block(self.spec.blocks[part], last)) is None:
                return None
            self.blocks[part] = block
            return part
        step, task = self.spec.steps[part], self.spec.task
        for use in step.candidates:
            if refused := component(use).refused:
                self.ignored[use] = refused
        candidates = {u: p for u, p in step.candidates.items() if u not in self.ignored}
        if not candidates:
            self.ignored[part] = "none of its candidates can be used"
            return None
        step = step.model_copy(update={"candidates": candidates})
        suited = {use: p for use, p in candidates.items() if suits(use, task)}
        if not suited:
            self.ignored[part] = f"no candidate suits {task}"
            return None
        if others := [use for use in step.candidates if use not in suited]:
            self.ignored[part] = f"{', '.join(others)} cannot perform {task}"
            step = step.model_copy(update={"candidates": suited})
        self.steps[part] = step
        return part

    def _sequence(self, parts: tuple[Part, ...], last: bool) -> tuple[Part, ...] | None:
        final = len(parts) - 1
        left = [self._part(part, last and index == final) for index, part in enumerate(parts)]
        if last and left[-1] is None:
            return None
        return tuple(part for part in left if part is not None) or None

    def _block(self, block: Block, last: bool) -> Block | None:
        left: object = None
        if block.sequence is not None:
            form, left = "sequence", self._sequence(block.sequence, last)
        elif block.choice is not None:
            alternatives = [self._part(part, last) for part in block.choice]
            form, left = "choice", tuple(part for part in alternatives if part is not None)
        else:
            form, left = "parallel", self._parallel(block.parallel or {})
        return block.model_copy(update={form: left}) if left else None

    def _parallel(self, parts: Mapping[ColumnKind, Part]) -> dict[ColumnKind, Part]:
        left = {}
        for kind, part in parts.items():
            if not self.spec.columns.of_kind(kind):
                for name in _names((part,), self.spec.blocks):
                    if name in self.spec.steps:
                        self.ignored[name] = f"there are no {kind} columns"
            elif (kept := self._part(part, last=False)) is not None:
                left[kind] = kept
        return left

    def _rules(
        self, blocks: Mapping[str, Block], steps: Mapping[str, Step]
    ) -> Iterator[tuple[str, Rule]]:
        def alive(selected: Mapping[str, tuple[str, ...]]) -> dict[str, Any]:
            left: dict[str, Any] = {}
            for name, uses in selected.items():
                offered = steps[name].candidates if name in steps else ()
                if (name in steps or name in blocks) and not uses:
                    left[name] = ANY
                elif remaining := tuple(use for use in uses if use in offered):
                    left[name] = remaining
            return left

        for name, rule in self.spec.constraints.items():
            if rule.pending:
                yield name, rule
                continue
            when, condition = rule.when, alive(rule.when.selected)
            require, forbid = alive(rule.require), alive(rule.forbid)
            if len(condition) < len(when.selected) or not (require or forbid):
                self.ignored[name] = "it concerns only what does not apply"
                continue
            certain = Condition(data=when.data, semantic=when.semantic, **condition)
            update = {"when": certain, "require": require, "forbid": forbid}
            yield name, Rule.model_validate({**dict(rule), **update})


def _names(parts: tuple[Part, ...], blocks: Mapping[str, Block]) -> Iterator[str]:
    """Every name the parts lead to."""
    for part in parts:
        if isinstance(part, str):
            yield part
            if part in blocks:
                yield from _names((blocks[part],), blocks)
        elif isinstance(part, tuple):
            yield from _names(part, blocks)
        else:
            inner = part.sequence or part.choice or tuple((part.parallel or {}).values())
            yield from _names(inner, blocks)
