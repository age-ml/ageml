"""Every located defect of a specification, of a plan under it, or of data checked against it."""

from collections import Counter
from collections.abc import Generator, Iterator, Mapping
from importlib.util import find_spec
from typing import TYPE_CHECKING, get_args

from ageml.components import METRICS, canonical_value, component, supports
from ageml.domain import (
    Choices,
    ColumnKind,
    ColumnRoles,
    Domain,
    PipelinePlan,
    PlanNode,
    Record,
    Task,
    Value,
)
from ageml.specification.records import Block, BoundSpecification, Part, Specification
from ageml.specification.structure import (
    Node,
    applicable,
    last_steps,
    structure,
    suits,
    tasks,
)
from ageml.specification.values import as_dates, as_text, day_first

if TYPE_CHECKING:
    import pandas as pd

# `data` and `semantic` are conditions, the others name what AGE-ML adds to a pipeline.
RESERVED = ("any", "columns", "data", "semantic", *get_args(ColumnKind.__value__))
LISTED = ("numeric", "categorical", "ordinal", "datetime", "text", "ignored")


class Issue(Record):
    path: str
    message: str


class SpecificationError(ValueError):
    """Every located defect found in a specification, or in data checked against it."""

    def __init__(self, issues: list[Issue]) -> None:
        self.issues = tuple(issues)
        super().__init__("\n".join(f"{issue.path}: {issue.message}" for issue in issues))


# Whether a pipeline can take a kind of columns is only known for certain with a dataset.
KINDS = (
    ColumnRoles(numeric=("number",), categorical=("category",)),
    ColumnRoles(numeric=("number",)),
    ColumnRoles(categorical=("category",)),
)


def defects(spec: Specification) -> Iterator[Issue]:
    """What is wrong with a specification whatever the dataset."""
    if spec.generation.source == "llm" and spec.llm is None:
        yield Issue(path="llm", message="generation by an LLM needs llm.model")
    named = list(_name_defects(spec))
    for name, step in spec.steps.items():
        for use, parameters in step.candidates.items():
            named += _candidate_defects(use, parameters, f"steps.{name}.candidates.{use}")
    yield from named
    yield from rule_defects(spec)
    if not named:
        named = list(_role_defects(structure(spec)))
        yield from named
    metric = spec.evaluation.metric
    if metric is not None and metric not in METRICS:
        yield _unknown_metric()
    elif not named:
        if not (offered := tasks(spec)):
            message = f"{metric} measures {METRICS[str(metric)].task}, which no candidate performs"
            yield Issue(path="evaluation.metric", message=message)
            return
        yield from _fact_defects(spec, offered)
        # Tasks share steps, so they can share defects too.
        yield from dict.fromkeys(issue for task in offered for issue in _least(spec, task))


def bound_defects(spec: BoundSpecification) -> Iterator[Issue]:
    """What is wrong with a valid specification for one task and its columns."""
    yield from _target_defects(spec.task, spec.columns)
    yield from _column_defects(spec.columns)
    fits = spec.evaluation.folds * len(spec.seeds.estimator)
    if (first := spec.search.first_folds) is not None and first >= fits:
        message = f"leaves nothing to save: each configuration has {fits} folds in all"
        yield Issue(path="search.stop_after", message=message)
    if (metric := METRICS.get(spec.evaluation.metric)) is None:
        yield _unknown_metric()
    elif metric.task != spec.task:
        message = f"{spec.evaluation.metric} does not measure {spec.task}"
        yield Issue(path="evaluation.metric", message=message)
    else:
        yield from _task_defects(spec)


def _unknown_metric() -> Issue:
    return Issue(path="evaluation.metric", message=f"unknown metric; use one of {[*METRICS]}")


def _least(spec: Specification, task: Task) -> list[Issue]:
    """The defects for the columns that suit a specification best."""
    shared = {name: getattr(spec, name) for name in Specification.model_fields}
    return min(
        (
            list(
                _task_defects(
                    BoundSpecification.model_construct(**shared, task=task, columns=columns)
                )
            )
            for columns in KINDS
        ),
        key=len,
    )


def _task_defects(spec: BoundSpecification) -> Iterator[Issue]:
    reduced, _ = applicable(spec)
    if not reduced.pipeline:
        yield Issue(path="pipeline", message=f"no candidate performs {spec.task}")
        return
    pipeline = structure(reduced)
    if spec.evaluation.metric is not None:
        for step in last_steps(pipeline):
            for use in step.candidates:
                try:
                    supports(use, spec.evaluation.metric)
                except ValueError as error:
                    yield Issue(path=f"{step.path}.candidates.{use}", message=str(error))
    yield from _flow_defects(pipeline, spec.columns, spec.task)


def _fact_defects(spec: Specification, offered: tuple[Task, ...]) -> Iterator[Issue]:
    if "classification" in offered:
        return
    for name, rule in spec.constraints.items():
        for fact, _ in rule.when.data.declared():
            if fact in ("classes", "minority_fraction"):
                message = "this fact exists only for classification"
                yield Issue(path=f"constraints.{name}.if.data.{fact}", message=message)


def _name_defects(spec: Specification) -> Iterator[Issue]:
    """Names that are reserved, ambiguous, unknown, used twice, never used or circular."""
    for section, names in (("steps", spec.steps), ("blocks", spec.blocks)):
        for name in names:
            if name in RESERVED:
                yield Issue(path=f"{section}.{name}", message="this name is reserved")
    for name in spec.blocks.keys() & spec.steps.keys():
        yield Issue(path=f"blocks.{name}", message="a step has the same name")
    used: Counter[str] = Counter()

    def visit(part: Part, path: str, inside: tuple[str, ...]) -> Iterator[Issue]:
        if isinstance(part, tuple):
            for index, item in enumerate(part):
                yield from visit(item, f"{path}.{index}", inside)
        elif isinstance(part, Block):
            for form in ("sequence", "choice"):
                if (items := getattr(part, form)) is not None:
                    yield from visit(items, f"{path}.{form}", inside)
            for kind, item in (part.parallel or {}).items():
                yield from visit(item, f"{path}.parallel.{kind}", inside)
        elif part in inside:
            yield Issue(path=path, message=f"block {part!r} contains itself")
        elif part not in spec.blocks and part not in spec.steps:
            yield Issue(path=path, message=f"unknown step or block {part!r}")
        else:
            used[part] += 1
            if used[part] > 1:
                yield Issue(path=path, message=f"{part!r} can be used only once")
            elif part in spec.blocks:
                yield from visit(spec.blocks[part], f"blocks.{part}", (*inside, part))

    yield from visit(spec.pipeline, "pipeline", ())
    for section, names in (("steps", spec.steps), ("blocks", spec.blocks)):
        for name in names:
            if not used[name] and name not in RESERVED:
                message = "it is not used in the pipeline"
                yield Issue(path=f"{section}.{name}", message=message)


def _candidate_defects(use: str, parameters: Mapping[str, Domain], path: str) -> Iterator[Issue]:
    try:
        component(use)
    except ValueError as error:
        yield Issue(path=path, message=str(error))
        return
    for name, domain in parameters.items():
        yield from _domain_defects(use, name, domain, f"{path}.{name}")


def _role_defects(pipeline: Node) -> Iterator[Issue]:
    """Models and only models come last, whatever their task."""
    if not (last := last_steps(pipeline)):
        yield Issue(path="pipeline", message="it must end with a model")
        return
    for step in pipeline.steps:
        for use in step.candidates:
            if (component(use).estimates is not None) != (step in last):
                role = "a model, as the last one" if step in last else "a transformer, not a model"
                yield Issue(path=f"{step.path}.candidates.{use}", message=f"this step needs {role}")


def _flow_defects(pipeline: Node, columns: ColumnRoles, task: Task) -> Iterator[Issue]:
    kinds = {kind for kind in get_args(ColumnKind.__value__) if columns.of_kind(kind)}
    yield from _flow(pipeline, kinds, task, first=True, last=True)


def _flow(
    node: Node, kinds: set[ColumnKind], task: Task, *, first: bool, last: bool, routed: bool = False
) -> Generator[Issue, None, set[ColumnKind]]:
    """Yield defects and return the kinds of columns that can leave a part of the pipeline."""
    if last and node.optional:
        yield Issue(path=f"{node.path}.optional", message="the model cannot be optional")
    produced: set[ColumnKind] = set(kinds) if node.optional else set()
    if node.form == "step":
        return produced | (yield from _step_flow(node, kinds, task, routed=routed))
    if node.form == "sequence":
        final, inside = len(node.parts) - 1, kinds
        for index, part in enumerate(node.parts):
            inside = yield from _flow(
                part, inside, task,
                first=first and index == 0, last=last and index == final, routed=routed,
            )  # fmt: skip
        return produced | inside
    if node.form == "choice":
        for part in node.parts:
            produced |= yield from _flow(part, kinds, task, first=first, last=last, routed=routed)
        return produced
    if last:
        yield Issue(path=f"{node.path}.parallel", message="a pipeline must end with a model")
    if not first or routed:
        # shortcut: columns lose their names after the first step, lift when they are tracked
        message = "only the first part of a pipeline can split the columns"
        yield Issue(path=f"{node.path}.parallel", message=message)
        return kinds
    if untaken := sorted(kinds - set(node.kinds)):
        message = f"no part takes the {' and '.join(untaken)} columns"
        yield Issue(path=f"{node.path}.parallel", message=message)
    for kind, part in zip(node.kinds, node.parts, strict=True):
        produced |= yield from _flow(part, {kind}, task, first=True, last=False, routed=True)
    return produced


def _step_flow(
    step: Node, kinds: set[ColumnKind], task: Task, *, routed: bool
) -> Generator[Issue, None, set[ColumnKind]]:
    produced: set[ColumnKind] = set()
    for use in step.candidates:
        path, declared = f"{step.path}.candidates.{use}", component(use)
        if not suits(use, task):
            yield Issue(path=path, message=f"{use} is not for {task}")
        elif declared.resamples and routed:
            message = "resampling changes rows, so it belongs outside parallel parts"
            yield Issue(path=path, message=message)
        elif unsupported := kinds - declared.accepts:
            message = f"{use} cannot receive {sorted(unsupported)} columns"
            yield Issue(path=path, message=message)
        produced |= {declared.produces} if declared.produces else kinds
    return produced


def plan_defects(spec: BoundSpecification, plan: PipelinePlan) -> Iterator[Issue]:
    """Check a plan as if it were the only pipeline its specification declared."""
    issues: list[Issue] = []
    for node in plan.walk():
        if not node.routes:
            issues += _candidate_defects(node.candidate_id, {}, node.node_id)
    for declared in plan.domains:
        key = declared.key
        if not issues:  # otherwise a candidate is unknown
            issues += _domain_defects(key.candidate_id, key.name, declared.domain, str(key))
    if not issues:
        whole = Node("plan", "sequence", parts=_planned(plan.nodes))
        issues = [*_role_defects(whole), *_flow_defects(whole, spec.columns, spec.task)]
    yield from issues


def _planned(nodes: tuple[PlanNode, ...]) -> tuple[Node, ...]:
    return tuple(
        Node(
            path=node.node_id,
            form="parallel",
            parts=tuple(Node(r.columns, "sequence", parts=_planned(r.nodes)) for r in node.routes),
            kinds=tuple(route.columns for route in node.routes),
        )
        if node.routes
        else Node(node.node_id, "step", candidates=(node.candidate_id,))
        for node in nodes
    )


def rule_defects(spec: Specification) -> Iterator[Issue]:
    for name, rule in spec.constraints.items():
        path = f"constraints.{name}"
        located = {"if": rule.when.selected, "require": rule.require, "forbid": rule.forbid}
        for field, selected in located.items():
            for target, uses in selected.items():
                where = f"{path}.{field}.{target}"
                if target in spec.blocks:
                    if uses:
                        yield Issue(path=where, message="a block has no candidates; write any")
                elif target not in spec.steps:
                    yield Issue(path=where, message=f"unknown step or block {target!r}")
                elif foreign := [u for u in uses if u not in spec.steps[target].candidates]:
                    message = f"{', '.join(foreign)}: not a candidate of {target!r}"
                    yield Issue(path=where, message=message)


def _target_defects(task: Task, columns: ColumnRoles) -> Iterator[Issue]:
    if task == "clustering" and columns.target is not None:
        message = "clustering has no target; list a column of known groups as ignored"
        yield Issue(path="columns.target", message=message)
    elif task != "clustering" and columns.target is None:
        yield Issue(path="columns.target", message=f"{task} needs a target column")


def _column_defects(columns: ColumnRoles) -> Iterator[Issue]:
    if not columns.features:
        yield Issue(path="columns", message="declare at least one feature column")
    owners = {} if columns.target is None else {columns.target: "target"}
    for role in ("group", "time", "sample_weight"):
        name = getattr(columns, role)
        if name is not None and owners.setdefault(name, role) != role:
            yield Issue(path=f"columns.{role}", message=f"{name!r} is already {owners[name]}")
    for role in LISTED:
        for index, name in enumerate(getattr(columns, role)):
            if name in owners:
                message = f"{name!r} is already declared as {owners[name]}"
                yield Issue(path=f"columns.{role}.{index}", message=message)
            owners.setdefault(name, role)


def _domain_defects(use: str, name: str, domain: Domain, path: str) -> Iterator[Issue]:
    located: dict[str, Value] = (
        {f"{path}.{index}": value for index, value in enumerate(domain.values)}
        if isinstance(domain, Choices)
        else {f"{path}.low": domain.low, f"{path}.high": domain.high}
    )
    declared = component(use)
    if name not in declared.parameters:
        located = {path: None}  # one report for the name instead of one per value
    for where, value in located.items():
        try:
            canonical_value(use, name, value)
        except ValueError as error:
            yield Issue(path=where, message=str(error))


def preflight(spec: BoundSpecification, data: "pd.DataFrame") -> None:
    """Reject data or policies this version cannot honor, before any work or output exists."""
    if issues := list(data_defects(spec.task, spec.columns, data)):
        raise SpecificationError(issues)
    uses = [use for step in applicable(spec)[0].steps.values() for use in step.candidates]
    if any(component(use).resamples for use in uses) and find_spec("imblearn") is None:
        raise ValueError("resampling needs imbalanced-learn: install age-ml[imbalance]")


def data_defects(task: Task, columns: ColumnRoles, data: "pd.DataFrame") -> Iterator[Issue]:
    yield from _target_defects(task, columns)
    for role in ("sample_weight", "sensitive"):
        if getattr(columns, role):
            yield Issue(path=f"columns.{role}", message="this role is not supported yet")
    located = {} if columns.target is None else {"columns.target": columns.target}
    for role in LISTED:
        located |= {f"columns.{role}.{i}": n for i, n in enumerate(getattr(columns, role))}
    for role in ("group", "time", "sample_weight"):
        if name := getattr(columns, role):
            located[f"columns.{role}"] = name
    present = [str(name) for name in data.columns]
    if len(set(present)) < len(present):
        yield Issue(path="data", message="column names must be unique")
        return
    if undeclared := sorted(set(present) - set(located.values()) - set(columns.sensitive)):
        message = f"undeclared columns: {', '.join(undeclared)}; list them as ignored or features"
        yield Issue(path="columns", message=message)
    for path, name in located.items():
        if name not in present:
            yield Issue(path=path, message=f"column {name!r} is not in the data")
        elif path.startswith("columns.numeric") and not is_numeric(data[name]):
            yield Issue(path=path, message=f"column {name!r} is not numeric")
        elif path.startswith("columns.datetime"):
            try:
                as_dates(data[name], day_first(data[name]))
            except ValueError as error:
                yield Issue(path=path, message=f"column {name!r}: {error}")
        elif path.startswith("columns.ordinal"):
            levels = as_text(data[name]).dropna().unique()
            if extra := sorted(set(levels) - {*columns.ordinal[name]})[:5]:
                yield Issue(path=path, message=f"values outside its order: {', '.join(extra)}")
    if columns.target is not None and columns.target in present:
        target = data[columns.target]
        if target.isna().any():
            yield Issue(path="columns.target", message="the target has missing values")
        elif task == "classification" and target.nunique() < 2:
            yield Issue(path="columns.target", message="the target needs at least two classes")
        elif task == "regression" and not is_numeric(target):
            yield Issue(path="columns.target", message="a regression target must be numeric")


def is_numeric(column: "pd.Series") -> bool:
    from pandas.api.types import is_bool_dtype, is_numeric_dtype  # slow, and only needed for data

    return is_numeric_dtype(column) and not is_bool_dtype(column)
