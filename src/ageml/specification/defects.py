"""Every located defect of a specification, of a plan under it, or of data checked against it."""

from collections.abc import Generator, Iterator
from importlib.util import find_spec
from typing import TYPE_CHECKING, Literal

from ageml.components import COMPONENTS, METRICS, canonical_value, component, supports
from ageml.domain import (
    Choices,
    ColumnKind,
    ColumnRoles,
    PipelinePlan,
    PlanNode,
    Range,
    Record,
    Task,
    Value,
)
from ageml.specification.records import Candidate, Route, Specification, Stage, Step

if TYPE_CHECKING:
    import pandas as pd


type Place = Literal["route", "stage", "last"]  # where a step stands


class Issue(Record):
    path: str
    message: str


class SpecificationError(ValueError):
    """Every located defect found in a specification, or in data checked against it."""

    def __init__(self, issues: list[Issue]) -> None:
        self.issues = tuple(issues)
        super().__init__("\n".join(f"{issue.path}: {issue.message}" for issue in issues))


def defects(spec: Specification) -> Iterator[Issue]:
    yield from _target_defects(spec.task, spec.columns)
    yield from _column_defects(spec.columns)
    if spec.generation.source == "llm" and spec.llm is None:
        yield Issue(path="llm", message="generation by an LLM needs llm.model")
    if spec.search.prioritizer == "llm" and spec.llm is None:
        yield Issue(path="llm", message="prioritization by an LLM needs llm.model")
    yield from _metric_defects(spec)
    yield from _pipeline_defects(spec)
    yield from _rule_defects(spec)


def _metric_defects(spec: Specification) -> Iterator[Issue]:
    metric = METRICS.get(spec.evaluation.metric)
    if metric is None:
        yield Issue(path="evaluation.metric", message=f"unknown metric; use one of {[*METRICS]}")
        return
    if metric.task != spec.task:
        message = f"{spec.evaluation.metric} does not measure {spec.task}"
        yield Issue(path="evaluation.metric", message=message)
    last_path = f"pipeline.{len(spec.pipeline) - 1}.candidates"
    for index, candidate in enumerate(spec.pipeline[-1].candidates):
        if candidate.use not in COMPONENTS:
            continue  # reported with the pipeline
        try:
            supports(candidate.use, spec.evaluation.metric)
        except ValueError as error:
            yield Issue(path=f"{last_path}.{index}.use", message=str(error))


def _pipeline_defects(spec: Specification) -> Iterator[Issue]:
    """Follow the kinds of columns that reach each stage."""
    kinds: set[ColumnKind] = set()
    if spec.columns.numeric:
        kinds.add("numeric")
    if spec.columns.categorical:
        kinds.add("categorical")
    seen: set[str] = set()
    last = len(spec.pipeline) - 1
    for index, stage in enumerate(spec.pipeline):
        path = f"pipeline.{index}"
        if not stage.routes:
            place: Place = "last" if index == last else "stage"
            kinds = yield from _step_defects(stage, path, seen, kinds, spec.task, place)
            continue
        yield from _identity_defects(stage.id, path, seen)
        if stage.candidates:
            yield Issue(path=path, message="declare either candidates or routes, not both")
        if index > 0:
            yield Issue(path=f"{path}.routes", message="only the first stage can route columns")
        if index == last:
            yield Issue(path=f"{path}.routes", message="the last stage must be an estimator")
        kinds = yield from _route_defects(stage, path, seen, kinds, spec.task)


def _route_defects(
    stage: Stage, path: str, seen: set[str], kinds: set[ColumnKind], task: Task
) -> Generator[Issue, None, set[ColumnKind]]:
    """Yield defects and return the column kinds that can leave the routing stage."""
    routed = [route.columns for route in stage.routes]
    if len(set(routed)) < len(routed) or set(routed) != kinds:
        message = f"routes must cover each declared column kind once: {sorted(kinds)}"
        yield Issue(path=f"{path}.routes", message=message)
    produced = set(kinds) if stage.optional else set[ColumnKind]()
    for r, route in enumerate(stage.routes):
        yield from _identity_defects(route.id, f"{path}.routes.{r}", seen)
        inside: set[ColumnKind] = {route.columns}
        for s, step in enumerate(route.steps):
            where = f"{path}.routes.{r}.steps.{s}"
            inside = yield from _step_defects(step, where, seen, inside, task, "route")
        produced |= inside
    return produced


def plan_defects(spec: Specification, plan: PipelinePlan) -> Iterator[Issue]:
    """Check a plan as if it were the only pipeline its specification declared."""

    def chosen(node: PlanNode) -> tuple[Candidate, ...]:
        owned = {
            d.key.name: d.domain
            for d in plan.domains
            if (d.key.node_id, d.key.candidate_id) == (node.node_id, node.candidate_id)
        }
        return (Candidate(use=node.candidate_id, parameters=owned),)

    def stage(node: PlanNode) -> Stage:
        if not node.routes:
            return Stage(id=node.node_id, candidates=chosen(node))
        routes = tuple(
            Route.model_construct(
                id=route.route_id,
                columns=route.columns,
                steps=tuple(Step(id=n.node_id, candidates=chosen(n)) for n in route.nodes),
            )
            for route in node.routes
        )
        return Stage(id=node.node_id, routes=routes)

    alone = {"pipeline": tuple(stage(node) for node in plan.nodes), "constraints": ()}
    yield from defects(spec.model_copy(update=alone))


def _rule_defects(spec: Specification) -> Iterator[Issue]:
    uses: dict[str, set[str]] = {}
    for stage in spec.pipeline:
        for step in (stage, *(step for route in stage.routes for step in route.steps)):
            uses[step.id] = {candidate.use for candidate in step.candidates}
    seen: set[str] = set()
    for index, rule in enumerate(spec.constraints):
        path = f"constraints.{index}"
        yield from _identity_defects(rule.id, path, seen)
        located = {"when.steps": rule.when.steps, "require": rule.require, "forbid": rule.forbid}
        for field, atoms in located.items():
            for position, atom in enumerate(atoms):
                where = f"{path}.{field}.{position}"
                if atom.step not in uses:
                    yield Issue(path=f"{where}.step", message=f"unknown step {atom.step!r}")
                    continue
                for u, use in enumerate(atom.use):
                    if use not in uses[atom.step]:
                        message = f"{use} is not a candidate of {atom.step!r}"
                        yield Issue(path=f"{where}.use.{u}", message=message)
        if spec.task != "classification":
            for name, _ in rule.when.data.declared():
                if name in ("classes", "minority_fraction"):
                    message = "this fact exists only for classification"
                    yield Issue(path=f"{path}.when.data.{name}", message=message)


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
    for role in ("numeric", "categorical", "ignored"):
        for index, name in enumerate(getattr(columns, role)):
            if name in owners:
                message = f"{name!r} is already declared as {owners[name]}"
                yield Issue(path=f"columns.{role}.{index}", message=message)
            owners.setdefault(name, role)


def _identity_defects(identity: str, path: str, seen: set[str]) -> Iterator[Issue]:
    if identity in seen:
        yield Issue(path=f"{path}.id", message=f"duplicate id {identity!r}")
    seen.add(identity)


def _step_defects(
    step: Step,
    path: str,
    seen: set[str],
    kinds: set[ColumnKind],
    task: Task,
    place: Place,
) -> Generator[Issue, None, set[ColumnKind]]:
    """Yield defects and return the column kinds that can leave the step."""
    estimates = task if place == "last" else None
    yield from _identity_defects(step.id, path, seen)
    if not step.candidates:
        yield Issue(path=f"{path}.candidates", message="declare at least one candidate")
    if estimates is not None and step.optional:
        yield Issue(path=f"{path}.optional", message="the final estimator cannot be optional")
    produced: set[ColumnKind] = set(kinds) if step.optional else set()
    uses = [candidate.use for candidate in step.candidates]
    for index, candidate in enumerate(step.candidates):
        where = f"{path}.candidates.{index}"
        if candidate.use in uses[:index]:
            yield Issue(path=f"{where}.use", message=f"duplicate candidate {candidate.use}")
        try:
            declared = component(candidate.use)
        except ValueError as error:
            yield Issue(path=f"{where}.use", message=str(error))
            continue
        if declared.estimates != estimates:
            role = f"a {estimates} estimator" if estimates else "a transformer, not an estimator"
            yield Issue(path=f"{where}.use", message=f"this stage needs {role}")
        elif declared.task not in (None, task):
            yield Issue(path=f"{where}.use", message=f"{candidate.use} is for {declared.task}")
        elif declared.resamples and place == "route":
            message = "resampling changes rows, so it belongs outside routes"
            yield Issue(path=f"{where}.use", message=message)
        elif unsupported := kinds - declared.accepts:
            message = f"{candidate.use} cannot receive {sorted(unsupported)} columns"
            yield Issue(path=f"{where}.use", message=message)
        produced |= {declared.produces} if declared.produces else kinds
        for name, domain in candidate.parameters.items():
            yield from _domain_defects(candidate.use, name, domain, f"{where}.parameters.{name}")
    return produced


def _domain_defects(use: str, name: str, domain: Choices | Range, path: str) -> Iterator[Issue]:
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


def preflight(spec: Specification, data: "pd.DataFrame") -> None:
    """Reject data or policies this version cannot honor, before any work or output exists."""
    if issues := list(data_defects(spec.task, spec.columns, data)):
        raise SpecificationError(issues)
    uses = [candidate.use for stage in spec.pipeline for candidate in stage.candidates]
    if any(component(use).resamples for use in uses) and find_spec("imblearn") is None:
        raise ValueError("resampling needs imbalanced-learn: install age-ml[imbalance]")


def data_defects(task: Task, columns: ColumnRoles, data: "pd.DataFrame") -> Iterator[Issue]:
    yield from _target_defects(task, columns)
    for role in ("sample_weight", "sensitive"):
        if getattr(columns, role):
            yield Issue(path=f"columns.{role}", message="this role is not supported yet")
    located = {} if columns.target is None else {"columns.target": columns.target}
    for role in ("numeric", "categorical", "ignored"):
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
        elif path.startswith("columns.numeric") and not _is_numeric(data[name]):
            yield Issue(path=path, message=f"column {name!r} is not numeric")
    if columns.target is not None and columns.target in present:
        target = data[columns.target]
        if target.isna().any():
            yield Issue(path="columns.target", message="the target has missing values")
        elif task == "classification" and target.nunique() < 2:
            yield Issue(path="columns.target", message="the target needs at least two classes")
        elif task == "regression" and not _is_numeric(target):
            yield Issue(path="columns.target", message="a regression target must be numeric")


def _is_numeric(column: "pd.Series") -> bool:
    from pandas.api.types import is_bool_dtype, is_numeric_dtype  # slow, and only needed for data

    return is_numeric_dtype(column) and not is_bool_dtype(column)
