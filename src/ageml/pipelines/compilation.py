"""Plan construction, parameter ownership and deterministic source templates."""

import hashlib
from collections.abc import Mapping

from jinja2 import Environment, StrictUndefined

from ageml.components import COLUMN_TRANSFORMER, canonical_value, component, pipeline_path
from ageml.domain import (
    Binding,
    Choices,
    CodeRevision,
    Domain,
    ParameterDomain,
    ParameterKey,
    PipelinePlan,
    PlanNode,
    PlanRoute,
    Range,
    contains,
    digest,
)
from ageml.resources import FILE_PIPELINE_TEMPLATE
from ageml.specification import Specification, Step

TEMPLATE_ID = "pipeline@1"


def build_plan(spec: Specification, selection: Mapping[str, str | None]) -> PipelinePlan:
    """Resolve one candidate (or None) per step id into a plan with owned, typed domains."""
    domains: list[ParameterDomain] = []

    def node(step: Step) -> tuple[PlanNode, ...]:
        chosen = selection[step.id]
        if chosen is None:
            return ()
        (candidate,) = (item for item in step.candidates if item.use == chosen)
        defaults = {n: Choices(values=(v,)) for n, v in component(chosen).defaults.items()}
        for name, domain in {**defaults, **candidate.parameters}.items():
            key = ParameterKey(node_id=step.id, candidate_id=chosen, name=name)
            domains.append(ParameterDomain(key=key, domain=_native(key, domain)))
        return (PlanNode(node_id=step.id, candidate_id=chosen),)

    nodes: list[PlanNode] = []
    for stage in spec.pipeline:
        if not stage.routes:
            nodes.extend(node(stage))
        elif selection.get(stage.id, COLUMN_TRANSFORMER) is not None:
            routes = tuple(
                PlanRoute(
                    route_id=route.id,
                    columns=route.columns,
                    nodes=tuple(n for step in route.steps for n in node(step)),
                )
                for route in stage.routes
            )
            nodes.append(PlanNode(node_id=stage.id, candidate_id=COLUMN_TRANSFORMER, routes=routes))
    return PipelinePlan(task=spec.task, nodes=tuple(nodes), domains=tuple(domains))


def _native(key: ParameterKey, domain: Domain) -> Domain:
    def decode(value: object) -> object:
        return canonical_value(key.candidate_id, key.name, value)

    if isinstance(domain, Choices):
        return Choices.model_validate({"values": tuple(decode(v) for v in domain.values)})
    return Range.model_validate(
        {"low": decode(domain.low), "high": decode(domain.high), "log": domain.log}
    )


def validate_plan(plan: PipelinePlan) -> None:
    """Reject ambiguous identities, misplaced estimators and domains without an owner."""
    identities = [node.node_id for node in plan.walk()]
    identities += [route.route_id for node in plan.walk() for route in node.routes]
    if duplicates := sorted({name for name in identities if identities.count(name) > 1}):
        raise ValueError(f"duplicate node ids: {', '.join(duplicates)}")
    last = plan.nodes[-1]
    estimators = [n.node_id for n in plan.walk() if component(n.candidate_id).estimates is not None]
    if estimators != [last.node_id]:
        raise ValueError(f"a plan needs exactly one estimator, in last position; got {estimators}")
    estimates = component(last.candidate_id).estimates
    if estimates != plan.task:
        raise ValueError(f"{last.candidate_id} performs {estimates}, not {plan.task}")
    if any(component(n.candidate_id).resamples for r in _routes(plan) for n in r.nodes):
        raise ValueError("resampling changes rows, so it belongs outside routes")
    if any(node.routes and node.candidate_id != COLUMN_TRANSFORMER for node in plan.walk()):
        raise ValueError(f"only {COLUMN_TRANSFORMER} can route columns")
    owners = {(node.node_id, node.candidate_id) for node in plan.walk()}
    keys = [declared.key for declared in plan.domains]
    for index, declared in enumerate(plan.domains):
        key = declared.key
        if (key.node_id, key.candidate_id) not in owners:
            raise ValueError(f"{key} does not belong to the plan")
        if key in keys[:index]:
            raise ValueError(f"{key} is declared more than once")
        if _native(key, declared.domain) != declared.domain:
            raise ValueError(f"{key} has a domain that is not in native form")
    for node in plan.walk():
        for name in component(node.candidate_id).defaults:
            key = ParameterKey(node_id=node.node_id, candidate_id=node.candidate_id, name=name)
            if key not in keys:
                raise ValueError(f"{key} needs a domain; its library default does not work")


def _routes(plan: PipelinePlan) -> list[PlanRoute]:
    return [route for node in plan.walk() for route in node.routes]


def unhandled_missing(plan: PipelinePlan) -> str | None:
    """The node that missing numeric values would reach although it rejects them."""
    routed = [n for r in plan.nodes[0].routes if r.columns == "numeric" for n in r.nodes]
    for node in (*routed, *plan.nodes):
        handling = component(node.candidate_id).missing
        if handling == "rejects":
            return node.node_id
        if handling == "removes":
            break
    # Categorical columns need no check: only encoders lead to a model, and they remove them.
    return None


def validate_bindings(plan: PipelinePlan, bindings: tuple[Binding, ...]) -> None:
    """Require exactly one admissible value for every domain the plan declares."""
    domains = {declared.key: declared.domain for declared in plan.domains}
    seen: set[ParameterKey] = set()
    for binding in bindings:
        if binding.key not in domains:
            raise ValueError(f"{binding.key} is not a parameter of the plan")
        if binding.key in seen:
            raise ValueError(f"{binding.key} is bound more than once")
        if not contains(domains[binding.key], binding.value):
            raise ValueError(f"{binding.key} cannot be {binding.value!r}")
        seen.add(binding.key)
    if missing := [str(key) for key in domains if key not in seen]:
        raise ValueError(f"unbound parameters: {', '.join(missing)}")


def assign_seeds(plan: PipelinePlan, estimator_seed: int) -> tuple[Binding, ...]:
    """Derive one seed per seedable node from stable coordinates, not from scheduling."""
    seeds = []
    for node in plan.walk():
        name = component(node.candidate_id).seed_parameter
        if name is not None:
            key = ParameterKey(node_id=node.node_id, candidate_id=node.candidate_id, name=name)
            coordinates = f"{estimator_seed}\n{key.canonical_payload()}".encode()
            value = int.from_bytes(hashlib.sha256(coordinates).digest()[:4])
            seeds.append(Binding(key=key, value=value))
    return tuple(seeds)


def render(plan: PipelinePlan) -> tuple[str, CodeRevision]:
    """Render the reviewed, data-free factory of a plan."""
    source = fill(plan)
    revision = CodeRevision(
        source_digest=digest(source.encode()), origin="template", generator=TEMPLATE_ID
    )
    return source, revision


def fill(plan: PipelinePlan, expressions: Mapping[str, str] | None = None) -> str:
    """The factory template of a plan, with the given expression in place of each step's own."""
    used = [component(node.candidate_id) for node in plan.walk()]
    pipeline = pipeline_path(node.candidate_id for node in plan.walk())
    template = Environment(
        undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=True
    ).from_string(FILE_PIPELINE_TEMPLATE.read_text(encoding="utf-8"))
    return template.render(
        imports=sorted({(item.module, item.name) for item in used}),
        pipeline_module=pipeline.rpartition(".")[0],
        nodes=plan.nodes,
        expressions=expressions,
        component=component,
        repr=repr,
    )
