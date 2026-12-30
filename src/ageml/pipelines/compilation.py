"""Plan construction, parameter ownership and deterministic source templates."""

import hashlib
from collections.abc import Iterator, Mapping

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
from ageml.specification import BoundSpecification, Node, structure

TEMPLATE_ID = "pipeline@1"
TEMPLATE_NAMES = ("Pipeline", "BuildContext", "Estimator")
ANONYMOUS = "columns"  # the step that splits the columns, unless its block has a name


def build_plan(spec: BoundSpecification, selection: Mapping[str, str | None]) -> PipelinePlan:
    """Resolve one candidate (or None) per step id into a plan with owned, typed domains."""
    domains: list[ParameterDomain] = []

    def resolve(node: Node) -> tuple[PlanNode, ...]:
        if node.form == "parallel":
            parts = [resolve(part) for part in node.parts]
            if not any(parts):
                return ()
            routes = tuple(
                PlanRoute(route_id=kind, columns=kind, nodes=nodes)
                for kind, nodes in zip(node.kinds, parts, strict=True)
            )
            name = node.name or ANONYMOUS
            return (PlanNode(node_id=name, candidate_id=COLUMN_TRANSFORMER, routes=routes),)
        if node.form != "step":
            return tuple(found for part in node.parts for found in resolve(part))
        name = str(node.name)
        if (chosen := selection[name]) is None:
            return ()
        defaults = {n: Choices(values=(v,)) for n, v in component(chosen).defaults.items()}
        declared = spec.steps[name].candidates[chosen]
        for parameter, domain in {**defaults, **declared}.items():
            key = ParameterKey(node_id=name, candidate_id=chosen, name=parameter)
            domains.append(ParameterDomain(key=key, domain=_native(key, domain)))
        return (PlanNode(node_id=name, candidate_id=chosen),)

    nodes = resolve(structure(spec))
    return PipelinePlan(task=spec.task, nodes=nodes, domains=tuple(domains))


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
    identities += [route.route_id for route in _routes(plan)]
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
        raise ValueError("resampling changes rows, so it belongs outside parallel parts")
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

    def numeric(nodes: tuple[PlanNode, ...]) -> Iterator[PlanNode]:
        for node in nodes:
            for route in node.routes:
                if route.columns == "numeric":
                    yield from numeric(route.nodes)
            if not node.routes:
                yield node

    for node in numeric(plan.nodes):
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


def local_names(plan: PipelinePlan) -> dict[str, str]:
    """What the source calls each class, by path: two libraries can use one name."""
    names: dict[str, str] = {}
    for path in sorted({component(node.candidate_id).path for node in plan.walk()}):
        name, taken = path.rpartition(".")[2], {*names.values(), *TEMPLATE_NAMES}
        count = sum(other.rpartition(".")[2] == name for other in names)
        names[path] = f"{name}{count + 1}" if name in taken else name
    return names


def fill(plan: PipelinePlan, expressions: Mapping[str, str] | None = None) -> str:
    """The factory template of a plan, with the given expression in place of each step's own."""
    names = local_names(plan)
    pipeline = pipeline_path(node.candidate_id for node in plan.walk())
    template = Environment(
        undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=True
    ).from_string(FILE_PIPELINE_TEMPLATE.read_text(encoding="utf-8"))
    return template.render(
        imports=sorted((*path.rpartition(".")[::2], name) for path, name in names.items()),
        names=names,
        pipeline_module=pipeline.rpartition(".")[0],
        nodes=plan.nodes,
        expressions=expressions,
        component=component,
        repr=repr,
    )
