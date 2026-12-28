"""Deterministic source construction, plan validation and parameter ownership."""

import hashlib
from collections.abc import Iterable

from jinja2 import Environment, StrictUndefined

from ageml.domain import Binding, CodeRevision, ParameterKey, PipelinePlan, digest
from ageml.registry import component
from ageml.resources import FILE_SEQUENTIAL_TEMPLATE

TEMPLATE_ID = "sequential@1"


def validate_plan(plan: PipelinePlan) -> None:
    """Reject ambiguous node identities and anything but one compatible terminal estimator."""
    identities = [node.node_id for node in plan.nodes]
    if duplicates := sorted({name for name in identities if identities.count(name) > 1}):
        raise ValueError(f"duplicate node ids: {', '.join(duplicates)}")
    estimators = [n.node_id for n in plan.nodes if component(n.candidate_id).estimates is not None]
    if estimators != identities[-1:]:
        raise ValueError(f"a plan needs exactly one estimator, in last position; got {estimators}")
    estimates = component(plan.nodes[-1].candidate_id).estimates
    if estimates != plan.task:
        raise ValueError(f"{plan.nodes[-1].candidate_id} performs {estimates}, not {plan.task}")


def validate_bindings(plan: PipelinePlan, bindings: Iterable[Binding]) -> None:
    owners = {(node.node_id, node.candidate_id) for node in plan.nodes}
    seen: set[ParameterKey] = set()
    for key in (binding.key for binding in bindings):
        if (key.node_id, key.candidate_id) not in owners:
            raise ValueError(f"{key} does not belong to the plan")
        if key.name not in component(key.candidate_id).parameters:
            raise ValueError(f"{key} is not a parameter of {key.candidate_id}")
        if key in seen:
            raise ValueError(f"{key} is bound more than once")
        seen.add(key)


def assign_seeds(plan: PipelinePlan, estimator_seed: int) -> tuple[Binding, ...]:
    """Derive one seed per seedable node from stable coordinates, not from scheduling."""
    seeds = []
    for node in plan.nodes:
        name = component(node.candidate_id).seed_parameter
        if name is not None:
            key = ParameterKey(node_id=node.node_id, candidate_id=node.candidate_id, name=name)
            coordinates = f"{estimator_seed}\n{key.canonical_payload()}".encode()
            value = int.from_bytes(hashlib.sha256(coordinates).digest()[:4])
            seeds.append(Binding(key=key, value=value))
    return tuple(seeds)


def render(plan: PipelinePlan) -> tuple[str, CodeRevision]:
    """Render a data-free factory for a sequential plan."""
    steps = [(node.node_id, component(node.candidate_id)) for node in plan.nodes]
    imports = sorted({(item.module, item.name) for _, item in steps})
    template = Environment(undefined=StrictUndefined, keep_trailing_newline=True).from_string(
        FILE_SEQUENTIAL_TEMPLATE.read_text(encoding="utf-8")
    )
    source = template.render(imports=imports, steps=steps)
    revision = CodeRevision(
        source_digest=digest(source.encode()), origin="template", generator=TEMPLATE_ID
    )
    return source, revision
