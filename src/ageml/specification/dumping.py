"""Specifications and dataset inputs as YAML that a person can edit and load again."""

import io
from collections.abc import Iterator
from typing import Any

from ruamel.yaml import YAML

from ageml.components import catalog
from ageml.specification.records import BoundSpecification, Specification
from ageml.specification.structure import applicable

SETTINGS = ("evaluation", "budget", "seeds", "search", "execution", "generation", "assistance")


def dump_inputs(bound: BoundSpecification) -> str:
    """The inputs of a completed specification, with what was guessed as comments."""
    known = {"task": bound.task, **bound.columns.model_dump(mode="json"), "public": [*bound.public]}
    guesses = [
        f"#   {item.path.partition('.')[2]!r}: {item.answer}, or maybe {item.alternative}"
        f" ({item.reason})\n"
        for item in bound.inferred
        if item.source == "guess" and item.path.startswith("columns.")
    ]
    heading = "# Guessed; move a column to correct it:\n" if guesses else ""
    known = {name: value for name, value in known.items() if value}
    return "".join([heading, *guesses, _yaml(known, flow=False)])


def dump_specification(bound: BoundSpecification) -> str:
    """The part of a completed specification that applies to its dataset, ready to be edited.

    Parameters it leaves alone are comments that say what they accept. The dataset itself stays
    in its inputs, so the result can serve similar ones.
    """
    spec, _ = applicable(bound)
    content = spec.model_dump(mode="json")
    settings = {name: content[name] for name in SETTINGS}
    lines = [f"# For {bound.task}; what does not apply to the dataset was left out.", "version: 1"]
    if spec.name is not None:
        lines.append(f"name: {_flow(spec.name)}")
    for section, values in settings.items():
        lines += [f"{section}:", *(f"  {name}: {_flow(value)}" for name, value in values.items())]
    if spec.llm is None:
        lines.append("llm: null")
    else:
        lines += ["llm:", *(f"  {name}: {_flow(value)}" for name, value in content["llm"].items())]
    lines += ["pipeline:", *(f"  - {_flow(_part(part))}" for part in content["pipeline"])]
    if spec.blocks:
        lines.append("blocks:")
        lines += [f"  {_flow(n)}: {_flow(_block(b))}" for n, b in content["blocks"].items()]
    lines += ["steps:", *_steps(spec, content["steps"])]
    if rules := content["constraints"]:
        lines += ["constraints:", *_rules(rules)]
    return "\n".join(lines) + "\n"


def _yaml(content: Any, *, flow: bool) -> str:
    yaml = YAML(typ="safe", pure=True)
    yaml.sort_base_mapping_type_on_output = False  # type: ignore[assignment]
    yaml.default_flow_style = flow
    yaml.allow_unicode = True
    yaml.width = 10**9
    buffer = io.StringIO()
    yaml.dump(content, buffer)
    return buffer.getvalue()


def _flow(value: Any) -> str:
    """A value on one line, quoted if it needs to be."""
    if isinstance(value, dict):
        return _yaml(value, flow=True).strip()
    return _yaml([value], flow=True).strip()[1:-1]  # alone, a scalar gets an end-of-document mark


def _part(part: Any) -> Any:
    if isinstance(part, dict):
        alone = not part["optional"] and len(part["choice"] or ()) == 1  # nothing to choose
        return _part(part["choice"][0]) if alone else _block(part)
    return [_part(inner) for inner in part] if isinstance(part, list) else part


def _block(block: dict[str, Any]) -> Any:
    """A block without what goes without saying."""
    ((form, parts),) = ((k, v) for k, v in block.items() if k != "optional" and v is not None)
    if form == "parallel":
        parts = {kind: _part(part) for kind, part in parts.items()}
    else:
        parts = [_part(part) for part in parts]
    return {"optional": True, form: parts} if block["optional"] else {form: parts}


def _steps(spec: Specification, steps: dict[str, Any]) -> Iterator[str]:
    for name, step in steps.items():
        yield f"  {_flow(name)}:"
        if step["optional"]:
            yield "    optional: true"
        yield "    candidates:"
        for use, domains in step["candidates"].items():
            yield f"      {use}:"
            for parameter, domain in domains.items():
                yield f"        {parameter}: {_flow(_domain(domain))}"
            for parameter, accepted, default in catalog.parameters(use):
                if parameter not in spec.steps[name].candidates[use]:
                    yield f"        # {parameter}: {accepted}; default {default}"


def _domain(domain: dict[str, Any]) -> Any:
    if "values" in domain:
        return domain["values"]
    return domain if domain["log"] else {"low": domain["low"], "high": domain["high"]}


def _rules(rules: dict[str, Any]) -> Iterator[str]:
    for name, rule in rules.items():
        yield f"  {_flow(name)}:"
        condition = rule["if"]
        facts = {fact: _known(bounds) for fact, bounds in _known(condition["data"]).items()}
        rule["if"] = _known({**condition, "data": facts or None})
        for key, value in rule.items():
            if value:
                yield f"    {key}: {_flow(value)}"


def _known(values: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in values.items() if value is not None}
