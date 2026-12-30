"""Values to try and orders of categories, suggested by a model that knows the dataset's facts."""

import json
from collections.abc import Iterator, Mapping
from typing import Any

import pandas as pd
from pydantic import Field, TypeAdapter, ValidationError

from ageml.assistance.facts import describe
from ageml.components import canonical_value, catalog, component
from ageml.domain import Choices, ColumnRoles, DataProfile, Domain, Range, Record
from ageml.llm import LLM, Ask, Completion, LLMFailure, LLMRequest, prompted
from ageml.resources import FILE_ORDERS_PROMPT, FILE_RANGES_PROMPT
from ageml.specification import (
    ANY,
    BoundSpecification,
    Decision,
    DomainSpec,
    applicable,
    as_text,
    as_tuples,
    is_numeric,
    taken,
)

RANGES_ID, ORDERS_ID = "ranges@1", "orders@1"
MIN_CONFIDENCE = 0.7
MAX_LEVELS = 20
DOMAIN: TypeAdapter[Domain] = TypeAdapter(DomainSpec)


class Ordered(Record):
    column: str
    reason: str
    confidence: float = Field(ge=0, le=1)
    levels: tuple[str, ...]


class Orders(Record):
    orders: tuple[Ordered, ...]


def _skipped(what: str, failure: LLMFailure) -> Decision:
    return Decision(path=what, answer="as they were", reason=f"no advice: {failure.message}")


def _answer[T: Record](model: type[T], request: LLMRequest, ask: Ask) -> T | LLMFailure:
    reply = ask(request)
    if not isinstance(reply, Completion):
        return reply
    try:
        return model.model_validate_json(reply.text)
    except ValidationError as error:
        return LLMFailure(kind="invalid-response", message=str(error)[:2000])


def order(
    spec: BoundSpecification, data: pd.DataFrame, development: pd.DataFrame, llm: LLM, ask: Ask
) -> BoundSpecification:
    """Rank the levels of public categories that have an order, such as low, medium and high.

    The model sees the levels of the development rows. An order that lacks a level which only
    other rows have is not used.
    """
    asserted = {i.path for i in spec.inferred if i.source == "user"}
    guessed = {i.path for i in spec.inferred} - asserted
    levels = {
        name: found
        for name in spec.columns.categorical
        if name in spec.public
        and not is_numeric(data[name])
        and f"columns.{name}" in guessed
        and 2 < len(found := sorted(as_text(development[name].dropna()).unique())) <= MAX_LEVELS
    }
    if not levels or "numeric" not in taken(spec):
        return spec
    request = prompted(
        FILE_ORDERS_PROMPT,
        prompt=ORDERS_ID,
        purpose="orders",
        subject=spec.fingerprint,
        llm=llm,
        schema=Orders.model_json_schema(),
        levels=json.dumps(levels, indent=1, ensure_ascii=False),
    )
    if isinstance(answer := _answer(Orders, request, ask), LLMFailure):
        return _noted(spec, [_skipped("orders", answer)])
    known = {i.path: i for i in spec.inferred}
    orders = dict(spec.columns.ordinal)
    for item in answer.orders:
        if item.column not in levels or item.confidence < MIN_CONFIDENCE:
            continue
        everywhere = as_text(data[item.column].dropna()).unique()
        if sorted(item.levels) != sorted(everywhere):
            continue
        orders[item.column] = item.levels
        path = f"columns.{item.column}"
        known[path] = Decision(
            path=path,
            answer="ordinal",
            reason=f"{' < '.join(item.levels)}: {item.reason}",
            source="model",
            alternative="categorical",
        )
    kept = tuple(name for name in spec.columns.categorical if name not in orders)
    roles = {**dict(spec.columns), "categorical": kept, "ordinal": orders}
    columns = ColumnRoles.model_validate(roles)
    return spec.model_copy(update={"columns": columns, "inferred": tuple(known.values())})


def _noted(spec: BoundSpecification, decisions: list[Decision]) -> BoundSpecification:
    return spec.model_copy(update={"inferred": (*spec.inferred, *decisions)})


def tune(spec: BoundSpecification, facts: DataProfile, llm: LLM, ask: Ask) -> BoundSpecification:
    """Replace the values of parameters declared `auto`; those of others are the user's."""
    reduced, _ = applicable(spec)
    open_ = {
        (name, use): _parameters(use, declared)
        for name, step in reduced.steps.items()
        for use, declared in step.automatic.items()
        if use in step.candidates
    }
    if not (open_ := {key: names for key, names in open_.items() if names}):
        return spec
    # A candidate means the same in every step, unless only some of them leave it to the model.
    asked = {use: names for (_, use), names in open_.items()}
    grid = spec.search.strategy == "grid"
    # An interval stays one: a few values from it would only make the search poorer.
    intervals = {
        (use, name)
        for use in asked
        for name, domain in _current(reduced, use).items()
        if isinstance(domain, Range) and not grid
    }
    request = prompted(
        FILE_RANGES_PROMPT,
        prompt=RANGES_ID,
        purpose="ranges",
        subject=spec.fingerprint,
        llm=llm,
        schema=_schema(asked, intervals, grid=grid),
        facts=describe(spec, facts),
        metric=spec.evaluation.metric,
        trials=spec.budget.trials,
        seconds=spec.execution.max_fit_time,
        grid=grid,
        candidates="\n".join(
            _listed(use, names, _current(reduced, use)) for use, names in asked.items()
        ),
    )
    if not isinstance(reply := ask(request), Completion):
        return _noted(spec, [_skipped("ranges", reply)])
    answers = json.loads(reply.text)
    steps, decisions = dict(spec.steps), []
    for (name, use), names in open_.items():
        answer = answers.get(use)
        if not isinstance(answer, Mapping):
            continue
        found, refused = {}, []
        for parameter, raw in answer.items():
            if parameter not in names:
                continue
            try:
                domain = _domain(use, parameter, raw)
                if isinstance(domain, Range) and grid:
                    raise ValueError("a grid needs a list")
                if isinstance(domain, Choices) and (use, parameter) in intervals:
                    raise ValueError("an interval is expected")
                found[parameter] = domain
            except ValueError:
                refused.append(parameter)
        step = steps[name]
        merged = {**step.candidates[use], **found}
        candidates = {**step.candidates, use: merged}
        steps[name] = step.model_copy(update={"candidates": candidates})
        if found:
            shown = "; ".join(f"{p}: {_text(d)}" for p, d in found.items())
            reason = str(answer.get("reason") or "no reason given")
            if refused:
                reason += f"; not usable for {', '.join(refused)}"
            decisions.append(
                Decision(path=f"ranges.{use}", answer=shown, reason=reason, source="model")
            )
    return _noted(spec.model_copy(update={"steps": steps}), decisions)


def _parameters(use: str, declared: tuple[str, ...]) -> list[str]:
    known = component(use).parameters
    return [*known] if ANY in declared else [name for name in declared if name in known]


def _current(spec: BoundSpecification, use: str) -> Mapping[str, Domain]:
    return next(step.candidates[use] for step in spec.steps.values() if use in step.candidates)


def _listed(use: str, names: list[str], current: Mapping[str, Domain]) -> str:
    rows = [f"{use}:"]
    for name, accepted, default in catalog.parameters(use):
        if name in names:
            usual = f"; usually {_text(current[name])}" if name in current else ""
            rows.append(f"  {name}: {accepted}; default {default}{usual}")
    return "\n".join(rows)


def _text(domain: Domain) -> str:
    if isinstance(domain, Choices):
        return json.dumps(domain.values)
    return f"{domain.low:g} to {domain.high:g}{' (logarithmic)' if domain.log else ''}"


def _domain(use: str, parameter: str, raw: Any) -> Domain:
    """Read values in the parameter's own type; whole numbers often come back as 10.0."""

    def native(value: Any) -> Any:
        try:
            return canonical_value(use, parameter, value)
        except ValueError:
            if isinstance(value, float) and value.is_integer():
                return canonical_value(use, parameter, int(value))
            raise

    domain = DOMAIN.validate_python(as_tuples(raw))
    if isinstance(domain, Range):
        return Range(low=native(domain.low), high=native(domain.high), log=domain.log)
    return Choices(values=tuple(dict.fromkeys(native(value) for value in domain.values)))


def _schema(
    asked: Mapping[str, list[str]], intervals: set[tuple[str, str]], *, grid: bool
) -> dict[str, Any]:
    number = {"type": "number"}
    interval = {
        "type": "object",
        "properties": {"low": number, "high": number, "log": {"type": "boolean"}},
        "required": ["low", "high", "log"],
    }

    def forms(use: str, name: str) -> Iterator[dict[str, Any]]:
        kind = TypeAdapter(component(use).parameters[name]).json_schema()
        definitions = kind.pop("$defs", None)
        # A type that refers to others is too much for some providers; checked on arrival anyway.
        if (use, name) not in intervals:
            yield {"type": "array", "items": {} if definitions else kind, "minItems": 1}
        if not grid and any(word in json.dumps(kind) for word in ('"integer"', '"number"')):
            yield interval

    def candidate(use: str, names: list[str]) -> dict[str, Any]:
        properties = {"reason": {"type": "string"}} | {
            name: {"anyOf": [*forms(use, name)]} for name in names
        }
        return {"type": "object", "properties": properties, "required": ["reason"]}

    properties = {use: candidate(use, names) for use, names in asked.items()}
    return {"type": "object", "properties": properties, "required": [*properties]}
