"""What a language model contributes before planning, and what it may see to do so."""

import json
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scripted import LLM_SETTINGS, ScriptedBroker

from ageml import api
from ageml.components import RANGES
from ageml.domain import Choices, Range
from ageml.llm import LLM, LLMFailure, LLMRequest
from ageml.llm.providers import unreachable
from ageml.planning import PlanningReport
from ageml.specification import (
    BoundSpecification,
    Inputs,
    Specification,
    SpecificationError,
    dump_inputs,
    dump_specification,
    load_inputs,
    load_specification,
)

ROWS = 200
FOREST = "random_forest_classifier@1"
SETTINGS = {f"llm.{name}": value for name, value in LLM_SETTINGS.items()} | {
    "budget.trials": 4,
    "evaluation.folds": 1,
}


def table() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    code = rng.integers(1, 9, ROWS)
    return pd.DataFrame(
        {
            "income": np.exp(rng.normal(10, 1, ROWS)).round(2),
            "postcode": code + 40120,
            "size": rng.choice(["small", "medium", "large"], ROWS),
            "contact": [f"p{i}@example.org" for i in range(ROWS)],
            "diagnosis": rng.choice(["flu", "asthma"], ROWS),
            "refund": rng.uniform(0, 1, ROWS),
            "left": rng.choice(["yes", "no"], ROWS),
        }
    )


COLUMNS = {
    "privacy": {
        "income": "public",
        "postcode": "public",
        "size": "public",
        "contact": "public",  # a mistake that its values reveal
        "diagnosis": "private",
        "refund": "doubtful",
        "left": "public",
    },
    "columns": [
        {"label": "postcode", "kind": "categorical", "reason": "places", "confidence": 0.95},
        {"label": "refund", "kind": "ignored", "reason": "paid after leaving", "confidence": 0.9},
    ],
}
ORDERS = {
    "orders": [
        {
            "column": "size",
            "levels": ["small", "medium", "large"],
            "reason": "sizes",
            "confidence": 1,
        }
    ]
}


class Script:
    """Answers by purpose; without one, the provider refuses."""

    def __init__(self, **answers: Any) -> None:
        self.answers = {"columns": COLUMNS, "orders": ORDERS, **answers}

    def __call__(self, request: LLMRequest) -> Any:
        refusal = LLMFailure(kind="rejected", message="not scripted")
        return self.answers.get(request.purpose, refusal)


def make_broker(**answers: Any) -> ScriptedBroker:
    return ScriptedBroker(Script(**answers))


def default(**overrides: Any) -> Specification:
    return load_specification(
        overrides=SETTINGS | {name.replace("__", "."): value for name, value in overrides.items()}
    )


def reasons(bound: BoundSpecification) -> Mapping[str, tuple[str, str]]:
    return {item.path: (item.answer, item.source) for item in bound.inferred}


TARGET = Inputs(target="left")


def test_a_first_look_sees_names_and_counts_but_no_value() -> None:
    broker = make_broker()
    bound = api.inspect(table(), default(), TARGET, broker=broker)
    (request,) = broker.requests
    assert request.purpose == "columns" and "postcode" in request.text
    answer = json.loads(request.response_schema)["properties"]["columns"]["items"]["properties"]
    assert {"numeric", "categorical", "ignored"} <= {*answer["kind"]["enum"]}  # or to agree
    for value in ("example.org", "asthma", "medium", "40121"):
        assert value not in request.canonical_payload()
    assert [exchange.request for exchange in bound.exchanges] == [request]


def test_a_sure_model_settles_kinds_but_never_drops_a_column_by_itself() -> None:
    bound = api.inspect(table(), default(), TARGET, broker=make_broker())
    found = reasons(bound)
    assert found["columns.postcode"] == ("categorical", "model")
    assert found["columns.refund"] == ("numeric", "guess") and "refund" in bound.columns.numeric
    (doubt,) = [item for item in bound.inferred if item.path == "columns.refund"]
    assert doubt.alternative == "ignored" and "paid after leaving" in doubt.reason


def test_an_unsure_model_changes_nothing() -> None:
    unsure = [{**item, "confidence": 0.6} for item in COLUMNS["columns"]]  # type: ignore[dict-item]
    broker = make_broker(columns={**COLUMNS, "columns": unsure})
    found = reasons(api.inspect(table(), default(), TARGET, broker=broker))
    assert found["columns.postcode"] == ("numeric", "guess")
    assert found["columns.refund"] == ("numeric", "rule")


def test_strict_leaves_nothing_to_a_model() -> None:
    with pytest.raises(SpecificationError, match="postcode"):
        api.inspect(table(), default(), TARGET, strict=True, broker=make_broker())


def test_local_checks_and_the_user_overrule_what_a_model_thinks_is_public() -> None:
    asked: list[str] = []

    def decide(questions: Any) -> dict[str, str]:
        asked.extend(q.path for q in questions if q.path.startswith("privacy."))
        return {"privacy.refund": "public"}

    bound = api.inspect(table(), default(), TARGET, broker=make_broker())
    assert bound.public == ("income", "postcode", "size", "left")  # in doubt means private
    bound = api.inspect(table(), default(), TARGET, broker=make_broker(), decide=decide)
    assert asked == ["privacy.refund"] and "refund" in bound.public
    said = Inputs(target="left", public=("diagnosis",), private=("income",))
    bound = api.inspect(table(), default(), said, broker=make_broker())
    assert "diagnosis" in bound.public and "income" not in bound.public
    assert load_inputs(dump_inputs(bound)).public == bound.public


@pytest.mark.parametrize(
    "value", ["+39 051 209 0000", "IT60 X054 2811 1010 0000 0123 456", "10.0.0.17", "a@b.it"]
)
def test_personal_values_are_recognized_locally(value: str) -> None:
    data = table().assign(size=["small", value] * (ROWS // 2))
    bound = api.inspect(data, default(), TARGET, broker=make_broker())
    assert "size" not in bound.public


def test_only_public_columns_of_development_rows_are_described() -> None:
    data = table()
    broker = make_broker()
    bound = api.assist(data, default(), TARGET, broker=broker)
    texts = {request.purpose: request.text for request in broker.requests}
    assert set(texts) == {"columns", "orders", "ranges", "judgment"}
    facts = texts["ranges"]
    assert '"income": "98% from' in facts and '"rows": 160' in facts and "medium 3" in facts
    for hidden in ("flu", "asthma", "example.org"):
        assert not any(hidden in text for text in texts.values())
    assert '"refund": "' not in facts
    never = api.inspect(data, default(assistance__values="never"), TARGET, broker=make_broker())
    assert bound.public and not never.public


def test_an_order_of_categories_is_used_only_if_it_covers_every_level() -> None:
    bound = api.assist(table(), default(), TARGET, broker=make_broker())
    assert dict(bound.columns.ordinal) == {"size": ("small", "medium", "large")}
    assert reasons(bound)["columns.size"] == ("ordinal", "model")
    partial = {"orders": [{**ORDERS["orders"][0], "levels": ["small", "medium"]}]}
    bound = api.assist(table(), default(), TARGET, broker=make_broker(orders=partial))
    assert not bound.columns.ordinal and "size" in bound.columns.categorical


def test_a_model_chooses_the_values_declared_auto_and_only_legal_ones() -> None:
    answer = {
        FOREST: {
            "reason": "few rows",
            "min_samples_leaf": {"low": 1.0, "high": 5, "log": False},
            "n_estimators": [100.0, 300],
            "max_depth": [-3],
            "max_features": {"low": 0.1, "high": 0.9, "log": False},
            "bootstrap": [True],
        },
        "svc@1": {"reason": "as usual"},
        "unknown@1": {"reason": "", "x": [1]},
    }
    bound = api.assist(table(), default(), TARGET, broker=make_broker(ranges=answer))
    forest = bound.steps["classification"].candidates[FOREST]
    assert forest["min_samples_leaf"] == Range(low=1, high=5)
    assert forest["n_estimators"] == Choices(values=(100, 300))
    assert forest["max_depth"] == Choices(values=tuple(RANGES[FOREST]["max_depth"]))
    assert forest["max_features"] == Range(low=0.1, high=0.9)
    assert "bootstrap" not in forest
    (note,) = [item for item in bound.inferred if item.path == f"ranges.{FOREST}"]
    assert "few rows" in note.reason and "max_depth" in note.reason and "1 to 5" in note.answer


def test_values_the_user_wrote_are_not_up_for_discussion() -> None:
    text = """
version: 1
pipeline: [model]
steps:
  model:
    candidates:
      random_forest_classifier: {max_depth: [7], min_samples_leaf: auto}
      logistic_regression: {alpha: [1.0]}
      k_neighbors_classifier:
"""
    spec = load_specification(text, SETTINGS | {"search.strategy": "random"})
    step = spec.steps["model"]
    assert step.automatic == {FOREST: ("min_samples_leaf",)}
    assert set(step.candidates[FOREST]) == {"max_depth", "min_samples_leaf"}
    answer = {FOREST: {"reason": "", "min_samples_leaf": [2], "max_depth": [1]}}  # a list
    broker = make_broker(ranges=answer)
    data = table()[["income", "refund", "left"]]
    bound = api.assist(data, spec, TARGET, broker=broker)
    assert bound.steps["model"].candidates[FOREST] == {
        "max_depth": Choices(values=(7,)),
        "min_samples_leaf": Range(low=1, high=10),  # not narrowed to a list
    }
    (request,) = [r for r in broker.requests if r.purpose == "ranges"]
    assert "logistic" not in request.text and "neighbors" not in request.text


SENTENCES = """
version: 1
pipeline: [scaling, model]
steps:
  scaling: {optional: true, candidates: {standard_scaler: , robust_scaler: }}
  model: {candidates: {logistic_regression: , random_forest_classifier: }}
constraints:
  long-tails: With long tails, linear models need robust scaling.
  images: {describe: Images need forests., soft: true}
"""


def sentences(**answers: Any) -> PlanningReport:
    spec = load_specification(SENTENCES, SETTINGS)
    data = table()[["income", "refund", "left"]]
    return api.plan(data, spec, TARGET, broker=make_broker(**answers))


def said(verdict: str, **meaning: Any) -> dict[str, Any]:
    parts = {"if": {}, "require": {}, "forbid": {}, **meaning}
    return {"verdict": verdict, "confidence": 0.9, "evidence": "skewness", **parts}


def test_a_sentence_becomes_a_rule_for_the_solver() -> None:
    meaning = {
        "if": {"model": ["logistic_regression@1"]},
        "require": {"scaling": ["robust_scaler@1"]},
    }
    answers = {"long-tails": said("applies", **meaning), "images": said("does-not-apply")}
    report = sentences(judgment=answers)
    chosen = {tuple(c.candidate_id for c in p.selection) for p in report.plans}
    assert chosen == {
        ("robust_scaler@1", "logistic_regression@1"),
        *((scaler, FOREST) for scaler in (None, "standard_scaler@1", "robust_scaler@1")),
    }
    assert [j.resolution for j in report.judgments] == ["does-not-apply", "applies"]


@pytest.mark.parametrize(
    "meaning",
    [
        {},
        {"require": {"scaling": ["min_max_scaler@1"]}},
        {"forbid": {"somewhere": ["any"]}},
        {"require": "robust"},
    ],
)
def test_a_sentence_that_was_not_understood_has_no_effect(meaning: dict[str, Any]) -> None:
    report = sentences(judgment={"long-tails": said("applies", **meaning)})
    assert len(report.plans) == 4 or len(report.plans) == 6
    judgment = {j.rule_id: j for j in report.judgments}["long-tails"]
    assert judgment.resolution == "unknown" and judgment.failure is not None
    assert "long-tails" in report.unresolved_rules


def test_a_saved_specification_needs_no_model_any_more() -> None:
    from ageml.assistance import resolve

    spec = load_specification(SENTENCES, SETTINGS)
    data = table()[["income", "refund", "left"]]
    meaning = {"require": {"scaling": ["robust_scaler@1"]}}
    answers = {"long-tails": said("applies", **meaning), "images": said("does-not-apply")}
    bound = api.assist(data, spec, TARGET, broker=make_broker(judgment=answers))
    text = dump_specification(resolve(bound, bound.judgments))
    saved = load_specification(text, {"assistance.mode": "off"})
    assert dict(saved.constraints["long-tails"].require) == {"scaling": ("robust_scaler@1",)}
    assert "images" not in saved.constraints
    plans = {p.plan.fingerprint for p in api.plan(data, saved, TARGET).plans}
    assert plans == {p.plan.fingerprint for p in api.plan(data, bound).plans} and len(plans) == 2


def test_a_run_records_all_exchanges_and_asks_nothing_again(tmp_path: Path) -> None:
    broker = make_broker()
    options: dict[str, Any] = {"runs_dir": tmp_path, "broker": broker}
    report = api.run(table(), default(), TARGET, **options, finalize=False)
    asked = [r.purpose for r in broker.requests]
    assert asked == ["columns", "orders", "ranges", "judgment", "preference"]
    assert [e.request.purpose for e in report.exchanges] == asked
    assert dict(report.request.columns.ordinal)["size"] == ("small", "medium", "large")
    assert report.specification is not None and not report.specification.exchanges
    api.finalize(report.directory, broker=broker)
    assert len(broker.requests) == len(asked)


def test_an_unreachable_model_is_turned_off_with_a_reason(tmp_path: Path) -> None:
    report = api.run(table(), default(), TARGET, runs_dir=tmp_path, finalize=False)
    assert report.best is not None and report.request.llm is None and not report.exchanges
    assert report.specification is not None
    assert reasons(report.specification)["assistance"] == ("off", "rule")
    quiet = api.inspect(table(), default(assistance__mode="off"), TARGET, broker=make_broker())
    assert quiet.llm is None and "assistance" not in reasons(quiet)
    with pytest.raises(ValueError, match="no test uses a model"):
        api.inspect(table(), default(assistance__mode="required"), TARGET)


def test_a_model_that_fails_every_time_costs_only_its_advice(tmp_path: Path) -> None:
    down = LLMFailure(kind="rejected", message="down")
    broker = ScriptedBroker(lambda _: down)
    report = api.run(table(), default(), TARGET, runs_dir=tmp_path, broker=broker, finalize=False)
    assert report.best is not None and report.specification is not None
    assert "down" in {i.path: i for i in report.specification.inferred}["ranges"].reason


def test_columns_that_differ_by_a_number_count_as_one() -> None:
    pixels = {f"pixel{i}": np.linspace(0, 1, ROWS) * i for i in range(1, 400)}
    data = pd.DataFrame(pixels | {"left": ["yes", "no"] * (ROWS // 2)})
    label = "pixel# (399 columns)"
    answer = {"privacy": {label: "public", "left": "public"}, "columns": []}
    broker = make_broker(columns=answer)
    bound = api.inspect(data, default(), TARGET, broker=broker)
    assert len(bound.public) == 400 and len(broker.requests[0].text) < 5000


@pytest.mark.parametrize(
    ("model", "status", "body", "reason"),
    [
        ("here", 200, {"models": [{"name": "here:latest"}]}, None),
        ("gone", 200, {"models": [{"name": "here:latest"}]}, "ollama pull gone"),
        ("here", 500, {}, "cannot be reached"),
        ("here", 200, {"error": 1}, "does not answer like Ollama"),
    ],
)
def test_an_endpoint_is_probed_before_any_request(
    model: str, status: int, body: Any, reason: str | None
) -> None:
    class Tags(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *_: Any) -> None: ...

    with HTTPServer(("127.0.0.1", 0), Tags) as server:
        Thread(target=server.handle_request, daemon=True).start()
        found = unreachable(
            LLM(model=model, base_url=f"http://127.0.0.1:{server.server_port}"), None
        )
    assert found is None if reason is None else reason in str(found)


def test_nothing_listens() -> None:
    found = unreachable(LLM(base_url="http://127.0.0.1:1"), None)
    assert found is not None and "cannot be reached" in found
