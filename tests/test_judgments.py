"""S7 acceptance: LLM judgments are evidence, and an uncertain one never admits a plan."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from builders import make_specification
from scripted import LLM_SETTINGS, ScriptedBroker

from ageml import api
from ageml.llm import LLMFailure
from ageml.planning import PlanningReport
from ageml.specification import Specification

FOREST, LINEAR = "random_forest_classifier@1", "logistic_regression@1"


def make_ruled(when: dict[str, Any] | None = None, **sections: Any) -> Specification:
    condition = {"semantic": "the columns are pixel intensities", **(when or {})}
    rule = {"id": "images", "when": condition, "forbid": [{"step": "model", "use": [FOREST]}]}
    pipeline = [
        {"id": "imputer", "candidates": [{"use": "simple_imputer@1"}]},
        {"id": "model", "candidates": [{"use": LINEAR}, {"use": FOREST}]},
    ]
    settings = {"llm": LLM_SETTINGS, "constraints": [rule], "pipeline": pipeline, **sections}
    return make_specification(**settings)


def verdict(name: str, confidence: float = 0.9) -> dict[str, Any]:
    return {"verdict": name, "confidence": confidence, "evidence": "column names"}


def models(report: PlanningReport) -> set[str | None]:
    return {p.selection[-1].candidate_id for p in report.plans}


@pytest.mark.parametrize(
    ("answer", "forest", "resolved"),
    [
        (verdict("does-not-apply"), True, "does-not-apply"),
        (verdict("applies"), False, "applies"),
        (verdict("unknown"), False, "unknown"),
        (verdict("does-not-apply", 0.5), False, "unknown"),
        (verdict("does-not-apply", 7), False, "unknown"),
        ({"verdict": "does-not-apply"}, False, "unknown"),
        ({"verdict": "sure", "confidence": 1, "evidence": ""}, False, "unknown"),
        (LLMFailure(kind="rejected", message="no"), False, "unknown"),
    ],
)
def test_only_a_confident_judgment_can_relax_a_rule(
    answer: Any, forest: bool, resolved: str, numeric_frame: pd.DataFrame
) -> None:
    broker = ScriptedBroker(lambda _: answer)
    report = api.plan(numeric_frame, make_ruled(), broker=broker)
    assert models(report) == ({LINEAR, FOREST} if forest else {LINEAR})
    (judgment,) = report.judgments
    assert (judgment.rule_id, judgment.resolution) == ("images", resolved)
    assert judgment.request == broker.requests[0].fingerprint
    assert report.unresolved_rules == (("images",) if resolved == "unknown" else ())
    assert (judgment.failure is not None) == (
        resolved == "unknown" and answer not in (verdict("unknown"), verdict("does-not-apply", 0.5))
    )


def test_requests_describe_the_development_data_without_its_values(
    numeric_frame: pd.DataFrame,
) -> None:
    data = numeric_frame.assign(private=[f"secret-{i}" for i in range(80)])
    data.loc[0, "signal"] = 123456.789
    columns = {"target": "target", "numeric": ["signal", "noise"], "ignored": ["private"]}
    broker = ScriptedBroker(lambda _: verdict("applies"))
    api.plan(data, make_ruled(columns=columns), broker=broker)
    (request,) = broker.requests
    assert request.purpose == "judgment" and request.subject == "images"
    assert "pixel intensities" in request.text and "signal" in request.text
    assert '"rows": 64' in request.text  # the 16 test rows are not described
    for hidden in ("private", "secret", "123456"):
        assert hidden not in request.canonical_payload()


def test_rules_that_data_already_settles_are_not_asked(numeric_frame: pd.DataFrame) -> None:
    broker = ScriptedBroker(lambda _: verdict("applies"))
    spec = make_ruled({"data": {"rows": {"min": 1000}}})
    report = api.plan(numeric_frame, spec, broker=broker)
    assert not broker.requests and not report.judgments
    assert models(report) == {LINEAR, FOREST}


def test_without_a_provider_the_condition_stays_unknown(numeric_frame: pd.DataFrame) -> None:
    report = api.plan(numeric_frame, make_ruled(llm=None))
    assert models(report) == {LINEAR} and report.unresolved_rules == ("images",)


def test_a_run_keeps_its_judgments_and_their_exchanges(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    broker = ScriptedBroker(lambda _: verdict("does-not-apply"))
    spec = make_ruled(budget={"llm_requests": 1})
    report = api.run(numeric_frame, spec, runs_dir=tmp_path, broker=broker, finalize=False)
    (exchange,) = report.exchanges
    assert report.planning is not None
    (judgment,) = report.planning.judgments
    assert judgment.request == exchange.request.fingerprint
    assert report.specification == spec  # the user's rule is kept as written
    resumed = api.resume(report.directory, broker=broker)
    assert resumed.final_evaluation is not None and len(broker.requests) == 1


def test_judgments_share_the_request_budget(numeric_frame: pd.DataFrame) -> None:
    spec = make_ruled(budget={"llm_requests": 1})
    second = spec.constraints[0].model_copy(update={"id": "again"})
    spec = spec.model_copy(update={"constraints": (*spec.constraints, second)})
    broker = ScriptedBroker(lambda _: verdict("does-not-apply"))
    report = api.plan(numeric_frame, spec, broker=broker)
    assert [j.resolution for j in report.judgments] == ["does-not-apply", "unknown"]
    assert models(report) == {LINEAR}


def test_soft_rules_can_be_judged_too(numeric_frame: pd.DataFrame) -> None:
    spec = make_ruled()
    soft = spec.constraints[0].model_copy(update={"soft": True})
    spec = spec.model_copy(update={"constraints": (soft,)})
    report = api.plan(numeric_frame, spec, broker=ScriptedBroker(lambda _: verdict("applies")))
    assert [p.outcomes[0].outcome for p in report.plans] == ["satisfied", "violated"]
    assert np.all([len(p.outcomes) == 1 for p in report.plans])
