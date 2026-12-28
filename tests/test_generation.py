"""S7 acceptance: LLM-written factories are verified, recorded, bounded and isolated."""

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from builders import example_plan, make_specification
from scripted import LLM_SETTINGS, ScriptedBroker

from ageml import api
from ageml.backends import LocalBackend, Outcome
from ageml.compilation import render
from ageml.generation import describe
from ageml.llm import LLMFailure, LLMRequest
from ageml.runtime import Event
from ageml.specification import Specification, SpecificationError

BROKEN = "import os\n"


class PretendContainer(LocalBackend):
    """Stands in for isolation, because these scripted sources are the reviewed template's."""

    image = "pretend"


def make_generating(**sections: Any) -> Specification:
    settings = {"generation": {"source": "llm"}, "llm": LLM_SETTINGS, **sections}
    return make_specification({"alpha": [0.1, 1.0]}, **settings)


def two_plans(**sections: Any) -> Specification:
    imputer = {"id": "imputer", "candidates": [{"use": "simple_imputer@1"}]}
    models = ("logistic_regression@1", "random_forest_classifier@1")
    model = {"id": "model", "candidates": [{"use": use} for use in models]}
    return make_generating(pipeline=[imputer, model], **sections)


def sources(data: pd.DataFrame, spec: Specification) -> dict[str, str]:
    plans = [item.plan for item in api.plan(data, spec).plans]
    return {plan.fingerprint: render(plan)[0] for plan in plans}


def run(
    data: pd.DataFrame, spec: Specification, runs_dir: Path, broker: ScriptedBroker, **options: Any
) -> api.RunReport:
    options.setdefault("backend", PretendContainer())
    return api.run(data, spec, runs_dir=runs_dir, broker=broker, **options)


def correct(data: pd.DataFrame, spec: Specification) -> Callable[[LLMRequest], Any]:
    written = sources(data, spec)
    return lambda request: {"source": written[request.subject]}


def test_generated_source_runs_like_the_template(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    spec = make_generating()
    broker = ScriptedBroker(correct(numeric_frame, spec))
    report = run(numeric_frame, spec, tmp_path / "llm", broker)
    template = api.run(
        numeric_frame, make_specification({"alpha": [0.1, 1.0]}), runs_dir=tmp_path / "template"
    )
    assert [c.score for c in report.configurations] == [c.score for c in template.configurations]
    assert report.final_evaluation is not None and report.final_evaluation.status == "complete"
    (request,) = broker.requests  # one source serves every configuration of its plan
    (exchange,) = report.exchanges
    revision = report.configurations[0].revision
    assert (revision.origin, revision.parent) == ("llm", None)
    assert revision.request == exchange.request.fingerprint == request.fingerprint
    assert revision.generator == request.prompt and len(request.prompt_digest) == 64
    assert request.llm.model == "scripted"
    assert api.load_run(report.directory) == report


def test_rejected_source_is_repaired_as_a_child_revision(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    spec = make_generating()
    answer = correct(numeric_frame, spec)
    broker = ScriptedBroker(
        lambda request: {"source": BROKEN} if request.purpose == "generation" else answer(request)
    )
    report = run(numeric_frame, spec, tmp_path, broker)
    first, second = broker.requests
    assert second.purpose == "repair"
    assert BROKEN in second.text and "os is not an approved import" in second.text
    assert BROKEN not in first.text
    (generation,) = report.generations
    rejected, accepted = generation.revisions
    assert not rejected.verification.admitted and accepted.verification.admitted
    assert accepted.revision.parent == rejected.revision.fingerprint
    assert rejected.source == BROKEN
    assert {c.revision.fingerprint for c in report.configurations} == {
        accepted.revision.fingerprint
    }


def test_repairs_are_bounded_and_rejected_source_never_runs(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    class Unused(PretendContainer):
        def execute(self, workspace: Path, seconds: float, cancel: threading.Event) -> Outcome:
            raise AssertionError("rejected source was executed")

    broker = ScriptedBroker(lambda _: {"source": BROKEN})
    spec = make_generating(generation={"source": "llm", "repairs": 1})
    report = run(numeric_frame, spec, tmp_path, broker, backend=Unused())
    assert len(broker.requests) == 2
    assert report.state == "complete" and not report.configurations
    (generation,) = report.generations
    assert generation.failure is None
    assert [r.verification.admitted for r in generation.revisions] == [False, False]
    # The outcome is final: resuming asks nothing again.
    api.resume(report.directory, backend=Unused(), broker=broker)
    assert len(broker.requests) == 2


def test_one_failed_plan_does_not_stop_the_others(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    spec = two_plans()
    written = sources(numeric_frame, spec)
    lost = min(written)
    refusal = LLMFailure(kind="rejected", message="no")
    broker = ScriptedBroker(
        lambda r: refusal if r.subject == lost else {"source": written[r.subject]}
    )
    report = run(numeric_frame, spec, tmp_path, broker)
    assert {c.plan.fingerprint for c in report.configurations} == set(written) - {lost}
    failures = {g.plan: g.failure for g in report.generations}
    assert failures.pop(lost) == refusal and set(failures.values()) == {None}
    assert report.final_evaluation is not None


def test_answers_without_source_are_failures(numeric_frame: pd.DataFrame, tmp_path: Path) -> None:
    broker = ScriptedBroker(lambda _: {"code": "x"}, max_attempts=1)
    spec = make_generating(llm={**LLM_SETTINGS, "max_attempts": 1})
    report = run(numeric_frame, spec, tmp_path, broker)
    (generation,) = report.generations
    assert generation.failure is not None and generation.failure.kind == "invalid-response"


def test_the_request_budget_bounds_the_whole_run(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    spec = two_plans(budget={"llm_requests": 1})
    broker = ScriptedBroker(correct(numeric_frame, spec))
    report = run(numeric_frame, spec, tmp_path, broker)
    assert len(broker.requests) == 1
    assert len(report.configurations) == 1
    kinds = [g.failure.kind for g in report.generations if g.failure]
    assert kinds == ["budget-exhausted"]


def test_failed_generation_releases_its_trial_reservation(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    spec = two_plans(budget={"trials": 1})
    written = sources(numeric_frame, spec)
    first = api.plan(numeric_frame, spec).plans[0].plan.fingerprint
    broker = ScriptedBroker(
        lambda r: {"source": BROKEN if r.subject == first else written[r.subject]}
    )
    report = run(numeric_frame, spec, tmp_path, broker)
    assert [c.status for c in report.configurations] == ["complete"]


def test_requests_carry_no_data(numeric_frame: pd.DataFrame, tmp_path: Path) -> None:
    spec = make_generating()
    broker = ScriptedBroker(correct(numeric_frame, spec))
    run(numeric_frame, spec, tmp_path, broker)
    text = broker.requests[0].canonical_payload()
    assert "signal" not in text and "noise" not in text  # generation needs no column names
    for value in numeric_frame["signal"]:
        assert str(value)[:8] not in text


def test_fits_continue_while_generation_waits(numeric_frame: pd.DataFrame, tmp_path: Path) -> None:
    spec = two_plans(execution={"workers": 2})
    answer = correct(numeric_frame, spec)
    fitted = threading.Event()

    def script(request: LLMRequest) -> Any:
        if len(broker.requests) == 2:
            assert fitted.wait(30), "no fit finished while the second request was in flight"
        return answer(request)

    def observe(event: Event) -> None:
        if event.kind == "attempt-succeeded":
            fitted.set()

    broker = ScriptedBroker(script)
    report = run(numeric_frame, spec, tmp_path, broker, observer=observe)
    assert [c.status for c in report.configurations] == ["complete", "complete"]


def test_cancelled_generation_is_resumed(numeric_frame: pd.DataFrame, tmp_path: Path) -> None:
    spec = make_generating()
    answer = correct(numeric_frame, spec)
    cancel, release = threading.Event(), threading.Event()

    def stuck(request: LLMRequest) -> Any:
        cancel.set()
        release.wait(30)
        return answer(request)

    started = time.monotonic()
    report = run(numeric_frame, spec, tmp_path, ScriptedBroker(stuck), cancel=cancel)
    release.set()
    assert time.monotonic() - started < 10
    assert report.state == "interrupted" and not report.generations
    assert [e.failure.kind for e in report.exchanges if e.failure] == ["cancelled"]
    resumed = api.resume(
        report.directory, backend=PretendContainer(), broker=ScriptedBroker(answer)
    )
    assert resumed.final_evaluation is not None and len(resumed.exchanges) == 2


def test_the_time_budget_ends_a_waiting_generation(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    release = threading.Event()
    spec = make_generating(budget={"run_seconds": 0.5})
    broker = ScriptedBroker(lambda _: release.wait(30))
    report = run(numeric_frame, spec, tmp_path, broker)
    release.set()
    assert report.state == "budget-exhausted" and not report.generations


def test_llm_source_needs_isolation(numeric_frame: pd.DataFrame, tmp_path: Path) -> None:
    broker = ScriptedBroker(lambda _: {"source": BROKEN})
    for backend in (None, LocalBackend()):
        with pytest.raises(ValueError, match="container"):
            run(numeric_frame, make_generating(), tmp_path, broker, backend=backend)
    assert not broker.requests and not list(tmp_path.iterdir())


def test_generation_needs_provider_settings() -> None:
    with pytest.raises(SpecificationError, match="llm"):
        make_specification(generation={"source": "llm"})


def test_a_broker_must_match_the_specification(numeric_frame: pd.DataFrame, tmp_path: Path) -> None:
    broker = ScriptedBroker(lambda _: {"source": BROKEN}, model="another")
    with pytest.raises(ValueError, match="other LLM settings"):
        run(numeric_frame, make_generating(), tmp_path, broker)
    assert not list(tmp_path.iterdir())


def test_the_prompt_describes_nested_plans() -> None:
    plan = example_plan()
    outline = json.loads(describe(plan))
    assert [step["id"] for step in outline] == [node.node_id for node in plan.nodes]
    assert outline[0]["routes"][0]["columns"] == "numeric"
