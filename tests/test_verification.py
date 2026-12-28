"""S6 acceptance: every executed source matches its plan, statically and once constructed."""

import threading
from pathlib import Path

import pandas as pd
import pytest
from builders import make_specification

from ageml import api
from ageml.backends import Failure, LocalBackend, Outcome
from ageml.compilation import build_plan, render
from ageml.domain import PipelinePlan
from ageml.resources import DIR_EXAMPLES
from ageml.specification import load_specification
from ageml.verification import verify
from ageml.worker import Job


def example_plan() -> PipelinePlan:
    spec = load_specification(DIR_EXAMPLES / "mixed-classification.yaml")
    steps = [
        step
        for stage in spec.pipeline
        for step in ([s for r in stage.routes for s in r.steps] or [stage])
    ]
    return build_plan(spec, {step.id: step.candidates[0].use for step in steps})


PLAN = example_plan()
SOURCE = render(PLAN)[0]


def outcomes(source: str) -> dict[str, str]:
    report = verify(source, PLAN)
    assert report.admitted == all(p.outcome == "pass" for p in report.properties)
    return {item.name: item.outcome for item in report.properties}


def test_reviewed_template_passes_every_property() -> None:
    assert set(outcomes(SOURCE).values()) == {"pass"}


def test_equivalent_formatting_and_local_names_pass() -> None:
    edited = SOURCE.replace("    return Pipeline(", "    pipeline = Pipeline(")
    assert set(outcomes(edited + "    return pipeline\n").values()) == {"pass"}


MODEL = "LogisticRegression(**context.arguments('estimator'))"
IMPUTER = "('numeric_imputer', SimpleImputer(**context.arguments('numeric_imputer'))),"
SCALER = "('scaler', MinMaxScaler(**context.arguments('scaler'))),"


@pytest.mark.parametrize(
    ("old", "new", "name", "outcome"),
    [
        ("def build_pipeline(", "def build_pipeline(:", "syntax", "fail"),
        ("def build_pipeline(", "def make(", "signature", "fail"),
        ("(context: BuildContext)", "(context: BuildContext, extra: int = 0)", "signature", "fail"),
        ("def build_pipeline(", "@staticmethod\ndef build_pipeline(", "signature", "fail"),
        ("from sklearn.pipeline", "import os\nfrom sklearn.pipeline", "imports", "fail"),
        ("import MinMaxScaler", "import StandardScaler as MinMaxScaler", "structure", "fail"),
        ("def build_pipeline(", "print('hi')\n\n\ndef build_pipeline(", "structure", "unknown"),
        (f"{IMPUTER}", f"{SCALER}", "structure", "fail"),
        (SCALER, "", "structure", "fail"),
        (SCALER, SCALER + SCALER.replace("'scaler', ", "'extra', "), "structure", "fail"),
        ("'scaler', MinMaxScaler", "'renamed', MinMaxScaler", "structure", "fail"),
        ("context.columns('numeric')", "context.columns('categorical')", "structure", "fail"),
        ("context.columns('numeric')", "['x']", "structure", "unknown"),
        (MODEL, "LogisticRegression(alpha=1.0, max_iter=500)", "bindings", "fail"),
        (MODEL, MODEL.replace("'estimator'", "'scaler'"), "bindings", "fail"),
        (MODEL, MODEL.replace("(**", "(tol=0.5, **"), "bindings", "fail"),
        ("handle_unknown='ignore'", "handle_unknown='error'", "bindings", "fail"),
        ("sparse_output=False, ", "", "bindings", "fail"),
        (MODEL, f"({MODEL} if True else None)", "structure", "unknown"),
        (MODEL, f"(lambda: {MODEL})()", "structure", "unknown"),
        (MODEL, f"[{MODEL} for _ in '1'][0]", "structure", "unknown"),
        (MODEL, "getattr(context, 'arguments')", "structure", "unknown"),
    ],
)
def test_counterexamples_are_not_admitted(old: str, new: str, name: str, outcome: str) -> None:
    assert old in SOURCE
    assert outcomes(SOURCE.replace(old, new, 1))[name] == outcome


def test_oversized_source_is_rejected_without_interpretation() -> None:
    nested = "(" * 150 + "1" + ")" * 150
    assert not verify(f"x = {nested}\n" + SOURCE, PLAN).admitted
    assert not verify(SOURCE + "# padding\n" * 50_000, PLAN).admitted


def test_report_identity_covers_source_and_plan() -> None:
    report = verify(SOURCE, PLAN)
    assert report.fingerprint == verify(SOURCE, PLAN).fingerprint
    assert report.fingerprint != verify(SOURCE + "\n", PLAN).fingerprint
    other = PLAN.model_copy(update={"domains": PLAN.domains[:-1]})
    assert report.fingerprint != verify(SOURCE, other).fingerprint


def test_each_revision_is_verified_once_and_reported(
    numeric_frame: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def counting(source: str, plan: PipelinePlan) -> object:
        calls.append(source)
        return verify(source, plan)

    monkeypatch.setattr("ageml.runtime.verify", counting)
    spec = make_specification({"alpha": [0.1, 1.0, 10.0]}, seeds=[0, 1])
    report = api.run(numeric_frame, spec, runs_dir=tmp_path, finalize=False)
    assert len(calls) == 1
    assert [c.verification.admitted for c in report.configurations] == [True] * 3
    observed = [
        a.result.observed
        for c in report.configurations
        for t in c.trials
        for a in t.attempts
        if a.result
    ]
    expected = [t.spec.bindings + t.spec.seeds for c in report.configurations for t in c.trials]
    assert observed == expected


HARD_CODED = """
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def build_pipeline(context):
    return Pipeline([("imputer", SimpleImputer()), ("model", LogisticRegression(alpha=7.0))])
"""


def test_constructed_bindings_are_checked_before_fitting(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    """Defence in depth: a factory that ignores its parameters cannot produce a result."""

    class Substituting(LocalBackend):
        def execute(self, workspace: Path, seconds: float, cancel: threading.Event) -> Outcome:
            file = workspace / "job.json"
            job = Job.model_validate_json(file.read_text(encoding="utf-8"))
            changed = job.model_copy(update={"source": HARD_CODED})
            file.write_text(changed.canonical_payload(), encoding="utf-8")
            return super().execute(workspace, seconds, cancel)

    spec = make_specification({"alpha": [0.5]})
    report = api.run(numeric_frame, spec, runs_dir=tmp_path, backend=Substituting())
    (attempt,) = report.configurations[0].trials[0].attempts
    assert isinstance(attempt.failure, Failure)
    assert attempt.failure.kind == "code-defect"
    assert "alpha" in attempt.failure.message


def test_an_import_cannot_replace_the_verified_factory() -> None:
    source = SOURCE + "\n\nfrom sklearn.pipeline import Pipeline as build_pipeline\n"
    assert outcomes(source)["signature"] == "fail"
