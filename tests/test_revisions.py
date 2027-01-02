"""S9 acceptance: people edit pipelines, and only what an edit affects is run again."""

import json
import sqlite3
import threading
from contextlib import closing
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from builders import make_specification
from scoring import ScoringBackend
from scripted import LLM_SETTINGS, ScriptedBroker

from ageml import api
from ageml.__main__ import main
from ageml.api import RunReport
from ageml.domain import Failure, PipelinePlan
from ageml.execution import LocalBackend
from ageml.pipelines import render
from ageml.runs import Event
from ageml.specification import Specification

IMPUTER = {"candidates": {"simple_imputer@1": None}}
LOGISTIC = {"logistic_regression@1": {"alpha": [0.1, 1.0, 100.0]}}
MLP = {"mlp_classifier@1": {"alpha": [0.1, 10.0]}}
Container = partial(ScoringBackend, image="pretend")


def two_plans(**sections: Any) -> Specification:
    steps = {"imputer": IMPUTER, "model": {"candidates": {**LOGISTIC, **MLP}}}
    return make_specification(steps=steps, **sections)


def plan_of(report: RunReport, candidate: str) -> PipelinePlan:
    assert report.planning is not None
    plans = [item.plan for item in report.planning.plans]
    return next(plan for plan in plans if plan.nodes[-1].candidate_id == candidate)


def export(report: RunReport, folder: Path, candidate: str = "logistic_regression@1") -> Path:
    api.export_pipeline(report.directory, folder, plan_of(report, candidate).fingerprint)
    return folder


def comment(folder: Path) -> None:
    file = folder / "pipeline.py"
    file.write_text(file.read_text(encoding="utf-8") + "# reviewed\n", encoding="utf-8")


def add_scaler(folder: Path, *, source: bool = True, plan: bool = True) -> None:
    """Insert a scaler after the imputer, in the source, the plan or both."""
    if source:
        file = folder / "pipeline.py"
        text = file.read_text(encoding="utf-8")
        entry = "('scaler', StandardScaler(**context.arguments('scaler'))),\n        ('model', "
        text = text.replace("('model', ", entry)
        text = text.replace(
            "from sklearn.pipeline",
            "from sklearn.preprocessing import StandardScaler\nfrom sklearn.pipeline",
        )
        file.write_text(text, encoding="utf-8")
    if plan:
        file = folder / "plan.json"
        content = json.loads(file.read_text(encoding="utf-8"))
        node = {"node_id": "scaler", "candidate_id": "standard_scaler@1", "routes": []}
        content["nodes"].insert(1, node)
        file.write_text(json.dumps(content), encoding="utf-8")


def fits_by_run(report: RunReport) -> dict[str | None, int]:
    counts: dict[str | None, int] = {}
    for configuration in report.configurations:
        for trial in configuration.trials:
            for attempt in trial.attempts:
                counts[attempt.run] = counts.get(attempt.run, 0) + 1
    return counts


def scores(report: RunReport) -> dict[str, float | None]:
    return {
        c.plan.fingerprint + repr(c.configuration.bindings): c.score for c in report.configurations
    }


def test_an_edit_is_a_child_revision_and_reruns_only_its_own_trials(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    first = api.run(numeric_frame, two_plans(), runs_dir=tmp_path, backend=Container())
    folder = export(first, tmp_path / "edit")
    comment(folder)
    backend = Container()
    preview = api.preview_revision(first.directory, edit=folder, backend=backend)
    assert (preview.reused, preview.fits, backend.calls) == (2, 3, 0)
    assert {r for work in preview.work for r in work.reasons} == {"the revision changed"}

    second = api.revise(first.directory, edit=folder, backend=backend)
    assert backend.calls == 3 + 2  # the affected fits, the refit and the test
    assert second.run_id != first.run_id and second.state == "complete"
    assert fits_by_run(second) == {first.run_id: 2, None: 3}
    edited = plan_of(first, "logistic_regression@1").fingerprint
    old = {c.revision.fingerprint for c in first.configurations if c.configuration.plan == edited}
    for configuration in second.configurations:
        human = configuration.configuration.plan == edited
        assert configuration.revision.origin == ("human" if human else "template")
        assert configuration.source.endswith("# reviewed\n") is human
        if human:
            assert configuration.revision.parent in old
    (generation,) = second.generations
    assert [r.revision.origin for r in generation.revisions] == ["template", "human"]
    assert scores(second) == scores(first)
    assert second.lineage is not None
    assert (second.lineage.run_id, second.lineage.plan) == (first.run_id, edited)
    assert api.load_run(first.directory) == first  # the original keeps its evidence
    assert api.load_run(second.directory) == second


def test_a_configuration_given_up_stays_so_after_an_edit_of_another(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    steps = {
        "imputer": IMPUTER,
        "model": {"candidates": {"logistic_regression@1": {"alpha": [100.0, 0.001]}, **MLP}},
    }
    spec = make_specification(
        steps=steps,
        evaluation={"metric": "log_loss", "folds": 5},
        search={"batch": 1, "stop_after": 2},
    )
    first = api.run(numeric_frame, spec, runs_dir=tmp_path, backend=Container())
    linear = plan_of(first, "logistic_regression@1").fingerprint
    assert [c.status for c in first.configurations if c.plan.fingerprint == linear] == [
        "complete",
        "stopped",
    ]
    folder = export(first, tmp_path / "edit", "mlp_classifier@1")
    comment(folder)
    preview = api.preview_revision(first.directory, edit=folder, backend=Container())
    assert sorted((work.reused, work.fits) for work in preview.work)[-2:] == [(2, 0), (5, 0)]
    second = api.revise(first.directory, edit=folder, backend=Container())
    assert scores(second) == scores(first)
    assert [c.status for c in second.configurations] == [c.status for c in first.configurations]


def test_changed_structure_needs_a_matching_plan(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    first = api.run(numeric_frame, two_plans(), runs_dir=tmp_path / "runs", backend=Container())
    revise = partial(api.revise, first.directory, backend=Container())
    folder = export(first, tmp_path / "source-only")
    add_scaler(folder, plan=False)
    with pytest.raises(ValueError, match=r"structure: .*scaler"):
        revise(edit=folder)
    folder = export(first, tmp_path / "plan-only")
    add_scaler(folder, source=False)
    with pytest.raises(ValueError, match=r"structure: .*scaler"):
        revise(edit=folder)
    assert len(list((tmp_path / "runs").iterdir())) == 1

    folder = export(first, tmp_path / "both")
    add_scaler(folder)
    backend = Container()
    second = revise(edit=folder, backend=backend)
    revised = plan_of(second, "logistic_regression@1")
    assert [node.node_id for node in revised.nodes] == ["imputer", "scaler", "model"]
    assert second.lineage is not None
    assert second.lineage.revised_plan == revised.fingerprint
    replaced = plan_of(first, "logistic_regression@1").fingerprint
    assert second.lineage.plan == replaced
    assert replaced not in {c.plan.fingerprint for c in second.configurations}
    # The revised plan is searched afresh, and the other one is untouched.
    assert fits_by_run(second) == {first.run_id: 2, None: 3}
    assert second.planning is not None
    (planned,) = [p for p in second.planning.plans if p.plan == revised]
    assert ("scaler", "standard_scaler@1") in {
        (c.step_id, c.candidate_id) for c in planned.selection
    }


def test_a_revised_domain_keeps_reviewed_source(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    first = api.run(numeric_frame, two_plans(), runs_dir=tmp_path, backend=ScoringBackend())
    folder = export(first, tmp_path / "edit")
    file = folder / "plan.json"
    file.write_text(file.read_text(encoding="utf-8").replace("0.1", "50.0"), encoding="utf-8")
    second = api.revise(first.directory, edit=folder, backend=ScoringBackend())
    assert {c.revision.origin for c in second.configurations} == {"template"}
    revised = plan_of(second, "logistic_regression@1").fingerprint
    values = [
        c.configuration.bindings[0].value
        for c in second.configurations
        if c.configuration.plan == revised
    ]
    assert values == [50.0, 1.0, 100.0]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ({"candidate_id": "one_hot_encoder@1"}, "cannot receive"),
        ({"candidate_id": "imaginary@1"}, "unknown candidate"),
        ({"candidate_id": "min_max_scaler@1"}, "violates no-min-max"),
        ({"node_id": "imputer"}, "duplicate"),
    ],
)
def test_revised_plans_obey_the_registry_and_the_rules(
    content: dict[str, str], message: str, numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    scalers = {"standard_scaler@1": None, "min_max_scaler@1": None}
    spec = make_specification(
        steps={
            "imputer": IMPUTER,
            "scaler": {"optional": True, "candidates": scalers},
            "model": {"candidates": LOGISTIC},
        },
        constraints={"no-min-max": {"forbid": {"scaler": "min_max_scaler@1"}}},
    )
    first = api.run(numeric_frame, spec, runs_dir=tmp_path / "runs", backend=Container())
    bare = next(c.plan for c in first.configurations if len(c.plan.nodes) == 2)
    folder = tmp_path / "edit"
    api.export_pipeline(first.directory, folder, bare.fingerprint)
    add_scaler(folder)
    # As it stands, the edit reproduces a plan the run already has.
    with pytest.raises(ValueError, match="already"):
        api.preview_revision(first.directory, edit=folder, backend=Container())
    file = folder / "plan.json"
    plan = json.loads(file.read_text(encoding="utf-8"))
    plan["nodes"][1] |= content
    file.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        api.preview_revision(first.directory, edit=folder, backend=Container())


def test_a_metric_change_rescores_without_fitting(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    first = api.run(numeric_frame, two_plans(), runs_dir=tmp_path, backend=ScoringBackend())
    fresh = api.run(
        numeric_frame,
        two_plans(evaluation={"metric": "f1_macro"}),
        runs_dir=tmp_path,
        backend=ScoringBackend(),
    )
    backend = ScoringBackend()
    second = api.revise(first.directory, metric="f1_macro", backend=backend, finalize=False)
    assert backend.calls == 0
    assert scores(second) == scores(fresh) != scores(first)
    trials = [[t.spec for c in r.configurations for t in c.trials] for r in (second, fresh)]
    assert trials[0] == trials[1]
    assert second.request == fresh.request and second.specification == fresh.specification
    assert fits_by_run(second) == {first.run_id: 5}
    assert api.load_run(first.directory) == first


def test_probabilities_that_were_not_retained_are_computed(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    first = api.run(numeric_frame, two_plans(), runs_dir=tmp_path, backend=ScoringBackend())
    preview = api.preview_revision(first.directory, metric="log_loss")
    assert (preview.reused, preview.fits) == (0, 5)
    assert {r for work in preview.work for r in work.reasons} == {
        "this metric needs class probabilities"
    }
    backend = ScoringBackend()
    second = api.revise(first.directory, metric="log_loss", backend=backend, finalize=False)
    assert backend.calls == 5
    assert all(c.score is not None for c in second.configurations)

    third = api.revise(second.directory, metric="roc_auc", backend=backend, finalize=False)
    assert backend.calls == 5  # probabilities serve every metric
    # Attempts name the run that executed them, not the one they were taken from.
    assert fits_by_run(third) == {second.run_id: 5}


def test_a_new_objective_restarts_adaptive_search_from_rescored_evidence(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    spec = make_specification(
        {"alpha": {"low": 0.001, "high": 1000.0, "log": True}},
        search={"strategy": "tpe", "batch": 2},
        budget={"trials": 20},
        evaluation={"metric": "log_loss"},
    )
    cancel, done = threading.Event(), 0

    def stop(event: Event) -> None:
        nonlocal done
        done += event.kind == "attempt-succeeded"
        if done == 14:
            cancel.set()

    stopped = api.run(
        numeric_frame,
        spec,
        runs_dir=tmp_path,
        backend=ScoringBackend(),
        observer=stop,
        cancel=cancel,
    )
    backend = ScoringBackend()
    # Accuracy grows where loss falls, so only a stale direction or score would agree.
    revised = api.revise(stopped.directory, metric="accuracy", backend=backend, finalize=False)
    assert backend.calls == 20 - 14
    resumed = api.resume(stopped.directory, backend=ScoringBackend(), finalize=False)
    assert revised.proposals[:14] == resumed.proposals[:14] == stopped.proposals[:14]
    assert revised.proposals[14:] != resumed.proposals[14:]


def damage(directory: Path, statement: str) -> None:
    with closing(sqlite3.connect(directory / "state.sqlite")) as connection, connection:
        assert connection.execute(statement).rowcount == 1


@pytest.mark.parametrize(
    ("assignment", "reason"),
    [
        ("result = NULL", "its predictions were not retained"),
        (
            "result = json_set(result, '$.score', 0.1)",
            "its predictions do not reproduce its score",
        ),
        ("result = json_remove(result, '$.predictions[0]')", "its predictions do not reproduce"),
    ],
)
def test_lost_or_altered_predictions_are_recomputed(
    assignment: str, reason: str, numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    first = api.run(numeric_frame, two_plans(), runs_dir=tmp_path, backend=ScoringBackend())
    damage(first.directory, f"UPDATE attempts SET {assignment} WHERE ordinal = 2")
    backend = ScoringBackend()
    preview = api.preview_revision(first.directory, metric="f1_macro")
    assert (preview.reused, preview.fits) == (4, 1)
    (found,) = {r for work in preview.work for r in work.reasons}
    assert found.startswith(reason)
    second = api.revise(first.directory, metric="f1_macro", backend=backend, finalize=False)
    assert backend.calls == 1 and all(c.score is not None for c in second.configurations)


def test_missing_artifacts_are_named(numeric_frame: pd.DataFrame, tmp_path: Path) -> None:
    first = api.run(numeric_frame, two_plans(), runs_dir=tmp_path, backend=ScoringBackend())
    for artifact in (first.directory / "artifacts").iterdir():
        content = artifact.read_bytes()
        if b"build_pipeline" not in content and content != b"model":
            artifact.unlink()  # the retained data
    with pytest.raises(ValueError, match=r"artifact \w+ .* is missing"):
        api.revise(first.directory, metric="f1_macro", backend=ScoringBackend())


def test_another_environment_invalidates_everything(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    first = api.run(numeric_frame, two_plans(), runs_dir=tmp_path, backend=ScoringBackend())
    folder = export(first, tmp_path / "edit")
    comment(folder)
    preview = api.preview_revision(first.directory, edit=folder, backend=Container())
    assert (preview.reused, preview.fits) == (0, 5)
    assert all("the environment changed" in work.reasons for work in preview.work)


def test_edited_source_runs_only_in_a_container(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    runs = tmp_path / "runs"
    first = api.run(numeric_frame, two_plans(), runs_dir=runs, backend=Container())
    folder = export(first, tmp_path / "edit")
    comment(folder)
    for backend in (None, LocalBackend()):
        with pytest.raises(ValueError, match="container"):
            api.revise(first.directory, edit=folder, backend=backend)
    assert len(list(runs.iterdir())) == 1
    second = api.revise(first.directory, edit=folder, backend=Container(), finalize=False)
    with pytest.raises(ValueError, match="environment changed"):
        api.finalize(second.directory)
    with pytest.raises(ValueError, match="container"):
        api.revise(second.directory, metric="f1_macro")


def test_meaningless_or_foreign_edits_are_refused(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    first, other = (
        api.run(numeric_frame, two_plans(), runs_dir=tmp_path / "runs", backend=Container())
        for _ in range(2)
    )
    folder = export(first, tmp_path / "edit")
    with pytest.raises(FileExistsError):
        export(first, folder)  # would overwrite someone's edits
    preview = partial(api.preview_revision, backend=Container())
    with pytest.raises(ValueError, match="nothing"):
        preview(first.directory, edit=folder)
    with pytest.raises(ValueError, match="nothing"):
        preview(first.directory, metric="accuracy")
    with pytest.raises(ValueError, match="another run"):
        preview(other.directory, edit=folder)
    with pytest.raises(ValueError, match="rmse"):
        preview(first.directory, metric="rmse")


def test_resume_retry_and_revision_are_distinct(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    lost = Failure(kind="infrastructure-failure", message="worker lost")
    cancel = threading.Event()

    def stop(event: Event) -> None:
        if event.kind == "attempt-succeeded":
            cancel.set()

    stopped = api.run(
        numeric_frame,
        two_plans(),
        runs_dir=tmp_path,
        backend=Container(lambda call: lost if call == 1 else None),
        observer=stop,
        cancel=cancel,
        finalize=False,
    )
    # A retry is another attempt at the same trial.
    (trial,) = stopped.configurations[0].trials
    assert [a.state for a in trial.attempts] == ["failed", "succeeded"]
    # Resuming adds trials to the same run, under the same revision.
    resumed = api.resume(stopped.directory, backend=Container(), finalize=False)
    assert resumed.run_id == stopped.run_id and resumed.lineage is None
    assert resumed.configurations[0].trials[0] == trial
    # Revising makes new trials in a new run, whose budget starts without the lost worker.
    folder = export(resumed, tmp_path / "edit", trial_candidate(resumed))
    comment(folder)
    revised = api.revise(resumed.directory, edit=folder, backend=Container(), finalize=False)
    assert revised.run_id != resumed.run_id
    (again,) = revised.configurations[0].trials
    assert again.spec.revision != trial.spec.revision
    assert [(a.state, a.run) for a in again.attempts] == [("succeeded", None)]


def trial_candidate(report: RunReport) -> str:
    return report.configurations[0].plan.nodes[-1].candidate_id


def test_observed_failures_are_kept_and_never_become_scores(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    broken = Failure(kind="fitting-failure", message="boom")
    first = api.run(
        numeric_frame,
        two_plans(),
        runs_dir=tmp_path,
        backend=ScoringBackend(lambda call: broken if call == 2 else None),
        finalize=False,
    )
    backend = ScoringBackend()
    second = api.revise(first.directory, metric="f1_macro", backend=backend, finalize=False)
    assert backend.calls == 0
    assert [c.status for c in second.configurations] == [c.status for c in first.configurations]
    assert [c.status for c in second.configurations].count("failed") == 1


def test_a_test_seen_before_the_revision_is_never_confirmatory(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    unseen = api.run(
        numeric_frame, two_plans(), runs_dir=tmp_path, backend=ScoringBackend(), finalize=False
    )
    clean = api.revise(unseen.directory, metric="f1_macro", backend=ScoringBackend())
    assert clean.final_evaluation is not None and clean.final_evaluation.result is not None
    assert clean.final_evaluation.result.score_role == "test"

    revise = partial(api.revise, backend=ScoringBackend(), finalize=False)
    after = revise(clean.directory, metric="accuracy")
    # The exposure is inherited, however many untested revisions follow.
    later = revise(after.directory, metric="f1_macro")
    assert not after.test_started and not later.test_started
    final = api.finalize(later.directory, backend=ScoringBackend())
    assert final.lineage is not None and final.lineage.test_exposed
    assert final.final_evaluation is not None and final.final_evaluation.result is not None
    assert final.final_evaluation.result.score_role == "post-hoc-test"
    # So is the run that really executed the fits.
    assert fits_by_run(final) == {unseen.run_id: 5}


def test_reused_fits_count_and_the_rest_stays_within_budget(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    spec = two_plans(budget={"trials": 4, "fits": 5})
    first = api.run(numeric_frame, spec, runs_dir=tmp_path, backend=Container(), finalize=False)
    folder = export(first, tmp_path / "edit")
    comment(folder)
    backend = Container()
    second = api.revise(first.directory, edit=folder, backend=backend, finalize=False)
    assert backend.calls == 2
    assert [c.status for c in second.configurations] == ["complete"] * 4


def test_a_person_can_repair_what_a_model_could_not_write(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    spec = make_specification(
        {"alpha": [1.0]}, generation={"source": "llm", "repairs": 0}, llm=LLM_SETTINGS
    )
    broker = ScriptedBroker(lambda _: {"imputer": "os.getcwd()", "model": "os.getcwd()"})
    first = api.run(numeric_frame, spec, runs_dir=tmp_path, backend=Container(), broker=broker)
    assert first.configurations == ()
    plan = plan_of(first, "logistic_regression@1")
    folder = tmp_path / "edit"
    api.export_pipeline(first.directory, folder, plan.fingerprint)
    assert "os.getcwd()" in (folder / "pipeline.py").read_text(encoding="utf-8")
    (folder / "pipeline.py").write_text(render(plan)[0], encoding="utf-8")
    second = api.revise(first.directory, edit=folder, backend=Container(), broker=broker)
    assert len(broker.requests) == 1  # the model is not asked again
    assert [c.status for c in second.configurations] == ["complete"]
    (generation,) = second.generations
    assert [r.revision.origin for r in generation.revisions] == ["llm", "human"]
    assert second.exchanges == first.exchanges  # the request behind the parent stays traceable


def test_revisions_from_the_command_line(
    numeric_frame: pd.DataFrame, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs = tmp_path / "runs"
    spec = make_specification({"alpha": [0.1, 1.0]})
    first = api.run(numeric_frame, spec, runs_dir=runs)
    folder = tmp_path / "edit"
    assert main(["export", str(first.directory), str(folder)]) == 0
    assert sorted(p.name for p in folder.iterdir()) == ["base.json", "pipeline.py", "plan.json"]
    command = ["revise", str(first.directory), "--metric", "f1_macro"]
    capsys.readouterr()
    assert main([*command, "--preview"]) == 0
    assert "2 fits reused, 0 to run again" in capsys.readouterr().out
    assert len(list(runs.iterdir())) == 1
    assert main(command) == 0
    printed = capsys.readouterr().out
    assert "2 fits reused, 0 to run again" in printed
    assert "post-hoc-test f1_macro" in printed
    assert len(list(runs.iterdir())) == 2
    comment(folder)
    assert main(["revise", str(first.directory), "--edit", str(folder)]) == 2
    assert "container" in capsys.readouterr().err


def test_a_metric_the_models_cannot_support_is_refused(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    spec = make_specification(use="svc@1")
    first = api.run(numeric_frame, spec, runs_dir=tmp_path, backend=Container())
    with pytest.raises(ValueError, match=r"svc@1 gives no probabilities.*roc_auc"):
        api.preview_revision(first.directory, metric="roc_auc", backend=Container())
    assert api.preview_revision(first.directory, metric="f1_macro", backend=Container()).fits == 0


def test_a_revised_plan_still_needs_to_handle_missing_values(
    numeric_frame: pd.DataFrame, tmp_path: Path
) -> None:
    first = api.run(numeric_frame, two_plans(), runs_dir=tmp_path / "runs", backend=Container())
    folder = export(first, tmp_path / "edit")
    file = folder / "plan.json"
    content = json.loads(file.read_text(encoding="utf-8"))
    content["nodes"] = [n for n in content["nodes"] if n["node_id"] != "imputer"]
    file.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(ValueError, match="model cannot receive missing values"):
        api.preview_revision(first.directory, edit=folder, backend=Container())
