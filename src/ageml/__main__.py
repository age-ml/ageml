"""Command-line presentation of the public API."""

import argparse
import importlib.util
import json
import os
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_args

from ageml import __version__
from ageml.domain import Task
from ageml.settings import (
    FILE_ENV,
    LOCAL,
    SETTINGS,
    SPECIFIED,
    Machine,
    Resolved,
    Setting,
    read_env_file,
    resolve,
    shown,
    unknown_variables,
)

if TYPE_CHECKING:
    from ageml.backends import ContainerBackend
    from ageml.reports import RepeatReport, RunReport
    from ageml.runtime import Observer


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; invalid input exits with status 2 and located diagnostics."""
    parser = argparse.ArgumentParser(
        prog="ageml", description="AGE-ML: specification-driven agentic AutoML."
    )
    parser.add_argument("--version", action="version", version=f"age-ml {__version__}")
    commands = parser.add_subparsers(dest="command")
    validate = commands.add_parser("validate", help="check a specification")
    commands.add_parser("schema", help="print the specification's JSON Schema")
    plan = commands.add_parser("plan", help="list admissible plans for a CSV file")
    run = commands.add_parser("run", help="run a specification on a CSV file")
    settings = commands.add_parser(
        "settings", help="show every setting, its value and where it comes from"
    )
    settings.add_argument("specification", type=Path, nargs="?")
    candidates = commands.add_parser(
        "candidates", help="show the components a specification can name"
    ).add_subparsers(dest="action", required=True)
    listing = candidates.add_parser("list", help="list them all, or those that suit a task")
    listing.add_argument("--task", choices=get_args(Task.__value__))
    show = candidates.add_parser("show", help="describe one, with its parameters and defaults")
    show.add_argument("name", help="such as pca, or pca@1 for one version")
    for command in (validate, plan, run):
        command.add_argument("specification", type=Path, help="YAML file")
    for command in (plan, run):
        command.add_argument("--data", type=Path, required=True, help="CSV file")
    resume = commands.add_parser("resume", help="continue an interrupted run")
    resume.add_argument("directory", type=Path)
    finalize = commands.add_parser("finalize", help="refit and test the winner of a search")
    finalize.add_argument("directory", type=Path)
    export = commands.add_parser("export", help="write a pipeline's source and plan for editing")
    export.add_argument("directory", type=Path)
    export.add_argument("destination", type=Path)
    export.add_argument("--plan", help="fingerprint of the plan; the best one by default")
    revise = commands.add_parser("revise", help="derive a run, redoing only what a change affects")
    revise.add_argument("directory", type=Path)
    revise.add_argument("--edit", type=Path, help="an exported folder, after editing")
    revise.add_argument("--metric", help="score the same predictions with another metric")
    revise.add_argument("--preview", action="store_true", help="only show the work, run nothing")
    track = commands.add_parser("track", help="show a run in MLflow")
    track.add_argument("directory", type=Path)
    for command in (run, resume, revise):
        command.add_argument(
            "--search-only", action="store_true", help="leave the test partition untouched"
        )
    machine = {setting.path: setting for setting in LOCAL}
    _add_settings(run, [*LOCAL, *SPECIFIED])
    _add_settings(settings, [*LOCAL, *SPECIFIED])
    for command in (validate, plan):
        _add_settings(command, SPECIFIED)
    tracking = [machine[name] for name in ("home", "mlflow_uri", "mlflow_experiment")]
    for command in (resume, finalize, revise):
        _add_settings(command, [machine["image"], machine["track"], *tracking])
    _add_settings(track, tracking)
    arguments = parser.parse_args(argv)
    if arguments.command is None:
        parser.print_help()
        return 0

    from ageml.specification import Specification, load_specification

    if arguments.command == "schema":
        print(json.dumps(Specification.model_json_schema(), indent=2))
        return 0
    try:
        if arguments.command == "candidates":
            from ageml import catalog

            listed = arguments.action == "list"
            lines = catalog.table(arguments.task) if listed else catalog.describe(arguments.name)
            print("\n".join(lines))
            return 0
        for name, value in read_env_file(Path(FILE_ENV)).items():
            os.environ.setdefault(name, value)  # API keys may be there too
        for name in unknown_variables(os.environ):
            print(f"warning: {name} is not a setting; see `ageml settings`", file=sys.stderr)
        given = resolve(vars(arguments), os.environ)
        local = Machine(**{s.path: given[s.path].value for s in LOCAL if s.path in given})
        overrides = {s.path: given[s.path].value for s in SPECIFIED if s.path in given}
        if arguments.command == "settings":
            return _settings(arguments.specification, local, overrides, given)
        if arguments.command == "export":
            from ageml import api

            api.export_pipeline(arguments.directory, arguments.destination, arguments.plan)
            print(f"exported: {arguments.destination}")
            return 0
        if arguments.command == "track":
            return _track(arguments.directory, local)
        from ageml import api
        from ageml.reports import FILE_REPEATS

        if arguments.command in ("resume", "finalize", "revise"):
            directory = arguments.directory
            if (directory / FILE_REPEATS).is_file() and arguments.command == "resume":
                runs = api.load_repeats(directory).runs
                threads = runs[0].request.execution.threads if runs else 1
                repeated = api.resume_repeats(
                    directory,
                    backend=_backend(local.image, threads),
                    observer=_observer(local),
                    finalize=not arguments.search_only,
                )
                return _summarize_repeats(repeated)
            threads = api.load_run(directory).request.execution.threads
            backend = _backend(local.image, threads)
            if arguments.command == "finalize":
                return _summarize(
                    api.finalize(directory, backend=backend, observer=_observer(local))
                )
            finalizing = not arguments.search_only
            if arguments.command == "revise":
                changes = {"edit": arguments.edit, "metric": arguments.metric}
                preview = api.preview_revision(directory, **changes, backend=backend)
                print(f"{preview.reused} fits reused, {preview.fits} to run again")
                for reason in sorted({r for work in preview.work for r in work.reasons}):
                    print(f"  {reason}")
                print(f"budget: {preview.budget.trials} trials, {preview.new_trials} still free")
                if arguments.preview:
                    return 0
                derived = api.revise(
                    directory,
                    **changes,
                    backend=backend,
                    observer=_observer(local),
                    finalize=finalizing,
                )
                return _summarize(derived)
            resumed = api.resume(
                directory, backend=backend, observer=_observer(local), finalize=finalizing
            )
            return _summarize(resumed)
        specification = load_specification(arguments.specification, overrides)
        if arguments.command == "validate":
            print(f"{arguments.specification}: valid")
            return 0

        data = api.read_csv(arguments.data, specification)
        if arguments.command == "plan":
            report = api.plan(data, specification)
            print(f"{report.status}: {len(report.plans)} plans")
            for planned in report.plans:
                mark = "* " if planned.plan.fingerprint in report.shortlist else "  "
                print(mark + " ".join(f"{c.step_id}={c.candidate_id}" for c in planned.selection))
            if (advice := report.advice) is not None and specification.llm is not None:
                for item in advice.answer.preferences if advice.answer else ():
                    wanted = f"{item.step}={' or '.join(item.options)}"
                    print(
                        f"{specification.llm.model} prefers {wanted} "
                        f"({item.confidence:g}): {item.reason}"
                    )
                if advice.failure is not None:
                    print(f"no preferences ({advice.failure.kind}): {advice.failure.message}")
            if report.conflicting_rules:
                print(f"conflicting rules: {', '.join(report.conflicting_rules)}")
            return 0 if report.plans else 1
        if specification.name is None:
            named = {"name": arguments.data.stem}
            specification = specification.model_copy(update=named)
        options: dict[str, Any] = {
            "runs_dir": Path(local.runs_dir),
            "backend": _backend(local.image, specification.execution.threads),
            "observer": _observer(local),
            "finalize": not arguments.search_only,
        }
        if specification.seeds.repeats > 1:
            return _summarize_repeats(api.repeat(data, specification, **options))
        result = api.run(data, specification, **options)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    return _summarize(result)


def _add_settings(command: argparse.ArgumentParser, settings: Iterable[Setting]) -> None:
    group = command.add_argument_group(
        "settings",
        "Each can also be an environment variable or a line in ./.env, named after the option: "
        "--llm-model is AGEML_LLM_MODEL. Durations accept units, such as 30m or 1h30m.",
    )
    for setting in settings:
        name = setting.path.rpartition(".")[2].upper()
        group.add_argument(setting.option, dest=setting.path, metavar=name)


def _settings(
    file: Path | None, local: Machine, overrides: Mapping[str, Any], given: Mapping[str, Resolved]
) -> int:
    """List effective settings; without a specification, those that any one would start from."""
    from ageml.specification import load_specification

    spec = load_specification(file, overrides) if file is not None else None
    for setting in SETTINGS:
        section, _, name = setting.path.rpartition(".")
        value, source = setting.default, "default"
        if setting.path in given:
            value, source = given[setting.path]
        elif spec is not None and section:
            holder = getattr(spec, section)
            value = getattr(holder, name, None)
            if holder is not None and name in holder.model_fields_set:
                source = "specification"
        print(f"{setting.path:<30} {shown(value):<28} {source:<30} {setting.variable}")
    return 0


def _mlflow_uri(local: Machine) -> str:
    from ageml.tracking import local_store

    named = local.mlflow_uri or os.environ.get("MLFLOW_TRACKING_URI")
    return named or local_store(Path(local.home))


def _observer(local: Machine) -> "Observer | None":
    """Follow runs in MLflow unless told not to; without MLflow, only if told to."""
    if local.track is False:
        return None
    if local.track is None and importlib.util.find_spec("mlflow") is None:
        return None
    from ageml import tracking

    tracking.require_mlflow()
    uri = _mlflow_uri(local)
    print(f"mlflow: {uri}")
    return tracking.MlflowObserver(uri=uri, experiment=local.mlflow_experiment)


def _track(directory: Path, local: Machine) -> int:
    from ageml import api, tracking
    from ageml.reports import FILE_REPEATS

    repeated = (directory / FILE_REPEATS).is_file()
    tracking.require_mlflow()
    uri = _mlflow_uri(local)
    for report in api.load_repeats(directory).runs if repeated else [api.load_run(directory)]:
        try:
            run = tracking.log_run(report, uri=uri, experiment=local.mlflow_experiment)
        except Exception as error:  # MLflow and its stores raise many unrelated types
            raise ValueError(f"MLflow at {uri} failed: {error}") from error
        print(f"tracked: {run} at {uri}")
    return 0


def _backend(image: str | None, threads: int) -> "ContainerBackend | None":
    from ageml.backends import ContainerBackend

    return ContainerBackend(image, threads) if image else None


def _summarize_repeats(result: "RepeatReport") -> int:
    print(f"repeats: {result.directory}")
    for run in result.runs:
        final = run.final_evaluation.result if run.final_evaluation else None
        scores = [
            *([f"validation {run.best.score:.6g}"] if run.best else []),
            *([f"{final.score_role} {final.score:.6g}"] if final else []),
        ]
        seed = run.request.evaluation.split_seed
        print(f"seed {seed}: {', '.join(scores) or run.reason} ({run.run_id})")
    for summary in result.summaries:
        spread = "" if summary.deviation is None else f" ± {summary.deviation:.3g}"
        count = f"over {len(summary.scores)} of {result.expected} repeats"
        print(f"{summary.role} {summary.metric}: {summary.mean:.6g}{spread} {count}")
    whole = [s for s in result.summaries if len(s.scores) == result.expected]
    return 0 if whole and len(whole) == len(result.summaries) else 1


def _summarize(result: "RunReport") -> int:
    print(f"run: {result.directory}")
    print(f"state: {result.state} ({result.reason})")
    for status in ("complete", "failed", "incomplete"):
        count = sum(c.status == status for c in result.configurations)
        print(f"{status} configurations: {count}")
    if result.best is None:
        return 1
    metric = result.request.evaluation.metric
    print(f"best validation {metric}: {result.best.score:.6g}")
    if result.final_model is not None and result.final_model.failure is not None:
        print(f"refit failed: {result.final_model.failure.message}")
        return 1
    if (final := result.final_evaluation) is None:
        return 0
    if final.result is None:
        print(f"test {final.status}: {final.failure.message if final.failure else ''}")
        return 1
    print(f"{final.result.score_role} {metric}: {final.result.score:.6g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
