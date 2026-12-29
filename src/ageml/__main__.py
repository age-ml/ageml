"""Command-line presentation of the public API."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from ageml import __version__

if TYPE_CHECKING:
    from ageml.backends import ContainerBackend
    from ageml.reports import RunReport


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
    for command in (validate, plan, run):
        command.add_argument("specification", type=Path)
    for command in (plan, run):
        command.add_argument("--data", type=Path, required=True)
    run.add_argument("--runs-dir", type=Path, default=Path("runs"))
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
    track.add_argument("--uri", required=True, help="MLflow tracking server")
    track.add_argument("--experiment", default="age-ml")
    for command in (run, resume, revise):
        command.add_argument(
            "--search-only", action="store_true", help="leave the test partition untouched"
        )
    for command in (run, resume, finalize, revise):
        command.add_argument("--image", help="execute in containers of this local Podman image")
    arguments = parser.parse_args(argv)
    if arguments.command is None:
        parser.print_help()
        return 0

    from ageml.specification import Specification, load_specification

    if arguments.command == "schema":
        print(json.dumps(Specification.model_json_schema(), indent=2))
        return 0
    try:
        if arguments.command == "export":
            from ageml import api

            api.export_pipeline(arguments.directory, arguments.destination, arguments.plan)
            print(f"exported: {arguments.destination}")
            return 0
        if arguments.command == "track":
            return _track(arguments.directory, arguments.uri, arguments.experiment)
        if arguments.command in ("resume", "finalize", "revise"):
            from ageml import api

            threads = api.load_run(arguments.directory).request.execution.threads
            backend = _backend(arguments.image, threads)
            if arguments.command == "finalize":
                return _summarize(api.finalize(arguments.directory, backend=backend))
            finalizing = not arguments.search_only
            if arguments.command == "revise":
                changes = {"edit": arguments.edit, "metric": arguments.metric}
                preview = api.preview_revision(arguments.directory, **changes, backend=backend)
                print(f"{preview.reused} fits reused, {preview.fits} to run again")
                for reason in sorted({r for work in preview.work for r in work.reasons}):
                    print(f"  {reason}")
                print(f"budget: {preview.budget.trials} trials, {preview.new_trials} still free")
                if arguments.preview:
                    return 0
                derived = api.revise(
                    arguments.directory, **changes, backend=backend, finalize=finalizing
                )
                return _summarize(derived)
            return _summarize(api.resume(arguments.directory, backend=backend, finalize=finalizing))
        specification = load_specification(arguments.specification)
        if arguments.command == "validate":
            print(f"{arguments.specification}: valid")
            return 0

        from ageml import api

        data = api.read_csv(arguments.data, specification)
        if arguments.command == "plan":
            report = api.plan(data, specification)
            print(f"{report.status}: {len(report.plans)} plans")
            for planned in report.plans:
                print("  " + " ".join(f"{c.step_id}={c.candidate_id}" for c in planned.selection))
            if report.conflicting_rules:
                print(f"conflicting rules: {', '.join(report.conflicting_rules)}")
            return 0 if report.plans else 1
        result = api.run(
            data,
            specification,
            runs_dir=arguments.runs_dir,
            backend=_backend(arguments.image, specification.execution.threads),
            finalize=not arguments.search_only,
        )
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    return _summarize(result)


def _track(directory: Path, uri: str, experiment: str) -> int:
    from ageml import api, tracking

    report = api.load_run(directory)
    try:
        print(f"tracked: {tracking.log_run(report, uri=uri, experiment=experiment)}")
    except Exception as error:  # MLflow and its stores raise many unrelated types
        raise ValueError(f"MLflow at {uri} failed: {error}") from error
    return 0


def _backend(image: str | None, threads: int) -> "ContainerBackend | None":
    from ageml.backends import ContainerBackend

    return ContainerBackend(image, threads) if image else None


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
