"""Command-line presentation of the public API."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from ageml import __version__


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
    arguments = parser.parse_args(argv)
    if arguments.command is None:
        parser.print_help()
        return 0

    from ageml.specification import Specification, load_specification

    if arguments.command == "schema":
        print(json.dumps(Specification.model_json_schema(), indent=2))
        return 0
    try:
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
        result = api.run(data, specification, runs_dir=arguments.runs_dir)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    print(f"validation {result.trial_result.metric}: {result.trial_result.score:.6g}")
    print(f"run: {result.directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
