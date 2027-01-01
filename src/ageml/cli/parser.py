"""Commands, their arguments and the settings each accepts."""

import argparse
from collections.abc import Iterable
from pathlib import Path
from typing import get_args

from ageml import __version__
from ageml.cli.settings import LOCAL, SPECIFIED, Setting
from ageml.domain import Family, Task


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ageml", description="AGE-ML: specification-driven agentic AutoML."
    )
    parser.add_argument("--version", action="version", version=f"age-ml {__version__}")
    commands = parser.add_subparsers(dest="command")
    validate = commands.add_parser("validate", help="check a specification")
    commands.add_parser("schema", help="print the specification's JSON Schema")
    inspect = commands.add_parser(
        "inspect", help="show, correct and save what is inferred from a CSV file"
    )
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
    show.add_argument("name", help="such as pca, pca@1 for one version, or sklearn.svm.NuSVC")
    validate.add_argument("specification", type=Path, help="YAML file")
    inspect.add_argument(
        "--save", type=Path, metavar="FILE", help="write the answers for --dataset; a new YAML file"
    )
    inspect.add_argument(
        "--save-spec",
        type=Path,
        metavar="FILE",
        help="write the specification that applies, for --spec, with every range to edit",
    )
    for command in (inspect, plan, run):
        command.add_argument(
            "--spec",
            dest="specification",
            type=Path,
            help="YAML file; the default covers every task",
        )
        _add_inputs(command)
    resume = commands.add_parser("resume", help="continue an interrupted run")
    finalize = commands.add_parser("finalize", help="refit and test the winner of a search")
    predict = commands.add_parser("predict", help="predict new rows with the model of a run")
    predict.add_argument("--data", type=Path, required=True, help="CSV file with new rows")
    predict.add_argument("--output", type=Path, required=True, help="new CSV file to write")
    predict.add_argument(
        "--keep",
        metavar="COLUMN,...",
        type=_names,
        default=(),
        help="columns to copy to the output, such as an identifier",
    )
    export = commands.add_parser("export", help="write a pipeline's source and plan for editing")
    revise = commands.add_parser("revise", help="derive a run, redoing only what a change affects")
    track = commands.add_parser("track", help="show a run in MLflow")
    for command in (resume, finalize, predict, export, revise, track):
        command.add_argument("directory", type=Path)
    export.add_argument("destination", type=Path)
    export.add_argument("--plan", help="fingerprint of the plan; the best one by default")
    revise.add_argument("--edit", type=Path, help="an exported folder, after editing")
    revise.add_argument("--metric", help="score the same predictions with another metric")
    revise.add_argument("--preview", action="store_true", help="only show the work, run nothing")
    for command in (run, resume, revise):
        command.add_argument(
            "--search-only", action="store_true", help="leave the test partition untouched"
        )
    machine = {setting.path: setting for setting in LOCAL}
    for command in (run, settings):
        _add_settings(command, [*LOCAL, *SPECIFIED])
    libraries = machine["allow_libraries"]
    _add_settings(validate, [libraries, *SPECIFIED])
    for command in (inspect, plan):
        _add_settings(command, [machine["image"], libraries, *SPECIFIED])
    _add_settings(show, [libraries])
    places = [machine[name] for name in ("image", "nomad", "nomad_image", "nomad_memory")]
    tracking = [machine[name] for name in ("home", "mlflow_uri", "mlflow_experiment")]
    for command in (resume, finalize, revise):
        _add_settings(command, [*places, libraries, machine["track"], *tracking])
    _add_settings(predict, [*places, libraries])
    _add_settings(track, tracking)
    return parser


def _add_inputs(command: argparse.ArgumentParser) -> None:
    group = command.add_argument_group(
        "dataset",
        "What is left out is inferred and shown. In a terminal, AGE-ML asks about what is in doubt;"
        " elsewhere it takes its best guess.",
    )
    group.add_argument("--data", type=Path, required=True, help="CSV file")
    group.add_argument(
        "--rows",
        type=int,
        help="work on this many random rows, for a file larger than memory",
    )
    group.add_argument(
        "--dataset",
        type=Path,
        metavar="FILE",
        help="answers saved by inspect; options win",
    )
    group.add_argument(
        "--strict", action="store_true", help="refuse to guess, and name what is in doubt"
    )
    group.add_argument("--target", metavar="COLUMN", help="what to predict, if anything")
    group.add_argument(
        "--task",
        choices=[*get_args(Task.__value__), *get_args(Family.__value__)],
        help="a task, or a family of tasks; needed without a target",
    )
    for role, meaning in (
        ("numeric", "quantities"),
        ("categorical", "categories, such as codes written as numbers"),
        ("datetime", "dates"),
        ("text", "sentences"),
        ("ignored", "columns to leave out"),
        ("public", "columns whose values the language model may see"),
        ("private", "columns whose values it may not see, whatever it thinks of their names"),
    ):
        group.add_argument(f"--{role}", metavar="COLUMN,...", type=_names, default=(), help=meaning)
    group.add_argument(
        "--ordinal",
        metavar="COLUMN=LOW,...,HIGH",
        type=_order,
        action="append",
        help="ordered categories from the lowest, such as size=S,M,L; repeat it for more columns",
    )
    group.add_argument("--group", metavar="COLUMN", help="rows of one group stay on one side")
    group.add_argument("--time", metavar="COLUMN", help="train on the past, test on the future")


def _names(text: str) -> tuple[str, ...]:
    return tuple(name.strip() for name in text.split(",") if name.strip())


def _order(text: str) -> tuple[str, tuple[str, ...]]:
    name, found, levels = text.rpartition("=")
    if not (found and name):
        raise argparse.ArgumentTypeError(f"expected COLUMN=LOW,...,HIGH, not {text!r}")
    return name.strip(), _names(levels)


def _add_settings(command: argparse.ArgumentParser, settings: Iterable[Setting]) -> None:
    group = command.add_argument_group(
        "settings",
        "Each can also be an environment variable or a line in ./.env, named after the option: "
        "--llm-model is AGEML_LLM_MODEL. Durations accept units, such as 30m or 1h30m.",
    )
    for setting in settings:
        name = setting.path.rpartition(".")[2].upper()
        group.add_argument(setting.option, dest=setting.path, metavar=name)
