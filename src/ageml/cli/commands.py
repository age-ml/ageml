"""What each command does. Scientific libraries are imported only by those that need them."""

import json
import os
import sys
from argparse import Namespace
from collections.abc import Callable, Mapping, Sequence
from importlib.util import find_spec
from math import ceil
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from ageml.cli import output, questions
from ageml.cli.parser import build_parser
from ageml.cli.settings import (
    FILE_ENV,
    LOCAL,
    SETTINGS,
    SPECIFIED,
    Machine,
    Resolved,
    read_env_file,
    resolve,
    shown,
    unknown_variables,
)

if TYPE_CHECKING:
    import pandas as pd

    from ageml.execution import Backend
    from ageml.runs import Observer
    from ageml.specification import BoundSpecification, Execution, Inputs, Specification


class Invocation(NamedTuple):
    """One command with its arguments and the settings in effect for it."""

    arguments: Namespace
    given: Mapping[str, Resolved]  # outside the specification, by path

    @property
    def local(self) -> Machine:
        return Machine(**{s.path: self.given[s.path].value for s in LOCAL if s.path in self.given})

    def specification(self) -> "Specification":
        from ageml.resources import FILE_DEFAULT_SPECIFICATION
        from ageml.specification import load_specification

        overrides = {s.path: self.given[s.path].value for s in SPECIFIED if s.path in self.given}
        named = self.arguments.specification
        return load_specification(named or FILE_DEFAULT_SPECIFICATION, overrides)

    def dataset(self) -> "tuple[pd.DataFrame, BoundSpecification]":
        """The data and the specification completed for it, after showing what was inferred."""
        from ageml import api
        from ageml.sampling import SOURCE_ROWS

        specification, inputs = self.specification(), self.inputs()
        file, strict = self.arguments.data, self.arguments.strict
        if self.arguments.rows is not None:
            file = api.sample_csv(file, self.arguments.rows, target=inputs.target)
        data = api.read_csv(file, inputs)
        decide = questions.ask if questions.interactive() else None
        bound = api.inspect(
            data,
            specification,
            inputs,
            decide=decide,
            strict=strict,
            backend=self.backend(specification.execution) if specification.written else None,
            approve=questions.approve if questions.interactive() else None,
        )
        if any(item.source in ("user", "model") for item in bound.inferred):
            data = api.read_csv(file, bound.columns)  # numbers may turn out to be text, or not
        output.sampled(len(data), data.attrs.get(SOURCE_ROWS))
        output.inferred(bound)
        if bound.llm is not None and bound.seeds.repeats == 1:  # else each repeat asks by itself
            known, bound = bound.inferred, api.assist(data, bound)
            output.advised(bound, known)
        return data, bound

    def inputs(self) -> "Inputs":
        """The options about the dataset, over what a file says of the columns they do not name."""
        from ageml.specification import Inputs, load_inputs

        arguments = vars(self.arguments)
        given = {name: arguments[name] for name in Inputs.model_fields if arguments.get(name)}
        if "ordinal" in given:
            given["ordinal"] = dict(given["ordinal"])
        if self.arguments.dataset is None:
            return Inputs(**given)
        saved = load_inputs(self.arguments.dataset)
        roles = {k: v for k, v in given.items() if k not in ("public", "private")}
        named = {n for v in roles.values() for n in (v if isinstance(v, tuple) else (v,))}
        merged: dict[str, Any] = {"task": given.get("task", saved.task)}
        if "task" not in given and given.get("target", saved.target) != saved.target:
            merged["task"] = None  # that of another target
        for name in Inputs.model_fields.keys() - {"task"}:
            value = getattr(saved, name)
            if name == "ordinal":
                orders = {column: order for column, order in value.items() if column not in named}
                merged[name] = orders | given.get(name, {})
            elif name in ("public", "private"):
                other = given.get("private" if name == "public" else "public", ())
                merged[name] = (*(n for n in value if n not in other), *given.get(name, ()))
            elif isinstance(value, tuple):
                kept = tuple(item for item in value if item not in named)
                merged[name] = kept + given.get(name, ())
            else:
                merged[name] = given.get(name) or (None if value in named else value)
        return Inputs(**merged)

    def backend(self, execution: "Execution") -> "Backend | None":
        from ageml.execution import ContainerBackend, NomadBackend

        local = self.local
        if local.nomad is None:
            return ContainerBackend(local.image, execution.threads) if local.image else None
        if local.image is not None:
            raise ValueError("choose one of --nomad and --image: a cluster or local containers")
        backend = NomadBackend(
            instances=local.nomad,
            slots=ceil(execution.workers / local.nomad),
            threads=execution.threads,
            memory_mb=local.nomad_memory,
            image=local.nomad_image,
            libraries=local.allow_libraries,
        )
        backend.start(lambda message: print(message, file=sys.stderr, flush=True))
        return backend  # which stops its job when this process exits

    def recorded_backend(self) -> "Backend | None":
        """The backend for a stored run, which keeps its number of threads."""
        from ageml import api

        report = api.load_run(self.arguments.directory)
        return self.backend(report.request.execution)

    def mlflow_uri(self) -> str:
        from ageml.tracking import local_store

        named = self.local.mlflow_uri or os.environ.get("MLFLOW_TRACKING_URI")
        return named or local_store(Path(self.local.home))

    def observer(self) -> "Observer | None":
        """Follow runs in MLflow unless told not to; without MLflow, only if told to."""
        track = self.local.track
        if track is False or (track is None and find_spec("mlflow") is None):
            return None
        from ageml.tracking import MlflowObserver, require_mlflow

        require_mlflow()
        uri = self.mlflow_uri()
        print(f"mlflow: {uri}")
        return MlflowObserver(uri=uri, experiment=self.local.mlflow_experiment)


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; invalid input exits with status 2 and located diagnostics."""
    parser = build_parser()
    arguments = parser.parse_args(argv)
    if arguments.command is None:
        parser.print_help()
        return 0
    try:
        if arguments.command in PLAIN:
            return PLAIN[arguments.command](arguments)
        for name, value in read_env_file(Path(FILE_ENV)).items():
            os.environ.setdefault(name, value)  # API keys may be there too
        for name in unknown_variables(os.environ):
            print(f"warning: {name} is not a setting; see `ageml settings`", file=sys.stderr)
        given = resolve(vars(arguments), os.environ)
        if "allow_libraries" in given:
            from ageml.components import allow_libraries

            allow_libraries(*given["allow_libraries"].value)
        return CONFIGURED[arguments.command](Invocation(arguments, given))
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2


def _schema(_: Namespace) -> int:
    from ageml.specification import Specification

    print(json.dumps(Specification.model_json_schema(), indent=2))
    return 0


def _candidates(invocation: Invocation) -> int:
    from ageml.components import catalog

    arguments = invocation.arguments
    listed = arguments.action == "list"
    lines = catalog.table(arguments.task) if listed else catalog.describe(arguments.name)
    print("\n".join(lines))
    return 0


def _settings(invocation: Invocation) -> int:
    """List effective settings; without a specification, those that any one would start from."""
    spec = invocation.specification() if invocation.arguments.specification else None
    for setting in SETTINGS:
        section, _, name = setting.path.rpartition(".")
        value, source = setting.default, "default"
        if setting.path in invocation.given:
            value, source = invocation.given[setting.path]
        elif spec is not None and section:
            holder = getattr(spec, section)
            value = getattr(holder, name, None)
            if holder is not None and name in holder.model_fields_set:
                source = "specification"
        print(f"{setting.path:<30} {shown(value):<28} {source:<30} {setting.variable}")
    return 0


def _validate(invocation: Invocation) -> int:
    invocation.specification()
    print(f"{invocation.arguments.specification}: valid")
    return 0


def _inspect(invocation: Invocation) -> int:
    from ageml.assistance import resolve
    from ageml.specification import dump_inputs, dump_specification

    arguments = invocation.arguments
    wanted = {arguments.save: dump_inputs, arguments.save_spec: dump_specification}
    if arguments.save is not None and arguments.save == arguments.save_spec:
        raise ValueError("--save and --save-spec need two files")
    for file in wanted:
        if file is not None and file.exists():
            raise ValueError(f"{file} already exists; name a new file")
    _, bound = invocation.dataset()
    bound = resolve(bound, bound.judgments)
    for file, dump in wanted.items():
        if file is not None:
            text = dump(bound)
            with file.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(text)
            print(f"saved: {file}")
    return 0


def _plan(invocation: Invocation) -> int:
    from ageml import api

    data, specification = invocation.dataset()
    return output.plans(api.plan(data, specification), specification.llm)


def _run(invocation: Invocation) -> int:
    from ageml import api
    from ageml.runs import runs_folder

    arguments, (data, specification) = invocation.arguments, invocation.dataset()
    if specification.name is None:
        specification = specification.model_copy(update={"name": arguments.data.stem})
    local = invocation.local
    options: dict[str, Any] = {
        "runs_dir": Path(local.runs_dir) if local.runs_dir else runs_folder(Path(local.home)),
        "backend": invocation.backend(specification.execution),
        "observer": invocation.observer(),
        "finalize": not arguments.search_only,
    }
    if specification.seeds.repeats > 1:
        return output.repeats(api.repeat(data, specification, **options))
    return output.run(api.run(data, specification, **options))


def _resume(invocation: Invocation) -> int:
    from ageml import api
    from ageml.specification import Execution

    directory, finalize = invocation.arguments.directory, not invocation.arguments.search_only
    if _holds_repeats(directory):
        runs = api.load_repeats(directory).runs
        backend = invocation.backend(runs[0].request.execution if runs else Execution())
        return output.repeats(
            api.resume_repeats(
                directory, backend=backend, observer=invocation.observer(), finalize=finalize
            )
        )
    backend = invocation.recorded_backend()
    return output.run(
        api.resume(directory, backend=backend, observer=invocation.observer(), finalize=finalize)
    )


def _finalize(invocation: Invocation) -> int:
    from ageml import api

    backend = invocation.recorded_backend()
    directory = invocation.arguments.directory
    return output.run(api.finalize(directory, backend=backend, observer=invocation.observer()))


def _predict(invocation: Invocation) -> int:
    from ageml import api

    arguments, backend = invocation.arguments, invocation.recorded_backend()
    directory, file, output_file = arguments.directory, arguments.data, arguments.output
    rows = api.predict_csv(directory, file, output_file, keep=arguments.keep, backend=backend)
    print(f"predicted: {rows} rows in {output_file}")
    return 0


def _export(invocation: Invocation) -> int:
    from ageml import api

    arguments = invocation.arguments
    api.export_pipeline(arguments.directory, arguments.destination, arguments.plan)
    print(f"exported: {arguments.destination}")
    return 0


def _revise(invocation: Invocation) -> int:
    from ageml import api

    arguments, backend = invocation.arguments, invocation.recorded_backend()
    changes = {"edit": arguments.edit, "metric": arguments.metric, "backend": backend}
    output.preview(api.preview_revision(arguments.directory, **changes))
    if arguments.preview:
        return 0
    derived = api.revise(
        arguments.directory,
        **changes,
        observer=invocation.observer(),
        finalize=not arguments.search_only,
    )
    return output.run(derived)


def _track(invocation: Invocation) -> int:
    from ageml import api, tracking

    directory, experiment = invocation.arguments.directory, invocation.local.mlflow_experiment
    tracking.require_mlflow()
    uri = invocation.mlflow_uri()
    repeated = _holds_repeats(directory)
    for report in api.load_repeats(directory).runs if repeated else [api.load_run(directory)]:
        try:
            run = tracking.log_run(report, uri=uri, experiment=experiment)
        except Exception as error:  # MLflow and its stores raise many unrelated types
            raise ValueError(f"MLflow at {uri} failed: {error}") from error
        print(f"tracked: {run} at {uri}")
    return 0


def _holds_repeats(directory: Path) -> bool:
    from ageml.runs import FILE_REPEATS

    return (directory / FILE_REPEATS).is_file()


PLAIN: Mapping[str, Callable[[Namespace], int]] = {"schema": _schema}
CONFIGURED: Mapping[str, Callable[[Invocation], int]] = {
    "candidates": _candidates,
    "settings": _settings,
    "validate": _validate,
    "inspect": _inspect,
    "plan": _plan,
    "run": _run,
    "resume": _resume,
    "finalize": _finalize,
    "predict": _predict,
    "export": _export,
    "revise": _revise,
    "track": _track,
}
