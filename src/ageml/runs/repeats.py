"""Whole experiments repeated with other seeds, in one directory."""

from pathlib import Path
from uuid import uuid4

import pandas as pd

from ageml.runs.lifecycle import proceed, retained_data, start
from ageml.runs.reports import FILE_REPEATS, RepeatReport, Request, read_run
from ageml.runs.session import Controls
from ageml.runs.store import RunStore
from ageml.specification import BoundSpecification


def start_repeats(
    data: pd.DataFrame, spec: BoundSpecification, runs_dir: Path, controls: Controls
) -> RepeatReport:
    directory = Path(runs_dir).expanduser().resolve() / f"repeats-{uuid4().hex}"
    directory.mkdir(parents=True)
    (directory / FILE_REPEATS).write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    return _repeat(directory, data, controls)


def proceed_repeats(directory: Path, controls: Controls) -> RepeatReport:
    runs = read_repeats(directory).runs
    if not runs:
        raise ValueError(f"no repeat in {directory} has started; run the specification again")
    data = retained_data(RunStore.open(runs[0].directory))
    return _repeat(Path(directory).resolve(), data, controls)


def read_repeats(directory: Path) -> RepeatReport:
    folder = Path(directory).resolve()
    expected = _repeated(folder).seeds.repeats
    # A run killed while it was being created holds no request, and is simply started again.
    stores = [RunStore.open(file.parent) for file in folder.glob("*/state.sqlite")]
    runs = [read_run(s.directory) for s in stores if s.find("request", Request) is not None]
    runs.sort(key=lambda report: report.request.evaluation.split_seed)
    return RepeatReport(directory=folder, expected=expected, runs=tuple(runs))


def _repeated(directory: Path) -> BoundSpecification:
    file = directory / FILE_REPEATS
    if not file.is_file():
        raise ValueError(f"{directory} does not hold repeated runs")
    return BoundSpecification.model_validate_json(file.read_text(encoding="utf-8"))


def _repeat(directory: Path, data: pd.DataFrame, controls: Controls) -> RepeatReport:
    spec = _repeated(directory)
    started = {r.request.evaluation.split_seed: r.directory for r in read_repeats(directory).runs}
    for index in range(spec.seeds.repeats):
        if controls.cancel.is_set():
            break
        single = _reseeded(spec, index)
        existing = started.get(single.evaluation.split_seed)
        if existing is not None:
            proceed(existing, controls)
        else:
            start(data, single, directory, controls)
    return read_repeats(directory)


def _reseeded(spec: BoundSpecification, index: int) -> BoundSpecification:
    """Shift every seed, far enough that repeats share no estimator seed."""
    seeds, evaluation = spec.seeds, spec.evaluation
    shift = index * (max(seeds.estimator) + 1)
    changed = {
        "planning": seeds.planning + index,
        "search": seeds.search + index,
        "estimator": tuple(seed + shift for seed in seeds.estimator),
        "final": None if seeds.final is None else seeds.final + shift,
        "repeats": 1,
    }
    split = evaluation.model_copy(update={"split_seed": evaluation.split_seed + index})
    return spec.model_copy(update={"seeds": seeds.model_copy(update=changed), "evaluation": split})
