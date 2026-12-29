"""Probe a wheel installation using only the wheel and its runtime dependencies."""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.resources
import importlib.util
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any


def run_pipeline(extra: str) -> None:
    """Run and recover one offline pipeline here, using the installed extra or missing them all."""
    pandas = importlib.import_module("pandas")
    api = importlib.import_module("ageml.api")
    specification = importlib.import_module("ageml.specification")
    settings = importlib.import_module("ageml.settings")
    examples = importlib.import_module("ageml.resources").DIR_EXAMPLES
    frame = pandas.DataFrame(
        {
            "x": [float(i) for i in range(40)],
            "colour": ["red", "green"] * 20,
            "y": ["a"] * 20 + ["b"] * 20,
            "row": range(40),
        }
    )
    specs = {f.name: specification.load_specification(f) for f in examples.glob("*.yaml")}
    spec = specs["mixed-classification.yaml"]
    adaptive = spec.model_copy(update={"search": settings.SearchPolicy(strategy="tpe")})
    smote = specification.Candidate(use="smote@1")
    sampler = specification.Stage(id="sampler", candidates=(smote,))
    balanced = spec.model_copy(
        update={"pipeline": (*spec.pipeline[:-1], sampler, spec.pipeline[-1])}
    )
    tracking = importlib.import_module("ageml.tracking")
    uri = tracking.local_store(Path("tracked"))
    uses: dict[str, Callable[[], Any]] = {
        "tpe": lambda: api.run(frame, adaptive, runs_dir=Path("adaptive")),
        "imbalance": lambda: api.run(frame, balanced, runs_dir=Path("balanced")),
        "mlflow": lambda: tracking.MlflowObserver(uri=uri),
    }
    for name, use in uses.items():
        if name == extra:
            continue
        try:
            use()
        except ValueError as error:
            if f"age-ml[{name}]" not in str(error):
                raise
        else:
            raise RuntimeError(
                f"The {name} extra is not needed, or it leaked into this environment"
            )
    if extra in ("tpe", "imbalance") and uses[extra]().best is None:
        raise RuntimeError(f"The {extra} extra could not complete a search")

    result = api.run(frame, spec, runs_dir=Path("runs"))
    if extra == "mlflow" and not tracking.log_run(result, uri=uri):
        raise RuntimeError("The mlflow extra could not track a run")
    if api.load_run(result.directory) != result or result.final_evaluation is None:
        raise RuntimeError("The installed wheel could not run and recover a pipeline")
    print(f"Pipeline ran from the installed wheel: {result.best.score:.2f}")


def main() -> int:
    """Verify installed identity, type marker, resource data and environment isolation."""
    distribution, expected_version, module_name, extra = sys.argv[1:]
    package = importlib.import_module(module_name)
    actual_version = importlib.metadata.version(distribution)
    if actual_version != expected_version or package.__version__ != expected_version:
        raise RuntimeError("Installed distribution and module versions disagree")
    if package.__file__ is None:
        raise RuntimeError("The installed package has no file location")
    package_file = Path(package.__file__).resolve()
    if not package_file.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f"Imported package is outside the isolated environment: {package_file}")
    resources = importlib.resources.files(module_name)
    if not resources.joinpath("py.typed").is_file():
        raise RuntimeError("The wheel omitted py.typed")
    metadata = json.loads(resources.joinpath("resources", "bootstrap.json").read_text("utf-8"))
    if metadata["distribution"] != distribution or metadata["schema_version"] != 1:
        raise RuntimeError("The wheel contains incorrect bootstrap metadata")
    module_resources = importlib.import_module(f"{module_name}.resources")
    if module_resources.FILE_BOOTSTRAP.read_bytes() != (
        resources.joinpath("resources", "bootstrap.json").read_bytes()
    ):
        raise RuntimeError("Packaged resource constant points to different bytes")
    for development_module in ("pytest", "mypy", "ruff", "coverage", "poethepoet", "hypothesis"):
        if importlib.util.find_spec(development_module) is not None:
            raise RuntimeError(
                f"Development dependency leaked into wheel environment: {development_module}"
            )
    run_pipeline(extra)
    print(
        f"Verified installed package, typing marker and resources: {distribution} {actual_version}"
        f", extra: {extra or 'none'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
