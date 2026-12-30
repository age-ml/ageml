"""Settings and where their values come from.

Every setting has one path, such as `llm.model`, that also names its environment variable
(`AGEML_LLM_MODEL`) and its option (`--llm-model`). An option outranks the environment, which
outranks `.env`, the specification and the values in `defaults`.
"""

import re
import types
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple, get_args, get_origin

from pydantic import Field, TypeAdapter, ValidationError, model_validator

from ageml import defaults
from ageml.domain import Duration, EvaluationPlan, Record
from ageml.llm import LLM

PREFIX = "AGEML_"
FILE_ENV = ".env"


class Budget(Record):
    """Bounds on work; a trial is one configuration under one estimator seed."""

    trials: int = Field(default=defaults.TRIALS, ge=1)
    fits: int | None = Field(default=defaults.FITS, ge=1)
    max_time: Duration | None = Field(default=defaults.MAX_TIME, gt=0)
    plans: Annotated[int, Field(ge=1)] | None = defaults.PLANS
    max_planning_time: Duration = Field(default=defaults.MAX_PLANNING_TIME, gt=0)
    llm_requests: int = Field(default=defaults.LLM_REQUESTS, ge=1)  # retries and repairs included


class Seeds(Record):
    planning: int = defaults.PLANNING_SEED
    search: int = defaults.SEARCH_SEED
    estimator: tuple[Annotated[int, Field(ge=0)], ...] = Field(
        default=defaults.ESTIMATOR_SEEDS, min_length=1
    )
    final: Annotated[int, Field(ge=0)] | None = defaults.FINAL_SEED
    repeats: int = Field(default=defaults.REPEATS, ge=1)  # whole experiments, each reseeded

    @model_validator(mode="after")
    def _distinct(self) -> "Seeds":
        if len(set(self.estimator)) < len(self.estimator):
            raise ValueError("estimator seeds must be distinct")
        return self


class Execution(Record):
    """Local resources. Only infrastructure failures are retried."""

    workers: int = Field(default=defaults.WORKERS, ge=1)
    threads: int = Field(default=defaults.THREADS, ge=1)
    max_fit_time: Duration = Field(default=defaults.MAX_FIT_TIME, gt=0)
    max_attempts: int = Field(default=defaults.FIT_ATTEMPTS, ge=1)


class SearchPolicy(Record):
    """How values are chosen. Learning happens only between batches, so choices are repeatable."""

    strategy: Literal["grid", "random", "tpe"] = defaults.SEARCH_STRATEGY
    batch: int = Field(default=defaults.SEARCH_BATCH, ge=1)  # configurations between learning
    turns: Literal["equal", "adaptive"] = defaults.TURNS  # adaptive: more for plans that score well
    prioritizer: Literal["none", "llm"] = defaults.PRIORITIZER  # who says what to try first
    # Preferred plans at most; none for as many as exploration allows.
    shortlist: Annotated[int, Field(ge=1)] | None = defaults.SHORTLIST
    exploration: float = Field(
        default=defaults.EXPLORATION, gt=0, le=1
    )  # share of turns for all plans


class GenerationPolicy(Record):
    """Who writes the factories. LLM source runs only in an isolating backend."""

    source: Literal["template", "llm"] = defaults.SOURCE
    repairs: int = Field(default=defaults.REPAIRS, ge=0)


class Machine(Record):
    """Settings of this machine, which no specification contains."""

    runs_dir: str = defaults.RUNS_DIR
    image: str | None = defaults.IMAGE
    home: str = defaults.HOME
    track: bool | None = defaults.TRACK
    mlflow_uri: str | None = defaults.MLFLOW_URI
    mlflow_experiment: str | None = defaults.MLFLOW_EXPERIMENT


class Setting(NamedTuple):
    path: str
    type: Any
    default: Any  # None also when it is required

    @property
    def variable(self) -> str:
        return PREFIX + self.path.replace(".", "_").upper()

    @property
    def option(self) -> str:
        return "--" + re.sub(r"[._]", "-", self.path)

    def parse(self, raw: object, source: str) -> Any:
        """Convert the text of an option or variable; `none` clears an optional setting."""
        if isinstance(raw, str):
            if raw.strip().lower() == "none" and _optional(self.type):
                return None
            if get_origin(self.type) is Annotated and get_origin(get_args(self.type)[0]) is tuple:
                raw = tuple(part.strip() for part in raw.strip(" []").split(",") if part.strip())
        try:
            return TypeAdapter(self.type).validate_python(raw)
        except ValidationError as error:
            raise ValueError(f"{source}: {error.errors()[0]['msg']}") from None


class Resolved(NamedTuple):
    value: Any
    source: str


SECTIONS: Mapping[str, type[Record]] = {
    "evaluation": EvaluationPlan,
    "budget": Budget,
    "seeds": Seeds,
    "search": SearchPolicy,
    "execution": Execution,
    "generation": GenerationPolicy,
    "llm": LLM,
}


def _declared(model: type[Record], prefix: str = "") -> Iterator[Setting]:
    for name, field in model.model_fields.items():
        default = None if field.is_required() or field.default_factory else field.default
        yield Setting(prefix + name, field.rebuild_annotation(), default)


def _optional(annotation: Any) -> bool:
    if get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]
    return isinstance(annotation, types.UnionType) and type(None) in get_args(annotation)


SPECIFIED = tuple(s for name, model in SECTIONS.items() for s in _declared(model, f"{name}."))
LOCAL = tuple(_declared(Machine))
SETTINGS = LOCAL + SPECIFIED


def resolve(options: Mapping[str, object], environment: Mapping[str, str]) -> dict[str, Resolved]:
    """The settings given outside the specification, by path; empty variables are ignored."""
    found = {}
    for setting in SETTINGS:
        if (raw := options.get(setting.path)) is not None:
            source = setting.option
        elif raw := environment.get(setting.variable, "").strip():
            source = setting.variable
        else:
            continue
        found[setting.path] = Resolved(setting.parse(raw, source), source)
    return found


def unknown_variables(environment: Mapping[str, str]) -> list[str]:
    """Variables that look like settings but are none, which are probably misspelled."""
    known = {setting.variable for setting in SETTINGS}
    return sorted(name for name in environment if name.startswith(PREFIX) and name not in known)


def read_env_file(file: Path) -> dict[str, str]:
    """Read `NAME=value` lines, optionally quoted; there is no interpolation."""
    if not file.is_file():
        return {}
    values = {}
    for number, line in enumerate(file.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = re.fullmatch(
            r"""\s*(?:export\s+)?(\w+)\s*=\s*(?:"([^"]*)"|'([^']*)'|(.*?))(?:\s+#.*|\s*)""", line
        )
        if match is None:
            raise ValueError(f"{file}, line {number}: expected NAME=value")
        name, *quoted = match.groups()
        values[name] = next((value for value in quoted if value is not None), "")
    return values


def shown(value: object) -> str:
    """The text that an option or variable would need to give this value."""
    if isinstance(value, tuple):
        return ",".join(map(str, value))
    return "none" if value is None else str(value)
