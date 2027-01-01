"""Settings and where their values come from.

Every setting has one path, such as `llm.model`, that also names its environment variable
(`AGEML_LLM_MODEL`) and its option (`--llm-model`). An option outranks the environment, which
outranks `.env`, the specification and the values in `defaults`.
"""

import re
import types
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Annotated, Any, NamedTuple, get_args, get_origin

from pydantic import Field, TypeAdapter, ValidationError

from ageml import defaults
from ageml.domain import EvaluationPolicy, Record
from ageml.llm import LLM
from ageml.specification import (
    Assistance,
    Budget,
    Execution,
    GenerationPolicy,
    SearchPolicy,
    Seeds,
)

PREFIX = "AGEML_"
FILE_ENV = ".env"


class Machine(Record):
    """Settings of this machine, which no specification contains."""

    image: str | None = defaults.IMAGE
    nomad: Annotated[int, Field(ge=1)] | None = defaults.NOMAD
    nomad_image: str | None = defaults.NOMAD_IMAGE
    nomad_memory: int = Field(default=defaults.NOMAD_MEMORY, ge=256)
    allow_libraries: tuple[str, ...] = defaults.ALLOW_LIBRARIES
    home: str = defaults.HOME
    runs_dir: str | None = defaults.RUNS_DIR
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
            plain = get_args(self.type)[0] if get_origin(self.type) is Annotated else self.type
            if get_origin(plain) is tuple and raw.strip().lower() == "none":
                raw = ()
            elif get_origin(plain) is tuple:
                raw = tuple(part.strip() for part in raw.strip(" []").split(",") if part.strip())
        try:
            return TypeAdapter(self.type).validate_python(raw)
        except ValidationError as error:
            raise ValueError(f"{source}: {error.errors()[0]['msg']}") from None


class Resolved(NamedTuple):
    value: Any
    source: str


SECTIONS: Mapping[str, type[Record]] = {
    "evaluation": EvaluationPolicy,
    "budget": Budget,
    "seeds": Seeds,
    "search": SearchPolicy,
    "execution": Execution,
    "generation": GenerationPolicy,
    "assistance": Assistance,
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
    if value == ():
        return "none"
    if isinstance(value, tuple):
        return ",".join(map(str, value))
    return "none" if value is None else str(value)
