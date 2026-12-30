"""Components that no library has: described by a person and written by a language model.

Their source travels with the specification and the run that use them. Knowing a component never
runs its source; only a worker does, in a container.
"""

import ast
import re
from functools import cache
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, Field

from ageml.components.registry import Component
from ageml.domain import ColumnKind, Record, Task, Value

DIR_WRITTEN = "ageml_written"  # the package that workers find them in
REQUIREMENT = r"[A-Za-z0-9][\w.-]*(\[[\w,.-]+\])?(==[\w.+!-]+)?"
SUFFIXES: tuple[tuple[str, Task], ...] = (
    ("classifier", "classification"),
    ("regressor", "regression"),
    ("clusterer", "clustering"),
)
WRITTEN: dict[str, "Written"] = {}


def _readable(source: str) -> str:
    try:
        ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
        raise ValueError(f"the source cannot be read: {error}") from None
    return source


class Written(Record):
    """A component by description, by the library it adapts, or both, and its source if it has one.

    Its identity is its content, so another source is another component.
    """

    name: str = Field(pattern=r"^[A-Za-z_]\w*$")
    describe: str | None = Field(default=None, min_length=1)
    runtime: str | None = Field(default=None, pattern=f"^{REQUIREMENT}$")  # as pip names it
    task: Task | None = None  # what a model performs; a transformer has none
    parameters: tuple[str, ...] = ()
    source: Annotated[str, AfterValidator(_readable)] | None = None
    # As its tests found:
    accepts: tuple[ColumnKind, ...] = ("numeric", "categorical", "datetime", "text")
    produces: ColumnKind | None = None  # none if columns stay as they are
    missing: Literal["removes", "keeps", "rejects"] = "rejects"
    reviewed: bool = False  # by a person
    refused: str | None = None  # why it has no source and will not get one

    def model_post_init(self, _: Any) -> None:
        # Known from here on to whoever finds its name in a plan. Nothing is imported or run.
        WRITTEN[self.candidate_id] = self

    @property
    def candidate_id(self) -> str:
        return f"{self.name}@{self.fingerprint[:12]}"

    @property
    def class_name(self) -> str:
        return "".join(part[:1].upper() + part[1:] for part in self.name.split("_"))

    @property
    def module(self) -> str:
        return f"{DIR_WRITTEN}.m{self.fingerprint[:12]}"

    @property
    def arguments(self) -> dict[str, ast.expr | None]:
        """The constructor's parameters and defaults, read without running anything."""
        for item in ast.parse(self.source or "").body:
            if isinstance(item, ast.ClassDef) and item.name == self.class_name:
                for method in item.body:
                    if isinstance(method, ast.FunctionDef) and method.name == "__init__":
                        names = [a.arg for a in method.args.args[1:]]
                        given = method.args.defaults
                        padded = [*[None] * (len(names) - len(given)), *given]
                        found = dict(zip(names, padded, strict=True))
                        only = zip(method.args.kwonlyargs, method.args.kw_defaults, strict=True)
                        return found | {a.arg: default for a, default in only}
        return {}

    def default(self, name: str) -> str:
        found = self.arguments.get(name)
        return ast.unparse(found) if found is not None else "unknown until it is written"

    def updated(self, **fields: Any) -> "Written":
        """Another component, known by its own name; `model_copy` would leave it unknown."""
        return Written.model_validate({**dict(self), **fields})

    @property
    def component(self) -> Component:
        return _described(self)


@cache
def _described(item: Written) -> Component:
    return Component(
        candidate_id=item.candidate_id,
        path=f"{item.module}.{item.class_name}",
        parameters=dict.fromkeys(item.parameters, Value),
        accepts=frozenset(item.accepts),
        produces=item.produces,
        estimates=item.task,
        seed_parameter="random_state" if "random_state" in item.arguments else None,
        missing=item.missing,
        probabilities="def predict_proba(" in (item.source or ""),
        refused=item.refused,
    )


def task_of(name: str) -> Task | None:
    """What a model performs according to its name, such as `tabnet_classifier`."""
    folded = re.sub(r"[\W_]", "", name).lower()
    return next((task for suffix, task in SUFFIXES if folded.endswith(suffix)), None)
