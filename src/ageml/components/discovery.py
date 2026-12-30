"""Components named by the path of their class, described by what the class says of itself."""

import inspect
import re
from collections.abc import Iterable, Iterator, Mapping
from functools import cache
from importlib import import_module
from numbers import Integral, Real
from typing import Annotated, Any, Literal

from annotated_types import Ge, Gt, Le, Lt

from ageml.components.registry import CATEGORICAL, NUMERIC, Component
from ageml.domain import Task, Value

DECLARATION = "__ageml__"  # a class attribute: fields of Component that the class cannot reveal
DECLARED = {"accepts", "produces", "estimates", "task", "missing", "probabilities"}
CONTROLLED = {"n_jobs", "verbose"}  # AGE-ML sets the threads and collects the output
PATH = re.compile(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)+")
ESTIMATES: Mapping[str | None, Task] = {
    "classifier": "classification",
    "regressor": "regression",
    "clusterer": "clustering",
}

OWN = frozenset({"sklearn", "imblearn"})
_allowed = {*OWN}


def allow_libraries(*names: str) -> None:
    """Let specifications name classes of these importable packages, in this process.

    Building a component runs its code, so this is for whoever runs AGE-ML to decide, never for
    a specification.
    """
    if unusable := [name for name in names if not name.isidentifier()]:
        raise ValueError(f"not the name of an importable package: {', '.join(unusable)}")
    _allowed.update(names)


def external_libraries(candidate_ids: Iterable[str]) -> set[str]:
    """The packages that candidates come from, besides those AGE-ML is made with."""
    return {name.partition(".")[0] for name in candidate_ids if is_path(name)} - OWN


@cache
def named(name: str) -> str | None:
    """The path of the scikit-learn class that a name such as `extra_trees_classifier` means."""
    from sklearn.utils import all_estimators

    wanted = name.replace("_", "").lower()
    found = [item for title, item in all_estimators() if title.lower() == wanted]
    if not found:
        return None
    parts = found[0].__module__.split(".")
    public = [part for part in parts if not part.startswith("_")]  # where its users import it from
    return f"{'.'.join(public[:2])}.{found[0].__name__}"


def is_path(candidate_id: str) -> bool:
    return PATH.fullmatch(candidate_id) is not None


def discovered(path: str) -> Component:
    """Describe a class, importing it only if its library is allowed."""
    library = path.partition(".")[0]
    if library not in _allowed:
        raise ValueError(
            f"the library {library!r} is not allowed; if you trust its code, use "
            f"`--allow-libraries {library}` or AGEML_ALLOW_LIBRARIES"
        )
    return _described(path)


@cache
def _described(path: str) -> Component:
    from sklearn.utils import get_tags

    module, _, name = path.rpartition(".")
    try:
        built = getattr(import_module(module), name)
    except (ImportError, AttributeError) as error:
        raise ValueError(f"{path} cannot be imported: {error}") from None
    if not inspect.isclass(built) or not hasattr(built, "fit"):
        raise ValueError(f"{path} is not a class with a `fit` method")
    try:
        example: Any = built()
        names = example.get_params(deep=False)
        tags = get_tags(example)
    except Exception as error:  # whatever a constructor raises
        raise ValueError(f"{path} cannot be used without arguments: {error}") from None
    estimates = ESTIMATES.get(tags.estimator_type)
    if tags.estimator_type == "density_estimator" and hasattr(example, "predict"):
        estimates = "clustering"  # a mixture, which predicts the most likely part
    # Transformers for categories take nothing else, while models that say this also take numbers.
    categorical = tags.input_tags.categorical and not estimates
    found: dict[str, Any] = {
        "accepts": CATEGORICAL if categorical else NUMERIC,
        "produces": "numeric" if categorical else None,
        "estimates": estimates,
        "resamples": hasattr(example, "fit_resample"),
        "missing": "keeps" if tags.input_tags.allow_nan else "rejects",
        "probabilities": hasattr(example, "predict_proba"),
        "seed_parameter": "random_state" if "random_state" in names else None,
    }
    if found["resamples"]:
        found["task"] = "classification"
    if module.startswith("sklearn.impute"):
        found["missing"] = "removes"
    found |= _declared(built, path)
    does = "fit_resample" if found["resamples"] else "transform"
    if found["estimates"]:
        does = "predict"
    if not hasattr(example, does):
        raise ValueError(f"{path} has no `{does}` method, so new rows cannot go through it")
    rules = getattr(built, "_parameter_constraints", None) or {}
    parameters = {
        key: _type(rules[key]) if key in rules else Value
        for key in names
        if key not in CONTROLLED and key != found["seed_parameter"]
    }
    known = {key: kind for key, kind in parameters.items() if kind is not None}
    return Component(candidate_id=path, path=path, parameters=known, **found)


def _declared(built: type, path: str) -> dict[str, Any]:
    declared = dict(getattr(built, DECLARATION, {}))
    if unknown := declared.keys() - DECLARED:
        raise ValueError(f"{path}.{DECLARATION} has unknown entries: {', '.join(sorted(unknown))}")
    if "accepts" in declared:
        declared["accepts"] = frozenset(declared["accepts"])
    return declared


def _type(rules: Any) -> Any:
    """The values a specification can write among those scikit-learn's rules allow, if any."""
    kinds = list(_kinds(rules if isinstance(rules, list) else [rules]))
    if not kinds:
        return None
    union = kinds[0]
    for kind in kinds[1:]:
        union = union | kind
    return union


def _kinds(rules: list[Any]) -> Iterator[Any]:
    from sklearn.utils._param_validation import Interval, Options

    for rule in rules:
        if rule is None:
            yield None
        elif rule == "boolean" or rule is bool:
            yield bool
        elif isinstance(rule, Interval):
            yield _interval(rule)
        elif isinstance(rule, Options):  # StrOptions included
            if options := tuple(o for o in rule.options if isinstance(o, str | bool | int)):
                yield Literal[tuple(sorted(options, key=repr))]
        elif rule is Integral or rule is int:
            yield int
        elif rule is Real or rule is float:
            yield float
        elif rule is str:
            yield str
        elif rule == "array-like" or rule is tuple or rule is list:
            yield tuple[Value, ...]


def _interval(rule: Any) -> Any:
    kind = int if rule.type is Integral else float
    bounds: list[Any] = []
    if rule.left is not None:
        bounds.append((Ge if rule.closed in ("left", "both") else Gt)(rule.left))
    if rule.right is not None:
        bounds.append((Le if rule.closed in ("right", "both") else Lt)(rule.right))
    return Annotated[kind, *bounds] if bounds else kind
