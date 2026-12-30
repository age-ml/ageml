"""Tests of a component that a model wrote. They run in a worker, where it can do no harm."""

import inspect
import pickle
import pkgutil
import re
import sys
import traceback
from collections.abc import Callable, Mapping
from contextlib import suppress
from importlib import import_module
from importlib.metadata import PackageNotFoundError, packages_distributions, version
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from ageml.components import DIR_WRITTEN, Written, folded
from ageml.domain import ColumnKind, Failure, Success, Task, Value

FILE = "<written component>"
ROWS, HELD_OUT = 200, 50
CHANCE = {"classification": 0.75, "regression": 0.3}  # accuracy and r2 on an easy problem
MAX_MODULES = 60
MAX_DOC = 6000


def install(written: tuple[Written, ...]) -> None:
    """Make written components importable in this process, for pipelines and saved models."""
    parent = sys.modules.setdefault(DIR_WRITTEN, ModuleType(DIR_WRITTEN))
    parent.__path__ = []
    for item in written:
        if item.source is not None and item.module not in sys.modules:
            module = ModuleType(item.module)
            sys.modules[item.module] = module
            exec(compile(item.source, FILE, "exec"), module.__dict__)


def look(item: Written) -> Success | Failure:
    """What a library says of the class that a component is named after."""
    requirement = re.split(r"[\[=]", item.runtime or "")[0]
    wanted = item.runtime.partition("==")[2] if item.runtime else ""

    def plain(name: str) -> str:
        return re.sub(r"[-_.]+", "-", name).lower()

    try:
        installed = version(requirement)
    except PackageNotFoundError:
        message = f"{requirement} is not in the worker image; build it with --install"
        return Failure(kind="invalid-configuration", message=message)
    if wanted and installed != wanted:
        message = f"the worker image has {requirement} {installed}, not {wanted}"
        return Failure(kind="invalid-configuration", message=message)
    roots = [
        name
        for name, owners in packages_distributions().items()
        if plain(requirement) in map(plain, owners) and name.isidentifier() and name[0] != "_"
    ]
    names = [*roots]
    for root in roots:
        with suppress(Exception):
            inside = pkgutil.iter_modules(import_module(root).__path__, f"{root}.")
            names += [module.name for module in inside if "._" not in module.name]
    classes: dict[str, Any] = {}
    for name in names[:MAX_MODULES]:
        with suppress(BaseException):  # whatever importing part of a library does
            for title, item_found in vars(import_module(name)).items():
                if (
                    inspect.isclass(item_found)
                    and title[0] != "_"
                    and item_found.__module__.startswith(name)
                ):
                    classes.setdefault(title, f"{name}.{title}")
    facts = {
        "version": installed,
        "imports": ", ".join(roots),
        "classes": ", ".join(sorted(classes.values()))[:MAX_DOC],
    }
    for title in [t for t in classes if folded(t) == folded(item.name)][:1]:
        module, _, _ = classes[title].rpartition(".")
        described = getattr(import_module(module), title)
        with suppress(TypeError, ValueError):
            facts["signature"] = f"{classes[title]}{inspect.signature(described)}"[:MAX_DOC]
        facts["documentation"] = (inspect.getdoc(described) or "")[:MAX_DOC]
    return Success(row_ids=(), labels=(), facts=facts)


def check(item: Written, values: Mapping[str, tuple[Value, ...]]) -> Success | Failure:
    """Try a component on made-up tables of the kinds of columns it will receive."""
    problems: list[str] = []

    def attempt(what: str, test: Callable[..., Any], *arguments: Any) -> Any:
        try:
            return test(*arguments)
        except Exception as error:
            trace = traceback.extract_tb(error.__traceback__)
            inside = [frame.lineno for frame in trace if frame.filename == FILE]
            where = f", at line {inside[-1]}" if inside else ""
            problems.append(f"{what}: {type(error).__name__}: {str(error)[:500]}{where}")
            return None

    try:
        install((item,))
        built = getattr(sys.modules[item.module], item.class_name)
    except Exception as error:
        return _refusal([f"importing: {type(error).__name__}: {error}"])
    seed = {"random_state": 0} if "random_state" in item.arguments else {}

    def make(**arguments: Any) -> Any:
        return built(**{**seed, **arguments})

    task = item.task
    attempt("sklearn.base.clone, with parameters and without", _cloned, make, values)
    made, missing = set(), set()
    for kind in item.accepts:
        table, target = example(kind, task)
        there = f"with {kind} columns"
        fitted = attempt(f"fitting {there}", _fitted, make(), table, target)
        if fitted is None:
            continue
        attempt(there, _behaves, task, make, fitted, table, target)
        made.add(attempt(there, _kind, task, fitted, table))
        if kind in ("numeric", "categorical"):
            attempt(f"{there} in a numpy array", _as_array, task, make(), table, target)
            missing.add(_missing(task, make, table, target))
        for name, options in values.items():
            for value in options:
                what = f"{name}={value!r} {there}"
                other = attempt(what, _fitted, make(**{name: value}), table, target)
                if other is not None:
                    attempt(what, _apply, task, other, table)
    if problems:
        return _refusal(problems)
    facts = {
        "produces": "numeric" if made == {"numeric"} else "",
        "missing": next((m for m in ("rejects", "keeps", "removes") if m in missing), "rejects"),
    }
    return Success(row_ids=(), labels=(), facts=facts)


def _refusal(problems: list[str]) -> Failure:
    return Failure(kind="code-defect", message="\n".join(dict.fromkeys(problems)))


def example(kind: ColumnKind, task: Task | None) -> tuple[pd.DataFrame, "pd.Series | None"]:
    """An easy problem: what to predict follows from the first column or two."""
    rng = np.random.default_rng(0)
    signal = rng.choice([-1.0, 1.0], ROWS)
    noise = rng.normal(0, 0.3, ROWS)
    words = np.where(signal > 0, "red", "blue").astype(object)
    columns: dict[str, Any]
    if kind == "numeric":
        columns = {"a": signal * 2 + noise, "b": signal + noise, "c": rng.normal(5, 40, ROWS)}
    elif kind == "categorical":
        columns = {
            "a": words,
            "b": rng.choice(["x", "y", "z", "rare one"], ROWS, p=[0.5, 0.3, 0.18, 0.02]),
        }
    elif kind == "datetime":
        days = pd.to_timedelta(np.where(signal > 0, 400, 0) + rng.integers(0, 300, ROWS), unit="D")
        columns = {"a": pd.Timestamp("2020-01-01") + days}
    else:
        endings = rng.choice(["today", "in the end", "of all"], ROWS)
        columns = {"a": [f"a {word} thing {end}" for word, end in zip(words, endings, strict=True)]}
    table = pd.DataFrame(columns)
    if task == "clustering":
        return table, None
    if task == "regression":
        return table, pd.Series(signal * 10 + noise, name="target")
    return table, pd.Series(np.where(signal > 0, "yes", "no"), name="target")


def _fitted(component: Any, table: pd.DataFrame, target: "pd.Series | None") -> Any:
    held = table.iloc[:-HELD_OUT]
    before = held.copy(deep=True)
    fitted = component.fit(held, None if target is None else target.iloc[:-HELD_OUT])
    _require(fitted is component, "fit must return self")
    pd.testing.assert_frame_equal(held, before, obj="the table given to fit, which must not change")
    return fitted


def _apply(task: Task | None, fitted: Any, table: Any) -> Any:
    found = fitted.transform(table) if task is None else fitted.predict(table)
    found = np.asarray(found.toarray() if hasattr(found, "toarray") else found)
    _require(len(found) == len(table), f"{len(found)} rows came out of {len(table)}")
    _require(found.ndim == (2 if task is None else 1), f"the result has {found.ndim} dimensions")
    return found


def _behaves(
    task: Task | None,
    make: Callable[..., Any],
    fitted: Any,
    table: pd.DataFrame,
    target: "pd.Series | None",
) -> None:
    new = table.iloc[-HELD_OUT:]
    found = _apply(task, fitted, new)
    backwards = _apply(task, fitted, new.iloc[::-1])[::-1]
    _same(found, backwards, "the result for a row depends on the other rows of its batch")
    _same(found, _apply(task, fitted, new), "the same call gives different results")
    again = _fitted(make(), table, target)
    _same(found, _apply(task, again, new), "fitting twice on the same rows gives different results")
    _same(
        found, _apply(task, pickle.loads(pickle.dumps(fitted)), new), "saving changes the results"
    )
    if task == "clustering":
        _require(len(np.unique(found)) > 1, "all rows are in one group, though there are two")
    if task is None or target is None:
        return
    truth = target.iloc[-HELD_OUT:].to_numpy()
    if task == "classification":
        _require(
            set(found.tolist()) <= {"yes", "no"}, "predict must return the labels given to fit"
        )
        score = float(np.mean(found == truth))
        if hasattr(fitted, "predict_proba"):
            chances = np.asarray(fitted.predict_proba(new), dtype=float)
            _require(chances.shape == (len(new), len(fitted.classes_)), "one probability a class")
            _require(np.allclose(chances.sum(axis=1), 1, atol=1e-3), "probabilities must sum to 1")
    else:
        spread = float(np.sum((truth - truth.mean()) ** 2))
        score = 1 - float(np.sum((truth - found.astype(float)) ** 2)) / spread
    _require(score > CHANCE[task], f"it learns almost nothing from an easy table ({score:.2f})")


def _as_array(
    task: Task | None, component: Any, table: pd.DataFrame, target: "pd.Series | None"
) -> None:
    """Within a pipeline, what comes out of the step before is an array."""
    rows = table.to_numpy()
    _apply(task, component.fit(rows, None if target is None else target.to_numpy()), rows)


def _kind(task: Task | None, fitted: Any, table: pd.DataFrame) -> str:
    if task is not None:
        return ""
    try:
        numbers = _apply(task, fitted, table).astype(float)
    except (TypeError, ValueError):
        return ""
    _require(bool(np.isfinite(numbers).all()), "numbers that are missing or infinite came out")
    return "numeric"


def _missing(
    task: Task | None, make: Callable[..., Any], table: pd.DataFrame, target: "pd.Series | None"
) -> str:
    holes = table.copy()
    holes.iloc[::7, 0] = np.nan
    try:
        found = _apply(task, _fitted(make(), holes, target), holes)
    except Exception:
        return "rejects"
    return "keeps" if task is not None or pd.isna(found).any() else "removes"


def _cloned(make: Callable[..., Any], values: Mapping[str, tuple[Value, ...]]) -> None:
    from sklearn.base import clone

    for arguments in ({}, {name: options[0] for name, options in values.items() if options}):
        copy = clone(make(**arguments))
        for name, value in arguments.items():
            _require(copy.get_params(deep=False)[name] == value, f"{name} is lost")


def _same(one: Any, other: Any, message: str) -> None:
    equal = one.dtype.kind in "fc" and other.dtype.kind in "fc"
    alike = np.allclose(one, other, equal_nan=True) if equal else (one == other).all()
    _require(bool(alike), message)


def _require(holds: bool, message: str) -> None:
    if not holds:
        raise ValueError(message)
