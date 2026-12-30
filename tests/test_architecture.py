"""Packages depend only on those before them, and enter each other through their fronts."""

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

import ageml

ROOT = Path(ageml.__file__).parent
# From the inside out. A name may import those before it, never those after.
LAYERS = (
    *("defaults", "resources", "domain", "factory", "estimators", "sampling", "components", "llm"),
    *("specification", "assistance", "pipelines", "planning", "search", "evaluation", "execution"),
    *("runs", "tracking", "api", "cli", "__main__"),
)
FILES = sorted(file for file in ROOT.rglob("*.py") if file != ROOT / "__init__.py")


def imported(file: Path) -> Iterator[str]:
    """The AGE-ML modules a file names, such as `llm.records`, wherever it imports them."""
    for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module == "ageml":
            yield from (alias.name for alias in node.names if not alias.name.startswith("__"))
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("ageml."):
            yield (node.module or "").removeprefix("ageml.")


def owner(file: Path) -> str:
    return file.relative_to(ROOT).with_suffix("").parts[0]


def test_every_module_has_a_layer() -> None:
    assert {owner(file) for file in FILES} == set(LAYERS)


@pytest.mark.parametrize("file", FILES, ids=lambda file: file.relative_to(ROOT).as_posix())
def test_dependencies_point_inward(file: Path) -> None:
    mine = owner(file)
    for name in imported(file):
        package, _, inside = name.partition(".")
        assert LAYERS.index(package) <= LAYERS.index(mine), f"{mine} imports {name}"
        assert not inside or package == mine, f"import from ageml.{package}, not from ageml.{name}"
