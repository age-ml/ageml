"""The published references describe the code that ships."""

import inspect
import re
from pathlib import Path

import pandas as pd
import pytest
from ruamel.yaml import YAML

from ageml import api
from ageml.components import COMPONENTS
from ageml.runs import RunReport
from ageml.specification import Inputs, Specification, load_inputs, load_specification

DOCS = Path(__file__).parents[1] / "docs"
RECORDS = {"RepeatReport", "RevisionPreview", "RunReport"}


def read(name: str) -> str:
    return (DOCS / name).read_text(encoding="utf-8")


def test_every_operation_is_documented_with_real_parameters() -> None:
    rows = re.findall(r"^\| `(\w+)\((.*?)\)`", read("api.md"), re.MULTILINE)
    assert {name for name, _ in rows} == set(api.__all__) - RECORDS
    for name, arguments in rows:
        parameters = inspect.signature(getattr(api, name)).parameters
        shown = [argument.rstrip("=") for argument in arguments.split(", ")]
        assert set(shown) <= set(parameters)
        required = {n for n, p in parameters.items() if p.default is p.empty}
        assert required <= set(shown)


def test_documented_report_fields_exist() -> None:
    section = read("api.md").split("## Reports")[1].split("## ")[0]
    fields = re.findall(r"`(\w+)`", " ".join(re.findall(r"^\| (`.*?) \|", section, re.MULTILINE)))
    assert len(fields) > 10
    assert all(name in RunReport.model_fields or hasattr(RunReport, name) for name in fields)


def test_the_migration_guide_names_real_settings_and_components() -> None:
    text = read("migration.md")
    assert set(re.findall(r"`(\w+@\d+)`", text)) <= set(COMPONENTS)
    targets = re.findall(r"`(\w+)\.(\w+)", "\n".join(re.findall(r"^\|.*?\|(.*)\|$", text, re.M)))
    schema = Specification.model_json_schema()
    checked = 0
    for section, name in targets:
        if section not in schema["properties"]:
            continue
        found = str(schema["properties"][section])
        definition = re.search(r"#/\$defs/(\w+)", found)
        assert definition is not None
        assert name in schema["$defs"][definition[1]]["properties"], f"{section}.{name}"
        checked += 1
    assert checked > 15


def test_the_migrated_example_is_a_valid_specification() -> None:
    (example,) = re.findall(r"~~~yaml\n# 6\n(.*?)~~~", read("migration.md"), re.DOTALL)
    assert load_specification("version: 1\n" + example).constraints


@pytest.mark.parametrize("name", ["api.md", "migration.md", "specification.md"])
def test_yaml_examples_use_known_fields_and_links_resolve(name: str) -> None:
    text = read(name)
    for block in re.findall(r"~~~yaml\n(.*?)~~~", text, re.DOTALL):
        if "\ntarget: " in block:
            assert load_inputs(block).target
            continue
        content = YAML(typ="safe", pure=True).load(block)
        if not block.startswith("# 5") and "max_iter" not in content:
            assert set(content) <= set(Specification.model_fields)
    for target, anchor in re.findall(r"\]\(([\w-]+\.md)#?([\w-]*)\)", text):
        headings = re.findall(r"^#+ (.*)$", read(target), re.MULTILINE)
        assert not anchor or anchor in {h.lower().replace(" ", "-") for h in headings}


def test_the_specification_in_the_readme_runs_and_is_easy_to_read(tmp_path: Path) -> None:
    text = (DOCS.parent / "README.md").read_text(encoding="utf-8")
    (example,) = re.findall(r"~~~yaml\n(version.*?)~~~", text, re.DOTALL)
    assert "@" not in example
    ages = [float(20 + i % 50) for i in range(120)]
    data = pd.DataFrame(
        {
            "age": ages,
            "income": [None if i % 9 == 0 else float(i % 17) for i in range(120)],
            "country": ["it", "fr", "de"] * 40,
            "churned": ["yes" if age > 45 else "no" for age in ages],
        }
    )
    spec = load_specification(example, {"budget.trials": 2})
    assert api.run(data, spec, Inputs(target="churned"), runs_dir=tmp_path).best is not None
