"""Settings come from options, the environment, `.env`, the specification and defaults, in order."""

import re
from pathlib import Path

import pandas as pd
import pytest

from ageml import api, defaults
from ageml.__main__ import main
from ageml.cli.settings import SPECIFIED, read_env_file, resolve
from ageml.domain import seconds
from ageml.resources import DIR_EXAMPLES
from ageml.specification import Budget, load_specification

EXAMPLE = DIR_EXAMPLES / "mixed-classification.yaml"
ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("90s", 90),
        ("30m", 1800),
        ("1h30m", 5400),
        ("1h 30m", 5400),
        ("1.5h", 5400),
        ("2d", 172800),
        ("500ms", 0.5),
        ("45", 45),
        (45, 45),
        (0.5, 0.5),
    ],
)
def test_durations_accept_units(text: object, expected: float) -> None:
    assert seconds(text) == expected
    assert Budget.model_validate({"max_time": text}).max_time == expected


@pytest.mark.parametrize("text", ["", "soon", "10 parsecs", "m", "-5s", "1h-5m", "0s", True])
def test_other_durations_are_refused(text: object) -> None:
    with pytest.raises(ValueError):
        Budget.model_validate({"max_time": text})


def test_options_outrank_the_environment() -> None:
    environment = {"AGEML_LLM_MODEL": "from-env", "AGEML_BUDGET_TRIALS": "7", "AGEML_LLM_SEED": ""}
    found = resolve({"llm.model": "from-option", "budget.trials": None}, environment)
    assert {path: item.value for path, item in found.items()} == {
        "llm.model": "from-option",
        "budget.trials": 7,
    }
    assert found["llm.model"].source == "--llm-model"
    assert found["budget.trials"].source == "AGEML_BUDGET_TRIALS"


def test_the_environment_outranks_the_specification_and_defaults_come_last() -> None:
    text = EXAMPLE.read_text(encoding="utf-8")
    plain = load_specification(text)
    changed = load_specification(
        text, {"evaluation.test_fraction": 0.3, "seeds.estimator": (3, 4), "llm.model": "m"}
    )
    assert changed.evaluation.test_fraction == 0.3
    assert changed.seeds.estimator == (3, 4)
    assert changed.evaluation.metric == plain.evaluation.metric
    assert changed.pipeline == plain.pipeline
    assert changed.llm is not None
    assert changed.llm.base_url == defaults.LLM_BASE_URL
    assert changed.budget.max_planning_time == defaults.MAX_PLANNING_TIME


def test_every_constant_of_a_specification_can_be_overridden() -> None:
    values = {
        "evaluation.metric": ("f1_macro", "f1_macro"),
        "evaluation.split_seed": ("4", 4),
        "evaluation.test_fraction": ("0.4", 0.4),
        "evaluation.folds": ("3", 3),
        "seeds.estimator": ("1, 2", (1, 2)),
        "budget.max_time": ("2h", 7200),
        "budget.fits": ("none", None),
        "execution.max_fit_time": ("5m", 300),
        "llm.model": ("1234", "1234"),
        "llm.base_url": ("http://10.0.0.1:11434", "http://10.0.0.1:11434"),
    }
    assert set(values) <= {setting.path for setting in SPECIFIED}
    found = resolve({path: text for path, (text, _) in values.items()}, {})
    assert {path: item.value for path, item in found.items()} == {
        path: value for path, (_, value) in values.items()
    }
    variables = [setting.variable for setting in SPECIFIED]
    options = [setting.option for setting in SPECIFIED]
    assert len(set(variables)) == len(variables) and len(set(options)) == len(options)


def test_a_bad_value_names_where_it_came_from() -> None:
    with pytest.raises(ValueError, match=r"AGEML_BUDGET_TRIALS: .*greater than"):
        resolve({}, {"AGEML_BUDGET_TRIALS": "0"})
    with pytest.raises(ValueError, match="--evaluation-folds"):
        resolve({"evaluation.folds": "five"}, {})


def test_env_files_never_replace_the_environment(tmp_path: Path) -> None:
    file = tmp_path / ".env"
    file.write_text(
        "# comment\n\nexport A=1\nB = two words  # note\nC='kept # here'\nD=\"q\"\nE=x#y\nF=\n",
        encoding="utf-8",
    )
    assert read_env_file(file) == {
        "A": "1",
        "B": "two words",
        "C": "kept # here",
        "D": "q",
        "E": "x#y",
        "F": "",
    }
    assert read_env_file(tmp_path / "absent") == {}
    file.write_text("fine=1\nnot a setting\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        read_env_file(file)


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, numeric_frame: pd.DataFrame) -> Path:
    monkeypatch.chdir(tmp_path)
    numeric_frame.to_csv(tmp_path / "data.csv", index=False)
    (tmp_path / "spec.yaml").write_text(
        """
version: 1
task: classification
columns: {target: target, numeric: [signal, noise]}
evaluation: {metric: accuracy, folds: 2}
budget: {trials: 3, plans: 10}
search: {strategy: random}
pipeline:
  - {id: imputer, candidates: [{use: simple_imputer@1}]}
  - id: model
    candidates:
      - {use: logistic_regression@1, parameters: {alpha: {low: 0.1, high: 1.0}}}
""",
        encoding="utf-8",
    )
    return tmp_path


def test_the_command_line_applies_every_level(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (project / ".env").write_text(
        "AGEML_BUDGET_TRIALS=1\nAGEML_EVALUATION_FOLDS=4\nAGEML_RUNS_DIR=elsewhere\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AGEML_EVALUATION_FOLDS", "3")
    command = ["run", "spec.yaml", "--data", "data.csv", "--evaluation-split-seed", "9"]
    assert main([*command, "--search-only"]) == 0
    (directory,) = (project / "elsewhere").iterdir()
    report = api.load_run(directory)
    assert report.request.budget.trials == 1  # .env over the specification
    assert report.request.evaluation.folds == 3  # environment over .env
    assert report.request.evaluation.split_seed == 9
    assert report.specification is not None  # the effective settings are what is recorded
    assert report.specification.evaluation == report.request.evaluation

    capsys.readouterr()
    assert main(["settings", "spec.yaml", "--budget-trials", "5"]) == 0
    shown = {line.split()[0]: line.split()[1:] for line in capsys.readouterr().out.splitlines()}
    assert shown["budget.trials"][:2] == ["5", "--budget-trials"]
    assert shown["evaluation.folds"][:2] == ["3", "AGEML_EVALUATION_FOLDS"]
    assert shown["search.strategy"][:2] == ["random", "specification"]
    assert shown["seeds.planning"][:2] == ["0", "default"]
    assert shown["budget.plans"][:2] == ["10", "specification"]  # declared in the file
    assert shown["runs_dir"][0] == "elsewhere"


def test_everything_defaults_to_one_folder(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for variable in ("HOME", "USERPROFILE"):  # the second is that of Windows
        monkeypatch.setenv(variable, str(project))
    monkeypatch.delenv("AGEML_HOME")
    assert main(["run", "spec.yaml", "--data", "data.csv", "--search-only"]) == 0
    (first,) = (project / ".ageml" / "runs").iterdir()
    assert str(first) in capsys.readouterr().out

    spec = load_specification(project / "spec.yaml")
    report = api.run(api.read_csv(project / "data.csv", spec), spec, finalize=False)
    assert report.directory.parent == first.parent
    repeated = load_specification(project / "spec.yaml", {"seeds.repeats": 2})
    data = api.read_csv(project / "data.csv", repeated)
    assert api.repeat(data, repeated, finalize=False).directory.parent == first.parent
    assert not (project / "~").exists()


def test_mistakes_in_settings_are_visible(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AGEML_BUGET_TRIALS", "1")
    assert main(["validate", "spec.yaml"]) == 0
    assert "AGEML_BUGET_TRIALS" in capsys.readouterr().err
    monkeypatch.setenv("AGEML_BUDGET_TRIALS", "many")
    assert main(["validate", "spec.yaml"]) == 2
    assert "AGEML_BUDGET_TRIALS" in capsys.readouterr().err


def test_the_published_template_lists_real_settings_with_their_defaults() -> None:
    from ageml.cli.settings import SETTINGS, shown

    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    listed = dict(re.findall(r"^# ?(AGEML_\w+)=(.*?)(?:  #.*)?$", text, re.MULTILINE))
    assert listed == {s.variable: shown(s.default) for s in SETTINGS}
