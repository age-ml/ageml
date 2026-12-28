"""Contracts for the installed AGE-ML bootstrap."""

import importlib.metadata
import importlib.resources
import json
import subprocess
import sys
from pathlib import Path

import pytest

import ageml
from ageml import resources
from ageml.__main__ import main


def test_distribution_identity() -> None:
    assert ageml.__version__ == importlib.metadata.version("age-ml")
    assert ageml.logger.name == "ageml"


def test_packaged_resources() -> None:
    package_files = importlib.resources.files("ageml")
    assert package_files.joinpath("py.typed").is_file()
    metadata_file = package_files.joinpath("resources", "bootstrap.json")
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    assert metadata["distribution"] == "age-ml"
    assert metadata["stage"] == "S0"
    assert metadata["schema_version"] == 1
    assert resources.FILE_BOOTSTRAP.read_bytes() == metadata_file.read_bytes()


def test_default_cli_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    output = capsys.readouterr()
    assert "usage: ageml" in output.out
    assert "--version" in output.out
    assert output.err == ""


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as result:
        main(["--version"])
    assert result.value.code == 0
    assert capsys.readouterr().out.strip() == f"age-ml {ageml.__version__}"


def test_unsupported_command_rejects(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as result:
        main(["run"])
    assert result.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_module_entrypoint_outside_checkout(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-I", "-m", "ageml", "--version"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == f"age-ml {ageml.__version__}"
    assert result.stderr == ""


def test_import_has_no_process_side_effects(tmp_path: Path) -> None:
    probe = Path(__file__).parent / "probes" / "import_purity.py"
    result = subprocess.run(
        [sys.executable, "-I", str(probe)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout) == {
        "files_unchanged": True,
        "environment_unchanged": True,
        "root_logging_unchanged": True,
        "random_state_unchanged": True,
        "optional_integrations_imported": [],
    }
    assert result.stderr == ""
