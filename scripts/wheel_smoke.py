"""Build and smoke-test the wheel in a fresh runtime-only environment."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


def run(command: list[str], cwd: Path, env: dict[str, str]) -> str:
    """Run one checked command without shell interpolation."""
    result = subprocess.run(command, cwd=cwd, env=env, check=False, capture_output=True, text=True)
    if result.stdout.strip():
        print(result.stdout.strip())
    if result.stderr.strip():
        print(result.stderr.strip(), file=sys.stderr)
    result.check_returncode()
    return result.stdout


def probe(
    root: Path,
    temporary: Path,
    wheel: Path,
    project: dict[str, Any],
    module: str,
    extra: str,
    env: dict[str, str],
) -> tuple[Path, Path]:
    """Install the wheel with at most one extra in its own environment and exercise it."""
    environment = temporary / f"runtime-{extra}"
    working = temporary / f"work-{extra}"
    working.mkdir()
    uv = str(shutil.which("uv"))
    # The lock supplies the exact runtime dependencies without consulting an index.
    run(
        [
            uv,
            "sync",
            "--offline",
            "--locked",
            "--python",
            sys.executable,
            "--no-default-groups",
            "--no-install-project",
            *(["--extra", extra] if extra else []),
        ],
        root,
        env | {"UV_PROJECT_ENVIRONMENT": str(environment)},
    )
    executables = environment / ("Scripts" if os.name == "nt" else "bin")
    python = executables / ("python.exe" if os.name == "nt" else "python")
    install = [uv, "pip", "install", "--offline", "--no-deps", "--python", str(python), str(wheel)]
    run(install, working, env)
    script = working / "wheel_probe.py"
    shutil.copyfile(root / "scripts" / "wheel_probe.py", script)
    identity = [project["name"], project["version"], module]
    # MLflow's lightweight client only has a file store to offer without a server.
    quiet = {"MLFLOW_ALLOW_FILE_STORE": "true", "MLFLOW_DISABLE_TELEMETRY": "true"}
    run([str(python), "-I", str(script), *identity, extra], working, env | quiet)
    return environment, working


def main() -> int:
    """Check packaging independently of the source checkout and development tools."""
    root = Path(__file__).resolve().parents[1]
    with (root / "pyproject.toml").open("rb") as stream:
        config = tomllib.load(stream)
    project = config["project"]
    backend = config["tool"]["uv"]["build-backend"]
    distribution = project["name"]
    version = project["version"]
    module = backend["module-name"]
    scripts = project["scripts"]
    if not all(isinstance(item, str) for item in (distribution, version, module)):
        raise TypeError("Project name, version and module-name must be strings")
    if not isinstance(scripts, dict) or not all(isinstance(key, str) for key in scripts):
        raise TypeError("Project scripts must be a mapping with string names")
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv must be available on PATH")
    env = dict(os.environ)
    for name in (
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "PYTHONPATH",
        "PYTHONHOME",
        "UV_PROJECT",
        "UV_PROJECT_ENVIRONMENT",
        "UV_WORKING_DIR",
        "UV_PYTHON",
    ):
        env.pop(name, None)
    env["UV_OFFLINE"] = "1"
    env["UV_PYTHON_DOWNLOADS"] = "never"
    with tempfile.TemporaryDirectory(prefix="ageml-wheel-") as directory:
        temporary = Path(directory).resolve()
        if temporary.is_relative_to(root):
            raise RuntimeError(
                "The wheel smoke-test temporary directory must be outside the checkout"
            )
        wheel_dir = temporary / "wheels"
        run(
            [
                uv,
                "build",
                "--offline",
                "--wheel",
                "--python",
                sys.executable,
                "--out-dir",
                str(wheel_dir),
            ],
            root,
            env,
        )
        wheels = list(wheel_dir.glob("*.whl"))
        if len(wheels) != 1:
            raise RuntimeError(f"Expected exactly one wheel, found {len(wheels)}")
        extras = ("", *project.get("optional-dependencies", {}))
        with ThreadPoolExecutor() as pool:
            environments = list(
                pool.map(
                    lambda extra: probe(root, temporary, wheels[0], project, module, extra, env),
                    extras,
                )
            )
        environment, working = environments[0]
        executables = environment / ("Scripts" if os.name == "nt" else "bin")
        python = executables / ("python.exe" if os.name == "nt" else "python")
        for arguments in (["--help"], ["--version"]):
            result = run([str(python), "-I", "-m", module, *arguments], working, env)
            if arguments == ["--version"] and version not in result:
                raise RuntimeError("Module CLI did not report the installed version")
        for command in scripts:
            executable = executables / (f"{command}.exe" if os.name == "nt" else command)
            for arguments in (["--help"], ["--version"]):
                result = run([str(executable), *arguments], working, env)
                if arguments == ["--version"] and version not in result:
                    raise RuntimeError(f"{command} did not report the installed version")
    print(f"Installed-wheel smoke passed: {distribution} {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
