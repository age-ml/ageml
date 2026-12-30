"""Build the image of ContainerBackend from this checkout and the locked runtime packages."""

import argparse
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*command: str) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="localhost/ageml-worker")
    parser.add_argument("--base", help="a glibc image with Python 3.12, instead of the default")
    arguments = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="ageml-image-") as directory:
        context = Path(directory)
        locked = str(context / "requirements.txt")
        run(
            *["uv", "export", "-q", "--locked", "--no-default-groups", "--no-emit-project"],
            # Workers never talk to language models.
            *["--prune=langchain", "--prune=langchain-ollama"],
            *["--extra=imbalance", "-o"],
            locked,
        )
        run("uv", "build", "-q", "--wheel", "--out-dir", directory)
        (wheel,) = context.glob("*.whl")
        install = ("uv", "pip", "install", "-q", "--target", str(context / "site"))
        run(*install, "--python-version=3.12", "--only-binary=:all:", "-r", locked)
        run(*install, "--no-deps", str(wheel))
        base = [f"--build-arg=BASE={arguments.base}"] if arguments.base else []
        file = f"--file={ROOT / 'scripts' / 'worker.Containerfile'}"
        run("podman", "build", "--network=none", file, f"--tag={arguments.tag}", *base, directory)


if __name__ == "__main__":
    main()
