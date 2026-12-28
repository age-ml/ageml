"""Command-line entry point for the AGE-ML bootstrap."""

import argparse
from collections.abc import Sequence

from ageml import __version__


def main(argv: Sequence[str] | None = None) -> int:
    """Display installed package information until the first pipeline slice is ready."""
    parser = argparse.ArgumentParser(
        prog="ageml",
        description="AGE-ML: specification-driven agentic AutoML (bootstrap).",
    )
    parser.add_argument("--version", action="version", version=f"age-ml {__version__}")
    parser.parse_args(argv)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
