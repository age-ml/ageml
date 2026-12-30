"""The `ageml` command, also as `python -m ageml`."""

from ageml.cli import main

__all__ = ["main"]

if __name__ == "__main__":
    raise SystemExit(main())
