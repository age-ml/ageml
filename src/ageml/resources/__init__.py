"""Paths to resources distributed with the AGE-ML wheel."""

from pathlib import Path

DIR_RESOURCES = Path(__file__).parent
FILE_BOOTSTRAP = DIR_RESOURCES / "bootstrap.json"

__all__ = ["DIR_RESOURCES", "FILE_BOOTSTRAP"]
