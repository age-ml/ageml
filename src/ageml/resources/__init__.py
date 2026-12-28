"""Paths to resources distributed with the AGE-ML wheel."""

from pathlib import Path

DIR_RESOURCES = Path(__file__).parent
DIR_TEMPLATES = DIR_RESOURCES / "templates"
FILE_BOOTSTRAP = DIR_RESOURCES / "bootstrap.json"
FILE_SEQUENTIAL_TEMPLATE = DIR_TEMPLATES / "sequential.py.jinja"

__all__ = ["DIR_RESOURCES", "DIR_TEMPLATES", "FILE_BOOTSTRAP", "FILE_SEQUENTIAL_TEMPLATE"]
