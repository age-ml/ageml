"""AGE-ML's public package identity; importing it has no runtime side effects."""

import logging
from importlib.metadata import version

__version__ = version("age-ml")
logger = logging.getLogger(__name__)

__all__ = ["__version__", "logger"]
