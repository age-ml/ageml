"""Observe library import in a fresh interpreter, without pytest state."""

import importlib
import json
import logging
import os
import random
import sys
from pathlib import Path


def main() -> None:
    root_logger = logging.getLogger()
    handlers_before = tuple(root_logger.handlers)
    level_before = root_logger.level
    environment_before = dict(os.environ)
    files_before = set(Path.cwd().iterdir())
    random_before = random.getstate()
    importlib.import_module("ageml")
    integrations = ("mlflow", "langchain", "ollama", "optuna", "google.genai")
    imported = sorted(
        name
        for name in sys.modules
        if any(name == prefix or name.startswith(f"{prefix}.") for prefix in integrations)
    )
    print(
        json.dumps(
            {
                "files_unchanged": set(Path.cwd().iterdir()) == files_before,
                "environment_unchanged": dict(os.environ) == environment_before,
                "root_logging_unchanged": (
                    tuple(root_logger.handlers) == handlers_before
                    and root_logger.level == level_before
                ),
                "random_state_unchanged": random.getstate() == random_before,
                "optional_integrations_imported": imported,
            }
        )
    )


if __name__ == "__main__":
    main()
