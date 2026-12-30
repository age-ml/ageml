"""Paths to resources distributed with the AGE-ML wheel."""

from pathlib import Path

DIR_RESOURCES = Path(__file__).parent
DIR_TEMPLATES = DIR_RESOURCES / "templates"
DIR_PROMPTS = DIR_RESOURCES / "prompts"
DIR_EXAMPLES = DIR_RESOURCES / "examples"
FILE_BOOTSTRAP = DIR_RESOURCES / "bootstrap.json"
FILE_PIPELINE_TEMPLATE = DIR_TEMPLATES / "pipeline.py.jinja"
FILE_GENERATION_PROMPT = DIR_PROMPTS / "generate.txt.jinja"
FILE_JUDGMENT_PROMPT = DIR_PROMPTS / "judge.txt.jinja"
FILE_PREFERENCE_PROMPT = DIR_PROMPTS / "prefer.txt.jinja"
FILE_STATE_SCHEMA = DIR_RESOURCES / "state.sql"

__all__ = [
    "DIR_EXAMPLES",
    "DIR_PROMPTS",
    "DIR_RESOURCES",
    "DIR_TEMPLATES",
    "FILE_BOOTSTRAP",
    "FILE_GENERATION_PROMPT",
    "FILE_JUDGMENT_PROMPT",
    "FILE_PIPELINE_TEMPLATE",
    "FILE_PREFERENCE_PROMPT",
    "FILE_STATE_SCHEMA",
]
