"""A first look at a dataset by a model that sees names, types and counts, but no value.

It says which columns raise a privacy concern, before any other request can describe values, and
what fixed rules cannot tell about columns and the task.
"""

import json
from typing import Any, get_args

from ageml.llm import LLM, Ask, Completion, LLMFailure, prompted
from ageml.resources import FILE_COLUMNS_PROMPT
from ageml.specification import Advice, Exposure, Survey

PROMPT_ID = "columns@1"
MAX_LABELS = 150  # shortcut: later ones stay private and as read, ask in parts if tables need it


def consult(survey: Survey, llm: LLM, ask: Ask) -> Advice | LLMFailure:
    """Ask once about all columns; those that differ only by a number count as one."""
    shown = survey.readings[:MAX_LABELS]
    request = prompted(
        FILE_COLUMNS_PROMPT,
        prompt=PROMPT_ID,
        purpose="columns",
        subject=survey.fingerprint,
        llm=llm,
        schema=_schema(survey, [r.label for r in shown]),
        rows=survey.rows,
        target=survey.target,
        doubt=survey.task,
        columns="\n".join(
            json.dumps(r.model_dump(mode="json", exclude={"columns"}), ensure_ascii=False)
            for r in shown
        ),
    )
    reply = ask(request)
    if not isinstance(reply, Completion):
        return reply
    try:
        return Advice.model_validate_json(reply.text)
    except ValueError as error:
        return LLMFailure(kind="invalid-response", message=str(error)[:2000])


def _schema(survey: Survey, labels: list[str]) -> dict[str, Any]:
    def shaped(properties: dict[str, Any]) -> dict[str, Any]:
        return {"type": "object", "properties": properties, "required": [*properties]}

    reasoned = {"reason": {"type": "string"}, "confidence": {"type": "number"}}
    kinds = sorted({k for r in survey.readings if r.could_be for k in (r.read_as, *r.could_be)})
    properties: dict[str, Any] = {
        "privacy": shaped({name: {"enum": [*get_args(Exposure.__value__)]} for name in labels}),
        "columns": {
            "type": "array",
            "items": shaped({"label": {"enum": labels}, **reasoned, "kind": {"enum": kinds}}),
        },
    }
    if not kinds:
        del properties["columns"]
    if survey.task is not None:
        properties["task"] = shaped({**reasoned, "answer": {"enum": [*survey.task.options]}})
    return shaped(properties)
