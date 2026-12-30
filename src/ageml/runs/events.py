"""Notifications about evidence that is already committed."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

logger = logging.getLogger(__name__)

type EventKind = Literal[
    "generation-ended",
    "configuration-admitted",
    "attempt-started",
    "attempt-succeeded",
    "attempt-failed",
    "run-ended",
    "winner-selected",
    "model-frozen",
    "test-ended",
]


@dataclass(frozen=True)
class Event:
    """Something already committed; observers can neither prevent nor alter it."""

    kind: EventKind
    directory: Path
    subject: str = ""

    @property
    def run_id(self) -> str:
        return self.directory.name


type Observer = Callable[[Event], None]


def notify(observer: Observer | None, event: Event) -> None:
    """Deliver an event; an observer's failure is logged and changes nothing else."""
    if observer is None:
        return
    try:
        observer(event)
    except Exception:
        logger.warning("observer failed on %s", event.kind, exc_info=True)
