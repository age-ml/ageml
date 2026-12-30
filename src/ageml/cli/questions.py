"""Doubts about a dataset, put to the user in a terminal."""

import sys
import textwrap
from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ageml.components import Written
    from ageml.specification import Question

SPLITTING = ("time", "group")  # a single column can have one of these roles


def interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def ask(questions: "tuple[Question, ...]") -> Mapping[str, str]:
    """Ask once for all columns with the same doubt. The end of the input leaves the rest open."""
    answers: dict[str, str] = {}
    groups: dict[tuple[str, str, str], dict[str, str]] = {}  # paths by column name
    try:
        for question in questions:
            if question.guess is None:
                answers[question.path] = _one_of(question)
            else:
                guess, other = question.options
                same = groups.setdefault((question.reason, guess, other), {})
                same[question.path.partition(".")[2]] = question.path
        for (reason, guess, other), paths in groups.items():
            if other in SPLITTING and set(answers.values()) & set(SPLITTING):
                continue
            chosen = _names(reason, guess, other, list(paths))
            answers |= {path: other if name in chosen else guess for name, path in paths.items()}
    except EOFError:
        print()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    return answers


def approve(item: "Written") -> bool:
    """Show what a model wrote, which passed its tests, and ask whether to use it."""
    asked = item.describe or f"what {item.name} of {item.runtime} does"
    print(f"\n{item.name}: {asked}\n\n{textwrap.indent(item.source or '', '    ')}")
    print(f"It passed its tests and a model's review. Missing values: it {item.missing} them.")
    try:
        return input("Use it? (y/N) ").strip().lower() in ("y", "yes")
    except EOFError:
        print()
        return False
    except KeyboardInterrupt:
        raise SystemExit(130) from None


def _one_of(question: "Question") -> str:
    while True:
        reply = input(f"{question.reason}. Is it {' or '.join(question.options)}? ").strip().lower()
        matching = [option for option in question.options if reply and option.startswith(reply)]
        if len(matching) == 1:
            return matching[0]


def _names(reason: str, guess: str, other: str, names: list[str]) -> list[str]:
    single = other in SPLITTING
    print(textwrap.fill(f"{reason}: {', '.join(names)}", 100, subsequent_indent="  "))
    how = "one name" if single else "names separated by commas, all"
    verb = "one is the" if single else "are"
    while True:
        reply = input(f"  taken as {guess}; which {verb} {other} instead? ({how}, or Enter) ")
        if reply.strip() in names:
            return [reply.strip()]
        if reply.strip() == "all" and not single:
            return names
        chosen = [name.strip() for name in reply.split(",") if name.strip()]
        if unknown := [name for name in chosen if name not in names]:
            print(f"  not among them: {', '.join(unknown)}")
        elif not (single and len(chosen) > 1):
            return chosen
