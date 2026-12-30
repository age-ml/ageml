"""Reports as text. Functions that present a result return the command's exit status."""

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ageml.llm import LLM
    from ageml.planning import PlanningReport
    from ageml.runs import RepeatReport, RevisionPreview, RunReport
    from ageml.specification import BoundSpecification


SHOWN = 8  # columns named before the rest are only counted


def inferred(spec: "BoundSpecification") -> None:
    """What was inferred and why, with together the columns that have the same reason."""
    columns: dict[tuple[str, str], list[str]] = {}
    guessed = 0
    for item in spec.inferred:
        section, _, name = item.path.partition(".")
        if section == "columns":
            maybe = f", or maybe {item.alternative}" if item.source == "guess" else ""
            guessed += item.source == "guess"
            columns.setdefault((item.answer + maybe, item.reason), []).append(name)
        else:
            print(f"{name or section}: {item.answer} ({item.reason})")
    for (role, reason), names in sorted(columns.items(), reverse=True):
        more = f" and {len(names) - SHOWN} more" if len(names) > SHOWN else ""
        print(f"{role}: {', '.join(names[:SHOWN])}{more} ({reason})")
    if guessed:
        print(
            f"warning: columns guessed: {guessed}; correct them with options such as "
            "--categorical, or once and for all with `ageml inspect --save FILE`",
            file=sys.stderr,
        )


def sampled(rows: int, source_rows: int | None) -> None:
    if source_rows is not None and rows < source_rows:
        print(f"sample: {rows} random rows of {source_rows}; models and scores rest on these alone")


def plans(report: "PlanningReport", llm: "LLM | None") -> int:
    print(f"{report.status}: {len(report.plans)} plans")
    for planned in report.plans:
        mark = "* " if planned.plan.fingerprint in report.shortlist else "  "
        print(mark + " ".join(f"{c.step_id}={c.candidate_id}" for c in planned.selection))
    if (advice := report.advice) is not None and llm is not None:
        for item in advice.answer.preferences if advice.answer else ():
            wanted = f"{item.step}={' or '.join(item.options)}"
            print(f"{llm.model} prefers {wanted} ({item.confidence:g}): {item.reason}")
        if advice.failure is not None:
            print(f"no preferences ({advice.failure.kind}): {advice.failure.message}")
    for reason in report.ignored:
        print(f"ignored {reason}")
    if report.conflicting_rules:
        print(f"conflicting rules: {', '.join(report.conflicting_rules)}")
    return 0 if report.plans else 1


def preview(revision: "RevisionPreview") -> None:
    print(f"{revision.reused} fits reused, {revision.fits} to run again")
    for reason in sorted({reason for work in revision.work for reason in work.reasons}):
        print(f"  {reason}")
    print(f"budget: {revision.budget.trials} trials, {revision.new_trials} still free")


def repeats(result: "RepeatReport") -> int:
    print(f"repeats: {result.directory}")
    for single in result.runs:
        final = single.final_evaluation.result if single.final_evaluation else None
        scores = [
            *([f"validation {single.best.score:.6g}"] if single.best else []),
            *([f"{final.score_role} {final.score:.6g}"] if final else []),
        ]
        seed = single.request.evaluation.split_seed
        print(f"seed {seed}: {', '.join(scores) or single.reason} ({single.run_id})")
    for summary in result.summaries:
        spread = "" if summary.deviation is None else f" ± {summary.deviation:.3g}"
        count = f"over {len(summary.scores)} of {result.expected} repeats"
        print(f"{summary.role} {summary.metric}: {summary.mean:.6g}{spread} {count}")
    whole = [s for s in result.summaries if len(s.scores) == result.expected]
    return 0 if whole and len(whole) == len(result.summaries) else 1


def run(result: "RunReport") -> int:
    print(f"run: {result.directory}")
    print(f"state: {result.state} ({result.reason})")
    for reason in result.planning.ignored if result.planning else ():
        print(f"ignored {reason}")
    for status in ("complete", "failed", "incomplete"):
        count = sum(c.status == status for c in result.configurations)
        print(f"{status} configurations: {count}")
    if result.best is None:
        return 1
    metric = result.request.evaluation.metric
    print(f"best validation {metric}: {result.best.score:.6g}")
    if result.final_model is not None and result.final_model.failure is not None:
        print(f"refit failed: {result.final_model.failure.message}")
        return 1
    if (final := result.final_evaluation) is None:
        return 0
    if final.result is None:
        print(f"test {final.status}: {final.failure.message if final.failure else ''}")
        return 1
    print(f"{final.result.score_role} {metric}: {final.result.score:.6g}")
    return 0
