"""Pipelines in the hands of a person: written to a folder, edited and read back."""

from dataclasses import dataclass
from pathlib import Path

from ageml.domain import PipelinePlan, Record
from ageml.pipelines import GeneratedRevision, render, verify
from ageml.runs.reports import RunReport

FILE_SOURCE, FILE_PLAN, FILE_BASE = "pipeline.py", "plan.json", "base.json"


class EditBase(Record):
    """Which pipeline of which run a person started from."""

    run_id: str
    plan: str


@dataclass(frozen=True)
class Edit:
    base: EditBase
    source: str
    plan: PipelinePlan

    @classmethod
    def read(cls, folder: Path) -> "Edit":
        return cls(
            EditBase.model_validate_json((folder / FILE_BASE).read_text(encoding="utf-8")),
            (folder / FILE_SOURCE).read_text(encoding="utf-8"),
            PipelinePlan.model_validate_json((folder / FILE_PLAN).read_text(encoding="utf-8")),
        )

    def write(self, folder: Path) -> None:
        folder.mkdir(parents=True)
        contents = {
            FILE_SOURCE: self.source,
            FILE_PLAN: self.plan.model_dump_json(indent=2),
            FILE_BASE: self.base.model_dump_json(indent=2),
        }
        for name, content in contents.items():
            (folder / name).write_text(content, encoding="utf-8")


def unedited(report: RunReport, plan: str | None = None) -> Edit:
    """One pipeline of a run as it is; without a fingerprint, that of the best configuration."""
    if plan is None:
        if report.best is None:
            raise ValueError("the run has no best configuration; name a plan to export")
        plan = report.best.configuration.plan
    if (found := known_plans(report).get(plan)) is None:
        raise ValueError(f"run {report.run_id} has no plan {plan}")
    base = EditBase(run_id=report.run_id, plan=plan)
    return Edit(base, current_revision(report, found).source, found)


def current_revision(report: RunReport, plan: PipelinePlan) -> GeneratedRevision:
    """The latest source of a plan, even one that was rejected."""
    name = plan.fingerprint
    for generation in report.generations:
        if generation.plan == name and generation.revisions:
            return generation.revisions[-1]
    for c in report.configurations:
        if c.configuration.plan == name:
            return GeneratedRevision(
                revision=c.revision, source=c.source, verification=c.verification
            )
    source, revision = render(plan)
    return GeneratedRevision(revision=revision, source=source, verification=verify(source, plan))


def known_plans(report: RunReport) -> dict[str, PipelinePlan]:
    plans = [planned.plan for planned in report.planning.plans] if report.planning else []
    return {p.fingerprint: p for p in [*plans, *(e.plan for e in report.request.explicit)]}
