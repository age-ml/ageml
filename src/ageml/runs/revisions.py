"""Human revisions: what an edit invalidates, and what a derived run may keep.

A finished run is never reopened. Revising derives another run that keeps every attempt whose
scientific identity is unchanged; the ordinary scheduler then finds the rest unfinished.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ageml.assistance import resolve
from ageml.components import external_libraries, require_metric
from ageml.domain import (
    CodeRevision,
    Configuration,
    DataArtifact,
    DatasetSnapshot,
    Environment,
    Failure,
    FoldResult,
    Lineage,
    Partition,
    PipelinePlan,
    Record,
    Success,
    TrialSpec,
    digest,
)
from ageml.evaluation import Reference, judge_output, reference
from ageml.execution import Backend
from ageml.pipelines import (
    GeneratedRevision,
    Generation,
    unhandled_missing,
    validate_plan,
    verify,
)
from ageml.planning import (
    Choice,
    PlannedPipeline,
    PlanningReport,
    RuleOutcome,
    judge,
    members,
    slots,
)
from ageml.runs.edits import Edit, current_revision, known_plans
from ageml.runs.lifecycle import commit, environment, recorded_libraries, retained_data
from ageml.runs.reports import (
    ConfigurationReport,
    Request,
    RunReport,
    TrialReport,
    fold_status,
    read_run,
)
from ageml.runs.session import UNTRUSTED
from ageml.runs.store import AttemptReport, RunStore
from ageml.runs.trials import Identities, trial_specs
from ageml.search import Proposal
from ageml.specification import BoundSpecification, Budget, applicable, plan_defects


class Rework(Record):
    """What one existing configuration keeps, and why the rest must run again."""

    configuration: str
    reused: int
    fits: int
    reasons: tuple[str, ...]


class RevisionPreview(Record):
    lineage: Lineage
    work: tuple[Rework, ...]
    budget: Budget
    new_trials: int  # what the budget leaves for further proposals, if there are any

    @property
    def reused(self) -> int:
        return sum(item.reused for item in self.work)

    @property
    def fits(self) -> int:
        return sum(item.fits for item in self.work)


@dataclass(frozen=True)
class Admission:
    """A configuration of the derived run, with the attempts it keeps."""

    configuration: Configuration
    trials: tuple[TrialSpec, ...]
    plan: PipelinePlan
    current: GeneratedRevision
    attempts: tuple[AttemptReport, ...]
    work: Rework


@dataclass(frozen=True)
class Draft:
    """Everything a derived run starts from."""

    lineage: Lineage
    request: Request
    specification: BoundSpecification | None
    planning: PlanningReport | None
    generations: tuple[Generation, ...]
    proposals: tuple[Proposal, ...]
    admissions: tuple[Admission, ...]

    @property
    def preview(self) -> RevisionPreview:
        trials = sum(len(admission.trials) for admission in self.admissions)
        return RevisionPreview(
            lineage=self.lineage,
            work=tuple(admission.work for admission in self.admissions),
            budget=self.request.budget,
            new_trials=max(self.request.budget.trials - trials, 0),
        )

    @property
    def trusted(self) -> bool:
        """Whether only reviewed templates would run."""
        current = [a.current for a in self.admissions]
        current += [g.accepted for g in self.generations if g.accepted is not None]
        return all(item.revision.origin == "template" for item in current)


def draft(
    report: RunReport,
    target: Reference,
    environment: Environment,
    *,
    edit: Edit | None = None,
    metric: str | None = None,
) -> Draft:
    """Work out a derived run from immutable evidence, without creating anything."""
    request, spec, planning = report.request, report.specification, report.planning
    previous = request.evaluation.metric
    if metric is not None and metric != previous:
        plans = [p for name, p in known_plans(report).items() if not edit or name != edit.base.plan]
        plans += [edit.plan] if edit else []
        require_metric(metric, request.task, (p.nodes[-1].candidate_id for p in plans))
        evaluation = request.evaluation.model_copy(update={"metric": metric})
        request = request.model_copy(update={"evaluation": evaluation})
        spec = spec and spec.model_copy(update={"evaluation": evaluation})
    generations = {generation.plan: generation for generation in report.generations}
    replaced = edited = None
    if edit is not None:
        replaced = edit.base.plan
        planning, edited = _edited(report, edit)
        if edited is not None:
            generations.pop(replaced, None)
            generations[edited.plan] = edited
    if edited is None and request == report.request:
        raise ValueError("there is nothing to revise: the source, plan and metric are unchanged")

    last = edited.revisions[-1].revision if edited else None
    lineage = Lineage(
        run_id=report.run_id,
        directory=str(report.directory),
        plan=replaced if edited else None,
        revised_plan=edited.plan if edited and edited.plan != replaced else None,
        revision=last.fingerprint if last and last.origin == "human" else None,
        metric=previous if request != report.request else None,
        test_exposed=report.test_started
        or (report.lineage is not None and report.lineage.test_exposed),
    )
    dropped = lineage.plan if lineage.revised_plan else None
    identities = Identities.of(request, report.dataset, report.partition, environment)
    admissions = []
    for found in report.configurations:
        if (name := found.configuration.plan) == dropped:
            continue
        accepted = generations[name].accepted if name in generations else None
        admissions.append(_admission(report, found, accepted, request, identities, target))
    return Draft(
        lineage=lineage,
        request=request,
        specification=spec,
        planning=planning,
        generations=tuple(generations.values()),
        proposals=tuple(p for p in report.proposals if p.plan.fingerprint != dropped),
        admissions=tuple(admissions),
    )


def _admission(
    report: RunReport,
    found: ConfigurationReport,
    accepted: GeneratedRevision | None,
    request: Request,
    identities: Identities,
    target: Reference,
) -> Admission:
    """A configuration under the current source of its plan, which is verified again."""
    source = accepted.source if accepted else found.source
    current = GeneratedRevision(
        revision=accepted.revision if accepted else found.revision,
        source=source,
        verification=verify(source, found.plan),
    )
    _require_admitted(current)
    configuration = Configuration(
        plan=found.configuration.plan,
        revision=current.revision.fingerprint,
        verification=current.verification.fingerprint,
        bindings=found.configuration.bindings,
    )
    trials = trial_specs(configuration, found.plan, identities, request.seeds)
    attempts, work = _retain(report, configuration, trials, found.trials, request, target)
    if found.stop and not work.reasons and request.evaluation == report.request.evaluation:
        work = work.model_copy(update={"fits": 0})  # it will be given up again
    return Admission(configuration, trials, found.plan, current, attempts, work)


def _edited(report: RunReport, edit: Edit) -> tuple[PlanningReport | None, Generation | None]:
    """The plans after an edit, and the edited plan's revisions if anything changed."""
    name, plans = edit.base.plan, known_plans(report)
    if edit.base.run_id != report.run_id or name not in plans:
        raise ValueError(f"this edit was exported from another run, {edit.base.run_id}")
    base = current_revision(report, plans[name])
    changed = edit.source != base.source
    if not changed and edit.plan == plans[name]:
        return report.planning, None
    planning = report.planning
    if edit.plan != plans[name]:
        if edit.plan.fingerprint in plans:
            raise ValueError("the revised plan is already part of the run")
        planning = _replan(report, name, edit.plan)
    revision = base.revision
    if changed:
        revision = CodeRevision(
            source_digest=digest(edit.source.encode()),
            origin="human",
            generator="human",
            parent=base.revision.fingerprint,
        )
    latest = GeneratedRevision(
        revision=revision, source=edit.source, verification=verify(edit.source, edit.plan)
    )
    _require_admitted(latest)
    chain = next((g.revisions for g in report.generations if g.plan == name), ()) or (base,)
    revisions = (*chain, latest) if changed else (*chain[:-1], latest)
    return planning, Generation(plan=edit.plan.fingerprint, revisions=revisions)


def _require_admitted(item: GeneratedRevision) -> None:
    if findings := item.verification.findings:
        raise ValueError(
            "the source does not match its plan; correct it, or revise the plan as well\n"
            + "\n".join(findings)
        )


def _replan(report: RunReport, replaced: str, plan: PipelinePlan) -> PlanningReport:
    """Put a person's plan in place of another, under the same registry and hard rules."""
    spec, planning = report.specification, report.planning
    if spec is None or planning is None:
        raise ValueError("a run of one explicit plan has no plan to revise; use run_plan")
    if defects := [f"{issue.path}: {issue.message}" for issue in plan_defects(spec, plan)]:
        raise ValueError("\n".join(defects))
    validate_plan(plan)
    if planning.profile.numeric_with_missing and (node := unhandled_missing(plan)):
        raise ValueError(f"{node} cannot receive missing values; impute them before it")
    spec, _ = applicable(spec)
    chosen: dict[str, str | None] = {slot.step_id: None for slot in slots(spec)}
    chosen |= {node.node_id: node.candidate_id for node in plan.walk()}
    outcomes = []
    known = members(spec)
    for name, rule in resolve(spec, planning.judgments).constraints.items():
        outcome = judge(rule, chosen, planning.profile, known)
        if outcome != "satisfied" and not rule.soft:
            raise ValueError(f"the revised plan violates {name} ({outcome})")
        outcomes.append(RuleOutcome(rule_id=name, outcome=outcome))
    revised = PlannedPipeline(
        plan=plan,
        selection=tuple(Choice(step_id=s, candidate_id=c) for s, c in chosen.items()),
        outcomes=tuple(outcomes),
    )
    plans = tuple(revised if p.plan.fingerprint == replaced else p for p in planning.plans)
    return planning.model_copy(update={"plans": plans})


def _retain(
    report: RunReport,
    configuration: Configuration,
    trials: Sequence[TrialSpec],
    earlier: Sequence[TrialReport],
    request: Request,
    target: Reference,
) -> tuple[tuple[AttemptReport, ...], Rework]:
    """Keep the attempts a new trial would have made itself, rescored under the new metric."""
    kept: list[AttemptReport] = []
    statuses, reasons = [], dict[str, None]()
    for spec, trial in zip(trials, earlier, strict=True):
        # The evaluation differs at most in its metric, which only scoring depends on.
        old = trial.spec.model_copy(update={"evaluation": spec.evaluation})
        changed = [n for n in TrialSpec.model_fields if getattr(old, n) != getattr(spec, n)]
        reasons |= dict.fromkeys(f"the {name} changed" for name in changed)
        for fold in range(len(report.partition.folds)):
            reused: list[AttemptReport] = []
            for attempt in trial.attempts if not changed else ():
                if attempt.fold != fold or attempt.state not in ("succeeded", "failed"):
                    continue
                result = _rescore(report, attempt, request.evaluation.metric, target)
                if isinstance(result, str):
                    reasons[result] = None
                    reused = []
                    break
                update = {
                    "trial": spec.fingerprint,
                    "result": result,
                    "run": attempt.run or report.run_id,
                }
                reused.append(attempt.model_copy(update=update))
            kept += reused
            statuses.append(fold_status(reused, request.execution.max_attempts))
    doomed = "failed" in statuses  # one failed fold already settles the configuration
    return tuple(kept), Rework(
        configuration=configuration.fingerprint,
        reused=len(kept),
        fits=0 if doomed else statuses.count("incomplete"),
        reasons=tuple(reasons),
    )


def _rescore(
    report: RunReport, attempt: AttemptReport, metric: str, target: Reference
) -> FoldResult | str | None:
    """Score retained predictions again, or say why they must be computed again."""
    previous = report.request.evaluation.metric
    if attempt.state == "failed":
        judged = attempt.failure is not None and attempt.failure.kind == "invalid-output"
        return (
            "an earlier failure depended on the metric" if judged and metric != previous else None
        )
    if (result := attempt.result) is None:
        return "its predictions were not retained"
    probabilities = tuple(p.probabilities for p in result.predictions if p.probabilities)
    output = Success(
        row_ids=tuple(p.row_id for p in result.predictions),
        labels=tuple(p.label for p in result.predictions),
        classes=result.classes,
        probabilities=probabilities or None,
        observed=result.observed,
    )
    split: Partition = report.partition
    rows = split.folds[attempt.fold].validation
    if judge_output(previous, target, rows, split.classes, output) != result:
        return "its predictions do not reproduce its score"
    rescored = judge_output(metric, target, rows, split.classes, output)
    return rescored.message if isinstance(rescored, Failure) else rescored


def open_draft(
    directory: Path, edit: Path | None, metric: str | None, backend: Backend | None
) -> tuple[RunStore, Draft, Environment]:
    """Draft a revision of a stored run, which must be free and able to run in this environment."""
    store = RunStore.open(Path(directory))
    with store.exclusive():
        report = read_run(store.directory)
        request = report.request
        target = reference(retained_data(store), request.columns, request.task, report.partition)
    changes = Edit.read(edit) if edit is not None else None
    libraries = recorded_libraries(report.environment)
    if changes is not None:
        libraries |= external_libraries(node.candidate_id for node in changes.plan.walk())
    current = environment(report.environment.threads, backend, libraries)
    drafted = draft(report, target, current, edit=changes, metric=metric)
    if not drafted.trusted and current.image is None:
        raise ValueError(UNTRUSTED)
    return store, drafted, current


def derive(
    source: RunStore, drafted: Draft, environment: Environment, runs_dir: Path | None
) -> RunStore:
    """Commit a drafted run beside the original, with the evidence it keeps."""
    records: dict[str, Record | None] = {
        "request": drafted.request,
        "dataset": source.load("dataset", DatasetSnapshot),
        "partition": source.load("partition", Partition),
        "environment": environment,
        "lineage": drafted.lineage,
        "specification": drafted.specification,
        "planning": drafted.planning,
        **{f"generation/{g.plan}": g for g in drafted.generations},
    }
    data = source.get_artifact(source.load("data", DataArtifact).digest)
    present = {role: record for role, record in records.items() if record is not None}
    store = commit(runs_dir or source.directory.parent, data, present)
    for exchange in source.exchanges():
        store.add_exchange(exchange)
    for proposal in drafted.proposals:
        store.add_proposal(proposal)
    for item in drafted.admissions:
        store.put_artifact(item.current.source.encode())
        uses = (item.plan, item.current.revision, item.current.verification)
        store.admit(item.configuration, item.trials, uses, item.attempts)
    return store
