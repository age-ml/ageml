"""An optional MLflow view of committed evidence; nothing in AGE-ML ever reads it back.

MLflow receives the specification, parameters, aggregate scores and pipeline source, never data,
labels or predictions. A projection can be repeated: it updates what an earlier one created.
"""

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from ageml.domain import DatasetSnapshot, PipelinePlan
from ageml.planning import slots
from ageml.runs import FILE_REPEATS, ConfigurationReport, Event, Request, RunReport, read_run
from ageml.specification import Specification, applicable

if TYPE_CHECKING:
    from mlflow import MlflowClient

EXPERIMENT = "age-ml"  # for runs whose specification has no name
RUN_TAG = "ageml.run_id"
CONFIGURATION_TAG = "ageml.configuration"
NAME, NOTE = "mlflow.runName", "mlflow.note.content"
STATUS = {"complete": "FINISHED", "failed": "FAILED", "incomplete": "KILLED", "stopped": "KILLED"}
RUN_STATUS = {"running": "RUNNING", "interrupted": "KILLED"}  # any other state is FINISHED
QUIET = {
    "MLFLOW_DISABLE_TELEMETRY": "true",
    "MLFLOW_DISABLE_AGENT_HINT": "1",
    "MLFLOW_LOGGING_LEVEL": "WARNING",
    "MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT": "1",
}


def local_store(home: Path) -> str:
    """The address of a store in a folder, whose artifacts go to `mlruns` beside it."""
    home = home.expanduser().resolve()
    home.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(home / 'mlflow.db').as_posix()}"


class MlflowObserver:
    """Project a run whenever its search, refit or test ends.

    After one failure it stays silent, as MLflow can retry for minutes; `log_run` can still send
    everything later.
    """

    def __init__(self, *, uri: str, experiment: str | None = None) -> None:
        require_mlflow()  # report a missing installation now; connecting may fail only later
        self.uri, self.experiment = uri, experiment
        self.failed = False

    def __call__(self, event: Event) -> None:
        if self.failed or event.kind not in ("run-ended", "model-frozen", "test-ended"):
            return
        report = read_run(event.directory)
        try:
            log_run(report, uri=self.uri, experiment=self.experiment)
        except Exception:
            self.failed = True
            raise


def log_run(report: RunReport, *, uri: str, experiment: str | None = None) -> str:
    """Create or update one MLflow run, with a child per configuration, and return its id.

    The experiment is, unless given, the name in the specification.
    """
    client = require_mlflow()(tracking_uri=uri)
    spec = report.specification
    where = _experiment(client, uri, experiment or (spec and spec.name) or EXPERIMENT)
    names = {
        item.configuration.fingerprint: _name(position, item)
        for position, item in enumerate(report.configurations, start=1)
    }
    parent = _log_parent(client, where, report, names)
    children = client.search_runs(
        [where], f"tags.`mlflow.parentRunId` = '{parent}'", max_results=50_000
    )
    existing = {child.data.tags.get(CONFIGURATION_TAG): child.info.run_id for child in children}
    for item in report.configurations:
        fingerprint = item.configuration.fingerprint
        child = existing.get(fingerprint) or _create_child(
            client, where, parent, item, names[fingerprint]
        )
        _log_child(client, child, report, item)
    # Last, so that a finished run has all its children.
    status = RUN_STATUS.get(report.state, "FINISHED")
    if status == "RUNNING":
        client.update_run(parent, status)
    else:
        client.set_terminated(parent, status)
    return parent


def _log_parent(
    client: "MlflowClient", where: str, report: RunReport, names: Mapping[str, str]
) -> str:
    known = client.search_runs([where], f"tags.`{RUN_TAG}` = '{report.run_id}'")
    parent: str = (
        known[0].info.run_id
        if known
        else client.create_run(where, tags={RUN_TAG: report.run_id}).info.run_id
    )
    if not known and report.specification is not None:
        client.log_text(
            parent,
            report.specification.model_dump_json(indent=2, include={*Specification.model_fields}),
            "specification.json",
        )
        client.log_text(
            parent,
            report.specification.model_dump_json(indent=2, exclude={*Specification.model_fields}),
            "dataset.json",
        )
    _log(client, parent, _settings(report.request, report.dataset), _scores(report))
    tags = {NAME: _title(report), NOTE: _summary(report, names), "ageml.reason": report.reason}
    if report.lineage is not None:
        tags["ageml.revised_from"] = report.lineage.run_id
    if (report.directory.parent / FILE_REPEATS).is_file():
        tags["ageml.repeats"] = report.directory.parent.name
    _tag(client, parent, tags)
    return parent


def _settings(request: Request, dataset: DatasetSnapshot) -> dict[str, object]:
    settings: dict[str, object] = {
        "task": request.task,
        "search": request.search.strategy,
        "turns": request.search.turns,
        "stop_after": request.search.stop_after,
        "prioritizer": request.search.prioritizer,
        "source": request.generation.source,
        "trials": request.budget.trials,
        "folds": request.evaluation.folds,
        "split_seed": request.evaluation.split_seed,
        "estimator_seeds": request.seeds.estimator,
        "dataset": dataset.content_digest,
    }
    return settings | ({} if request.llm is None else {"llm": request.llm.model})


def _scores(report: RunReport) -> dict[str, float]:
    metric, scores = report.request.evaluation.metric, dict[str, float]()
    if report.best is not None and report.best.score is not None:
        scores[f"validation_{metric}"] = report.best.score
    final = report.final_evaluation
    if final is not None and final.result is not None:
        scores[f"{final.result.score_role}_{metric}"] = final.result.score
    return scores


def _create_child(
    client: "MlflowClient", where: str, parent: str, item: ConfigurationReport, name: str
) -> str:
    tags = {
        "mlflow.parentRunId": parent,
        CONFIGURATION_TAG: item.configuration.fingerprint,
        "ageml.plan": item.configuration.plan,
        "ageml.origin": item.revision.origin,
        "ageml.model": item.plan.nodes[-1].candidate_id,
        NOTE: outline(item.plan),
    }
    child: str = client.create_run(where, run_name=name, tags=tags).info.run_id
    client.log_text(child, item.source, "pipeline.py")
    return child


def _log_child(
    client: "MlflowClient", child: str, report: RunReport, item: ConfigurationReport
) -> None:
    values: dict[str, object] = dict(_components(report, item.plan))
    values |= {f"{b.key.node_id}.{b.key.name}": b.value for b in item.configuration.bindings}
    metric = report.request.evaluation.metric
    _log(client, child, values, {} if item.score is None else {f"validation_{metric}": item.score})
    won = report.best is not None and report.best.configuration == item.configuration
    _tag(client, child, {"ageml.winner": "yes" if won else "no"})
    client.set_terminated(child, STATUS[item.status])


def outline(plan: PipelinePlan) -> str:
    """A plan on a few lines, one per route and one for the steps they lead to."""
    lines, common = [], []
    for node in plan.nodes:
        for route in node.routes:
            steps = " → ".join(_short(n.candidate_id) for n in route.nodes) or "unchanged"
            lines.append(f"- {route.columns}: {steps}")
        if not node.routes:
            common.append(_short(node.candidate_id))
    return "\n".join([*lines, f"- {'then' if lines else 'all'}: {' → '.join(common)}"])


def _short(use: str) -> str:
    return use.partition("@")[0]


def _name(position: int, item: ConfigurationReport) -> str:
    model = _short(item.plan.nodes[-1].candidate_id)
    return f"{position:02} {model} · {item.configuration.fingerprint[:8]}"


def _title(report: RunReport) -> str:
    request = report.request
    parts = [f"{request.search.strategy} search", f"seed {request.evaluation.split_seed}"]
    if request.generation.source == "llm" and request.llm is not None:
        parts.insert(1, request.llm.model)
    if report.lineage is not None:
        parts.append("revised")
    return " · ".join([*parts, report.run_id[:8]])


def _summary(report: RunReport, names: Mapping[str, str]) -> str:
    metric, rows = report.request.evaluation.metric, report.dataset.rows
    lines = [f"{report.request.task} on {rows} rows, {len(names)} configurations: {report.reason}."]
    if (best := report.best) is not None:
        lines += [
            f"**Best: {names[best.configuration.fingerprint]}**, "
            f"validation {metric} {best.score:.6g}",
            outline(best.plan),
        ]
    final = report.final_evaluation
    if final is not None and final.result is not None:
        lines.append(f"{final.result.score_role} {metric}: {final.result.score:.6g}")
    return "\n\n".join(lines)


def _components(report: RunReport, plan: PipelinePlan) -> dict[str, str]:
    """The component of every step, and `none` for the declared steps a plan leaves out."""
    declared = {}
    if report.specification is not None:
        steps = slots(applicable(report.specification)[0])
        declared = {slot.step_id: "none" for slot in steps}
    return declared | {n.node_id: n.candidate_id for n in plan.walk() if not n.routes}


def _experiment(client: "MlflowClient", uri: str, name: str) -> str:
    if (found := client.get_experiment_by_name(name)) is not None:
        return str(found.experiment_id)
    # Without this MLflow puts the artifacts of a local store in the current folder.
    file = uri.removeprefix("sqlite:///")
    beside = (Path(file).resolve().parent / "mlruns").as_uri() if file != uri else None
    return str(client.create_experiment(name, artifact_location=beside))


def _tag(client: "MlflowClient", run: str, tags: Mapping[str, str]) -> None:
    from mlflow.entities import RunTag

    client.log_batch(run, tags=[RunTag(name, value) for name, value in tags.items()])


def _log(
    client: "MlflowClient", run: str, values: Mapping[str, object], scores: Mapping[str, float]
) -> None:
    from mlflow.entities import Metric, Param

    # MLflow restricts names, while step ids are free text.
    params = [Param(re.sub(r"[^\w\-. /]", "_", name), str(v)) for name, v in values.items()]
    metrics = [Metric(name, score, 0, 0) for name, score in scores.items()]
    client.log_batch(run, metrics=metrics, params=params)


def require_mlflow() -> "type[MlflowClient]":
    """The client class, or a clear error where MLflow is not installed."""
    for name, value in QUIET.items():
        os.environ.setdefault(name, value)
    try:
        from mlflow import MlflowClient
    except ImportError as error:
        raise ValueError("tracking needs MLflow: install age-ml[mlflow]") from error
    return MlflowClient
