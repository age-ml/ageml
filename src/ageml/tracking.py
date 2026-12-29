"""An optional MLflow view of committed evidence; nothing in AGE-ML ever reads it back.

MLflow receives parameters, aggregate scores and pipeline source, never data, labels or
predictions. A projection can be repeated: it updates what an earlier one created.
"""

import re
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from ageml.reports import RunReport, read_run
from ageml.runtime import Event

if TYPE_CHECKING:
    from mlflow import MlflowClient

RUN_TAG = "ageml.run_id"
CONFIGURATION_TAG = "ageml.configuration"
STATUS = {"complete": "FINISHED", "failed": "FAILED", "incomplete": "KILLED"}
RUN_STATUS = {"running": "RUNNING", "interrupted": "KILLED"}  # any other state is FINISHED


class MlflowObserver:
    """Project a run whenever its search, refit or test ends.

    `runs_dir` is the folder given to the run, whose directories are named by run id.
    After one failure it stays silent, as MLflow can retry for minutes; `log_run` can still send
    everything later.
    """

    def __init__(self, runs_dir: Path, *, uri: str, experiment: str = "age-ml") -> None:
        _client_type()  # report a missing installation now; connecting may fail only later
        self.runs_dir, self.uri, self.experiment = Path(runs_dir), uri, experiment
        self.failed = False

    def __call__(self, event: Event) -> None:
        if self.failed or event.kind not in ("run-ended", "model-frozen", "test-ended"):
            return
        report = read_run(self.runs_dir / event.run_id)
        try:
            log_run(report, uri=self.uri, experiment=self.experiment)
        except Exception:
            self.failed = True
            raise


def log_run(report: RunReport, *, uri: str, experiment: str = "age-ml") -> str:
    """Create or update one MLflow run, with a child per configuration, and return its id."""
    client = _client_type()(tracking_uri=uri)
    found = client.get_experiment_by_name(experiment)
    where = found.experiment_id if found else client.create_experiment(experiment)
    request, metric = report.request, report.request.evaluation.metric

    known = client.search_runs([where], f"tags.`{RUN_TAG}` = '{report.run_id}'")
    parent: str = (
        known[0].info.run_id
        if known
        else client.create_run(
            where, run_name=report.run_id, tags={RUN_TAG: report.run_id}
        ).info.run_id
    )
    scores: dict[str, float] = {}
    if report.best is not None and report.best.score is not None:
        scores[f"validation_{metric}"] = report.best.score
    final = report.final_evaluation
    if final is not None and final.result is not None:
        scores[f"{final.result.score_role}_{metric}"] = final.result.score
    settings = {
        "task": request.task,
        "search": request.search.strategy,
        "source": request.generation.source,
        "trials": request.budget.trials,
        "folds": request.evaluation.folds,
        "split_seed": request.evaluation.split_seed,
        "estimator_seeds": request.seeds.estimator,
        "dataset": report.dataset.content_digest,
    }
    _log(client, parent, settings, scores)
    client.set_tag(parent, "ageml.reason", report.reason)
    if report.lineage is not None:
        client.set_tag(parent, "ageml.revised_from", report.lineage.run_id)

    children = client.search_runs(
        [where], f"tags.`mlflow.parentRunId` = '{parent}'", max_results=50_000
    )
    existing = {child.data.tags.get(CONFIGURATION_TAG): child.info.run_id for child in children}
    for item in report.configurations:
        name = item.configuration.fingerprint
        child = existing.get(name)
        if child is None:
            tags = {
                "mlflow.parentRunId": parent,
                CONFIGURATION_TAG: name,
                "ageml.plan": item.configuration.plan,
                "ageml.origin": item.revision.origin,
                "ageml.model": item.plan.nodes[-1].candidate_id,
            }
            child = client.create_run(where, run_name=name[:12], tags=tags).info.run_id
            client.log_text(child, item.source, "pipeline.py")
        values = {f"{b.key.node_id}.{b.key.name}": b.value for b in item.configuration.bindings}
        achieved = {} if item.score is None else {f"validation_{metric}": item.score}
        _log(client, child, values, achieved)
        client.set_terminated(child, STATUS[item.status])
    status = RUN_STATUS.get(report.state, "FINISHED")
    if status == "RUNNING":
        client.update_run(parent, status)
    else:
        client.set_terminated(parent, status)
    return parent


def _log(
    client: "MlflowClient", run: str, values: Mapping[str, object], scores: Mapping[str, float]
) -> None:
    from mlflow.entities import Metric, Param

    # MLflow restricts names, while step ids are free text.
    params = [Param(re.sub(r"[^\w\-. /]", "_", name), str(v)) for name, v in values.items()]
    metrics = [Metric(name, score, 0, 0) for name, score in scores.items()]
    client.log_batch(run, metrics=metrics, params=params)


def _client_type() -> "type[MlflowClient]":
    try:
        from mlflow import MlflowClient
    except ImportError as error:
        raise ValueError("tracking needs MLflow: install age-ml[mlflow]") from error
    return MlflowClient
