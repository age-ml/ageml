# API reference

Import operations from `ageml.api`; `import ageml` alone loads no scientific library. Every
operation returns or accepts immutable records, and everything a run produced can be recovered
from its directory. Invalid input raises `ValueError`, or its subclass `SpecificationError`
whose `issues` each have a `path` and a `message`.

~~~python
from pathlib import Path

from ageml import api
from ageml.specification import load_specification

spec = load_specification(Path("specification.yaml"))  # a str is read as YAML text
data = api.read_csv(Path("data.csv"), spec)  # or any pandas DataFrame
report = api.run(data, spec, runs_dir=Path("runs"))
~~~

## Operations

| Operation | Purpose | Command |
|---|---|---|
| `read_csv(path, specification)` | Read a CSV file, keeping declared categories as text | `--data` |
| `plan(data, specification)` | List admissible plans without running anything | `ageml plan` |
| `run(data, specification, runs_dir=)` | Plan, search and finalize | `ageml run` |
| `run_plan(data, columns=, plan=, evaluation=, runs_dir=)` | Evaluate one explicit configuration, without a specification | |
| `resume(directory)` | Continue an interrupted run in the same environment | `ageml resume` |
| `finalize(directory)` | Refit and test the winner of a finished search, once | `ageml finalize` |
| `load_run(directory)` | Recover the report of any run | |
| `export_run(directory, file)` | Write that report as JSON | |
| `export_pipeline(directory, destination, plan)` | Write a pipeline's source and plan for editing | `ageml export` |
| `preview_revision(directory, edit=, metric=)` | Show what a revision keeps and repeats | `ageml revise --preview` |
| `revise(directory, edit=, metric=)` | Derive a run from an edit or another metric | `ageml revise` |

`ageml validate` checks a specification and `ageml schema` prints its JSON Schema.

Operations that execute work share these options:

- `backend`: `LocalBackend(threads)` by default, or `ContainerBackend(image, threads)`, both
  from `ageml.backends`. Source no one reviewed runs only in a container.
- `broker`: an `ageml.llm.Broker`, to share one request limit between runs.
- `observer`: a function called with an `ageml.runtime.Event` after something was committed. Its
  failures are logged and change nothing.
- `cancel`: a `threading.Event`; setting it stops the run, which can then be resumed.
- `finalize=False`: leave the test partition untouched.

## Reports

A `RunReport` holds, among others:

| Field | Content |
|---|---|
| `state`, `reason` | `complete`, `budget-exhausted`, `interrupted` or `running`, and why |
| `best` | The configuration that leads on validation, or `None` |
| `configurations` | Each with `plan`, `source`, `status`, `score` and its `trials` |
| `planning`, `generations`, `exchanges` | Proposed plans, written source and model requests |
| `selection`, `final_model`, `final_evaluation` | The frozen winner, its refit and its test |
| `environment`, `partition`, `dataset` | What a repetition needs to be comparable |
| `lineage` | The run this one was revised from, if any |

A configuration has a `score` only if every seed and fold succeeded. `best.score` is validation
evidence, used for selection and therefore optimistic. `final_evaluation.result` is the
independent estimate; its `score_role` is `test`, or `post-hoc-test` if a revision could have
seen that test before.

## Repeating results

The seeds in the specification fix plan order, search and estimators, and
`evaluation.split_seed` fixes the partitions. The same specification, data and package versions
repeat the same scores, except where a language model answers or `run_seconds` stops the
search. Each configuration can be evaluated under several estimator seeds:

~~~yaml
seeds: {planning: 0, search: 0, estimator: [0, 1, 2], final: 0}
evaluation: {metric: rmse, split_seed: 7, folds: 5}
~~~

## MLflow

`age-ml[mlflow]` adds an optional view of runs in MLflow. AGE-ML never reads it back, so its
loss or failure cannot change a result.

~~~python
from ageml.tracking import MlflowObserver

observer = MlflowObserver(Path("runs"), uri="http://localhost:5000", experiment="houses")
api.run(data, spec, runs_dir=Path("runs"), observer=observer)
~~~

~~~bash
ageml track runs/RUN_ID --uri http://localhost:5000 --experiment houses
~~~

`ageml track`, or `ageml.tracking.log_run`, sends or refreshes a run at any time. Each run gets
one MLflow run, with a child per configuration holding its parameters, validation score, status
and `pipeline.py`. Data, labels, predictions and local paths are not sent.

- The extra installs MLflow's lightweight client, for a tracking server. A local `sqlite:///`
  address needs the full `mlflow` package.
- With an unreachable server, MLflow retries for minutes before the observer gives up, once per
  run. Lower `MLFLOW_HTTP_REQUEST_MAX_RETRIES` to wait less.
- MLflow collects its own usage telemetry unless `MLFLOW_DISABLE_TELEMETRY=true`.
