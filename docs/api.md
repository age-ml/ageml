# API reference

Import operations from `ageml.api`; `import ageml` alone loads no scientific library. Every
operation returns or accepts immutable records, and everything a run produced can be recovered
from its directory. Invalid input raises `ValueError`, or its subclass `SpecificationError`
whose `issues` each have a `path` and a `message`.

~~~python
from pathlib import Path

from ageml import api
from ageml.specification import Inputs, load_specification

spec = load_specification(Path("specification.yaml"))  # a str is read as YAML text
data = api.read_csv(Path("churn.csv"))  # or any pandas DataFrame
report = api.run(data, spec, Inputs(target="churned"))
~~~

`Inputs` holds what you know about the dataset: `target`, `task`, `numeric`, `categorical`,
`ignored`, `group` and `time`. The rest is [inferred](specification.md#dataset). `inspect` returns
the completed specification, whose `inferred` lists each answer with its reason; so does
`report.specification`. Pass either instead of a plain one to repeat a run without inferring again.

To settle [doubts](specification.md#settling-doubts), give `inspect` a function. It receives all
questions at once, each with `path`, `options`, `reason` and `guess`, and returns the answers it has:

~~~python
bound = api.inspect(data, spec, inputs, decide=lambda questions: {"columns.season": "categorical"})
report = api.run(data, bound)
~~~

`load_inputs(path)` and `dump_inputs(bound)`, from `ageml.specification`, read and write the file
that `--dataset` takes, and `dump_specification(bound)` writes the specification that applies to the
dataset, to be edited.

## Operations

| Operation | Purpose | Command |
|---|---|---|
| `read_csv(source, columns)` | Read a CSV file, keeping declared categories and codes such as `007` as text, and `?` as missing | `--data` |
| `sample_csv(path, rows, seed=, target=)` | Draw random rows of a [large file](specification.md#files-larger-than-memory), for `read_csv` | `--rows` |
| `inspect(data, specification, inputs, decide, strict, backend, approve)` | Infer what `inputs` leaves out, without running anything | `ageml inspect` |
| `assist(data, specification, inputs)` | Add what a [language model](language-models.md) says once the data is split: orders, values to try, rules in words | `ageml inspect` |
| `plan(data, specification, inputs)` | List admissible plans without running anything | `ageml plan` |
| `run(data, specification, inputs, runs_dir=)` | Plan, search and finalize | `ageml run` |
| `repeat(data, specification, inputs, runs_dir=)` | Run it `seeds.repeats` times with different seeds | `ageml run --seeds-repeats` |
| `run_plan(data, columns=, plan=, evaluation=, runs_dir=)` | Evaluate one explicit configuration, without a specification | |
| `resume(directory)` | Continue an interrupted run in the same environment | `ageml resume` |
| `resume_repeats(directory)` | Finish repeats that are incomplete or missing | `ageml resume` |
| `finalize(directory)` | Refit and test the winner of a finished search, once | `ageml finalize` |
| `predict(directory, data)` | [Predict](#predictions) new rows with the final model of a run | |
| `predict_csv(directory, file, destination, keep=)` | The same for a CSV file of any size | `ageml predict` |
| `load_run(directory)` | Recover the report of any run | |
| `load_repeats(directory)` | Recover the reports of repeated runs | |
| `export_run(directory, file)` | Write that report as JSON | |
| `export_pipeline(directory, destination, plan)` | Write a pipeline's source and plan for editing | `ageml export` |
| `preview_revision(directory, edit=, metric=)` | Show what a revision keeps and repeats | `ageml revise --preview` |
| `revise(directory, edit=, metric=)` | Derive a run from an edit or another metric | `ageml revise` |

`ageml validate` checks a specification, `ageml schema` prints its JSON Schema and
`ageml settings` shows [what is in effect](specification.md#settings). `ageml candidates list` and
`ageml candidates show NAME` describe [what a specification can name](specification.md#catalog).

Operations that execute work share these options:

- `backend`: `LocalBackend(threads)` by default, `ContainerBackend(image, threads)`, or
  `NomadBackend(instances, slots)` for a [cluster](#nomad), all from `ageml.execution`. Source no
  one reviewed runs only with `ContainerBackend`.
- `broker`: an `ageml.llm.Broker`, to share one request limit between runs.
- `observer`: a function called with an `ageml.runs.Event` after something was committed. Its
  failures are logged and change nothing.
- `cancel`: a `threading.Event`; setting it stops the run, which can then be resumed.
- `finalize=False`: leave the test partition untouched.

## Predictions

~~~bash
ageml predict ~/.ageml/runs/RUN_ID --data new.csv --output predictions.csv --keep customer
~~~

The output has one row per row of `new.csv`, in the same order: the columns to `--keep`, a
`prediction` and, if the model provides them, a `probability of CLASS` for each class. The file is
read in parts, so it can be larger than memory, and nothing is written if a part fails.

- The model is the one that was tested. It was trained on all rows but the test ones, and it is
  not trained again, since its score would then be that of another model.
- New data needs every feature column of the training data. Other columns, target included, are
  left out. A category never seen in training is encoded as unknown, without a warning.
- The model needs the Python and library versions it was trained with and, for a run that used an
  `--image`, the same image.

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

A `RepeatReport` holds the `runs` of repeated experiments, how many were `expected`, and
`summaries` with the `scores`, `mean` and `deviation` of each kind of score.

## Repeating results

The seeds in the specification fix plan order, search and estimators, and
`evaluation.split_seed` fixes the partitions. The same specification, data and package versions
repeat the same scores, except where a language model answers or `max_time` stops the
search. Each configuration can be evaluated under several estimator seeds:

~~~yaml
seeds: {planning: 0, search: 0, estimator: [0, 1, 2], final: 0}
evaluation: {metric: rmse, split_seed: 7, folds: 5}
~~~

## Storage

AGE-ML keeps everything in one folder, `~/.ageml` unless `--home` or `AGEML_HOME` names another:

| Content | Purpose | With a tracking server |
|---|---|---|
| `runs/RUN_ID/` | State and artifacts of a run, the only evidence AGE-ML reads | stays here |
| `mlflow.db`, `mlruns/` | The local [MLflow](#mlflow) store | on the server |

`--runs-dir`, or `runs_dir=` in Python, puts runs elsewhere. A run directory holds a copy of the
data and can be moved or deleted on its own; no run is ever deleted automatically. A server is
given with `--mlflow-uri http://HOST:5000`.

## Nomad

With `age-ml[nomad]`, the fits of a run can go to a [Nomad](https://www.nomadproject.io) cluster.
Planning, language models, scores and storage stay on your machine.

~~~bash
export NOMAD_ADDR=https://nomad:4646 NOMAD_NAMESPACE=mine NOMAD_CACERT=ca.pem   # as for `nomad`
export NOMAD_TOKEN=...            # never stored, nor sent to the workers
ageml run --data churn.csv --target churned --nomad 4 --execution-workers 32
~~~

This keeps four containers, each with a core for every one of its eight simultaneous fits, until
the run ends. They start from the official Python image and install the versions of scikit-learn
and the other packages that you use, so there is no image to build and no registry to run.

| Setting | Meaning |
|---|---|
| `--nomad`, `AGEML_NOMAD` | Containers to keep; `execution.workers` is the total of fits at once |
| `--nomad-memory`, `AGEML_NOMAD_MEMORY` | MiB for each fit; 4096 by default |
| `--nomad-image`, `AGEML_NOMAD_IMAGE` | Another image with the same version of Python, `pip` and `sh` |

- **What the cluster needs.** The Docker driver and access to PyPI from the workers. The token must
  be able to submit jobs, read files and run commands in allocations (`alloc-exec`). Files travel
  through Nomad's API, compressed, and each container receives a file only once.
- **Your data goes there.** Development rows and labels are copied to the workers, and removed with the
  containers. Test rows follow only for the final test, without their labels.
- **Interruptions.** A fit whose container is lost is tried elsewhere. If the token expires or Nomad
  cannot be reached, the run stops and `ageml resume --nomad 4` continues it. Containers stop with
  the run, or by themselves after 15 minutes without work.
- **Not a sandbox.** Containers have a network, so pipelines written by a language model are refused
  there; use `--image`.

~~~python
from ageml.execution import NomadBackend

with NomadBackend(instances=4, slots=8) as backend:  # several runs can share it
    api.run(data, spec, backend=backend)
~~~

## MLflow

`age-ml[mlflow]` adds an optional view of runs in MLflow. AGE-ML never reads it back, so its
loss or failure cannot change a result. Where it is installed, `ageml run`, `resume`, `finalize`
and `revise` use it unless given `--track no`.

| Setting | Meaning |
|---|---|
| `--mlflow-uri`, `AGEML_MLFLOW_URI` | A tracking server instead of the [local store](#storage); `MLFLOW_TRACKING_URI` also works |
| `--mlflow-experiment`, `AGEML_MLFLOW_EXPERIMENT` | Experiment; otherwise the specification's `name`, or the data file's |
| `--track`, `AGEML_TRACK` | `yes` requires MLflow, `no` turns it off |

~~~bash
mlflow ui --backend-store-uri sqlite:///$HOME/.ageml/mlflow.db   # look at the local store
ageml track ~/.ageml/runs/RUN_ID --mlflow-uri http://localhost:5000       # send a run again, or elsewhere
~~~

~~~python
from ageml.tracking import MlflowObserver, local_store

observer = MlflowObserver(uri=local_store(Path("~/.ageml")), experiment="houses")
api.run(data, spec, observer=observer)
~~~

What appears there:

- **Experiment**: one study, such as `houses`.
- **Run**: `random search · seed 0 · f0b5892d`. Its description names the best configuration, its
  pipeline and the scores; `specification.json` is what was run, and `dataset.json` the task
  and columns it ran on. Repeats share the tag
  `ageml.repeats`.
- **Child run**: `03 random_forest_classifier · 0fdac548`, a configuration in the order it was
  tried. Each step is a parameter whose value is its component (`scaler = robust_scaler@1`, or
  `none`), so runs can be filtered and compared by component; hyperparameters follow as
  `model.max_depth`. The description outlines the pipeline, `pipeline.py` is its source, and the
  tag `ageml.winner` marks the best one.

Data, labels, predictions and local paths are not sent. Column names and declared settings are,
as part of the specification; an API key never is, only the name of its variable.

- With an unreachable server, MLflow retries for minutes before the observer gives up, once per
  run. Lower `MLFLOW_HTTP_REQUEST_MAX_RETRIES` to wait less.
- AGE-ML turns MLflow's own usage telemetry off unless `MLFLOW_DISABLE_TELEMETRY` is already set.
