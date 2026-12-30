# AGE-ML

A clean reimplementation of specification-driven agentic AutoML.

Implemented so far: strict YAML specifications for classification, regression and clustering, planned under
declarative constraints, compiled into a reviewed template or written by an LLM and verified,
searched by grid, random or TPE, and executed with complete provenance (roadmap stages S1-S9).

Give AGE-ML a table and the column to predict, and it searches for the best pipeline:

~~~bash
ageml run --data churn.csv --target churned
~~~

It infers the task, the metric and the kind of every column, and shows each with its reason:

~~~text
task: classification (churned has values that are not numbers)
metric: balanced_accuracy (the default for classification)
numeric: age, income (numbers)
ignored: customer (a row number)
categorical: country (text)
~~~

In a terminal it asks about what is in doubt; `ageml inspect --save FILE` keeps your answers for
`--dataset FILE`. [Correct what it got wrong](docs/specification.md#dataset) with options such as
`--task`, `--numeric` and `--ignored`. Without a target, name a task: `--task clustering`.

`ageml inspect --save-spec FILE` exports the specification for your data, with every parameter range
to edit. To decide yourself what a pipeline may contain, write one. It names no dataset, so it can
serve many:

~~~yaml
version: 1
pipeline:
  - parallel:
      numeric: [imputation, scaling]
      categorical: encoding
  - classification
steps:
  imputation:
    candidates: {simple_imputer: }
  scaling:
    optional: true
    candidates: {standard_scaler: , robust_scaler: }
  encoding:
    candidates: {one_hot_encoder: }
  classification:
    candidates:
      random_forest_classifier: {n_estimators: [100, 300]}
      k_neighbors_classifier: {n_neighbors: [3, 10, 30]}
constraints:
  neighbors-need-scaling:
    if: {classification: k_neighbors_classifier}
    require: {scaling: any}
~~~

`pipeline` says how steps combine: one after another in a list, side by side on their own columns
under `parallel`, or one of several under `choice`. Each step selects one of its `candidates`, and
each candidate lists values to try for its parameters.

Names mean the latest version of a component; write `standard_scaler@1` to
[pin one](docs/specification.md#pipeline). `ageml candidates list` shows what you can name, and
`ageml candidates show random_forest_classifier` the parameters of one, with what they accept. You can
also name [any other class](docs/specification.md#other-components) by its path, from scikit-learn, a
library you allow or your own package.

~~~bash
ageml validate specification.yaml
ageml plan --spec specification.yaml --data churn.csv --target churned
ageml run --spec specification.yaml --data churn.csv --target churned
ageml resume ~/.ageml/runs/RUN_ID
ageml predict ~/.ageml/runs/RUN_ID --data new.csv --output predictions.csv
ageml export ~/.ageml/runs/RUN_ID edit/
ageml revise ~/.ageml/runs/RUN_ID --edit edit/ --image localhost/ageml-worker
~~~

Change anything without editing the file, through an option, an environment variable or `.env`
(start from [`.env.example`](.env.example)); `ageml settings` shows what is in effect:

~~~bash
ageml run --data churn.csv --target churned --budget-max-time 30m --seeds-repeats 5
AGEML_LLM_MODEL=gemma4:31b AGEML_LLM_BASE_URL=http://gpu:11434 ageml run \
  --data churn.csv --target churned --generation-source llm --image localhost/ageml-worker
~~~

~~~python
from pathlib import Path

from ageml.api import load_run, run
from ageml.specification import Inputs, load_specification

spec = load_specification(Path("specification.yaml"))  # without a file, the default one
result = run(frame, spec, Inputs(target="churned"))
print(result.best.score)  # validation evidence, the only selection signal
print(result.final_evaluation)  # one independent test of the frozen, refitted winner
assert load_run(result.directory) == result
~~~

See the [specification reference](docs/specification.md), the [API reference](docs/api.md), the
packaged [examples](src/ageml/resources/examples) and, for users of version 5, the
[migration guide](docs/migration.md). Extras: `age-ml[tpe]` for adaptive search,
`age-ml[imbalance]` for resampling and
`age-ml[mlflow]` for [tracking](docs/api.md#mlflow).

Everything is kept in [one folder](docs/api.md#storage), `~/.ageml` unless told otherwise.

## Develop

Use Python 3.12 and uv:

~~~bash
uv sync --locked
uv run ageml --help
uv run ageml --version
uv run python -m ageml --version
~~~

The console and module entry points use the same main function. Invoking the CLI
without arguments displays help.

~~~bash
uv run poe test
uv run poe static-checks
uv run poe worker-image    # needs Podman
uv run poe container-test  # needs the worker image
uv run poe provider-test   # needs AGEML_OLLAMA_URL and AGEML_OLLAMA_MODEL
uv run poe ci-coverage
uv run poe coverage-report
uv build
~~~

ci-coverage runs the offline tests with branch coverage and checks the built wheel
in a fresh runtime-only environment outside the checkout.

Local hooks can be installed with:

~~~bash
uv run poe install-hooks
~~~

## Design and next work

- [Architecture](docs/architecture.md): ownership, boundaries and scientific contracts.
- [Complete reimplementation plan](docs/reimplementation-plan.md): ordered TDD stages.
- [Next slice](docs/next-step.md): the supported classical product.
- [Provenance](docs/provenance.md) and [reuse ledger](docs/reuse-ledger.md).
- [Release policy](docs/releases.md).

Library implementation belongs here. Campaigns, dataset downloads, baselines, analyses
and paper assets belong in the separate benchmarks repository.

Introduce modules and dependencies as their first tested behavior arrives. Templates,
LLM generation and human revisions will share one source and execution contract.

## Generated CI

gha.config.yaml is authoritative. Use the Node toolchain selected by package.json:

~~~bash
npm ci
npx gha-gen generate
npx gha-gen check
~~~

Commit the configuration and generated outputs together. The initial workflow targets
Python 3.12 on Linux, Windows and macOS. Publication is disabled because the release
mapping is absent. GitHub remotes and organization settings are deliberately unset.

## License

Apache-2.0; see LICENSE. Template attribution is preserved in the provenance record.
