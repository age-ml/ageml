# AGE-ML

**End-to-end AutoML that follows your rules, and shows its work.**

[![CI](https://github.com/age-ml/ageml/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/age-ml/ageml/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue)](pyproject.toml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)
[![Paper](https://img.shields.io/badge/paper-FGCS%202027-orange)](https://doi.org/10.1016/j.future.2026.108988)

From a raw table to predictions on new data, in one tool. AGE-ML understands your columns, designs
pipelines, tunes them, tests the best one honestly, and gives you a model with the full story of how
it was chosen.

Most AutoML tools give you a model and ask for your trust. AGE-ML takes a short, readable
**specification** of what a pipeline may contain and which rules it must respect, or starts from a
sensible one. A language model brings the experience, a constraint solver enforces the rules, and
cross-validation has the last word.

```mermaid
flowchart LR
    D[Table] --> U[Understand<br/>columns, task, privacy]
    U --> P[Plan<br/>rules and solver]
    S[Specification] --> P
    P --> B[Build<br/>templates or LLM]
    B --> X[Search<br/>cross-validation]
    X --> T[Test<br/>once]
    T --> M[Predict]
    X -.-> R[(Record<br/>of everything)]
    T -.-> R
```

## Quick start

~~~bash
pip install "age-ml @ git+https://github.com/age-ml/ageml.git"   # Python 3.12
ageml run --data churn.csv --target churned
~~~

No configuration needed. AGE-ML works out the rest, and tells you why:

~~~text
assistance: gemma4:31b (http://localhost:11434)
task: classification (churned has values that are not numbers)
metric: balanced_accuracy (the default for classification)
numeric: age, income (numbers)
ignored: customer (a row number)
plan: ordinal (according to the model: basic < plus < pro)
rule few-rows-suit-simple-models: applies (The dataset has 480 development rows.)
...
best validation balanced_accuracy: 0.871078
test balanced_accuracy: 0.868347
~~~

Then use the model on new data:

~~~bash
ageml predict ~/.ageml/runs/RUN_ID --data new.csv --output predictions.csv
~~~

Without a target, look for groups: `ageml run --data customers.csv --task clustering`.

## What it does, and why

| Step | What you get | Why |
|---|---|---|
| **Understand** | The task, the metric and the kind of each column are inferred: numbers, categories, dates, text. You are asked when in doubt | Setup mistakes, such as reading a code as a quantity, spoil everything after them |
| **Protect** | A language model sees names and counts first, then summaries of harmless columns only | Its advice should not cost you your data's privacy |
| **Plan** | A solver lists only pipelines that obey your rules, for classification, regression and clustering | Rules are guaranteed, not hoped for, and no time goes to pipelines you would reject |
| **Advise** | The model suggests values to try and what to try first, and applies rules written in plain words | Experience narrows the search. It only advises, so a wrong hint cannot break the conditions you wrote |
| **Build** | Readable scikit-learn code from templates, or written by a model and checked | You can read, export and edit what runs |
| **Extend** | Any scikit-learn class that handles new rows, other libraries, or a component [you describe in words](docs/language-models.md#components-in-your-own-words) | The catalog should not be the limit. Code a model wrote runs only in a container |
| **Search** | Grid, random or Bayesian (TPE) search in parallel, here or on a [Nomad cluster](docs/api.md#nomad), within limits on trials and time | You decide the cost in advance |
| **Test** | Test rows are set aside first and used once, on the final model | A score that guided the search is too optimistic to report |
| **Use** | Predictions for new files of any size, with class probabilities | A model is worth something when it is used |
| **Trace** | Data, splits, seeds, code and environment are recorded, with optional [MLflow](docs/api.md#mlflow) tracking | Results can be explained, compared and reproduced |
| **Continue** | Interrupted runs resume. After an edit, only what it affects is run again | Finished work is never paid for twice |

## Write your own rules

A specification says which steps a pipeline has, what each may use, and what must go together. It
names no dataset, so one file can serve many, and it can be reviewed and versioned like code.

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
  few-rows: {describe: "With only a few hundred rows, avoid deep trees.", soft: true}
~~~

~~~bash
ageml plan --spec specification.yaml --data churn.csv --target churned   # what is allowed?
ageml run  --spec specification.yaml --data churn.csv --target churned
~~~

Not starting from scratch? `ageml inspect --data churn.csv --target churned --save-spec FILE` writes
one for your data, ready to edit. `ageml candidates list` shows the 40 or so built-in components, and
[any other class](docs/specification.md#other-components) can be named by its path: from
scikit-learn, from a library you allow, such as XGBoost, or from your own package.

## The language model

It is on by default, and AGE-ML works without it too: if no model can be reached, it says so and goes
on with fixed rules. Run one locally with [Ollama](https://ollama.com), or use a hosted one through
[LangChain](https://python.langchain.com):

~~~bash
ollama pull gemma4:31b                                   # the default, on this machine
export AGEML_LLM_BASE_URL=http://gpu:11434               # or on another one
ageml run --data churn.csv --target churned
ageml run --data churn.csv --target churned --assistance-mode off    # or not at all
~~~

It says what columns mean, which values are worth trying, what your plain-language rules imply for
this table, and which pipelines to try first. It never sees test rows, and it cannot step outside your
specification. [What it does, what it sees and how to turn it down](docs/language-models.md).

Something no library has? Describe it, and the model writes it. Its code is tested in a container, reviewed
by a model, and used [only if you approve](docs/language-models.md#components-in-your-own-words):

~~~yaml
candidates:
  rare_grouper: {describe: "Replace categories with fewer than min_rows rows by 'other'.", min_rows: [5, 20]}
  XGBClassifier: {runtime: xgboost, max_depth: [3, 6]}
~~~

It can also write the pipelines, with `--generation-source llm`. Its code is checked against the plan
and runs in a container without a network, which needs Podman and the
[worker image](CONTRIBUTING.md#worker-image).

## Use it from Python

~~~python
import pandas as pd

from ageml import api
from ageml.specification import Inputs, load_specification

data = pd.read_csv("churn.csv")
report = api.run(data, load_specification(), Inputs(target="churned"))
print(report.best.score, report.final_evaluation.result.score)
predictions = api.predict(report.directory, data)
~~~

## Learn more

| | |
|---|---|
| [Specification](docs/specification.md) | The language: steps, candidates, constraints, budgets |
| [Language models](docs/language-models.md) | What they help with, what they see, how to turn them down |
| [Commands and Python API](docs/api.md) | Every operation, reports, storage and [MLflow](docs/api.md#mlflow) |
| [Examples](src/ageml/resources/examples) | Specifications to start from |
| [Architecture](docs/architecture.md) | How it works inside |
| [Benchmarks](https://github.com/age-ml/benchmarks) | Experiments and comparisons with other tools |

Optional extras: `tpe` for `tpe` and `guided` search, `imbalance` for resampling, `mlflow` for tracking,
`nomad` for clusters.
`ageml settings` lists every option; each can also be an environment variable or a line in `.env`.

## Cite

AGE-ML is inspired by the approach presented in this paper. If it helps your research, please cite it:

> M. Matteini, M. Magnini, M. Francia, G. Ciatto, A. Omicini. *A specification-driven and governed
> agentic AutoML framework for reliable MLOps.* Future Generation Computer Systems 191 (2027) 108988.
> [doi:10.1016/j.future.2026.108988](https://doi.org/10.1016/j.future.2026.108988)

~~~bibtex
@article{ageml2027,
  title   = {A specification-driven and governed agentic {AutoML} framework for reliable {MLOps}},
  author  = {Matteini, Mattia and Magnini, Matteo and Francia, Matteo and Ciatto, Giovanni and Omicini, Andrea},
  journal = {Future Generation Computer Systems},
  volume  = {191},
  pages   = {108988},
  year    = {2027},
  doi     = {10.1016/j.future.2026.108988}
}
~~~

## Contribute

Issues and pull requests are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under
[Apache 2.0](LICENSE).
