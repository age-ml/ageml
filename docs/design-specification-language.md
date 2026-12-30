# Design: a general specification language

**Status:** sections 2 to 4 are implemented and described in the
[specification reference](specification.md), except for `evaluation.report` and the dataset file. Of
section 5, the fixed rules over all rows are implemented; other sources and deciders, and the
warning about columns that look like a group or time, are to come. The taxonomy of tasks is settled,
and its registry is in `components.tasks`.

What is not marked *proposed* is agreed. Section 7 lists what is still open.

## 1. Principles

- A specification is a reusable policy. It names no dataset, no column and no target.
- Few general concepts, which combine freely. No phase, such as preprocessing or training, is built
  into the language.
- In YAML, a list means order and a mapping means no order. The one exception is the domain of a
  parameter, where `[100, 300]` lists alternatives.
- One way to write each thing, except that a block may be named or written in place.
- Whatever is inferred is shown with its reason and recorded in the run, so a run can be repeated
  without inferring it again.

## 2. Concepts

| Concept | Meaning |
|---|---|
| Candidate | One algorithm, with domains for some of its parameters |
| Step | A named low-level activity; exactly one of its candidates is selected |
| Block | A combination of steps and other blocks, named or written in place |
| Pipeline | The outermost sequence |
| Constraint | What a condition requires or forbids, naming steps or blocks |

A block has one of three forms:

| Form | Meaning | Written as |
|---|---|---|
| `sequence` | One part after the other | a list |
| `parallel` | Parts side by side, results joined | a mapping from a kind of columns to the part that takes them |
| `choice` | Exactly one of the parts | a list, whose order has no meaning |

There is no separate concept for a route (a `parallel` block), a cascade (a `sequence`) or a stage
(any named block).

A plain list is a sequence wherever a part is expected, as it is for `pipeline`. The keyword
`sequence` is needed only to say more about it, such as `optional: true`.

## 3. Syntax

~~~yaml
version: 1
pipeline:
  - parallel:
      numeric: [imputation, scaling]
      categorical: encoding
  - choice: [classification, regression]

steps:
  imputation:
    candidates: {simple_imputer: {strategy: [median, mean]}}
  scaling:
    optional: true
    candidates: {standard_scaler: {}, robust_scaler: {}}
  encoding:
    candidates: {one_hot_encoder: {}}
  classification:
    candidates:
      random_forest_classifier: {n_estimators: [100, 300]}
      k_neighbors_classifier: {n_neighbors: [3, 10, 30]}
  regression:
    candidates: {random_forest_regressor: {}, ridge: {}}

constraints:
  neighbors-need-scaling:
    if: {classification: k_neighbors_classifier}
    require: {scaling: any}
~~~

`evaluation`, `budget`, `seeds`, `search`, `execution`, `generation` and `llm` stay as they are,
except that `evaluation.metric` becomes optional and `evaluation.report` is new: other metrics to
compute on validation and test rows, which never influence the selection. A reported metric that a
model cannot provide, such as `roc_auc` without probabilities, is shown as unavailable and does not
exclude the model.

The same pipeline with names, which constraints can then use:

~~~yaml
pipeline: [preprocessing, modelling]
blocks:
  preprocessing:
    parallel: {numeric: impute-then-scale, categorical: encoding}
  impute-then-scale: {sequence: [imputation, scaling], optional: true}
  modelling: {choice: [classification, regression]}
~~~

### Structure

- Only the first part of a pipeline can split the columns, because their names are lost after the
  first step. Lifting this, and letting several parts take the same columns, needs no new syntax for
  the former and a list under `parallel` for the latter.
- Steps and blocks share one set of names. Each is used at most once in the pipeline, because
  constraints and parameters refer to it by name. Two imputations are therefore two steps, such as
  `numeric-imputation` and `categorical-imputation`.
- A part is a name or a block written in place. Only a named block can be used in constraints.
- A block cannot contain itself.
- A step or block is mandatory unless it says `optional: true`. Most steps are mandatory, so this is
  the shorter spelling. The paper has the opposite default, `mandatory: true`.
- An optional block is kept or left out as a whole: if any of its steps runs, all its mandatory
  steps run. This expresses steps that only make sense together.
- Whichever way the choices fall, the pipeline ends with a step suited to the task, and the columns
  each step receives are of a kind it accepts. As today, violations are reported before any run.

### Constraints

- `if`, `require` and `forbid` map a step to `any`, to one candidate or to a list of alternative
  candidates; they map a block to `any`.
- A step holds when it runs and, if candidates are given, selects one of them. A block holds when at
  least one of its steps runs.
- Every entry of `if` and of `require` must hold, and no entry of `forbid` may.
- `soft: true` keeps its present meaning. The conditions on `data` and the `semantic` ones move
  inside `if`, so no step or block can have these two names.

### Parts that do not apply

A specification meets datasets its author never saw, so some parts will not apply:

- a branch of a `parallel` block disappears when the data has no column of its kind;
- a candidate disappears when it does not suit the task, and a step when no candidate is left;
- a block disappears when no part is left, and a `choice` with one part left takes it.

A requirement on a part that does not apply counts as met. The run lists every part it ignored and
why. A column that no branch takes is an error: features are never dropped silently.

### Names

- A candidate and its parameters have the names of the library that implements them. Case, `-` and
  `_` are ignored: `RandomForestClassifier`, `random_forest_classifier` and
  `random-forest-classifier` are one name. A prefix, such as `xgboost.`, can tell libraries apart
  once there is more than one.
- `gaussian_naive_bayes` became `gaussian_nb`. `logistic_regression` takes `alpha`, as scikit-learn
  does since it deprecated `C`. Components with no exact counterpart, such as `categorical_imputer`,
  `select_k_best_classification` and the `svr` that rescales its target, need a decision each.
- `@1` still pins the version of a component.
- By convention, steps are named after low-level activities (`imputation`, `scaling`), and blocks
  after larger ones (`preprocessing`) or after their parts, joined by `-then-` for a sequence,
  `-and-` for a parallel block and `-or-` for a choice.

## 4. Dataset inputs

What concerns the data is given when a run starts:

~~~bash
ageml run --data churn.csv --target churned
ageml run --data churn.csv --target churned --spec my.yaml
ageml run --data customers.csv --task clustering
~~~

- Without `--spec`, a default specification covers every supported task.
- Column kinds and roles (`numeric`, `categorical`, `ignored`, `group`, `time`) are inferred or
  declared. For many columns, a dataset file can hold them, and one command can write it from what
  was inferred, for the user to correct.
- `group` and `time` are never inferred, because missing one silently inflates scores. AGE-ML
  asks when a column looks like one.

## 5. Inspection

Two pluggable parts answer two questions:

- **How are facts gathered?** From all rows, or from a sample when the data is large. Sampling saves
  little until data can be loaded in parts: today a file is read into memory whole.
- **Who decides from the facts?** Fixed rules, a language model or the user.

Deciders form a chain, and the first confident answer wins:

1. what the user declared;
2. fixed rules;
3. a language model, if enabled; it sees column names and aggregate facts, never values;
4. the user, in an interactive terminal;
5. otherwise an error that names the option to set.

Every answer records its source and reason. A resumed or revised run reuses the recorded answers.

### Rules

| Question | Evidence | Answer |
|---|---|---|
| Kind of a column | numbers | numeric |
| | text or booleans | categorical |
| | digits with leading zeros in the file | categorical |
| | dates, free text, one distinct value per row | ignored, with a warning |
| Task, given a target | text, booleans or two distinct values | classification |
| | numbers with fractions | regression |
| | integers with few distinct values | unclear: ask the next decider |
| | integers with many distinct values | regression |
| Metric | classification | `balanced_accuracy` |
| | regression | `rmse`, suggesting `mae` for a target with extreme values |
| | clustering | `silhouette` |

The metric follows the task and not the distribution of the target, since the right one depends on
the cost of errors, which data does not show. Codes such as `40126` look like quantities and must be
declared. An order such as S < M < L cannot be inferred by rules either; an `ordinal` kind comes
later. "Few" is at most 30 for now. A row number, which is consecutive whole numbers, is ignored too.

## 6. Taxonomy of tasks

### What makes a task admissible

AGE-ML selects pipelines by comparing scores. A task is admissible when:

1. a fitted pipeline can be applied to rows it has not seen;
2. its output there has a score that is comparable between different pipelines;
3. there is a split that keeps this score honest.

A task is then an entry in a registry that declares its **inputs**, the **output** of the last step,
its **metrics** with a default, its **split** and the **rule** that recognizes it. Adding a task adds
an entry and candidates, and does not change the language.

### First tasks

| Family | Task | Required besides the data | Optional | Default metric | State |
|---|---|---|---|---|---|
| Prediction | Classification | target | group, time | `balanced_accuracy` | supported |
| | Regression | numeric target | group, time | `rmse` | supported |
| | Ranking | target (relevance), query | time | NDCG | new |
| | Forecasting | numeric target, time, horizon | series, columns known ahead | MASE | new |
| Structure | Clustering | the task | range of clusters | `silhouette` | supported |
| | Anomaly detection | the task, known anomalies | expected share | average precision | new |
| | Dimensionality reduction | the task, number of dimensions | | trustworthiness | new |

- `--task` accepts a family or an exact task. A target implies prediction, and its values tell
  classification from regression. A query column implies ranking and a horizon implies forecasting,
  so these need no `--task` either *(proposed)*.
- Without a target the task must be given, unless the specification allows only one. The default
  specification allows several, so a forgotten target is an error and not a clustering.

Later: multi-output regression, multilabel and ordinal classification, survival, density estimation.

### What each new task needs *(proposed)*

| Task | Candidates | Split | Work |
|---|---|---|---|
| Anomaly detection | `isolation_forest`, `one_class_svm`, `local_outlier_factor` | stratified on the known anomalies | small |
| Dimensionality reduction | `pca`, `kernel_pca`, `isomap`; not t-SNE, which cannot place new rows | random | small |
| Ranking | the regressors, scoring each row alone; true rankers need a library such as LightGBM | a query stays on one side | medium |
| Forecasting | the regressors, over features built from the past, and a naive forecast to beat | past to future, repeated from several dates | large |

### Cases that need care

- **Anomaly detection** has no trustworthy score without some known anomalies. They are used to
  score, never to fit. Without them AGE-ML could fit a detector but not choose between two, so the
  first version requires them.
- **Dimensionality reduction** scores usually improve with more dimensions, so pipelines are only
  comparable at a fixed number. They are compared in one common space, as clusterings are. As a step
  before a model, `pca` needs none of this and works today.
- **Clustering** needs methods that can label new rows, which excludes DBSCAN. A range for the
  number of clusters is the most useful input, as `silhouette` often prefers very few.
- **Ranking** is scored within each query, so a query with one row, or with equal relevance
  everywhere, says nothing and is left out of the score.
- **Forecasting** differs most. A row needs the history before it, both to fit and to predict, while
  every other task treats rows one by one. A column whose future values are unknown when forecasting,
  such as the weather, leaks the future unless it is delayed by the horizon. AGE-ML would delay every
  column that is not declared as known ahead.

### Not admissible for now

- Association rules: nothing to apply to new rows and score.
- Causal effects: the true effect of a treatment is never observed on a row, so ordinary scores do
  not apply.
- Semi-supervised learning: a target with missing values is refused today.
- Images, audio and long text: the data is a table.

## 7. Open questions

1. Forecasting: are the features built from the past a step of the language, with the delays as
   parameters to search, or prepared by AGE-ML before the pipeline? A step is more general, but it is
   the only one that needs other rows. It deserves a design of its own.
2. Ranking: is scoring each row with a regressor enough at first, or is LightGBM needed as an extra?
3. Is a free order between steps needed, as in the paper? A fourth form, `any-order`, could add it,
   and each use multiplies the number of plans.
4. Is there a dataset file, or are there options only?
5. Which tasks must be in place for release 6.0.0?

## 8. Order of work

1. The language: steps, blocks, constraints and names. Done.
2. Dataset inputs at launch, the registry of tasks and inference by fixed rules, for the three
   tasks supported now. Done.
3. Pluggable inspection: questions, the user and a function as deciders, and the dataset file are
   done; a language model, sampling and reported metrics are next.
4. Anomaly detection, then dimensionality reduction, then ranking.
5. Forecasting, after its own design.
