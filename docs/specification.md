# Specification reference (version 1)

A specification says which pipelines to try and how to compare them. It names no dataset: the
[target and columns](#dataset) are given when a run starts. It is one YAML 1.2 document. `ageml validate FILE` reports every defect with
its field path; `ageml schema` prints the JSON Schema generated from the same model. The
packaged examples in `src/ageml/resources/examples` are validated by the test suite.

| Field | Meaning |
|---|---|
| `version` | The integer 1 |
| `name` | Optional; groups the runs of one study in MLflow. `ageml run` uses the data file's name |
| `evaluation` | `metric` (that of the task by default), `split_seed`, `test_fraction`, `folds`, `validation_fraction` |
| `budget` | `trials`, `fits`, `max_time`, `plans`, `max_planning_time` |
| `execution` | `workers`, `threads`, `max_fit_time`, `max_attempts` |
| `seeds` | `planning` selects which plans are proposed, and in which order; `estimator` lists the seeds every configuration is evaluated under; `repeats` repeats [everything](#repeating-an-experiment) |
| `search`, `generation`, `llm` | [How values are chosen](#search) and [who writes the source](#language-models) |
| `assistance` | What a [language model helps with](language-models.md) |
| `pipeline` | [How steps combine](#pipeline); the last one selects the model |
| `steps` | Activities by name, each with its candidates |
| `blocks` | Optional; combinations of steps that have a name of their own |
| `constraints` | Rules every plan must satisfy, or should if `soft` |

## Settings

Every value in `evaluation`, `budget`, `seeds`, `search`, `execution`, `generation`,
`assistance` and `llm` can
be replaced without editing the file. One path gives all its names:

| Specification | Option | Environment variable |
|---|---|---|
| `llm.model` | `--llm-model` | `AGEML_LLM_MODEL` |
| `budget.max_time` | `--budget-max-time` | `AGEML_BUDGET_MAX_TIME` |

The first of these that gives a value wins: an option, an environment variable, `.env` in the
current folder, the specification, and the default in `src/ageml/defaults.py`. The run records
the values it used. `ageml settings [FILE]` lists every setting, its value and its source, and
[`.env.example`](../.env.example) lists every variable.

~~~bash
ageml run --data houses.csv --target price --llm-model qwen3.8:27b-q4_K_M \
  --llm-base-url http://gpu:11434 --budget-max-time 1h30m --seeds-estimator 0,1,2
~~~

Write lists with commas and `none` to clear an optional value. Durations are numbers of seconds
or use units: `500ms`, `90s`, `30m`, `1h30m`, `2d`. A few settings belong to the machine and
are never in a specification: `--home`, `--runs-dir`, `--image`, `--nomad`, `--nomad-image`,
`--nomad-memory`, `--allow-libraries`, `--track`, `--mlflow-uri` and
`--mlflow-experiment`. In Python, pass `load_specification(file, {"budget.trials": 50})`; the
library itself reads no `AGEML_` variable. `resume`, `finalize` and `revise` keep the settings
their run was started with, apart from those of the machine.

## Dataset

~~~bash
ageml run --data churn.csv --target churned
ageml run --data wine.csv --target quality --task regression --spec specification.yaml
ageml run --data customers.csv --task clustering --ignored segment
~~~

Only `--data` is always needed, and a target unless the task has none. Without `--spec`, the
[default specification](#default-specification) covers every task. What you do not declare is
inferred by fixed rules from all rows, shown before the run starts and recorded with it. Where the
evidence allows two answers, AGE-ML asks, or takes the first one as its guess:

| Question | Evidence | Answer |
|---|---|---|
| Task (`--task`) | The specification allows only one with a target | That one |
| | Text, booleans or two distinct values in the target | `classification` |
| | Numbers with fractions, or more than 30 distinct whole numbers | `regression` |
| | Fewer distinct whole numbers | `classification` or `regression`, never guessed |
| Metric (`--evaluation-metric`) | The task | `balanced_accuracy`, `rmse` or `silhouette` |
| Kind of a column (`--numeric`, `--categorical`) | Numbers | `numeric` |
| | Up to 30 distinct whole numbers, repeated, but more than two | `numeric` or `categorical` |
| | Text or booleans | `categorical` |
| | Digits kept as text, for their leading zeros | `categorical` or `numeric` |
| Left out (`--ignored`) | Consecutive whole numbers, one per row | `ignored`, as a row number |
| | Whole numbers without repetitions in a column named like `customer_id` | `ignored`, as an identifier |
| | Dates | `datetime` or `time` |
| | Dates such as `01/02/2024`, if no row tells the day from the month | `ignored` |
| | Text that is mostly distinct, of five words or more | `text` or `ignored` |
| | Categories that pandas orders | `ordinal` |
| | Other text that is mostly distinct, such as names | `ignored`, or `categorical` if some repeats |
| How to split (`--group`, `--time`) | Repeated values in a column named like `customer_id` | Its kind, or `group` |

A cell with only `?` is a missing value, as an empty one is. Pipelines receive categories as text,
whatever their type in the data: `1` and `1.0` are both `1`.

Dates and text are used only if the specification has a [place](#pipeline) for them, as the default
one has; otherwise they are ignored.

**Ordered categories.** No value reveals that S < M < L, so give the order, from the lowest:
`--ordinal size=S,M,L`, once per column, or `ordinal: {size: [S, M, L]}` in a dataset file. The
column then arrives in pipelines as a number, its rank. A value outside the order is an error in
training, and missing in later predictions.

Check the answers all the same: a code such as `40126` looks like any quantity, so nothing asks
about it; declare it with `--categorical`. `--task` also takes a family, `prediction` or
`structure`. A forgotten target is an error, never a clustering, unless the specification allows
nothing else.

### Settling doubts

In a terminal, commands ask once for all columns with the same doubt:

~~~console
$ ageml inspect --data bikes.csv --target cnt --save bikes.yaml
few distinct whole numbers: season, mnth, hr
  taken as numeric; which are categorical instead? (names separated by commas, all, or Enter) season
~~~

Elsewhere, as in scripts and pipes, guesses are taken and a warning counts them; with `--strict`
they are errors. A task in doubt is always an error there. `inspect` runs nothing, and `--save`
writes the answers to a new file, with what was only guessed as comments:

~~~yaml
# Guessed; move a column to correct it:
#   'dteday': ignored, or maybe time (dates)
task: regression
target: cnt
numeric: [mnth, hr, temp]
categorical: [season]
ignored: [dteday]
~~~

To edit what will be tried, export the specification too. It is the one of `--spec`, or the default
one, reduced to what applies to the dataset, with the metric filled in and, as comments, the
parameters it leaves at their defaults:

~~~console
$ ageml inspect --data bikes.csv --target cnt --save bikes.yaml --save-spec bikes-spec.yaml
$ $EDITOR bikes-spec.yaml   # change ranges, remove candidates, uncomment parameters
$ ageml run --data bikes.csv --dataset bikes.yaml --spec bikes-spec.yaml
~~~

`--dataset bikes.yaml` replaces the questions in `plan` and `run`. Options outrank the file,
and columns that neither mentions are inferred. From Python, `inspect` takes a function that
[answers the questions](api.md).

`--group` keeps the rows of a group on one side of every split, and `--time` trains on the past and
tests on the future. AGE-ML may ask about them but never guesses them, and forgetting one can
inflate scores. Dates written as text are read as dates; if day and month cannot be told apart,
they are refused.

`sample_weight` and `sensitive` exist in `Inputs`, but data using them is refused until they have an
effect.

### Files larger than memory

A table takes about five times the size of its file. When that does not fit, AGE-ML refuses the
file before reading it, and `--rows` makes it work on random rows, drawn in one pass:

~~~bash
ageml run --data clicks.csv --target bought --rows 200000
ageml predict ~/.ageml/runs/RUN_ID --data clicks.csv --output all.csv  # of any size
~~~

Search, final model and test all use the sample, always the same one for a file; the report says how
many rows the file has. A sample without any row of some class is an error. Each worker holds
a copy of its rows, so leave room for `--execution-workers` of them. Most models of scikit-learn
need all their rows at once, so AGE-ML does not train on more than fits in memory.

## Pipeline

~~~yaml
pipeline:
  - parallel:
      numeric: [imputation, scaling]
      categorical: encoding
  - choice: [classification, regression]
steps:
  imputation: {candidates: {simple_imputer: {strategy: [median, mean]}}}
  scaling: {optional: true, candidates: {standard_scaler: , robust_scaler: }}
  encoding: {candidates: {one_hot_encoder: }}
  classification: {candidates: {random_forest_classifier: {n_estimators: [100, 300]}}}
  regression: {candidates: {random_forest_regressor: , ridge: }}
~~~

A **step** is an activity with a name; exactly one of its `candidates` is selected. `pipeline`
combines steps, and each part of it is the name of a step or block, or one of these:

| Form | Meaning |
|---|---|
| `[a, b]`, or `{sequence: [a, b]}` | `a`, then `b` |
| `{parallel: {numeric: a, categorical: b}}` | `a` on the numeric columns and `b` on the categorical ones, side by side, with their results joined |
| `{choice: [a, b]}` | Exactly one of `a` and `b` |

Forms nest freely, with three limits: the pipeline ends with a model, only its first part can split
the columns, and each name is used once. The kinds are `numeric`, `categorical`,
`datetime` and `text`; one that no part takes is an error, or ignored if it was inferred as dates or
text. To have
the columns of one kind pass unchanged, give them an optional step.

Steps are mandatory unless they say `optional: true`. So can a block: it is then kept or left out as
a whole, which suits steps that only make sense together:

~~~yaml
pipeline: [preparation, classification]
blocks:
  preparation: {optional: true, sequence: [scaling, reduction]}
~~~

A block needs a name only if constraints refer to it, or if the name makes the pipeline clearer.
Steps and blocks share one set of names. By convention, steps are named after activities, and blocks
after larger ones or their parts: `impute-then-scale`, `scale-and-encode`,
`classification-or-regression`.

A **candidate** names an algorithm and lists values for some of its parameters; the others keep the
library's defaults. Names are those of the library, in any spelling: `RandomForestClassifier`,
`random_forest_classifier` and `random-forest-classifier` are the same. A parameter belongs to its
step, so two steps can use the same candidate with different values.

Lists mean order and mappings do not, except that the values of a parameter are alternatives.

What suits neither the task nor the columns is left out: a candidate for another task, a step
without candidates, a part for a kind of columns that the data lacks. Constraints that require it
count as met. `ageml plan` and `ageml run` print what was ignored and why, and reports keep it in
`planning.ignored`.

The number after `@` is the version of AGE-ML's definition of the component, not of the library
that implements it. Without it, a name means the latest version, in candidates and constraints
alike: `standard_scaler` is `standard_scaler@1` until there is a second. The run records the full
name, so resuming it never changes what it uses. Write the version when a file must keep its
meaning after an upgrade of AGE-ML, and write it in all the places that name the candidate or in
none.

~~~yaml
max_iter: [100, 300]                       # choices
alpha: {low: 0.0001, high: 1.0, log: true} # closed range
feature_range: [[0, 1], [-1, 1]]           # choices of a tuple-valued parameter
~~~

Values must already have the parameter's native type: `'10'` is not an integer. An integer
literal is accepted where a float is expected. Seeds such as `random_state` belong to
AGE-ML and cannot be declared.

## Catalog

These are the registered components; each parameter not listed keeps the library's value. The
command line shows the same, with the values each parameter accepts and its default:

~~~bash
ageml candidates list --task regression  # or without a task, for all
ageml candidates show pca                # the latest version; pca@1 for that one
~~~

| Transformer | Columns | Missing values | Parameters |
|---|---|---|---|
| `simple_imputer@1` | numeric | removes | `strategy`, `add_indicator` |
| `iterative_imputer@1` | numeric | removes | `max_iter`, `tol` |
| `standard_scaler@1` | numeric | keeps | `with_mean`, `with_std` |
| `min_max_scaler@1` | numeric | keeps | `feature_range`, `clip` |
| `robust_scaler@1` | numeric | keeps | `with_centering`, `with_scaling` |
| `categorical_imputer@1` | categorical | removes | `strategy` (`most_frequent` if undeclared) |
| `one_hot_encoder@1` | categorical to numeric | removes | `min_frequency` |
| `ordinal_encoder@1` | categorical to numeric | removes | none |
| `date_features@1` | datetime to numeric | removes | `cyclical` |
| `text_features@1` | text to numeric | removes | `n_components`, `max_features`, `analyzer` |
| `power_transformer@1` | numeric | keeps | `standardize` |
| `k_bins_discretizer@1` | numeric | rejects | `n_bins`, `encode` (`ordinal` if undeclared), `strategy` |
| `binarizer@1` | numeric | rejects | `threshold` |
| `select_k_best_classification@1`, `select_k_best_regression@1` | numeric | rejects | `k` |
| `pca@1` | numeric | rejects | `n_components` (a count, or a share of the variance), `whiten` |

`date_features@1` describes each date with the time elapsed, as a share of the span seen in
training, and its place in the year, month, week and day; `cyclical: [true]` puts these on circles,
where December is next to January. `text_features@1` weighs words (TF-IDF) and compresses them to
`n_components` numbers per column. The results of both are small enough to need no scaling.

| Sampler, classification only | Missing values | Parameters |
|---|---|---|
| `smote@1` | rejects | `k_neighbors` |
| `near_miss@1` | rejects | `version`, `n_neighbors` |

Samplers balance the classes of the rows a model is fitted on, never of those it is scored on.
They need `age-ml[imbalance]` and belong in a step of their own, outside `parallel`.

| Classifier | Regressor | Missing values | Parameters |
|---|---|---|---|
| `logistic_regression@1` | | rejects | `alpha`, `max_iter` |
| | `ridge@1` | rejects | `alpha` |
| `gaussian_nb@1` | | rejects | `var_smoothing` |
| `ada_boost_classifier@1` | | rejects | `n_estimators`, `learning_rate` |
| | `linear_regression@1` | rejects | none |
| | `lasso@1` | rejects | `alpha`, `max_iter` |
| | `elastic_net@1` | rejects | `alpha`, `l1_ratio`, `max_iter` |
| `decision_tree_classifier@1` | `decision_tree_regressor@1` | keeps | `max_depth`, `min_samples_leaf`, `min_samples_split` |
| `random_forest_classifier@1` | `random_forest_regressor@1` | keeps | `n_estimators`, `max_depth`, `min_samples_leaf`, `min_samples_split`, `max_features` |
| `hist_gradient_boosting_classifier@1` | `hist_gradient_boosting_regressor@1` | keeps | `learning_rate`, `max_iter`, `max_depth`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization` |
| `svc@1` | | rejects | `C`, `kernel`, `gamma` |
| | `svr@1` | rejects | `C`, `kernel`, `gamma`, `epsilon` |
| `k_neighbors_classifier@1` | `k_neighbors_regressor@1` | rejects | `n_neighbors`, `weights` |
| `mlp_classifier@1` | `mlp_regressor@1` | rejects | `hidden_layer_sizes`, `alpha`, `max_iter` |

`svr@1` and `mlp_regressor@1` learn the target in units of its standard deviation, which is also the
unit of `epsilon`, and predict it in its own. `iterative_imputer@1` models only the columns that had
gaps in training; gaps that first appear in others get their mean.

| Clusterer | Missing values | Parameters |
|---|---|---|
| `k_means@1` | rejects | `n_clusters`, `init`, `n_init` |
| `mini_batch_k_means@1` | rejects | `n_clusters`, `batch_size`, `n_init` |
| `bisecting_k_means@1` | rejects | `n_clusters`, `bisecting_strategy` |
| `birch@1` | rejects | `n_clusters`, `threshold`, `branching_factor` |
| `gaussian_mixture@1` | rejects | `n_components` (2 if undeclared), `covariance_type`, `reg_covar` |

Two rules follow from these capabilities and need no declaration:

- If a numeric column has missing values in the development rows, a plan must impute before
  anything that rejects them. When nothing satisfies this, planning names the rule
  `missing-values-need-imputation`. Missing values that occur only in test rows are not
  foreseen, so keep an imputer if new data may have them.
- `svc@1` gives no probabilities, so it cannot be a candidate under `roc_auc` or `log_loss`.

### Other components

A candidate can also be the path of a class, with no change to AGE-ML. Any scikit-learn class that
can process new rows works, by its path or its bare name, and `ageml candidates show` describes it.
Anything else can be [written by a language model](language-models.md#components-in-your-own-words):

~~~yaml
steps:
  shaping: {candidates: {sklearn.preprocessing.SplineTransformer: {n_knots: [5, 10]}}}
  classification:
    candidates:
      sklearn.ensemble.ExtraTreesClassifier: {n_estimators: [100, 300]}
      mypackage.models.Special: {strength: {low: 0.1, high: 10.0}}
~~~

The class itself tells its task, its parameters and what they accept, whether it handles missing
values and gives probabilities, and its `random_state`, which AGE-ML sets, as it does `n_jobs`.

Classes of **other libraries, or of your own package**, follow the interface of scikit-learn: they
extend its `BaseEstimator`, can be built without arguments, and have `fit` with `predict` or
`transform`. Building one runs its code, so you allow its library on your machine, with
`--allow-libraries mypackage,xgboost`, `AGEML_ALLOW_LIBRARIES` or, in Python,
`ageml.components.allow_libraries("mypackage")`. A specification cannot do that, and says which
library it needs.

What a class cannot reveal, it can declare. A class of another library can be extended for that:

~~~python
class Lengths(TransformerMixin, BaseEstimator):
    __ageml__ = {"accepts": ["categorical"], "produces": "numeric", "missing": "removes"}
~~~

The other entries are `estimates` (the task of a model), `task` (the only one a transformer suits)
and `probabilities`. `missing` is `removes`, `keeps` or `rejects`.

- The package must be installed where AGE-ML is (`uv pip install -e .` for your own) and, with
  `--image`, in the image too. Fits run in processes that see no other folder.
- A run records the library's version or, for a package installed from its folder, a digest of its
  code, and resumes only with the same one.
- Classes that need another model as an argument, such as `StackingClassifier`, are refused.
- `xgboost.XGBClassifier` takes only classes numbered from 0; extend it to translate others.

### Default specification

Runs without `--spec` use the packaged `default.yaml`. For every task, it offers the imputers,
encoders, common scalers and most models of this catalog, with sensible domains and constraints. To
start from it:

~~~bash
python -c "from ageml.resources import FILE_DEFAULT_SPECIFICATION as f; print(f.read_text())" > specification.yaml
~~~

## Constraints

~~~yaml
constraints:
  small-networks-need-scaling:
    if: {classification: mlp_classifier, data: {rows: {max: 1000}}}
    require: {scaling: any}
  only-trees-read-codes:
    if: {encoding: ordinal_encoder}
    require: {classification: [decision_tree_classifier, random_forest_classifier]}
  prefer-minmax:
    soft: true
    require: {scaling: min_max_scaler}
~~~

`if`, `require` and `forbid` map the name of a step to one candidate, to a list of alternatives or
to `any`. A step holds when it is in the plan and, unless it says `any`, selects one of those
candidates. A block can only be `any`, and holds when at least one of its steps is in the plan. A
rule applies when all of `if` holds; then all of `require` must hold and nothing in `forbid` may.
Forbidding one candidate therefore leaves its siblings available.

A condition on `classes` or `minority_fraction` never holds for a task without classes. Inside `if`, `data` and `semantic` are conditions of another kind, so no step can have these names.

`data` compares facts about the development rows (never the test rows) with inclusive
bounds: `rows`, `numeric_features`, `categorical_features`, `columns_with_missing`,
`numeric_with_missing`, `max_categories`, `classes` and `minority_fraction`.

`semantic` states a condition in natural language. While unresolved it is *unknown*: a plan
is admitted only if the rule would be satisfied either way. If a model can be reached, it
judges the condition before planning, from the task, the target and feature column names and
the facts listed above. A whole rule can also be [a sentence](language-models.md#in-a-specification).
A verdict counts only at a stated confidence of 0.7 or more; doubt,
failure or an exhausted budget leaves the condition unknown. Judgments never override
structural or data conditions, and the report keeps each with its evidence.

Soft rules order plans, those meeting all of them first, and never exclude one.

## Planning

At most `budget.plans` plans are proposed within `budget.max_planning_time`; unless it is set, as
many as `budget.trials` can try once each. When the constraints allow fewer, the remaining trials
try more parameter values. The report says
whether the space is `complete`, `bounded` by the plan limit, `truncated` by the deadline or
`unsatisfiable`, naming the conflicting rules. `seeds.planning` reproduces the proposal
order; the sample is not claimed to be uniform.

## Language models

[What a model helps with](language-models.md) has its own page. This is how to reach one, and to let
it write the source.

~~~yaml
llm:
  provider: ollama            # or any that LangChain supports, by its name there
  model: gemma4:31b
  base_url: http://localhost:11434   # the default for ollama
  # api_key_env: MY_KEY              # names a variable; keys are never written here
generation: {source: llm, repairs: 2}
budget: {llm_requests: 50}    # all of assistance, generation, repairs and retries together
~~~

With `generation.source: llm` a model completes one factory per plan. The template writes the
imports, the function and the pipeline's structure; the model gives only the expression that
constructs each step, which is reprinted in one style. The result must pass the same
verification as the template's own source; otherwise it is returned with its diagnostics up to
`repairs` times, and a plan without admitted source is skipped. Requests describe the plan
only, without parameter values, column names or data. Such source runs only in a container:
pass `--image`, or `backend=ContainerBackend(image)`.

`max_inflight` (default 1) bounds simultaneous requests while fits continue. Pass one
`Broker` to several runs to share that limit; separate processes do not share it.
`temperature`, `seed`, `max_output_tokens`, `timeout` and `max_attempts` are optional. Some models
accept no temperature: `temperature: null` sends none.

### Providers

[LangChain](https://docs.langchain.com/oss/python/integrations/providers/overview) reaches the
provider. Ollama is installed with AGE-ML; any other needs one more package, which the error names:

| `llm.provider` | Install | Key, unless `api_key_env` names another variable |
|---|---|---|
| `ollama` | | none |
| `openai`, or a compatible service at `base_url` | `langchain-openai` | `OPENAI_API_KEY` |
| `google_genai` (Gemini) | `langchain-google-genai` | `GOOGLE_API_KEY` |
| `anthropic` | `langchain-anthropic` | `ANTHROPIC_API_KEY` |

These four are tested against a stub of their service, and Ollama also for real; others follow the
same path without a test. AGE-ML keeps for itself what a run must account for: LangChain never
retries, answers that were cut off are refused, and its tracing is off even if the environment
turns it on.

A seed is only forwarded: providers do not guarantee the same answer twice.
With Ollama, `thinking: false` stops models that support it from reasoning before every answer.
That is much faster and may change the answers; it is the default. `thinking: null` leaves it to
the model.

## Evaluation

Test rows are reserved first, before profiling and planning. The remaining development rows
form `folds` cross-validation folds, or one holdout of `validation_fraction` when `folds`
is 1. Every configuration uses the same folds. Classification splits are stratified; `group`
keeps related rows on one side of every split; `time` trains on the past only and never
separates simultaneous rows. Impossible combinations, such as a class with too few rows,
are rejected before a run exists.

A trial's score is the mean over all folds and a configuration's is the mean over all
estimator seeds. If any is missing there is no score. Metrics: `accuracy`,
`balanced_accuracy`, `f1_macro`, `roc_auc`, `log_loss`, `r2`, `rmse`, `mae`, and for clustering
`silhouette`, `calinski_harabasz` and `davies_bouldin` (lower is better).

After the search, the best configuration (the earliest admitted on ties) is frozen, refitted
on all development rows with `seeds.final` (by default the first estimator seed) and tested
once. A failed refit prevents testing, a failed test never promotes another configuration,
and a test interrupted without a durable outcome is recorded as such, not repeated.
`--search-only` stops before this; `ageml finalize RUN_DIRECTORY` does it later.

## Clustering

`--task clustering` takes no target; give a column of known groups as `--ignored`. All else
works as for the other tasks: clusters are fitted on training rows and must then label validation
rows and, for the winner, test rows. Methods that cannot label new rows, such as DBSCAN and
agglomerative clustering, are therefore not in the catalog.

Pipelines scale and encode data differently, so scores in their own spaces could not be compared.
Every clustering is instead scored in one space, computed from the development rows: numeric
columns are imputed with the median and standardized, and rows with different categories are one
unit apart. Preprocessing helps only if it leads to groups that are compact and separate there.
A validation fold where every row falls in one cluster has no score, so its configuration fails.
`silhouette` uses at most 10,000 rows of a fold, always the same ones.

These scores measure shape, not meaning: `silhouette` often prefers few, coarse clusters. Bound
`n_clusters` by what you can use.

## Search

~~~yaml
search: {strategy: guided, batch: 4}   # grid (default), random, tpe or guided
seeds: {search: 0}
budget: {trials: 40}
~~~

Plans take turns to contribute one configuration, equally unless told otherwise, and no
configuration is proposed twice. A plan whose finite space is covered leaves the others to
continue.

- `grid` covers listed values in declared order and rejects ranges before a run starts.
- `random` draws uniformly, on a logarithmic scale when a range says `log: true`.
- `tpe` learns each plan's promising values from earlier scores, using Optuna; install
  `age-ml[tpe]`. The first ten proposals of a plan are random, so give it a larger budget. A
  configuration that fails counts as worse than any scored one.
- `guided` is `tpe` that also spends the budget where it pays: unless declared otherwise, it sets
  `turns: adaptive` and, with more than five folds, `stop_after: 5`. Both are described below;
  `turns: equal` and `stop_after: never` turn them off.

`tpe` and `guided` propose `batch` configurations at a time and wait for all of them before learning.
Small batches learn sooner; batches smaller than `execution.workers` can leave workers idle.
`batch` does not affect the other strategies, unless turns are adaptive or `stop_after` is set.

With `turns: adaptive`, under any strategy, plans that score well get more turns. Each plan is
tried once; then turns are shared in proportion to 1, 1/2, 1/3 and so on, from the plan with the
best validation score down. No plan is given up, places are updated after every `batch`, and a plan
that only failed comes last. Set `budget.plans` well below `budget.trials` with it: with one trial
for each plan it changes nothing. `equal`, the default but for `guided`, gives every plan as many turns.

With `stop_after: 5`, under any strategy, a configuration is compared after five folds with the best
one of the batches before. If it is worse on those folds by more than two standard errors of the
difference, it is given up: the other folds are not run, it is reported as `stopped` and has no
score. Folds after the fifth wait for the comparison. It needs more folds than that, counting those
of every estimator seed, and is off by default but for `guided`. A high number is safer and saves less.

With template source, the same specification, data and library versions propose the same
configurations whatever the number of workers, as long as fits give the same scores and
neither time nor lost workers cut the run short. A resumed search continues from its recorded
proposals.

### Prioritizing plans

~~~yaml
search: {strategy: random, prioritizer: llm, exploration: 0.25}
~~~

With `prioritizer: llm`, the default, a model is asked once, before planning, which options it would try first in
the steps where it matters, such as `model: [random_forest_classifier@1, ada_boost_classifier@1]`.
It sees the steps and their options, the metric, the names and roles of the feature and target
columns, and aggregate facts about the development rows; never test rows or scores.

The solver then proposes plans as if those preferences were constraints, and an `exploration` share
of `budget.plans` without them; `shortlist` can limit the former further. A preference that contradicts the constraints or a more
confident preference is ignored, and when too few plans follow them all the least confident is
given up first. The shortlisted plans share the turns that would otherwise
go to all; an `exploration` share of turns and of plans, which cannot be zero, does not depend on
the model.

The model can neither admit a plan nor exclude one, and does not affect scores or selection. An
answer that names an unknown step or option, repeats a step or is malformed is discarded whole,
and the search proceeds as with `prioritizer: none`. The report's `planning.advice`
holds the answer with its reasons and confidence, and `planning.shortlist` the plans. A resumed run keeps them without asking again. The request counts
towards `budget.llm_requests`.

## Execution and budgets

A configuration under one estimator seed is a trial. A configuration is admitted only if
its complete seed group fits the remaining `trials` and `fits`, and it has an aggregate
score only when every seed succeeded. Retries consume `fits`, and one fit is always reserved for the
final refit. `max_time` bounds the search, not finalization.

Each fit runs in a fresh process that receives training rows, their labels and unlabeled
rows to predict. Failures are classified as `invalid-configuration`, `code-defect`,
`fitting-failure`, `invalid-output`, `timeout`, `cancelled` or `infrastructure-failure`;
only the last is retried, up to `max_attempts`.

`ageml resume RUN_DIRECTORY` continues an interrupted run in the same environment without
repeating committed work.

## Repeating an experiment

`seeds.estimator: [0, 1, 2]` scores every configuration under three estimator seeds, on the same
splits. `seeds.repeats: 5`, or `--seeds-repeats 5`, instead repeats the whole experiment: each
repeat adds to the split, planning, search and estimator seeds, so it holds out other test rows
and may choose another winner. The first repeat uses the seeds as written, and budgets apply to
each repeat.

The runs share a folder, `~/.ageml/runs/repeats-ID`. The summary gives the mean and sample standard
deviation of validation and test scores, and how many repeats they cover. `ageml resume` on that
folder finishes incomplete repeats. Test rows of different repeats overlap, so the deviation
describes variability between experiments; it is not a confidence interval.

## Revisions

~~~bash
ageml export RUN_DIRECTORY edit/          # pipeline.py, plan.json and base.json
ageml revise RUN_DIRECTORY --edit edit/ --image IMAGE --preview
ageml revise RUN_DIRECTORY --edit edit/ --image IMAGE
ageml revise RUN_DIRECTORY --metric f1_macro
~~~

`revise` never changes the original run. It derives another one that keeps every fit the
change cannot affect, runs the rest within the same budget, and selects and finalizes again.
`--preview` shows how many fits are kept and why others are not, and runs nothing.

- **Source.** Edit `pipeline.py`. It passes the same verification as any other source, so code
  the verifier cannot read, such as a helper function, is refused. Edited source runs only in a
  container.
- **Structure or domains.** Edit `plan.json` too, so that it says what the source does. A
  revised plan may use any registered component, but must satisfy the hard constraints. It
  replaces the exported plan and is searched afresh.
- **Metric.** Retained predictions are scored again without fitting. `log_loss` and `roc_auc`
  need probabilities, which are kept only by runs that used such a metric; otherwise every
  fit is repeated.

A fit is kept only in the same environment, image included. To edit source later without
repeating everything, use `--image` from the first run.

If the original run, or one it derives from, had opened the test partition when the revision
was made, the new test score is labelled `post-hoc-test`: whoever revised could have seen it, so
it is not independent evidence. AGE-ML cannot tell what happened later or in sibling runs:
finalize only one of them, or confirm on fresh data.
