# Specification reference (version 1)

A specification is one YAML 1.2 document. `ageml validate FILE` reports every defect with
its field path; `ageml schema` prints the JSON Schema generated from the same model. The
packaged examples in `src/ageml/resources/examples` are validated by the test suite.

| Field | Meaning |
|---|---|
| `version` | The integer 1 |
| `task` | `classification` or `regression` |
| `columns` | Column roles; every data column must be declared |
| `evaluation` | `metric`, `split_seed`, `test_fraction`, `validation_fraction` |
| `budget` | `trials`, `fits`, `run_seconds`, `plans`, `planning_seconds` |
| `execution` | `workers`, `threads`, `fit_seconds`, `max_attempts` |
| `seeds` | `planning` selects which plans are proposed, and in which order; `estimator` lists the seeds every configuration is evaluated under |
| `constraints` | Rules every plan must satisfy, or should if `soft` |
| `pipeline` | Ordered stages; the last one selects the estimator |

## Columns

`target`, `numeric`, `categorical` and `ignored` are supported. `group`, `time`,
`sample_weight` and `sensitive` are recognized, but data using them fails preflight until
the matching policy exists: they are never silently dropped.

## Pipeline

A stage has an `id`, may be `optional`, and lists `candidates`. The first stage may instead
list `routes`, each sending one column kind through its own `steps`. Ids are unique across
the document because they own parameters: `imputer` and `classifier` can both declare
`max_iter`, and one candidate can occur in several stages.

A candidate names an exact registry entry in `use` and gives a domain to some of its
`parameters`; undeclared parameters keep the library default.

~~~yaml
max_iter: [100, 300]                       # choices
alpha: {low: 0.0001, high: 1.0, log: true} # closed range
feature_range: [[0, 1], [-1, 1]]           # choices of a tuple-valued parameter
~~~

Values must already have the parameter's native type: `'10'` is not an integer. An integer
literal is accepted where a float is expected. Seeds such as `random_state` belong to
AGE-ML and cannot be declared.

## Constraints

~~~yaml
constraints:
  - id: small-mlp-needs-scaling
    when:
      steps: [{step: model, use: [mlp_classifier@1]}]
      data: {rows: {max: 1000}}
    require: [{step: scaler}]
  - id: prefer-minmax
    soft: true
    require: [{step: scaler, use: [min_max_scaler@1]}]
~~~

An atom `{step, use}` holds when the step is present and, if `use` is given, selects one of
those candidates. A rule applies when every condition in `when` holds; it then needs every
`require` atom to hold and no `forbid` atom to. Forbidding one candidate therefore leaves
its siblings available.

`data` compares facts about the development rows (never the test rows) with inclusive
bounds: `rows`, `numeric_features`, `categorical_features`, `columns_with_missing`,
`max_categories`, `classes` and `minority_fraction`.

`semantic` states a condition in natural language. While unresolved it is *unknown*: a plan
is admitted only if the rule would be satisfied either way.

Soft rules order plans, those meeting all of them first, and never exclude one.

## Planning

At most `budget.plans` plans are proposed within `budget.planning_seconds`. The report says
whether the space is `complete`, `bounded` by the plan limit, `truncated` by the deadline or
`unsatisfiable`, naming the conflicting rules. `seeds.planning` reproduces the proposal
order; the sample is not claimed to be uniform.

## Execution and budgets

Every plan contributes configurations in turn until its finite grid is covered. Ranges need
a search strategy, which arrives with S8; until then they are rejected before a run starts.

A configuration under one estimator seed is a trial. A configuration is admitted only if
its complete seed group fits the remaining `trials` and `fits`, and it has an aggregate
score only when every seed succeeded. Retries consume `fits`.

Each fit runs in a fresh process that receives training rows, their labels and unlabeled
rows to predict. Failures are classified as `invalid-configuration`, `code-defect`,
`fitting-failure`, `invalid-output`, `timeout`, `cancelled` or `infrastructure-failure`;
only the last is retried, up to `max_attempts`.

`ageml resume RUN_DIRECTORY` continues an interrupted run in the same environment without
repeating committed work.
