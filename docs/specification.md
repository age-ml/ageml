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
| `budget` | `trials`, `plans`, `planning_seconds` |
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
