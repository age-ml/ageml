# Migrating from AGE-ML 5

Version 6 is a new implementation with a new specification format and API. Nothing of version 5
is imported or read: old specifications must be rewritten and old results stay with the old
version. This guide was written against version 5 at commit `b187a66`.

## Running

~~~bash
# 5
python -m ageml --spec_path spec.yml --dataset_path adult.csv --target_column class \
  --task classification --validation_metric balanced_accuracy --model_name gemini-2.5-flash
# 6
ageml run --spec specification.yaml --data adult.csv --target class
~~~

| Version 5 | Version 6 |
|---|---|
| `target_column`, `task` | `--target`; `--task` only if it cannot be [inferred](specification.md#dataset) |
| Column types inferred from data | Inferred too, shown, and replaced with `--numeric`, `--categorical` or `--ignored` |
| `validation_metric`, `maximize` | `evaluation.metric`; the direction is known |
| `split_seed` | `evaluation.split_seed` |
| `split_manifest` | No equivalent; the same seed and data give the same partition |
| `model_provider`, `model_name`, `model_base_url`, `model_api_key_env` | `llm.provider` (`google_genai` for Gemini), `llm.model`, `llm.base_url`, `llm.api_key_env` |
| `model_seed`, `model_temperature` | `llm.seed`, `llm.temperature` |
| `run_seed` | `seeds.planning`, `seeds.search`, `seeds.estimator`, `seeds.final` |
| `time_budget_seconds`, `budgets.time` | `budget.max_time` |
| `budgets.pipelines` | `budget.plans`; `budget.trials` also bounds configurations |
| `budgets.workers` | `execution.workers` |
| `budgets.generation_attempts` | `generation.repairs` and `budget.llm_requests` |
| `retry_on_execution_failure` | No equivalent; only lost workers are retried |
| `retry_on_semantic_failure` | `generation.repairs: 0` disables repairs; a program checks the source, not a model |
| `protocol_output_dir`, `out/` | `~/.ageml/runs`, or `--runs-dir`; one directory per run |
| Results read from MLflow | `ageml.api.load_run`; MLflow is an [optional view](api.md#mlflow) |

By default reviewed templates write the pipelines, and a language model only
[advises](language-models.md). Ask it to write them with `generation.source: llm`; its source then runs only in a container.

## Specification

~~~yaml
# 5
pipeline:
  steps:
    normalization:
      candidates:
        - minmax: {params: {feature_range: [[0, 1]]}}
    classification:
      candidates:
        - knn: {params: {n_neighbors: [5, 11]}}
ordering:
  - sequence: [normalization, classification]
constraints:
  - if: {step: {classification: knn}}
    require: [normalization]
~~~

~~~yaml
# 6
pipeline: [normalization, classification]  # the order of the list is the order of the pipeline
steps:
  normalization:
    optional: true  # was the default; now steps are mandatory unless optional
    candidates:
      min_max_scaler: {feature_range: [[0, 1]]}
  classification:
    candidates:
      k_neighbors_classifier: {n_neighbors: [5, 11]}
constraints:
  neighbors-need-scaling:
    if: {classification: k_neighbors_classifier}
    require: {normalization: any}
~~~

One specification can still serve several tasks: put their steps in a `choice`, and those that do
not suit the task are left out, without constraints to tell them apart. Conditions on
data use [measured facts](specification.md#constraints), and anything else can be written as a
`semantic` condition. `technical_details` has no equivalent.

| Version 5 | Version 6 |
|---|---|
| `simple_imputer`, `iterative_imputer` | `simple_imputer@1` (`strategy`), `iterative_imputer@1` |
| `standard`, `minmax`, `robust_scaler` | `standard_scaler@1`, `min_max_scaler@1`, `robust_scaler@1` (without `quantile_range`) |
| `decision_tree`, `random_forest`, `random_forest_regressor` | `decision_tree_classifier@1` (without `min_samples_split`), `random_forest_classifier@1`, `random_forest_regressor@1` |
| `knn`, `knn_regressor` | `k_neighbors_classifier@1`, `k_neighbors_regressor@1` |
| `nn`, `nn_regressor` | `mlp_classifier@1`, `mlp_regressor@1` |
| `ridge`, `elastic_net`, `svr` | `ridge@1`, `elastic_net@1`, `svr@1` |
| `linear`, `lasso` | `ridge@1` with `alpha: [0.0]`, `elastic_net@1` with `l1_ratio: [1.0]` |
| `naive_bayes`, `ada_boost` | `gaussian_nb@1`, `ada_boost_classifier@1` |
| `kbins`, `binarizer`, `power_transformer` | `k_bins_discretizer@1`, `binarizer@1`, `power_transformer@1` |
| `select_k_best`, `pca` | `select_k_best_classification@1` or `select_k_best_regression@1`, `pca@1` |
| `smote`, `near_miss` | `smote@1`, `near_miss@1` |

Categorical columns, which version 5 left to generated code, need a step with an
encoder; the [default specification](specification.md#default-specification) shows one.

## Scores are not comparable

Do not expect the numbers of version 5. Version 6 reserves the test rows before looking at the
data, selects on validation only, scores a configuration only when every fold and seed
succeeded, refits the winner on all development rows and tests it once.
