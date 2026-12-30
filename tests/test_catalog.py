"""S10 acceptance: every shipped candidate, parameter domain and capability is real."""

import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from builders import load_bound
from sklearn.base import clone
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

from ageml.api import run
from ageml.assistance import profile
from ageml.components import COLUMN_TRANSFORMER, COMPONENTS, canonical_value
from ageml.components.registry import Component
from ageml.domain import Binding, Choices, ColumnRoles, ParameterKey, PipelinePlan, PlanNode
from ageml.execution.worker import build, observe
from ageml.factory import BuildContext
from ageml.pipelines import assign_seeds, render, validate_plan, verify
from ageml.planning.planner import enumerate_plans
from ageml.resources import DIR_EXAMPLES, FILE_DEFAULT_SPECIFICATION
from ageml.specification import applicable

type Values = dict[str, tuple[list[Any], list[Any]]]  # accepted and rejected

TREE: Values = {
    "max_depth": ([None, 1, 5], [0, 2.0]),
    "min_samples_leaf": ([1, 3], [0, 0.1]),
}
SPLITTING: Values = {**TREE, "min_samples_split": ([2, 5], [1])}
FOREST: Values = {
    **SPLITTING,
    "n_estimators": ([1, 5], [0]),
    "max_features": (["sqrt", "log2", 0.5, 1.0, None], ["auto", 0.0, 1.5]),
}
BOOSTING: Values = {
    **TREE,
    "learning_rate": ([0.1, 1.0], [0.0]),
    "max_iter": ([1, 5], [0]),
    "max_leaf_nodes": ([None, 2, 31], [1]),
    "l2_regularization": ([0.0, 1.0], [-1.0]),
}
KERNEL: Values = {
    "C": ([0.1, 10.0], [0.0]),
    "kernel": (["linear", "poly", "rbf", "sigmoid"], ["precomputed"]),
    "gamma": (["scale", "auto", 0.1], [0.0, "none"]),
}
NEIGHBORS: Values = {"n_neighbors": ([1, 5], [0]), "weights": (["uniform", "distance"], ["other"])}
MLP: Values = {
    "hidden_layer_sizes": ([(4,), (4, 2)], [(0,), 4]),
    "alpha": ([0.0, 0.1], [-0.1]),
    "max_iter": ([20], [0]),
}
CLUSTERS: tuple[list[Any], list[Any]] = ([2, 5], [1])
# Every advertised parameter.
VALUES: dict[str, Values] = {
    "simple_imputer@1": {
        "strategy": (["mean", "median", "most_frequent"], ["constant"]),
        "add_indicator": ([True, False], [1]),
    },
    "iterative_imputer@1": {"max_iter": ([1, 5], [0]), "tol": ([0.001], [0.0])},
    "categorical_imputer@1": {"strategy": (["most_frequent", "constant"], ["mean"])},
    "standard_scaler@1": {"with_mean": ([True, False], [0]), "with_std": ([True, False], [0])},
    "min_max_scaler@1": {
        "feature_range": ([(0.0, 1.0), (-1.0, 1.0)], [(0.0,)]),
        "clip": ([True, False], [0]),
    },
    "robust_scaler@1": {
        "with_centering": ([True, False], [0]),
        "with_scaling": ([True, False], [0]),
    },
    "one_hot_encoder@1": {"min_frequency": ([None, 1, 3], [0])},
    "ordinal_encoder@1": {},
    "date_features@1": {"cyclical": ([True, False], [1])},
    "text_features@1": {
        "n_components": ([1, 20], [0]),
        "max_features": ([None, 100], [0]),
        "analyzer": (["word", "char_wb"], ["char"]),
    },
    "power_transformer@1": {"standardize": ([True, False], [0])},
    "k_bins_discretizer@1": {
        "n_bins": ([2, 10], [1]),
        "encode": (["ordinal", "onehot-dense"], ["onehot"]),
        "strategy": (["uniform", "quantile", "kmeans"], ["other"]),
    },
    "binarizer@1": {"threshold": ([0.0, 0.5], ["0"])},
    "select_k_best_classification@1": {"k": ([1, 2, 10], [0])},
    "select_k_best_regression@1": {"k": ([1, 2, 10], [0])},
    "pca@1": {"n_components": ([None, 1, 0.95], [0, 1.5]), "whiten": ([True, False], [0])},
    "smote@1": {"k_neighbors": ([1, 5], [0])},
    "near_miss@1": {"version": ([1, 2], [0, 3]), "n_neighbors": ([1, 3], [0])},
    "gaussian_nb@1": {"var_smoothing": ([1e-9, 0.1], [-1.0])},
    "ada_boost_classifier@1": {"n_estimators": ([5], [0]), "learning_rate": ([0.1], [0.0])},
    "linear_regression@1": {},
    "lasso@1": {"alpha": ([0.01, 1.0], [0.0]), "max_iter": ([1000], [0])},
    "logistic_regression@1": {"alpha": ([0.1, 1.0], [0.0]), "max_iter": ([50], [0])},
    "decision_tree_classifier@1": SPLITTING,
    "random_forest_classifier@1": FOREST,
    "hist_gradient_boosting_classifier@1": BOOSTING,
    "svc@1": KERNEL,
    "k_neighbors_classifier@1": NEIGHBORS,
    "mlp_classifier@1": MLP,
    "ridge@1": {"alpha": ([0.0, 1.0], [-1.0])},
    "elastic_net@1": {
        "alpha": ([0.01, 1.0], [0.0]),
        "l1_ratio": ([0.0, 0.5, 1.0], [1.5]),
        "max_iter": ([1000], [0]),
    },
    "decision_tree_regressor@1": SPLITTING,
    "random_forest_regressor@1": FOREST,
    "hist_gradient_boosting_regressor@1": BOOSTING,
    "svr@1": {**KERNEL, "epsilon": ([0.0, 0.1], [-0.1])},
    "k_neighbors_regressor@1": NEIGHBORS,
    "mlp_regressor@1": MLP,
    "k_means@1": {
        "n_clusters": CLUSTERS,
        "init": (["k-means++", "random"], ["other"]),
        "n_init": ([1, 3], [0]),
    },
    "mini_batch_k_means@1": {
        "n_clusters": CLUSTERS,
        "batch_size": ([8, 100], [0]),
        "n_init": ([1, 3], [0]),
    },
    "bisecting_k_means@1": {
        "n_clusters": CLUSTERS,
        "bisecting_strategy": (["biggest_inertia", "largest_cluster"], ["other"]),
    },
    "birch@1": {
        "n_clusters": CLUSTERS,
        "threshold": ([0.1, 0.3], [0.0]),
        "branching_factor": ([2, 50], [1]),
    },
    "gaussian_mixture@1": {
        "n_components": CLUSTERS,
        "covariance_type": (["full", "tied", "diag", "spherical"], ["other"]),
        "reg_covar": ([0.0, 0.001], [-1.0]),
    },
}
MODELS = [name for name, item in COMPONENTS.items() if item.estimates]
SAMPLERS = [name for name, item in COMPONENTS.items() if item.resamples]
TRANSFORMERS = [name for name in VALUES if name not in MODELS + SAMPLERS]


def test_the_table_covers_the_whole_catalog() -> None:
    advertised = {name: set(item.parameters) for name, item in COMPONENTS.items()}
    del advertised[COLUMN_TRANSFORMER]
    assert {name: set(values) for name, values in VALUES.items()} == advertised


def test_the_reference_documents_every_component() -> None:
    text = (Path(__file__).parents[1] / "docs" / "specification.md").read_text(encoding="utf-8")
    rows = [line for line in text.splitlines() if line.startswith("|")]
    for name in VALUES:
        (row,) = (line for line in rows if f"`{name}`" in line)
        assert COMPONENTS[name].missing in row
        assert all(f"`{parameter}`" in row for parameter in VALUES[name])


def fixture(item: Component, missing: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    if item.accepts == {"datetime"}:
        days = pd.date_range("2024-01-01", periods=40)
        data = pd.DataFrame({"a": days, "b": days[::-1]})
    elif item.accepts <= {"categorical", "text"}:
        data = pd.DataFrame({c: rng.choice(["red", "green", "blue"], 40) for c in "ab"})
    else:
        data = pd.DataFrame(rng.normal(size=(40, 2)), columns=["a", "b"])
    if missing:
        data.loc[::7, "a"] = None
    signal = rng.normal(size=40)
    numeric = "regression" in (item.estimates, item.task)
    target = signal if numeric else np.where(signal > 0.4, "yes", "no")
    return data, pd.Series(target)


def construct(name: str, values: dict[str, Any]) -> Any:
    """The component alone, through the plan, template, verifier and binding check."""
    # Only the shape of the plan matters here, so it may lack an estimator.
    plan = PipelinePlan(
        task=COMPONENTS[name].estimates or COMPONENTS[name].task or "classification",
        nodes=(PlanNode(node_id="only", candidate_id=name),),
    )
    source, _ = render(plan)
    assert verify(source, plan).admitted
    bindings = tuple(
        Binding(
            key=ParameterKey(node_id="only", candidate_id=name, name=parameter),
            value=canonical_value(name, parameter, value),
        )
        for parameter, value in values.items()
    )
    bindings += assign_seeds(plan, 0)
    built = build(source, BuildContext(bindings, ColumnRoles(target="y", numeric=("a", "b"))))
    assert observe(built, bindings) == bindings
    return built


def use(name: str, values: dict[str, Any], missing: bool = False) -> np.ndarray:
    data, target = fixture(COMPONENTS[name], missing)
    built = construct(name, {**COMPONENTS[name].defaults, **values})
    # Parallel tests would otherwise fight over cores, as each fit takes all of them.
    with threadpool_limits(1), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # tiny fits need not converge
        if name in SAMPLERS:
            rows, labels = built.steps[0][1].fit_resample(data, target)
            assert labels.value_counts().nunique() == 1  # balanced
            return np.asarray(rows)
        built.fit(data, target)
        output = built.predict(data) if name in MODELS else built.transform(data)
        if COMPONENTS[name].probabilities and COMPONENTS[name].estimates == "classification":
            assert built.predict_proba(data).shape == (40, 2)
    assert len(output) == 40
    return np.asarray(output)


@pytest.mark.parametrize(
    ("name", "parameter"), [(name, parameter) for name in VALUES for parameter in VALUES[name]]
)
def test_every_advertised_value_binds_and_fits(name: str, parameter: str) -> None:
    accepted, rejected = VALUES[name][parameter]
    for value in accepted:
        output = use(name, {parameter: value})
        if COMPONENTS[name].estimates == "regression":
            assert np.isfinite(output).all()
    for value in rejected:
        with pytest.raises(ValueError):
            canonical_value(name, parameter, value)


@pytest.mark.parametrize("name", VALUES)
def test_declared_handling_of_missing_values_is_true(name: str) -> None:
    handling = COMPONENTS[name].missing
    if handling == "rejects":
        with pytest.raises(ValueError, match="NaN"):
            use(name, {}, missing=True)
        return
    output = use(name, {}, missing=True)
    if name in TRANSFORMERS + SAMPLERS:
        assert pd.isna(output).any() == (handling == "keeps")


@pytest.mark.parametrize("name", [n for n in MODELS if COMPONENTS[n].estimates == "classification"])
def test_declared_probabilities_are_true(name: str) -> None:
    assert hasattr(construct(name, {}), "predict_proba") == COMPONENTS[name].probabilities


@pytest.mark.parametrize("name", ["one_hot_encoder@1", "ordinal_encoder@1"])
def test_encoders_accept_unseen_and_missing_categories(name: str) -> None:
    data, target = fixture(COMPONENTS[name], missing=True)
    built = construct(name, {}).fit(data, target)
    unseen = pd.DataFrame({"a": ["violet", None], "b": ["red", "violet"]})
    codes = built.transform(unseen)
    assert np.isfinite(codes).all()
    if name == "ordinal_encoder@1":
        assert codes[:, 0].tolist() == [-1, -2]  # unseen and missing stay distinguishable


TABLE = {
    "target": "target",
    "numeric": ("number_1", "number_2"),
    "categorical": ("category_1",),
}


def table(task: str) -> pd.DataFrame:
    """A leading target, missing values in both kinds and categories unseen in training."""
    rng = np.random.default_rng(2)
    size = 150
    frame = pd.DataFrame(
        {
            "target": np.zeros(size),
            "number_1": rng.normal(size=size),
            "category_1": rng.choice(["red", "green"], size),
            "number_2": rng.normal(size=size),
        }
    )
    signal = frame["number_1"] + (frame["category_1"] == "red")
    frame["target"] = np.where(signal > 0.5, "a", "b") if task == "classification" else signal
    frame.loc[::9, "number_2"] = np.nan
    frame.loc[::13, "category_1"] = None
    frame.loc[::17, "category_1"] = [f"rare-{i}" for i in range(len(frame.loc[::17]))]
    return frame


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_default_profile_offers_the_catalog_and_runs(task: str, tmp_path: Path) -> None:
    spec = load_bound(FILE_DEFAULT_SPECIFICATION, task=task, columns=TABLE)
    offered = set(spec.steps[task].candidates)
    left_out = {
        "gaussian_nb@1",
        "ada_boost_classifier@1",
        "linear_regression@1",
        "lasso@1",
    }
    models = {name for name in MODELS if COMPONENTS[name].estimates == task}
    assert offered == models - left_out
    offered |= {use for step in spec.steps.values() for use in step.candidates}
    # Selection, reduction, discretization and resampling are for specifications that want them.
    assert offered >= {
        n for n in TRANSFORMERS if n.endswith(("imputer@1", "encoder@1", "scaler@1"))
    }

    small = spec.budget.model_copy(update={"trials": 6, "plans": 6})
    evaluation = spec.evaluation.model_copy(update={"folds": 1})
    execution = spec.execution.model_copy(update={"workers": 3})
    spec = spec.model_copy(
        update={"budget": small, "evaluation": evaluation, "execution": execution}
    )
    report = run(table(task), spec, runs_dir=tmp_path)
    assert [c.status for c in report.configurations] == ["complete"] * 6
    assert report.final_evaluation is not None
    assert report.final_evaluation.status == "complete"


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_default_profile_scales_and_one_hot_encodes_where_it_matters(task: str) -> None:
    spec = load_bound(FILE_DEFAULT_SPECIFICATION, task=task, columns=TABLE)
    spec = spec.model_copy(update={"budget": spec.budget.model_copy(update={"plans": 100})})
    facts = profile(spec, table(task))
    assert (facts.columns_with_missing, facts.numeric_with_missing) == (2, 1)
    report = enumerate_plans(applicable(spec)[0], facts)
    assert report.status == "complete"
    seen = set()
    for planned in report.plans:
        chosen = {c.step_id: c.candidate_id for c in planned.selection}
        model = str(chosen[task])
        seen.add(model)
        if not any(tree in model for tree in ("tree", "forest", "boosting")):
            assert chosen["scaling"] is not None
            assert chosen["encoding"] == "one_hot_encoder@1"
    assert seen == set(spec.steps[task].candidates)


def test_an_undeclared_parameter_gets_a_default_that_works(tmp_path: Path) -> None:
    text = (DIR_EXAMPLES / "mixed-classification.yaml").read_text(encoding="utf-8")
    declared = "strategy: [most_frequent]"
    assert text.count(declared) == 1
    columns = {"target": "y", "number_1": "x", "category_1": "colour", "number_2": "row"}
    data = table("classification").rename(columns=columns)
    spec = load_bound(text.replace(declared, ""))
    report = run(data, spec, runs_dir=tmp_path, finalize=False)
    (configuration,) = report.configurations
    assert configuration.status == "complete"
    chosen = {b.key.node_id: b.value for b in configuration.configuration.bindings}
    assert chosen["categorical-imputation"] == "most_frequent"
    constant = load_bound(text.replace("[most_frequent]", "[constant]"))
    (planned,) = enumerate_plans(constant, profile(constant, data)).plans
    domains = {d.key.node_id: d.domain for d in planned.plan.domains}
    assert domains["categorical-imputation"] == Choices(values=("constant",))
    lacking = configuration.plan.model_copy(update={"domains": ()})
    with pytest.raises(ValueError, match=r"categorical-imputation.*strategy.*needs a domain"):
        validate_plan(lacking)


SELECTING = """
version: 1
task: classification
columns: {target: target, numeric: [number_1, number_2], categorical: [category_1]}
evaluation: {metric: balanced_accuracy, folds: 2}
pipeline:
  - parallel: {numeric: [imputer, scaler], categorical: [filler, encoder]}
  - features
  - rebalancing
  - model
steps:
  imputer: {candidates: {simple_imputer@1: }}
  scaler: {candidates: {power_transformer@1: }}
  filler: {candidates: {categorical_imputer@1: }}
  encoder: {candidates: {one_hot_encoder@1: }}
  features: {candidates: {select_k_best_classification@1: {k: [3]}, pca@1: }}
  rebalancing: {optional: true, candidates: {smote@1: , near_miss@1: }}
  model: {candidates: {gaussian_nb@1: }}
"""


def test_features_are_selected_and_classes_rebalanced_after_routing(tmp_path: Path) -> None:
    report = run(table("classification"), load_bound(SELECTING), runs_dir=tmp_path)
    assert len(report.configurations) == 6
    assert [c.status for c in report.configurations] == ["complete"] * 6
    for item in report.configurations:
        resampled = any(COMPONENTS[n.candidate_id].resamples for n in item.plan.walk())
        assert ("imblearn.pipeline" in item.source) == resampled
        assert ("sklearn.pipeline" in item.source) != resampled
        foreign = item.source.replace("imblearn.pipeline", "sklearn.pipeline")
        assert verify(foreign, item.plan).admitted != resampled
    assert report.final_evaluation is not None
    assert report.final_evaluation.status == "complete"


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("power_transformer@1", "smote@1", "outside parallel parts"),
        ("gaussian_nb@1", "smote@1", "needs a model"),
    ],
)
def test_misplaced_components_are_refused(old: str, new: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_bound(SELECTING.replace(old, new))


def test_resampling_without_its_library_is_refused_before_a_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "imblearn", None)
    with pytest.raises(ValueError, match=r"age-ml\[imbalance\]"):
        run(table("classification"), load_bound(SELECTING), runs_dir=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["svr@1", "mlp_regressor@1"])
def test_regressors_sensitive_to_scale_cope_with_large_targets(name: str) -> None:
    """Prices in the hundreds of thousands must not reduce them to guessing the mean."""
    rows = np.random.default_rng(0).normal(size=(200, 3))
    prices = 200_000 + rows @ [80_000.0, 30_000.0, 0.0]
    model = construct(name, {}).fit(rows[:150], prices[:150])
    assert r2_score(prices[150:], model.predict(rows[150:])) > 0.8
    constant = construct(name, {}).fit(rows, np.full(200, 7.0))
    assert constant.predict(rows) == pytest.approx(7, abs=0.5)
    assert repr(clone(model)) == repr(model)


def test_iterative_imputation_models_only_columns_with_gaps() -> None:
    rows = np.random.default_rng(0).normal(size=(50, 4))
    rows[0, 1] = np.nan
    model = construct("iterative_imputer@1", {}).fit(rows)
    assert {step.feat_idx for step in model[-1].imputation_sequence_} == {1}
