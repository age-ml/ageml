"""The shared source of component identity, typed parameters, capabilities and seed targets."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import cache
from typing import Annotated, Any, Literal

from annotated_types import Ge, Gt, Le, Lt
from pydantic import ConfigDict, TypeAdapter, ValidationError

from ageml.domain import ColumnKind, Task, Value

Positive = Annotated[int, Ge(1)]
PositiveFloat = Annotated[float, Gt(0)]
NonNegativeFloat = Annotated[float, Ge(0)]
NUMERIC: frozenset[ColumnKind] = frozenset({"numeric"})
CATEGORICAL: frozenset[ColumnKind] = frozenset({"categorical"})
COLUMN_TRANSFORMER = "column_transformer@1"


@dataclass(frozen=True)
class Component:
    """A versioned constructor. Parameter types are the native codecs of its bindings."""

    candidate_id: str
    path: str
    parameters: Mapping[str, Any] = field(default_factory=dict)
    fixed: Mapping[str, Value] = field(default_factory=dict)
    # Values of undeclared parameters whose library default does not suit the component.
    defaults: Mapping[str, Value] = field(default_factory=dict)
    accepts: frozenset[ColumnKind] = NUMERIC
    produces: ColumnKind | None = None  # None: the kinds it received
    estimates: Task | None = None
    task: Task | None = None  # the only task a transformer or sampler makes sense for
    resamples: bool = False  # changes the training rows, never those to predict
    seed_parameter: str | None = None
    missing: Literal["removes", "keeps", "rejects"] = "keeps"  # what it does with missing values
    probabilities: bool = True  # whether a classifier can predict them

    @property
    def module(self) -> str:
        return self.path.rpartition(".")[0]

    @property
    def name(self) -> str:
        return self.path.rpartition(".")[2]


TREE = {"max_depth": Positive | None, "min_samples_leaf": Positive}
SPLITTING = {**TREE, "min_samples_split": Annotated[int, Ge(2)]}
FOREST = {
    **SPLITTING,
    "n_estimators": Positive,
    "max_features": Literal["sqrt", "log2"] | Annotated[float, Gt(0), Le(1)] | None,
}
BOOSTING = {
    **TREE,
    "learning_rate": PositiveFloat,
    "max_iter": Positive,
    "max_leaf_nodes": Annotated[int, Ge(2)] | None,
    "l2_regularization": NonNegativeFloat,
}
KERNEL = {
    "C": PositiveFloat,
    "kernel": Literal["linear", "poly", "rbf", "sigmoid"],
    "gamma": Literal["scale", "auto"] | PositiveFloat,
}
NEIGHBORS = {"n_neighbors": Positive, "weights": Literal["uniform", "distance"]}
CLUSTERS = Annotated[int, Ge(2)]
MLP = {
    "hidden_layer_sizes": tuple[Positive, ...],
    "alpha": NonNegativeFloat,
    "max_iter": Positive,
}
COMPONENTS = {
    item.candidate_id: item
    for item in (
        Component(COLUMN_TRANSFORMER, "sklearn.compose.ColumnTransformer"),
        Component(
            "simple_imputer@1",
            "sklearn.impute.SimpleImputer",
            {"strategy": Literal["mean", "median", "most_frequent"], "add_indicator": bool},
            missing="removes",
        ),
        Component(
            "iterative_imputer@1",
            "sklearn.impute.IterativeImputer",
            {"max_iter": Positive, "tol": PositiveFloat},
            # Otherwise it also models every column without gaps, which takes minutes on wide data.
            fixed={"skip_complete": True},
            seed_parameter="random_state",
            missing="removes",
        ),
        Component(
            "categorical_imputer@1",
            "sklearn.impute.SimpleImputer",
            {"strategy": Literal["most_frequent", "constant"]},
            fixed={"fill_value": "missing"},
            defaults={"strategy": "most_frequent"},
            accepts=CATEGORICAL,
            missing="removes",
        ),
        Component(
            "standard_scaler@1",
            "sklearn.preprocessing.StandardScaler",
            {"with_mean": bool, "with_std": bool},
        ),
        Component(
            "min_max_scaler@1",
            "sklearn.preprocessing.MinMaxScaler",
            {"feature_range": tuple[float, float], "clip": bool},
        ),
        Component(
            "robust_scaler@1",
            "sklearn.preprocessing.RobustScaler",
            {"with_centering": bool, "with_scaling": bool},
        ),
        Component(
            "one_hot_encoder@1",
            "sklearn.preprocessing.OneHotEncoder",
            {"min_frequency": Positive | None},
            fixed={"handle_unknown": "ignore", "sparse_output": False},
            accepts=CATEGORICAL,
            produces="numeric",
            missing="removes",
        ),
        Component(
            "ordinal_encoder@1",
            "sklearn.preprocessing.OrdinalEncoder",
            fixed={
                "handle_unknown": "use_encoded_value",
                "unknown_value": -1,
                "encoded_missing_value": -2,
            },
            accepts=CATEGORICAL,
            produces="numeric",
            missing="removes",
        ),
        Component(
            "power_transformer@1",
            "sklearn.preprocessing.PowerTransformer",
            {"standardize": bool},
        ),
        Component(
            "k_bins_discretizer@1",
            "sklearn.preprocessing.KBinsDiscretizer",
            {
                "n_bins": Annotated[int, Ge(2)],
                "encode": Literal["ordinal", "onehot-dense"],
                "strategy": Literal["uniform", "quantile", "kmeans"],
            },
            defaults={"encode": "ordinal"},  # the library's sparse output suits few models
            seed_parameter="random_state",
            missing="rejects",
        ),
        Component(
            "binarizer@1",
            "sklearn.preprocessing.Binarizer",
            {"threshold": float},
            missing="rejects",
        ),
        Component(
            "select_k_best_classification@1",
            "sklearn.feature_selection.SelectKBest",
            {"k": Positive},
            task="classification",
            missing="rejects",
        ),
        Component(
            "select_k_best_regression@1",
            "ageml.estimators.SelectKBestRegression",
            {"k": Positive},
            task="regression",
            missing="rejects",
        ),
        Component(
            "pca@1",
            "sklearn.decomposition.PCA",
            {"n_components": Positive | Annotated[float, Gt(0), Lt(1)] | None, "whiten": bool},
            seed_parameter="random_state",
            missing="rejects",
        ),
        Component(
            "smote@1",
            "imblearn.over_sampling.SMOTE",
            {"k_neighbors": Positive},
            task="classification",
            resamples=True,
            seed_parameter="random_state",
            missing="rejects",
        ),
        Component(
            "near_miss@1",
            "imblearn.under_sampling.NearMiss",
            {"version": Literal[1, 2], "n_neighbors": Positive},
            task="classification",
            resamples=True,
            missing="rejects",
        ),
        Component(
            "logistic_regression@1",
            "sklearn.linear_model.LogisticRegression",
            {"alpha": PositiveFloat, "max_iter": Positive},
            estimates="classification",
            seed_parameter="random_state",
            missing="rejects",
        ),
        Component(
            "decision_tree_classifier@1",
            "sklearn.tree.DecisionTreeClassifier",
            SPLITTING,
            estimates="classification",
            seed_parameter="random_state",
        ),
        Component(
            "random_forest_classifier@1",
            "sklearn.ensemble.RandomForestClassifier",
            FOREST,
            estimates="classification",
            seed_parameter="random_state",
        ),
        Component(
            "hist_gradient_boosting_classifier@1",
            "sklearn.ensemble.HistGradientBoostingClassifier",
            BOOSTING,
            estimates="classification",
            seed_parameter="random_state",
        ),
        Component(
            "svc@1",
            "sklearn.svm.SVC",
            KERNEL,
            estimates="classification",
            missing="rejects",
            probabilities=False,
        ),
        Component(
            "k_neighbors_classifier@1",
            "sklearn.neighbors.KNeighborsClassifier",
            NEIGHBORS,
            estimates="classification",
            missing="rejects",
        ),
        Component(
            "mlp_classifier@1",
            "sklearn.neural_network.MLPClassifier",
            MLP,
            estimates="classification",
            seed_parameter="random_state",
            missing="rejects",
        ),
        Component(
            "gaussian_naive_bayes@1",
            "sklearn.naive_bayes.GaussianNB",
            {"var_smoothing": NonNegativeFloat},
            estimates="classification",
            missing="rejects",
        ),
        Component(
            "ada_boost_classifier@1",
            "sklearn.ensemble.AdaBoostClassifier",
            {"n_estimators": Positive, "learning_rate": PositiveFloat},
            estimates="classification",
            seed_parameter="random_state",
            missing="rejects",
        ),
        Component(
            "linear_regression@1",
            "sklearn.linear_model.LinearRegression",
            estimates="regression",
            missing="rejects",
        ),
        Component(
            "lasso@1",
            "sklearn.linear_model.Lasso",
            {"alpha": PositiveFloat, "max_iter": Positive},
            estimates="regression",
            seed_parameter="random_state",
            missing="rejects",
        ),
        Component(
            "ridge@1",
            "sklearn.linear_model.Ridge",
            {"alpha": NonNegativeFloat},
            estimates="regression",
            seed_parameter="random_state",
            missing="rejects",
        ),
        Component(
            "elastic_net@1",
            "sklearn.linear_model.ElasticNet",
            {
                "alpha": PositiveFloat,
                "l1_ratio": Annotated[float, Ge(0), Le(1)],
                "max_iter": Positive,
            },
            estimates="regression",
            missing="rejects",
        ),
        Component(
            "decision_tree_regressor@1",
            "sklearn.tree.DecisionTreeRegressor",
            SPLITTING,
            estimates="regression",
            seed_parameter="random_state",
        ),
        Component(
            "random_forest_regressor@1",
            "sklearn.ensemble.RandomForestRegressor",
            FOREST,
            estimates="regression",
            seed_parameter="random_state",
        ),
        Component(
            "hist_gradient_boosting_regressor@1",
            "sklearn.ensemble.HistGradientBoostingRegressor",
            BOOSTING,
            estimates="regression",
            seed_parameter="random_state",
        ),
        Component(
            "svr@1",
            "ageml.estimators.StandardizedTargetSVR",
            KERNEL | {"epsilon": NonNegativeFloat},
            estimates="regression",
            missing="rejects",
        ),
        Component(
            "k_neighbors_regressor@1",
            "sklearn.neighbors.KNeighborsRegressor",
            NEIGHBORS,
            estimates="regression",
            missing="rejects",
        ),
        Component(
            "mlp_regressor@1",
            "ageml.estimators.StandardizedTargetMLPRegressor",
            MLP,
            estimates="regression",
            seed_parameter="random_state",
            missing="rejects",
        ),
        # Only clusterers that can assign rows they were not fitted on.
        Component(
            "k_means@1",
            "sklearn.cluster.KMeans",
            {"n_clusters": CLUSTERS, "init": Literal["k-means++", "random"], "n_init": Positive},
            estimates="clustering",
            seed_parameter="random_state",
            missing="rejects",
        ),
        Component(
            "mini_batch_k_means@1",
            "sklearn.cluster.MiniBatchKMeans",
            {"n_clusters": CLUSTERS, "batch_size": Positive, "n_init": Positive},
            estimates="clustering",
            seed_parameter="random_state",
            missing="rejects",
        ),
        Component(
            "bisecting_k_means@1",
            "sklearn.cluster.BisectingKMeans",
            {
                "n_clusters": CLUSTERS,
                "bisecting_strategy": Literal["biggest_inertia", "largest_cluster"],
            },
            estimates="clustering",
            seed_parameter="random_state",
            missing="rejects",
        ),
        Component(
            "birch@1",
            "sklearn.cluster.Birch",
            {"n_clusters": CLUSTERS, "threshold": PositiveFloat, "branching_factor": CLUSTERS},
            estimates="clustering",
            missing="rejects",
        ),
        Component(
            "gaussian_mixture@1",
            "sklearn.mixture.GaussianMixture",
            {
                "n_components": CLUSTERS,
                "covariance_type": Literal["full", "tied", "diag", "spherical"],
                "reg_covar": NonNegativeFloat,
            },
            defaults={"n_components": 2},  # the library's single component is no clustering
            estimates="clustering",
            seed_parameter="random_state",
            missing="rejects",
        ),
    )
}


@dataclass(frozen=True)
class Metric:
    task: Task
    greater_is_better: bool
    needs_probabilities: bool = False


METRICS = {
    "accuracy": Metric("classification", True),
    "balanced_accuracy": Metric("classification", True),
    "f1_macro": Metric("classification", True),
    "roc_auc": Metric("classification", True, needs_probabilities=True),
    "log_loss": Metric("classification", False, needs_probabilities=True),
    "r2": Metric("regression", True),
    "rmse": Metric("regression", False),
    "mae": Metric("regression", False),
    "silhouette": Metric("clustering", True),
    "calinski_harabasz": Metric("clustering", True),
    "davies_bouldin": Metric("clustering", False),
}


def component(candidate_id: str) -> Component:
    try:
        return COMPONENTS[candidate_id]
    except KeyError:
        raise ValueError(f"unknown candidate {candidate_id!r}") from None


def latest(name: str) -> str:
    """Complete a name that has no version with the latest one; leave any other as it is."""
    found = [use for use in COMPONENTS if use.partition("@")[0] == name]
    return max(found, key=lambda use: int(use.partition("@")[2]), default=name)


def pipeline_path(candidate_ids: Iterable[str]) -> str:
    """The pipeline class of a plan: only imbalanced-learn's lets a step change the rows."""
    library = "imblearn" if any(component(c).resamples for c in candidate_ids) else "sklearn"
    return f"{library}.pipeline.Pipeline"


def supports(candidate_id: str, metric: str) -> None:
    """Reject a model that cannot produce what a metric needs."""
    if METRICS[metric].needs_probabilities and not component(candidate_id).probabilities:
        raise ValueError(f"{candidate_id} gives no probabilities, which {metric} needs")


def require_metric(metric: str, task: Task, models: Iterable[str]) -> None:
    """Reject a metric that does not measure the task or that a model cannot support."""
    if metric not in METRICS or METRICS[metric].task != task:
        raise ValueError(f"{metric!r} is not a {task} metric")
    for candidate_id in models:
        supports(candidate_id, metric)


@cache
def _codec(candidate_id: str, name: str) -> TypeAdapter[Any]:
    declared = component(candidate_id)
    if name not in declared.parameters:
        if name == declared.seed_parameter:
            raise ValueError(f"{name!r} is a seed controlled by AGE-ML and cannot be bound")
        raise ValueError(f"unknown parameter {name!r} of {candidate_id}")
    return TypeAdapter(
        declared.parameters[name], config=ConfigDict(strict=True, allow_inf_nan=False)
    )


def canonical_value(candidate_id: str, name: str, value: object) -> Any:
    """Decode a declared value into the parameter's native type, or reject it."""
    try:
        return _codec(candidate_id, name).validate_python(value)
    except ValidationError as error:
        reasons = dict.fromkeys(detail["msg"] for detail in error.errors())
        raise ValueError(f"{'; '.join(reasons)} (got {value!r})") from None
