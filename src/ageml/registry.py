"""The shared source of component identity, typed parameters, capabilities and seed targets."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from typing import Annotated, Any, Literal

from annotated_types import Ge, Gt, Le
from pydantic import ConfigDict, TypeAdapter, ValidationError

from ageml.domain import ColumnKind, Task, Value

Positive = Annotated[int, Ge(1)]
PositiveFloat = Annotated[float, Gt(0)]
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
    accepts: frozenset[ColumnKind] = NUMERIC
    produces: ColumnKind | None = None  # None: the kinds it received
    estimates: Task | None = None
    seed_parameter: str | None = None

    @property
    def module(self) -> str:
        return self.path.rpartition(".")[0]

    @property
    def name(self) -> str:
        return self.path.rpartition(".")[2]


FOREST = {
    "n_estimators": Positive,
    "max_depth": Positive | None,
    "min_samples_leaf": Positive,
    "max_features": Literal["sqrt", "log2"] | Annotated[float, Gt(0), Le(1)] | None,
}
COMPONENTS = {
    item.candidate_id: item
    for item in (
        Component(COLUMN_TRANSFORMER, "sklearn.compose.ColumnTransformer"),
        Component(
            "simple_imputer@1",
            "sklearn.impute.SimpleImputer",
            {"strategy": Literal["mean", "median", "most_frequent"], "add_indicator": bool},
        ),
        Component(
            "iterative_imputer@1",
            "sklearn.impute.IterativeImputer",
            {"max_iter": Positive, "tol": PositiveFloat},
            seed_parameter="random_state",
        ),
        Component(
            "categorical_imputer@1",
            "sklearn.impute.SimpleImputer",
            {"strategy": Literal["most_frequent", "constant"]},
            fixed={"fill_value": "missing"},
            accepts=CATEGORICAL,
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
            "one_hot_encoder@1",
            "sklearn.preprocessing.OneHotEncoder",
            {"min_frequency": Positive | None},
            fixed={"handle_unknown": "ignore", "sparse_output": False},
            accepts=CATEGORICAL,
            produces="numeric",
        ),
        Component(
            "logistic_regression@1",
            "sklearn.linear_model.LogisticRegression",
            {"alpha": PositiveFloat, "max_iter": Positive},
            estimates="classification",
            seed_parameter="random_state",
        ),
        Component(
            "mlp_classifier@1",
            "sklearn.neural_network.MLPClassifier",
            {
                "hidden_layer_sizes": tuple[Positive, ...],
                "alpha": Annotated[float, Ge(0)],
                "max_iter": Positive,
            },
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
            "ridge@1",
            "sklearn.linear_model.Ridge",
            {"alpha": Annotated[float, Ge(0)]},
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
}


def component(candidate_id: str) -> Component:
    try:
        return COMPONENTS[candidate_id]
    except KeyError:
        raise ValueError(f"unknown candidate {candidate_id!r}") from None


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
