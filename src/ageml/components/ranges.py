"""Values worth trying when a specification says `auto` and no language model suggests others.

As in a specification, a list holds choices and a mapping is an interval.
"""

from collections.abc import Mapping
from typing import Any

TREE = {"max_depth": [None, 3, 5, 10], "min_samples_leaf": {"low": 1, "high": 20}}
FOREST = {
    "n_estimators": [200],
    "max_depth": [None, 5, 10, 20],
    "min_samples_leaf": {"low": 1, "high": 10},
    "max_features": ["sqrt", 0.5, 1.0],
}
BOOSTING = {
    "learning_rate": {"low": 0.01, "high": 0.3, "log": True},
    "max_iter": [100, 300],
    "max_leaf_nodes": [15, 31, 63],
    "min_samples_leaf": {"low": 5, "high": 50},
    "l2_regularization": [0.0, 0.1, 1.0],
}
KERNEL = {
    "C": {"low": 0.01, "high": 100.0, "log": True},
    "kernel": ["rbf", "linear"],
    "gamma": ["scale", "auto"],
}
NEIGHBORS = {"n_neighbors": {"low": 1, "high": 30}, "weights": ["uniform", "distance"]}
MLP = {
    "hidden_layer_sizes": [[32], [64], [64, 32]],
    "alpha": {"low": 0.00001, "high": 0.1, "log": True},
    "max_iter": [500],
}
PENALTY = {"low": 0.001, "high": 100.0, "log": True}
CLUSTERS = {"low": 2, "high": 10}

RANGES: Mapping[str, Mapping[str, Any]] = {
    "simple_imputer@1": {"strategy": ["median", "mean"], "add_indicator": [False, True]},
    "categorical_imputer@1": {"strategy": ["most_frequent", "constant"]},
    "one_hot_encoder@1": {"min_frequency": [None, 5]},
    "date_features@1": {"cyclical": [False, True]},
    "text_features@1": {"n_components": [10, 50], "analyzer": ["word", "char_wb"]},
    "logistic_regression@1": {"alpha": PENALTY, "max_iter": [1000]},
    "decision_tree_classifier@1": TREE,
    "random_forest_classifier@1": FOREST,
    "hist_gradient_boosting_classifier@1": BOOSTING,
    "svc@1": KERNEL,
    "k_neighbors_classifier@1": NEIGHBORS,
    "mlp_classifier@1": MLP,
    "ridge@1": {"alpha": PENALTY},
    "elastic_net@1": {
        "alpha": {"low": 0.0001, "high": 10.0, "log": True},
        "l1_ratio": [0.1, 0.5, 0.9],
        "max_iter": [5000],
    },
    "decision_tree_regressor@1": TREE,
    "random_forest_regressor@1": FOREST,
    "hist_gradient_boosting_regressor@1": BOOSTING,
    "svr@1": {**KERNEL, "epsilon": {"low": 0.001, "high": 1.0, "log": True}},
    "k_neighbors_regressor@1": NEIGHBORS,
    "mlp_regressor@1": MLP,
    "k_means@1": {"n_clusters": CLUSTERS, "n_init": [10]},
    "mini_batch_k_means@1": {"n_clusters": CLUSTERS},
    "bisecting_k_means@1": {"n_clusters": CLUSTERS},
    "birch@1": {"n_clusters": CLUSTERS, "threshold": {"low": 0.05, "high": 0.25}},
    "gaussian_mixture@1": {
        "n_components": CLUSTERS,
        "covariance_type": ["full", "tied", "diag", "spherical"],
    },
}
