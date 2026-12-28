"""The shared source of component identity, ownership and seed targets."""

from dataclasses import dataclass

from ageml.domain import Task


@dataclass(frozen=True)
class Component:
    candidate_id: str
    module: str
    name: str
    parameters: frozenset[str]
    estimates: Task | None = None
    seed_parameter: str | None = None


COMPONENTS = {
    component.candidate_id: component
    for component in (
        Component("simple_imputer@1", "sklearn.impute", "SimpleImputer", frozenset({"strategy"})),
        Component(
            "standard_scaler@1",
            "sklearn.preprocessing",
            "StandardScaler",
            frozenset({"with_mean", "with_std"}),
        ),
        Component(
            "logistic_regression@1",
            "sklearn.linear_model",
            "LogisticRegression",
            frozenset({"C", "max_iter"}),
            estimates="classification",
            seed_parameter="random_state",
        ),
    )
}


def component(candidate_id: str) -> Component:
    try:
        return COMPONENTS[candidate_id]
    except KeyError:
        raise ValueError(f"unknown candidate {candidate_id!r}") from None
