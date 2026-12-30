"""The identity of trials."""

from dataclasses import dataclass

from ageml.domain import (
    Configuration,
    DatasetSnapshot,
    Environment,
    Partition,
    PipelinePlan,
    TrialSpec,
)
from ageml.pipelines import assign_seeds
from ageml.runs.reports import Request
from ageml.specification import Seeds


@dataclass(frozen=True)
class Identities:
    """Fingerprints shared by every trial of a run."""

    dataset: str
    evaluation: str
    partition: str
    environment: str

    @classmethod
    def of(
        cls,
        request: Request,
        dataset: DatasetSnapshot,
        split: Partition,
        environment: Environment,
    ) -> "Identities":
        return cls(
            dataset=dataset.fingerprint,
            evaluation=request.evaluation.fingerprint,
            partition=split.fingerprint,
            environment=environment.fingerprint,
        )


def trial_specs(
    configuration: Configuration, plan: PipelinePlan, identities: Identities, seeds: Seeds
) -> tuple[TrialSpec, ...]:
    """The complete seed group of a configuration."""
    return tuple(
        TrialSpec(
            dataset=identities.dataset,
            evaluation=identities.evaluation,
            partition=identities.partition,
            environment=identities.environment,
            plan=configuration.plan,
            revision=configuration.revision,
            bindings=configuration.bindings,
            estimator_seed=seed,
            seeds=assign_seeds(plan, seed),
        )
        for seed in seeds.estimator
    )
