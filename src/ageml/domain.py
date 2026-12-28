"""Immutable, content-identified records shared by every AGE-ML boundary."""

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = 1

type Value = bool | int | float | str | tuple[Value, ...] | None
type Task = Literal["classification", "regression"]
type Label = bool | int | float | str


class Record(BaseModel):
    """A frozen value whose identity is the digest of its canonical payload."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)

    def canonical_payload(self) -> str:
        return json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), allow_nan=False
        )

    @property
    def fingerprint(self) -> str:
        envelope = f"{type(self).__name__}/{SCHEMA_VERSION}\n{self.canonical_payload()}"
        return digest(envelope.encode())


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


class ParameterKey(Record):
    """Structural ownership of a parameter; never recovered from a display string."""

    node_id: str = Field(min_length=1)
    candidate_id: str = Field(min_length=1)
    name: str = Field(min_length=1)

    def __str__(self) -> str:
        return f"{self.node_id}[{self.candidate_id}].{self.name}"


class Binding(Record):
    key: ParameterKey
    value: Value


class PlanNode(Record):
    node_id: str = Field(min_length=1)
    candidate_id: str = Field(min_length=1)


class PipelinePlan(Record):
    task: Task
    nodes: tuple[PlanNode, ...] = Field(min_length=1)


class DatasetSnapshot(Record):
    content_digest: str
    target: str
    features: tuple[str, ...]
    dtypes: tuple[str, ...]
    rows: int


class EvaluationPlan(Record):
    metric: str
    split_seed: int
    test_fraction: float = Field(default=0.2, gt=0, lt=1)
    validation_fraction: float = Field(default=0.25, gt=0, lt=1)


class Fold(Record):
    train: tuple[int, ...] = Field(min_length=1)
    validation: tuple[int, ...] = Field(min_length=1)


class Partition(Record):
    test: tuple[int, ...] = Field(min_length=1)
    folds: tuple[Fold, ...] = Field(min_length=1)


class CodeRevision(Record):
    source_digest: str
    origin: Literal["template"]
    generator: str


class Environment(Record):
    python: str
    platform: str
    packages: tuple[tuple[str, str], ...]


class TrialSpec(Record):
    """Every input that can affect the scientific behavior of one trial."""

    dataset: str
    evaluation: str
    partition: str
    plan: str
    revision: str
    environment: str
    bindings: tuple[Binding, ...]
    estimator_seed: int
    seeds: tuple[Binding, ...]


class Prediction(Record):
    row_id: int
    label: Label


class TrialResult(Record):
    trial: str
    score_role: Literal["validation"] = "validation"
    metric: str
    score: float
    predictions: tuple[Prediction, ...]
