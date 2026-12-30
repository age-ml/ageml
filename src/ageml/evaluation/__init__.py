"""How pipelines are compared: partitions, trusted scoring and aggregation."""

from ageml.evaluation.partitions import partition, snapshot
from ageml.evaluation.scoring import Reference, aggregate, judge_output, reference

__all__ = ["Reference", "aggregate", "judge_output", "partition", "reference", "snapshot"]
