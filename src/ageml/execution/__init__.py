"""Fits in fresh processes or containers, here or on a Nomad cluster."""

from ageml.execution.backends import Backend, ContainerBackend, LocalBackend
from ageml.execution.jobs import FILE_MODEL, FILE_OUTCOME, OUTCOME, Job, Mode, write_frame
from ageml.execution.nomad import NomadBackend, NomadCluster

__all__ = [
    "FILE_MODEL",
    "FILE_OUTCOME",
    "OUTCOME",
    "Backend",
    "ContainerBackend",
    "Job",
    "LocalBackend",
    "Mode",
    "NomadBackend",
    "NomadCluster",
    "write_frame",
]
