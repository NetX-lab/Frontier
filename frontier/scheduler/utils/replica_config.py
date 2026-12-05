"""Compatibility imports for cluster-local replica scheduler configuration."""

from frontier.config.replica_scheduler_config import (
    _CLUSTER_PREFIX,
    _OVERRIDE_FIELDS,
    _SCHEDULER_TYPES,
    resolve_replica_scheduler_config,
)

__all__ = ["resolve_replica_scheduler_config"]
