"""Experimental query-budgeted patch research primitives.

This package supplies configuration, environments, policy features, callbacks,
and evaluation helpers. It is not a completed end-to-end training CLI or a source
of the historical DIRP paper results. See docs/EXPERIMENT_STATUS.md.
"""

from patchrl.config import (
    AttackGoalConfig,
    AssetsConfig,
    ConfigError,
    ExperimentConfig,
    TrainingConfig,
    load_experiment_config,
    parse_experiment_config,
)

__all__ = [
    "AttackGoalConfig",
    "AssetsConfig",
    "ConfigError",
    "ExperimentConfig",
    "TrainingConfig",
    "load_experiment_config",
    "parse_experiment_config",
]
