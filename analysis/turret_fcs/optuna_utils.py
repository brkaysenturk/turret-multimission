"""Ortak Optuna TPE yardimcilari re-export'u (SSOT: turret_core.optuna_utils)."""

from turret_core.optuna_utils import (
    recommended_startup_trials,
    recommended_webots_startup_trials,
)

__all__ = [
    "recommended_startup_trials",
    "recommended_webots_startup_trials",
]
