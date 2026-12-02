"""Statik gorsel kilit takipcileri icin ortak puanlama re-export'u (SSOT: turret_core.static_tracker_scoring)."""

from turret_core.static_tracker_scoring import (
    STATIC_TRACKER_SCENARIO_DURATION_S,
    score_static_tracker_arrays,
)

__all__ = [
    "STATIC_TRACKER_SCENARIO_DURATION_S",
    "score_static_tracker_arrays",
]
